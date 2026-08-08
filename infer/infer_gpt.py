# Runs MMMU-Pro inference against an OpenAI model, either request-by-request
# or via the Batch API (recommended for full runs: half the cost, one job
# instead of hundreds of parallel requests).
#
# Usage: python infer/infer_gpt.py [MODEL] [MODE] [SETTING] [--batch] [--run-id N] [--start-at N] [--batch-size N]
# Example: python infer/infer_gpt.py gpt-5 cot "standard (4 options)" --batch --run-id 0

import argparse
import base64
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import requests
from dotenv import dotenv_values
from openai import OpenAI
from tqdm import tqdm

from common import (
    append_csv_row,
    build_prompt_and_images,
    compute_accuracy_from_outputs,
    get_unique_filename,
    load_existing_results,
    load_prompt_config,
    load_sliced_dataset,
    save_results_to_file,
)

MAX_OUTPUT_TOKENS = 1024
WORKERS = 10
BATCH_POLL_INTERVAL = 300  # seconds between batch status checks
BATCH_TIMEOUT = 24 * 60 * 60

PRICING = {
    "gpt-5": {"input": 1.25 / 1_000_000, "output": 10.00 / 1_000_000},
}
BATCH_PRICING = {model: {k: v * 0.5 for k, v in p.items()} for model, p in PRICING.items()}

ANSWER_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "answer_schema",
        "schema": {
            "type": "object",
            "properties": {
                "answer": {
                    "type": "string",
                    "enum": ["Answer: A", "Answer: B", "Answer: C", "Answer: D"],
                    "description": "The final answer in the format 'Answer: <letter>'",
                }
            },
            "required": ["answer"],
            "additionalProperties": False,
        },
        "strict": True,
    },
}

total_input_tokens = 0
total_output_tokens = 0


def encode_pil_image(pil_image):
    buffered = BytesIO()
    pil_image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode('utf-8')


def make_interleave_content(texts_or_images):
    content = []
    for item in texts_or_images:
        if isinstance(item, str):
            content.append({"type": "text", "text": item})
        else:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{encode_pil_image(item)}"},
            })
    return content


def create_batch_request(custom_id, prompt, images, model):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": make_interleave_content([prompt, *images])}],
        "max_completion_tokens": MAX_OUTPUT_TOKENS,
        "temperature": 1.0,
        "response_format": ANSWER_SCHEMA,
    }
    return {"custom_id": custom_id, "method": "POST", "url": "/v1/chat/completions", "body": body}


def create_batch_file(dataset, setting, prompt_config, model, run_id, start_at):
    os.makedirs("./batch_inputs", exist_ok=True)
    batch_file_path = f"./batch_inputs/{model}_{setting}_start{start_at}_run{run_id}_pid{os.getpid()}.jsonl"

    with open(batch_file_path, 'w', encoding='utf-8') as f:
        for idx, data in enumerate(dataset):
            prompt, images = build_prompt_and_images(data, setting, prompt_config)
            request = create_batch_request(f"request-{idx}", prompt, images, model)
            f.write(json.dumps(request, ensure_ascii=False) + '\n')

    return batch_file_path


def submit_batch_job(batch_file_path, client):
    with open(batch_file_path, 'rb') as f:
        file_response = client.files.create(file=f, purpose="batch")
    return client.batches.create(
        input_file_id=file_response.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )


def wait_for_batch_completion(batch_id, client):
    print(f"Waiting for batch {batch_id} to complete...")
    start_time = time.time()

    while True:
        batch_status = client.batches.retrieve(batch_id)

        if batch_status.status == "completed":
            print("Batch completed successfully!")
            return batch_status
        elif batch_status.status == "failed":
            print(f"Batch failed: {batch_status.errors}")
            return None
        elif batch_status.status in ("expired", "cancelled"):
            print(f"Batch {batch_status.status}")
            return None
        if time.time() - start_time > BATCH_TIMEOUT:
            print(f"Batch timeout reached ({BATCH_TIMEOUT} seconds)")
            return None

        print(f"Batch status: {batch_status.status}. Waiting {BATCH_POLL_INTERVAL} seconds...")
        time.sleep(BATCH_POLL_INTERVAL)


def download_batch_results(batch_status, client):
    if not batch_status.output_file_id:
        print("No output file available")
        return []
    result_file_response = client.files.content(batch_status.output_file_id)
    return [json.loads(line) for line in result_file_response.text.split('\n') if line.strip()]


def process_batch_results(batch_results, dataset):
    global total_input_tokens, total_output_tokens
    results = []

    for result in batch_results:
        idx = int(result['custom_id'].split('-')[1])
        data = dataset[idx]

        if result.get('error') is not None:
            results.append(({"error": result['error']}, data))
            continue

        response_data = result['response'].get('body', result['response'])
        choices = response_data.get('choices') or []
        if choices:
            raw_text = choices[0]['message']['content']
            try:
                response_content = json.loads(raw_text).get("answer", "").strip()
            except (ValueError, TypeError, AttributeError):
                response_content = raw_text.strip() if isinstance(raw_text, str) else str(raw_text)
        else:
            response_content = str(response_data)

        usage = response_data.get('usage', {})
        total_input_tokens += usage.get('input_tokens', usage.get('prompt_tokens', 0))
        total_output_tokens += usage.get('output_tokens', usage.get('completion_tokens', 0))

        results.append((response_content, data))

    return results


def request_with_images(texts_or_images, model, api_key, base_url, timeout=60):
    global total_input_tokens, total_output_tokens

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": make_interleave_content(texts_or_images)},
        ],
        "max_completion_tokens": MAX_OUTPUT_TOKENS,
    }
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}

    response = requests.post(f"{base_url}/chat/completions", headers=headers, json=payload, timeout=timeout)
    response.raise_for_status()
    response_json = response.json()

    usage = response_json.get("usage", {})
    total_input_tokens += usage.get("prompt_tokens", 0)
    total_output_tokens += usage.get("completion_tokens", 0)

    return response_json["choices"][0]["message"]["content"]


def process_prompt(data, setting, prompt_config, model, api_key, base_url):
    prompt, images = build_prompt_and_images(data, setting, prompt_config)
    try:
        response = request_with_images([prompt, *images], model, api_key, base_url)
    except Exception as e:
        response = {"error": str(e)}
    return response, data


def save_summary_to_csv(filename, model, num_questions, pricing, accuracy, is_batch):
    input_cost = total_input_tokens * pricing.get("input", 0)
    output_cost = total_output_tokens * pricing.get("output", 0)
    avg_cost_per_question = (input_cost + output_cost) / num_questions if num_questions else 0
    est_cost_1730 = avg_cost_per_question * 1730

    header = ["model", "num_questions", "total_input_tokens", "total_output_tokens",
              "avg_cost_per_question", "estimated_cost_1730", "estimated_cost_10x", "accuracy"]
    row = [
        f"{model}{'_batch' if is_batch else ''}",
        num_questions, total_input_tokens, total_output_tokens,
        f"{avg_cost_per_question:.5f}", f"{est_cost_1730:.4f}", f"{est_cost_1730 * 10:.4f}",
        accuracy,
    ]
    append_csv_row(filename, header, row)


def run_batch_processing(args, prompt_config):
    dataset = load_sliced_dataset(args.setting, args.start_at, args.batch_size)
    print(f"Running batch processing for {len(dataset)} questions...")

    client = OpenAI(api_key=args.api_key)
    batch_file_path = create_batch_file(dataset, args.setting, prompt_config, args.model, args.run_id, args.start_at)
    batch_response = submit_batch_job(batch_file_path, client)
    print(f"Submitted batch job: {batch_response.id}")

    batch_status = wait_for_batch_completion(batch_response.id, client)
    if not batch_status:
        print("Batch processing failed or timed out")
        return

    batch_results = download_batch_results(batch_status, client)
    print(f"Downloaded {len(batch_results)} results")
    results = process_batch_results(batch_results, dataset)

    output_path = get_unique_filename(f"./output/{args.model}_{args.setting}_{args.mode}_batch_run{args.run_id}.jsonl")
    save_results_to_file(results, output_path)

    accuracy = compute_accuracy_from_outputs(results)
    pricing = BATCH_PRICING.get(args.model, {})
    save_summary_to_csv("token_cost_summary_gpt.csv", args.model, len(dataset), pricing, accuracy, is_batch=True)


def run_individual_processing(args, prompt_config):
    dataset = load_sliced_dataset(args.setting, args.start_at, args.batch_size)
    output_path = f"./output/{args.model}_{args.setting}_{args.mode}.jsonl"

    if os.path.exists(output_path):
        print(f"Loading existing results from {output_path}")
        results = load_existing_results(output_path)
    else:
        output_path = get_unique_filename(output_path)
        with ThreadPoolExecutor(max_workers=WORKERS) as executor:
            futures = [
                executor.submit(process_prompt, data, args.setting, prompt_config, args.model, args.api_key,
                                 "https://api.openai.com/v1")
                for data in dataset
            ]
            results = [future.result() for future in tqdm(futures, desc=f"Processing {args.setting}")]
        save_results_to_file(results, output_path)

    accuracy = compute_accuracy_from_outputs(results)
    pricing = PRICING.get(args.model, {})
    save_summary_to_csv("token_cost_summary_gpt.csv", args.model, len(dataset), pricing, accuracy, is_batch=False)


def parse_args():
    parser = argparse.ArgumentParser(description='Run MMMU-Pro inference on an OpenAI model')
    parser.add_argument('model', nargs='?', default='gpt-5')
    parser.add_argument('mode', nargs='?', default='cot')
    parser.add_argument('setting', nargs='?', default='standard (4 options)')
    parser.add_argument('--batch', action='store_true', help='Use the Batch API')
    parser.add_argument('--run-id', type=int, default=0, help='Run ID for repeated trials')
    parser.add_argument('--start-at', type=int, default=0, help='Index to start from')
    parser.add_argument('--batch-size', type=int, default=0, help='Number of questions to process (0 = all)')
    args = parser.parse_args()
    args.api_key = dotenv_values(".env").get("OPENAI_API_KEY")
    return args


def main():
    args = parse_args()
    print(f"Running with MODEL={args.model}, MODE={args.mode}, SETTING={args.setting}")
    print(f"Batch processing: {'ENABLED' if args.batch else 'DISABLED'}")

    prompt_config = load_prompt_config(args.mode)
    os.makedirs('./output', exist_ok=True)

    if args.batch:
        run_batch_processing(args, prompt_config)
    else:
        run_individual_processing(args, prompt_config)


if __name__ == '__main__':
    main()
