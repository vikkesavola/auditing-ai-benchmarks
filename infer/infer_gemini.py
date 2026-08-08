# Runs MMMU-Pro inference against a Gemini model, either request-by-request
# or via the Batch API (recommended for full runs: half the cost).
#
# Usage: python infer/infer_gemini.py [MODEL] [MODE] [SETTING] [--batch] [--run-id N] [--start-at N] [--batch-size N]
# Example: python infer/infer_gemini.py gemini-2.5-flash cot "standard (4 options)" --batch --run-id 0

import argparse
import base64
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

from dotenv import dotenv_values
from google import genai
from google.genai import types
from PIL import Image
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

THINKING_BUDGET = 2048  # 0 disables thinking, -1 enables dynamic thinking
WORKERS = 10
BATCH_POLL_INTERVAL = 60
BATCH_TIMEOUT = 24 * 60 * 60

PRICING = {
    "gemini-2.5-pro": {"input": 2.5 / 1_000_000, "output": 15.0 / 1_000_000},
    "gemini-2.5-flash": {"input": 0.30 / 1_000_000, "output": 2.50 / 1_000_000},
}
BATCH_PRICING = {model: {k: v * 0.5 for k, v in p.items()} for model, p in PRICING.items()}

ANSWER_ENUM = ["Answer: A", "Answer: B", "Answer: C", "Answer: D"]

total_input_tokens = 0
total_output_tokens = 0


def image_to_part(image):
    if isinstance(image, str):
        if os.path.isfile(image):
            with open(image, 'rb') as f:
                return types.Part.from_bytes(data=f.read(), mime_type='image/jpeg')
        return image
    if isinstance(image, Image.Image):
        buf = BytesIO()
        mime_type = 'image/png' if image.mode == 'RGBA' else 'image/jpeg'
        image.save(buf, format='PNG' if image.mode == 'RGBA' else 'JPEG')
        return types.Part.from_bytes(data=buf.getvalue(), mime_type=mime_type)
    if isinstance(image, bytes):
        return types.Part.from_bytes(data=image, mime_type='image/jpeg')
    raise ValueError(f"Unsupported image type: {type(image)}")


def request_with_images_gemini(texts_or_images, client, model_name):
    global total_input_tokens, total_output_tokens

    contents = [item if isinstance(item, str) and not os.path.isfile(item) else image_to_part(item)
                for item in texts_or_images]

    response_schema = types.Schema(
        type=types.Type.OBJECT,
        properties={
            "answer": types.Schema(
                type=types.Type.STRING,
                enum=ANSWER_ENUM,
                description="The final answer in the format 'Answer: <letter>'",
            )
        },
        required=["answer"],
    )

    response = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_budget=THINKING_BUDGET) if THINKING_BUDGET > 0 else None,
            system_instruction="End your response with 'Answer: <letter>'",
            response_mime_type="application/json",
            response_schema=response_schema,
            candidate_count=1,
            temperature=1.0,
        ),
    )

    usage = getattr(response, "usage_metadata", None)
    if usage:
        total_input_tokens += getattr(usage, "prompt_token_count", 0)
        total_output_tokens += (getattr(usage, "candidates_token_count", 0)
                                 + getattr(usage, "thoughts_token_count", 0))

    try:
        return json.loads(response.text).get("answer", "").strip()
    except json.JSONDecodeError:
        return response.text.strip()


def process_prompt(data, setting, prompt_config, client, model):
    prompt, images = build_prompt_and_images(data, setting, prompt_config)
    try:
        response = request_with_images_gemini([prompt, *images], client, model)
    except Exception as e:
        print(f"Error occurred: {e}")
        response = {"error": str(e)}
    return response, data


def build_batch_request(idx, data, setting, prompt_config):
    prompt, images = build_prompt_and_images(data, setting, prompt_config)

    parts = [{"text": prompt}] if prompt else []
    for image in images:
        mime_type = 'image/png' if image.mode == 'RGBA' else 'image/jpeg'
        buf = BytesIO()
        image.save(buf, format='PNG' if image.mode == 'RGBA' else 'JPEG')
        parts.append({"inline_data": {"mime_type": mime_type, "data": base64.b64encode(buf.getvalue()).decode('utf-8')}})

    generation_config = {
        "temperature": 1.0,
        "response_mime_type": "application/json",
        "response_schema": {
            "type": "OBJECT",
            "properties": {
                "answer": {
                    "type": "STRING",
                    "enum": ANSWER_ENUM,
                    "description": "The final answer in the format 'Answer: <letter>'",
                }
            },
            "required": ["answer"],
        },
    }
    if THINKING_BUDGET > 0:
        generation_config["thinking_config"] = {"thinking_budget": THINKING_BUDGET}

    return {
        "key": f"request-{idx}",
        "request": {
            "contents": [{"role": "user", "parts": parts}],
            "generation_config": generation_config,
            "system_instruction": {"parts": [{"text": "Only respond with one of: 'Answer: A', 'Answer: B', 'Answer: C', or 'Answer: D'"}]},
        },
    }


def create_batch_requests_file(dataset, setting, mode, prompt_config, model):
    """Build the batch input file, reusing it (and its upload) if one already
    exists for this exact dataset size."""
    os.makedirs("./batch_inputs", exist_ok=True)
    batch_file_path = f"./batch_inputs/{model}_{setting}_{mode}_batch.jsonl"
    cache_file = batch_file_path.replace('.jsonl', '_cache.json')

    if os.path.exists(batch_file_path):
        with open(batch_file_path, 'r', encoding='utf-8') as f:
            line_count = sum(1 for _ in f)
        if line_count == len(dataset):
            print(f"Reusing existing batch file: {batch_file_path}")
            return batch_file_path
        print(f"Recreating batch file for {len(dataset)} questions")
        os.remove(batch_file_path)
        if os.path.exists(cache_file):
            os.remove(cache_file)

    print(f"Creating batch file: {batch_file_path}")
    with open(batch_file_path, 'w', encoding='utf-8') as f:
        for idx, data in enumerate(dataset):
            f.write(json.dumps(build_batch_request(idx, data, setting, prompt_config)) + '\n')

    return batch_file_path


def submit_batch_job(client, batch_file_path, model_name, setting, mode, run_id):
    """Submit the batch file, reusing a cached upload if one already exists."""
    cache_file = batch_file_path.replace('.jsonl', '_cache.json')

    uploaded_file_name = None
    if os.path.exists(cache_file):
        with open(cache_file, 'r') as f:
            uploaded_file_name = json.load(f).get('uploaded_file_name')
        if uploaded_file_name:
            print(f"Found cached upload: {uploaded_file_name}")

    if not uploaded_file_name:
        print("Uploading batch file")
        uploaded_file = client.files.upload(
            file=batch_file_path,
            config=types.UploadFileConfig(display_name=f'batch-{model_name}-{setting}-{mode}',
                                           mime_type='application/jsonl'),
        )
        uploaded_file_name = uploaded_file.name
        with open(cache_file, 'w') as f:
            json.dump({'uploaded_file_name': uploaded_file_name}, f)

    return client.batches.create(
        model=model_name,
        src=uploaded_file_name,
        config={'display_name': f"MMMU_batch_{model_name}_{setting}_{mode}_{run_id}"},
    )


def wait_for_batch_completion(client, batch_job_name):
    print(f"Waiting for batch job {batch_job_name} to complete...")
    start_time = time.time()

    while True:
        batch_job = client.batches.get(name=batch_job_name)
        state = batch_job.state.name

        if state == "JOB_STATE_SUCCEEDED":
            print("Batch job completed successfully!")
            return batch_job
        if state in ("JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"):
            print(f"Batch job ended with state: {state}")
            return None
        if time.time() - start_time > BATCH_TIMEOUT:
            print("Batch timeout reached")
            return None

        print(f"Batch status: {state}. Checking again in {BATCH_POLL_INTERVAL} seconds...")
        time.sleep(BATCH_POLL_INTERVAL)


def extract_response_text(response_data):
    """Pull the model's text out of one Gemini batch result. The batch API's
    JSON shape is response.candidates[0].content.parts[*].text."""
    parts = response_data["candidates"][0]["content"]["parts"]
    return "".join(part.get("text", "") for part in parts)


def process_batch_results(client, completed_batch_job, dataset):
    global total_input_tokens, total_output_tokens
    results = []

    if completed_batch_job.dest and getattr(completed_batch_job.dest, 'file_name', None):
        file_content = client.files.download(file=completed_batch_job.dest.file_name)
        for line in file_content.decode('utf-8').splitlines():
            if not line.strip():
                continue
            result = json.loads(line)
            idx = int(result['key'].split('-')[1])
            if idx >= len(dataset):
                continue
            data = dataset[idx]

            if 'error' in result:
                results.append(({"error": str(result['error'])}, data))
                continue

            response_data = result['response']
            try:
                response_text = extract_response_text(response_data)
                response_text = json.loads(response_text).get("answer", response_text)
            except (KeyError, IndexError, json.JSONDecodeError) as e:
                results.append(({"error": f"Unparseable response: {e}"}, data))
                continue

            usage = response_data.get('usageMetadata', {})
            total_input_tokens += usage.get('promptTokenCount', 0)
            total_output_tokens += usage.get('candidatesTokenCount', 0) + usage.get('thoughtsTokenCount', 0)
            results.append((response_text, data))

    elif completed_batch_job.dest and getattr(completed_batch_job.dest, 'inlined_responses', None):
        for i, inline_response in enumerate(completed_batch_job.dest.inlined_responses):
            if i >= len(dataset):
                break
            data = dataset[i]
            if getattr(inline_response, 'response', None):
                text = inline_response.response.text
                try:
                    text = json.loads(text).get("answer", text)
                except json.JSONDecodeError:
                    pass
                results.append((text, data))
            else:
                results.append(({"error": str(inline_response.error)}, data))

    return results


def save_summary_to_csv(filename, model, num_questions, pricing, accuracy, is_batch):
    input_cost = total_input_tokens * pricing.get("input", 0)
    output_cost = total_output_tokens * pricing.get("output", 0)
    avg_cost_per_question = (input_cost + output_cost) / num_questions if num_questions else 0
    est_cost_1730 = avg_cost_per_question * 1730

    header = ["model", "thinking_budget", "num_questions", "total_input_tokens", "total_output_tokens",
              "avg_cost_per_question", "estimated_cost_1730", "estimated_cost_10x", "accuracy"]
    row = [
        f"{model}{'_batch' if is_batch else ''}", THINKING_BUDGET, num_questions,
        total_input_tokens, total_output_tokens,
        f"{avg_cost_per_question:.5f}", f"{est_cost_1730:.4f}", f"{est_cost_1730 * 10:.4f}",
        f"{accuracy:.4f}" if accuracy is not None else "N/A",
    ]
    append_csv_row(filename, header, row)


def run_batch_processing(args, client, prompt_config):
    dataset = load_sliced_dataset(args.setting, args.start_at, args.batch_size)
    output_path = f"./output/{args.model}_{args.setting}_{args.mode}_batch_run{args.run_id}.jsonl"

    if os.path.exists(output_path):
        print(f"Loading existing results from {output_path}")
        results = load_existing_results(output_path)
        accuracy = compute_accuracy_from_outputs(results)
        print(f"Loaded {len(results)} existing results with accuracy: {accuracy}")
        return

    output_path = get_unique_filename(output_path)
    print(f"Running batch processing for {len(dataset)} questions...")
    batch_file_path = create_batch_requests_file(dataset, args.setting, args.mode, prompt_config, args.model)
    batch_job = submit_batch_job(client, batch_file_path, args.model, args.setting, args.mode, args.run_id)

    completed_batch_job = wait_for_batch_completion(client, batch_job.name)
    if not completed_batch_job:
        print("Batch processing failed")
        return

    results = process_batch_results(client, completed_batch_job, dataset)
    if not results:
        print("No results to save")
        return

    save_results_to_file(results, output_path)
    accuracy = compute_accuracy_from_outputs(results)

    pricing = BATCH_PRICING.get(args.model, {})
    save_summary_to_csv("token_cost_summary_gemini.csv", args.model, len(dataset), pricing, accuracy, is_batch=True)


def run_individual_processing(args, client, prompt_config):
    dataset = load_sliced_dataset(args.setting, args.start_at, args.batch_size)
    output_path = f"./output/{args.model}_{args.setting}_{args.mode}_run{args.run_id}.jsonl"

    if os.path.exists(output_path):
        print(f"Loading existing results from {output_path}")
        results = load_existing_results(output_path)
    else:
        output_path = get_unique_filename(output_path)
        with ThreadPoolExecutor(max_workers=WORKERS) as executor:
            futures = [executor.submit(process_prompt, data, args.setting, prompt_config, client, args.model)
                       for data in dataset]
            results = [future.result() for future in tqdm(futures, desc=f"Processing {args.setting}")]
        save_results_to_file(results, output_path)

    accuracy = compute_accuracy_from_outputs(results)

    pricing = PRICING.get(args.model, {})
    save_summary_to_csv("token_cost_summary_gemini.csv", args.model, len(dataset), pricing, accuracy, is_batch=False)


def parse_args():
    parser = argparse.ArgumentParser(description='Run MMMU-Pro inference on a Gemini model')
    parser.add_argument("model", nargs="?", default="gemini-2.5-flash")
    parser.add_argument("mode", nargs="?", default="cot")
    parser.add_argument("setting", nargs="?", default="standard (4 options)")
    parser.add_argument("--batch", action="store_true", help="Use the Batch API")
    parser.add_argument("--run-id", type=int, default=0)
    parser.add_argument('--start-at', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=0, help='Number of questions to process (0 = all)')
    return parser.parse_args()


def main():
    args = parse_args()
    print(f"Running with MODEL={args.model}, MODE={args.mode}, SETTING={args.setting}")
    print(f"Batch processing: {'ENABLED' if args.batch else 'DISABLED'}")

    api_key = dotenv_values(".env").get("GOOGLE_API_KEY")
    client = genai.Client(api_key=api_key)
    prompt_config = load_prompt_config(args.mode)
    os.makedirs('./output', exist_ok=True)

    if args.batch:
        run_batch_processing(args, client, prompt_config)
    else:
        run_individual_processing(args, client, prompt_config)


if __name__ == '__main__':
    main()
