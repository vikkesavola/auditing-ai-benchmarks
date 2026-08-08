# Runs MMMU-Pro inference against a Claude model, either request-by-request
# or via the Batch API (recommended for full runs: half the cost).
#
# Usage: python infer/infer_claude.py [MODEL] [MODE] [SETTING] [--batch] [--run-id N] [--start-at N] [--batch-size N]
# Example: python infer/infer_claude.py claude-sonnet-4-5-20250929 cot "standard (4 options)" --batch --run-id 0

import argparse
import base64
import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import anthropic
import requests
from dotenv import dotenv_values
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

MAX_TOKENS = 4096
BUDGET_TOKENS = 2048  # thinking budget; must be less than MAX_TOKENS
WORKERS = 10

PRICING = {
    "claude-opus-4-20250514": {
        "input": 15.00 / 1_000_000, "output": 75.00 / 1_000_000,
        "batch_input": 7.50 / 1_000_000, "batch_output": 37.50 / 1_000_000,
    },
    "claude-sonnet-4-5-20250929": {
        "input": 6.00 / 1_000_000, "output": 22.50 / 1_000_000,
        "batch_input": 3.00 / 1_000_000, "batch_output": 11.25 / 1_000_000,
    },
}

total_input_tokens = 0
total_output_tokens = 0


def encode_pil_image(pil_image, max_size_mb=5):
    """Base64-encode a PIL image as lossless PNG, downscaling only if needed
    to stay under Claude's per-image size limit."""
    max_size_bytes = max_size_mb * 1024 * 1024

    def to_base64(image):
        buffered = BytesIO()
        image.save(buffered, format="PNG", optimize=True, compress_level=9)
        return base64.b64encode(buffered.getvalue()).decode('utf-8')

    img_str = to_base64(pil_image)
    if len(img_str.encode('utf-8')) <= max_size_bytes:
        return img_str

    original_size = pil_image.size
    scale_factor = 0.90
    while scale_factor >= 0.05:
        new_size = (max(1, int(original_size[0] * scale_factor)), max(1, int(original_size[1] * scale_factor)))
        resized = pil_image.resize(new_size, Image.Resampling.LANCZOS)
        img_str = to_base64(resized)
        if len(img_str.encode('utf-8')) <= max_size_bytes:
            return img_str
        scale_factor -= 0.02

    return img_str


def make_interleave_content(texts_or_images):
    content = []
    for item in texts_or_images:
        if isinstance(item, str):
            content.append({"type": "text", "text": item})
        else:
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": encode_pil_image(item)},
            })
    return content


def thinking_config(if_thinking=True):
    return {"type": "enabled", "budget_tokens": BUDGET_TOKENS} if if_thinking else None


def prepare_batch_request(data, custom_id, setting, prompt_config, model):
    prompt, images = build_prompt_and_images(data, setting, prompt_config)
    params = {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "messages": [{"role": "user", "content": make_interleave_content([prompt, *images])}],
        "thinking": thinking_config(),
    }
    return {"custom_id": custom_id, "params": params}


def create_batch_file(dataset, setting, prompt_config, model, batch_file_path):
    with open(batch_file_path, 'w', encoding='utf-8') as f:
        for i, data in enumerate(dataset):
            request = prepare_batch_request(data, f"request_{i}", setting, prompt_config, model)
            f.write(json.dumps(request) + '\n')


def submit_batch(client, batch_file_path):
    print("Uploading batch file...")
    with open(batch_file_path, 'r', encoding='utf-8') as f:
        batch_requests = [json.loads(line) for line in f]
    batch = client.messages.batches.create(requests=batch_requests)
    print(f"Batch created with ID: {batch.id}")
    return batch


def wait_for_batch_completion(client, batch_id, check_interval=30):
    print(f"Waiting for batch {batch_id} to complete...")
    while True:
        batch = client.messages.batches.retrieve(batch_id)
        if batch.processing_status == "ended":
            print("Batch completed successfully!")
            return batch
        if batch.processing_status in ("failed", "cancelled"):
            raise RuntimeError(f"Batch {batch.processing_status}")
        print(f"Batch status: {batch.processing_status}. Checking again in {check_interval} seconds...")
        time.sleep(check_interval)


def process_batch_results(client, batch, dataset):
    global total_input_tokens, total_output_tokens
    results = [None] * len(dataset)

    for result in client.messages.batches.results(batch.id):
        idx = int(result.custom_id.split('_')[1])

        if result.result.type != 'succeeded':
            error = getattr(result.result.error, 'message', f"Request failed with type: {result.result.type}")
            results[idx] = ({"error": error}, dataset[idx])
            continue

        message = result.result.message
        if hasattr(message, 'usage'):
            total_input_tokens += getattr(message.usage, 'input_tokens', 0)
            total_output_tokens += getattr(message.usage, 'output_tokens', 0)

        response_text = "".join(block.text for block in message.content if hasattr(block, 'text'))
        results[idx] = (response_text, dataset[idx])

    return [r for r in results if r is not None]


def process_batch_results_fallback(batch, dataset, api_key):
    """Manual HTTP fallback for fetching batch results, used if the SDK's
    messages.batches.results() call fails (e.g. on an older anthropic
    version). A multi-hour batch job is expensive to resubmit, so this is
    worth the extra path rather than losing the results outright."""
    global total_input_tokens, total_output_tokens
    headers = {'x-api-key': api_key, 'anthropic-version': '2023-06-01'}
    response = requests.get(batch.results_url, headers=headers)
    response.raise_for_status()

    results = [None] * len(dataset)
    for line in response.text.strip().split('\n'):
        if not line.strip():
            continue
        result = json.loads(line)
        idx = int(result['custom_id'].split('_')[1])
        result_data = result['result']

        if result_data['type'] != 'succeeded':
            error = result_data.get('error', {}).get('message', f"Request failed with type: {result_data['type']}")
            results[idx] = ({"error": error}, dataset[idx])
            continue

        message = result_data['message']
        usage = message.get('usage', {})
        total_input_tokens += usage.get('input_tokens', 0)
        total_output_tokens += usage.get('output_tokens', 0)

        content = message.get('content', [])
        response_text = "".join(block.get("text", "") for block in content if block.get("type") == "text")
        results[idx] = (response_text, dataset[idx])

    return [r for r in results if r is not None]


def request_claude(content, api_key, model):
    client = anthropic.Anthropic(api_key=api_key)
    try:
        response = client.messages.create(
            model=model,
            max_tokens=MAX_TOKENS,
            thinking=thinking_config(),
            messages=[{"role": "user", "content": content}],
        )
    except Exception as e:
        return {"error": str(e)}

    global total_input_tokens, total_output_tokens
    total_input_tokens += response.usage.input_tokens
    total_output_tokens += response.usage.output_tokens
    return "".join(block.text for block in response.content if hasattr(block, 'text'))


def process_prompt(data, setting, prompt_config, api_key, model):
    prompt, images = build_prompt_and_images(data, setting, prompt_config)
    content = make_interleave_content([prompt, *images])
    return request_claude(content, api_key, model), data


def save_summary_to_csv(filename, model, num_questions, pricing, accuracy, is_batch):
    input_key, output_key = ("batch_input", "batch_output") if is_batch else ("input", "output")
    input_cost = total_input_tokens * pricing.get(input_key, 0)
    output_cost = total_output_tokens * pricing.get(output_key, 0)
    avg_cost_per_question = (input_cost + output_cost) / num_questions if num_questions else 0
    est_cost_1730 = avg_cost_per_question * 1730

    header = ["model", "max_tokens", "budget_tokens", "num_questions", "total_input_tokens", "total_output_tokens",
              "avg_cost_per_question", "estimated_cost_1730", "estimated_cost_10x", "accuracy", "processing_mode"]
    row = [
        f"{model}{'_batch' if is_batch else ''}", MAX_TOKENS, BUDGET_TOKENS, num_questions,
        total_input_tokens, total_output_tokens,
        f"{avg_cost_per_question:.5f}", f"{est_cost_1730:.4f}", f"{est_cost_1730 * 10:.4f}",
        accuracy, "batch" if is_batch else "individual",
    ]
    append_csv_row(filename, header, row)


def run_batch_processing(args, prompt_config):
    dataset = load_sliced_dataset(args.setting, args.start_at, args.batch_size)
    output_path = f"./output/{args.model}_{args.setting}_{args.mode}_batch_run{args.run_id}.jsonl"
    print(f"Running batch processing for {len(dataset)} questions...")

    if os.path.exists(output_path):
        print(f"Loading existing results from {output_path}")
        results = load_existing_results(output_path)
    else:
        output_path = get_unique_filename(output_path)
        batch_file_path = f"./batch_{args.model}_{args.setting}_{args.mode}_{uuid.uuid4().hex[:8]}.jsonl"
        try:
            create_batch_file(dataset, args.setting, prompt_config, args.model, batch_file_path)
            client = anthropic.Anthropic(api_key=args.api_key)
            batch = submit_batch(client, batch_file_path)
            completed_batch = wait_for_batch_completion(client, batch.id)
            try:
                results = process_batch_results(client, completed_batch, dataset)
            except Exception as e:
                print(f"SDK result fetch failed ({e}); falling back to a direct HTTP request...")
                results = process_batch_results_fallback(completed_batch, dataset, args.api_key)
            save_results_to_file(results, output_path)
        finally:
            if os.path.exists(batch_file_path):
                os.remove(batch_file_path)

    accuracy = compute_accuracy_from_outputs(results)
    pricing = PRICING.get(args.model, {})
    save_summary_to_csv("token_cost_summary_claude.csv", args.model, len(dataset), pricing, accuracy, is_batch=True)


def run_individual_processing(args, prompt_config):
    dataset = load_sliced_dataset(args.setting, args.start_at, args.batch_size)
    output_path = f"./output/{args.model}_{args.setting}_{args.mode}_run{args.run_id}.jsonl"

    if os.path.exists(output_path):
        print(f"Loading existing results from {output_path}")
        results = load_existing_results(output_path)
    else:
        output_path = get_unique_filename(output_path)
        with ThreadPoolExecutor(max_workers=WORKERS) as executor:
            futures = [executor.submit(process_prompt, data, args.setting, prompt_config, args.api_key, args.model)
                       for data in dataset]
            results = [future.result() for future in tqdm(futures, desc=f"Processing {args.setting}")]
        save_results_to_file(results, output_path)

    accuracy = compute_accuracy_from_outputs(results)
    pricing = PRICING.get(args.model, {})
    save_summary_to_csv("token_cost_summary_claude.csv", args.model, len(dataset), pricing, accuracy, is_batch=False)


def parse_args():
    parser = argparse.ArgumentParser(description='Run MMMU-Pro inference on a Claude model')
    parser.add_argument('model', nargs='?', default='claude-sonnet-4-5-20250929')
    parser.add_argument('mode', nargs='?', default='cot')
    parser.add_argument('setting', nargs='?', default='standard (4 options)')
    parser.add_argument('--batch', action='store_true', help='Use the Batch API')
    parser.add_argument('--run-id', type=int, default=0)
    parser.add_argument('--start-at', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=0, help='Number of questions to process (0 = all)')
    args = parser.parse_args()
    args.api_key = dotenv_values(".env").get("ANTHROPIC_API_KEY")
    return args


def main():
    args = parse_args()
    print(f"Running with MODEL={args.model}, MODE={args.mode}, SETTING={args.setting}")
    print(f"Batch processing: {'ENABLED' if args.batch else 'DISABLED'}")

    if not args.api_key:
        print("ERROR: ANTHROPIC_API_KEY not found in environment variables")
        print("Please check your .env file and ensure it contains: ANTHROPIC_API_KEY=your_key_here")
        return

    prompt_config = load_prompt_config(args.mode)
    os.makedirs('./output', exist_ok=True)

    if args.batch:
        run_batch_processing(args, prompt_config)
    else:
        run_individual_processing(args, prompt_config)


if __name__ == '__main__':
    main()
