# Available models include claude-opus-4-20250514 and claude-sonnet-4-20250514 (opus more intelligent & better at reasoning).
# Usage: python infer/infer_claude_batch.py [MODEL] [MODE] [SETTING] [--batch] [--run-id <number>]
# Example: python infer/infer_claude_batch.py claude-sonnet-4-20250514 cot "standard (4 options)" --batch --run-id 0

questions_selected = 1 # set to 0 to use all questions, or set to a positive integer to limit the number of questions processed
if_max_tokens = False
MAX_TOKENS = 4096  # Set to 0 to disable max tokens, or -1 to turn on dynamic thinking;
if_thinking = "enabled"  # Set to "disabled" to disable thinking
BUDGET_TOKENS = 3 * 2048  # Set to 0 to disable thinking, or -1 to turn on dynamic thinking; must be less than MAX_TOKENS

import re
import ast
import os
import json
import argparse
from dotenv import load_dotenv
from PIL import Image
from tqdm import tqdm
import sys
import csv
import anthropic
import base64
from io import BytesIO
import requests
from concurrent.futures import ThreadPoolExecutor
from datasets import load_dataset
import time
import uuid

# Import from evaluate.py to compute accuracy
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate import mmmu_process_results, mmmu_aggregate_results

# Token tracking
total_input_tokens = 0
total_output_tokens = 0

# Pricing per million tokens ($) - batch processing gets 50% discount
PRICING = {
    "claude-opus-4-20250514": {
        "input": 15.00 / 1_000_000, 
        "cached_input": 0.50 / 1_000_000, 
        "output": 75.00 / 1_000_000,
        "batch_input": 7.50 / 1_000_000,  # 50% discount
        "batch_output": 37.50 / 1_000_000  # 50% discount
    },
    "claude-sonnet-4-20250514": {
        "input": 3.00 / 1_000_000, 
        "output": 15.00 / 1_000_000,
        "batch_input": 1.50 / 1_000_000,  # 50% discount
        "batch_output": 7.50 / 1_000_000  # 50% discount
    },
}

# Parse command line arguments
parser = argparse.ArgumentParser(description='Run inference on Claude model with optional batch processing')
parser.add_argument('model', nargs='?', default='claude-sonnet-4-20250514', help='Model name (default: claude-sonnet-4-20250514)')
parser.add_argument('mode', nargs='?', default='cot', help='Mode (default: cot)')
parser.add_argument('setting', nargs='?', default='standard (4 options)', help='Setting (default: standard (4 options))')
parser.add_argument('--batch', action='store_true', help='Use batch processing')
parser.add_argument('--run-id', type=int, default=0, help='Run ID number for repeated trials')

args = parser.parse_args()
MODEL = args.model
MODE = args.mode
SETTING = args.setting
USE_BATCH = args.batch
RUN_ID = args.run_id

# Legacy command line support
if len(sys.argv) >= 4 and not any(arg.startswith('--') for arg in sys.argv[1:4]):
    MODEL = sys.argv[1]
    MODE = sys.argv[2]
    SETTING = sys.argv[3]
    print(f"Using legacy command line format. Consider using: python {sys.argv[0]} {MODEL} {MODE} \"{SETTING}\" --batch")

load_dotenv()
API_KEY = os.getenv("ANTHROPIC_API_KEY")
NUM = 1730
WORKERS = 10

# Load prompts from YAML file
import yaml
with open("prompts.yaml", "r") as file:
    prompt_config = yaml.safe_load(file)[MODE]

# Added to fix vision not working, used in run_and_save
def clean_data_for_json(data):
    cleaned = {}
    for k, v in data.items():
        if isinstance(v, Image.Image):
            continue
        cleaned[k] = v
    return cleaned

def replace_images_tokens(input_string):
    image_order = [int(num) for num in re.findall(r'<image\s+(\d+)>', input_string)]
    input_string = re.sub(r'<image\s+\d+>', '<image>', input_string)
    return input_string, image_order

def parse_options(options):
    option_letters = [chr(ord("A") + i) for i in range(len(options))]
    choices_str = "\n".join([f"{option_letter}. {option}" for option_letter, option in zip(option_letters, options)])
    return choices_str

def construct_prompt(doc):
    question = doc["question"]
    parsed_options = parse_options(ast.literal_eval(str(doc["options"])))
    question = f"{question}\n{parsed_options}\n{prompt_config['standard']}"
    return question

def mmmu_doc_to_text(doc):
    question = construct_prompt(doc)
    return replace_images_tokens(question)

def origin_mmmu_doc_to_visual(doc, image_order):
    visual = []
    for idx in image_order:
        visual.append(doc[f'image_{idx}'])
    return visual

def vision_mmmu_doc_to_visual(doc):
    return [doc['image']]

def load_model(model_name="Claude", base_url="", api_key="", model="claude-sonnet-4-20250514"):
    model_components = {}
    model_components['model_name'] = model_name
    model_components['model'] = model
    model_components['base_url'] = base_url
    model_components['api_key'] = api_key
    return model_components

def encode_pil_image(pil_image):
    # Create a byte stream object
    buffered = BytesIO()
    # Save the PIL image object as a byte stream in PNG format
    pil_image.save(buffered, format="PNG")
    # Get the byte stream data and perform Base64 encoding
    img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
    return img_str

# Function to create interleaved content of texts and images
def make_interleave_content(texts_or_image_paths):
    content = []
    for item in texts_or_image_paths:
        if isinstance(item, str):
            content.append({"type": "text", "text": item})
        else:
            base64_image = encode_pil_image(item)
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": base64_image
                }
            })
    return content

def prepare_batch_request(data, custom_id, model, max_tokens=MAX_TOKENS):
    """Prepare a single batch request from data"""
    if SETTING in ['standard (10 options)', 'standard (4 options)']:
        prompt, image_order = mmmu_doc_to_text(data)
        images = origin_mmmu_doc_to_visual(data, image_order)
    elif SETTING == 'vision':
        prompt = construct_prompt(data)
        images = vision_mmmu_doc_to_visual(data)
    else:
        raise ValueError(f"Unknown setting: {SETTING}")

    # Create the message content
    content = make_interleave_content([prompt, *images])
    
    # Build the batch request
    batch_request = {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/messages",
        "body": {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": 1.0,
            "messages": [
                {
                    "role": "user",
                    "content": content
                }
            ]
        }
    }
    
    # Add thinking parameters if enabled
    if if_thinking == "enabled":
        batch_request["body"]["thinking"] = {
            "type": if_thinking,
            "budget_tokens": BUDGET_TOKENS
        }
    
    return batch_request

def create_batch_file(dataset, model, batch_file_path):
    """Create a batch file with all requests"""
    batch_requests = []
    
    for i, data in enumerate(dataset):
        custom_id = f"request_{i}"
        batch_request = prepare_batch_request(data, custom_id, model, MAX_TOKENS)
        batch_requests.append(batch_request)
    
    # Write batch requests to file
    with open(batch_file_path, 'w', encoding='utf-8') as f:
        for request in batch_requests:
            f.write(json.dumps(request) + '\n')
    
    return batch_requests

def submit_batch(client, batch_file_path):
    """Submit the batch file to Claude's batch API"""
    print("Uploading batch file...")
    
    # Upload the batch file
    with open(batch_file_path, 'rb') as f:
        batch_input_file = client.files.create(
            file=f,
            purpose='batch'
        )
    
    print(f"Batch file uploaded with ID: {batch_input_file.id}")
    
    # Create the batch
    batch = client.batches.create(
        input_file_id=batch_input_file.id,
        endpoint="/v1/messages",
        completion_window="24h"
    )
    
    print(f"Batch created with ID: {batch.id}")
    return batch

def wait_for_batch_completion(client, batch_id, check_interval=30):
    """Wait for batch to complete and return the result"""
    print(f"Waiting for batch {batch_id} to complete...")
    
    while True:
        batch = client.batches.retrieve(batch_id)
        
        if batch.status == "completed":
            print("Batch completed successfully!")
            return batch
        elif batch.status == "failed":
            print(f"Batch failed with error: {batch.errors}")
            raise Exception(f"Batch failed: {batch.errors}")
        elif batch.status == "cancelled":
            print("Batch was cancelled")
            raise Exception("Batch was cancelled")
        
        print(f"Batch status: {batch.status}. Checking again in {check_interval} seconds...")
        time.sleep(check_interval)

def process_batch_results(client, batch, dataset):
    """Process the results from a completed batch"""
    global total_input_tokens, total_output_tokens
    
    # Download the output file
    output_file_id = batch.output_file_id
    output_file = client.files.content(output_file_id)
    
    # Parse the results
    results = []
    output_lines = output_file.decode('utf-8').strip().split('\n')
    
    # Create a mapping from custom_id to dataset index
    custom_id_to_index = {}
    for i, line in enumerate(output_lines):
        result = json.loads(line)
        custom_id = result['custom_id']
        request_index = int(custom_id.split('_')[1])
        custom_id_to_index[custom_id] = request_index
    
    # Process results in original order
    results = [None] * len(dataset)
    
    for line in output_lines:
        result = json.loads(line)
        custom_id = result['custom_id']
        request_index = int(custom_id.split('_')[1])
        
        if result.get('response'):
            response_data = result['response']
            
            # Extract token usage
            if 'usage' in response_data:
                usage = response_data['usage']
                total_input_tokens += usage.get('input_tokens', 0)
                total_output_tokens += usage.get('output_tokens', 0)
            
            # Extract the actual response content
            if 'content' in response_data:
                content = response_data['content']
                if isinstance(content, list):
                    response_text = "".join(block.get("text", "") for block in content if block.get("type") == "text")
                else:
                    response_text = str(content)
            else:
                response_text = str(response_data)
                
            results[request_index] = (response_text, dataset[request_index])
        else:
            # Handle error case
            error_msg = result.get('error', {}).get('message', 'Unknown error')
            results[request_index] = ({"error": error_msg}, dataset[request_index])
    
    return results

def request_claude(prompt, max_tokens=MAX_TOKENS, api_key="", model="claude-sonnet-4-20250514"):
    """Make a single request to Claude"""
    global total_input_tokens, total_output_tokens
    
    client = anthropic.Anthropic(api_key=api_key)
    
    try:
        # Build the request
        request_params = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": 1.0,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        }
        
        # Add thinking parameters if enabled
        if if_thinking == "enabled":
            request_params["thinking"] = {
                "type": if_thinking,
                "budget_tokens": BUDGET_TOKENS
            }
        
        response = client.messages.create(**request_params)
        
        # Extract token usage
        if hasattr(response, 'usage'):
            total_input_tokens += response.usage.input_tokens
            total_output_tokens += response.usage.output_tokens
        
        # Extract response content
        if hasattr(response, 'content') and response.content:
            response_text = "".join(block.text for block in response.content if hasattr(block, 'text'))
        else:
            response_text = str(response)
        
        return response_text
        
    except Exception as e:
        return {"error": str(e)}

def infer(prompts, max_tokens=MAX_TOKENS, **kwargs):
    """Inference function for individual requests"""
    api_key = kwargs.get('api_key')
    model = kwargs.get('model')
    
    if isinstance(prompts, list):
        prompts = prompts[0]
    
    try:
        if isinstance(prompts, dict) and 'images' in prompts:
            # Handle images + text
            prompt, images = prompts['prompt'], prompts['images']
            content = make_interleave_content([prompt, *images])
            response = request_claude(content, max_tokens=max_tokens, api_key=api_key, model=model)
        else:
            # Handle text only
            response = request_claude(prompts, max_tokens=max_tokens, api_key=api_key, model=model)
            
        return response
        
    except Exception as e:
        return {"error": str(e)}

def process_prompt(data, model_components):
    """Process a single prompt for individual requests"""
    if SETTING in ['standard (10 options)', 'standard (4 options)']:
        prompt, image_order = mmmu_doc_to_text(data)
        images = origin_mmmu_doc_to_visual(data, image_order)
    elif SETTING == 'vision':
        prompt = construct_prompt(data)
        images = vision_mmmu_doc_to_visual(data)
    else:
        raise ValueError(f"Unknown setting: {SETTING}")

    return infer({"prompt": prompt, "images": images}, max_tokens=MAX_TOKENS, **model_components), data

def get_unique_filename(base_path):
    if not os.path.exists(base_path):
        return base_path
    
    base, ext = os.path.splitext(base_path)
    i = 1
    while True:
        new_path = f"{base}({i}){ext}"
        if not os.path.exists(new_path):
            return new_path
        i += 1

def save_summary_to_csv(
    filename,
    model,
    max_tokens,
    budget_tokens,
    num_questions,
    total_input_tokens,
    total_output_tokens,
    pricing,
    accuracy,
    batch_mode=False
):
    # Use batch pricing if available and batch mode is enabled
    if batch_mode:
        input_cost = total_input_tokens * pricing.get("batch_input", pricing.get("input", 0))
        output_cost = total_output_tokens * pricing.get("batch_output", pricing.get("output", 0))
    else:
        input_cost = total_input_tokens * pricing.get("input", 0)
        output_cost = total_output_tokens * pricing.get("output", 0)
    
    total_cost = input_cost + output_cost
    avg_cost_per_question = total_cost / num_questions
    est_cost_1730 = avg_cost_per_question * 1730
    est_cost_10x = est_cost_1730 * 10

    batch_suffix = "_batch" if batch_mode else ""
    
    row = [
        f"{model}{batch_suffix}",
        max_tokens if if_max_tokens else "N/A",
        budget_tokens if if_thinking == "enabled" else "N/A",
        num_questions,
        total_input_tokens,
        total_output_tokens,
        f"{avg_cost_per_question:.5f}",
        f"{est_cost_1730:.4f}",
        f"{est_cost_10x:.4f}",
        accuracy,
        "batch" if batch_mode else "individual"
    ]

    file_exists = os.path.isfile(filename)
    with open(filename, 'a', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        if not file_exists:
            # Write header
            writer.writerow([
                "model",
                "max_tokens",
                "budget_tokens",
                "num_questions",
                "total_input_tokens",
                "total_output_tokens",
                "avg_cost_per_question",
                "estimated_cost_1730",
                "estimated_cost_10x",
                "accuracy",
                "processing_mode"
            ])
        writer.writerow(row)

def compute_accuracy_from_outputs(results):
    processed = []
    for response, data in results:
        if isinstance(response, dict) and 'error' in response:
            # Handle error cases - you might want to skip these or handle differently
            data['response'] = ""
        else:
            data['response'] = response
        processed.append(mmmu_process_results(data))
    return mmmu_aggregate_results(processed)

def run_batch_processing():
    """Run batch processing workflow"""
    dataset = load_dataset('MMMU/MMMU_Pro', SETTING, split='test')
    dataset = dataset.select(range(questions_selected)) if questions_selected > 0 else dataset
    
    print(f"Running batch processing for {len(dataset)} questions...")
    
    def save_results_to_file(results, output_path):
        with open(output_path, 'w', encoding='utf-8') as outfile:
            for output, data in results:
                if isinstance(output, dict) and 'error' in output:
                    data['response'] = ""
                    data['error'] = output['error']
                else:
                    data['response'] = output
                data = {k: v for k, v in data.items() if not k.startswith('image_')}
                data = clean_data_for_json(data)
                json.dump(data, outfile, ensure_ascii=False)
                outfile.write('\n')
    
    def process_and_save_part(part_data, part_name, model):
        print(f"Begin processing {part_name}")
        
        base_output_path = f"./output/{MODEL}_{part_name}_{MODE}_batch_run{RUN_ID}.jsonl"
        output_path = get_unique_filename(base_output_path)
        
        # Check if results already exist
        if os.path.exists(output_path):
            print(f"Loading existing results for {part_name}")
            results = []
            with open(output_path, 'r', encoding='utf-8') as infile:
                for line in infile:
                    data = json.loads(line)
                    results.append((data.get('response', ''), data))
        else:
            # Create batch file
            batch_file_path = f"./batch_{MODEL}_{part_name}_{MODE}_{uuid.uuid4().hex[:8]}.jsonl"
            
            try:
                # Create batch requests
                batch_requests = create_batch_file(part_data, model, batch_file_path)
                
                # Initialize client and submit batch
                client = anthropic.Anthropic(api_key=API_KEY)
                batch = submit_batch(client, batch_file_path)
                
                # Wait for completion
                completed_batch = wait_for_batch_completion(client, batch.id)
                
                # Process results
                results = process_batch_results(client, completed_batch, part_data)
                
                # Save results
                save_results_to_file(results, output_path)
                
            finally:
                # Clean up batch file
                if os.path.exists(batch_file_path):
                    os.remove(batch_file_path)
        
        # Compute accuracy
        accuracy = compute_accuracy_from_outputs(results)
        return output_path, accuracy

    # Process the dataset
    temp_files = []
    output_path, accuracy = process_and_save_part(dataset, SETTING, MODEL)
    temp_files.append(output_path)

    # Save summary with batch pricing
    csv_summary_path = "token_cost_summary_claude.csv"
    max_tokens = MAX_TOKENS
    budget_tokens = BUDGET_TOKENS
    save_summary_to_csv(
        csv_summary_path,
        MODEL,
        max_tokens,
        budget_tokens,
        len(dataset),
        total_input_tokens,
        total_output_tokens,
        PRICING.get(MODEL, {}),
        accuracy,
        batch_mode=True
    )

def run_individual_processing():
    """Run individual processing workflow"""
    def save_results_to_file(results, output_path):
        with open(output_path, 'w', encoding='utf-8') as outfile:
            for output, data in results:
                if isinstance(output, dict) and 'error' in output:
                    data['response'] = ""
                    data['error'] = output['error']
                else:
                    data['response'] = output
                data = {k: v for k, v in data.items() if not k.startswith('image_')}
                data = clean_data_for_json(data)
                json.dump(data, outfile, ensure_ascii=False)
                outfile.write('\n')
    
    dataset = load_dataset('MMMU/MMMU_Pro', SETTING, split='test')
    dataset = dataset.select(range(questions_selected)) if questions_selected > 0 else dataset
    model_components = load_model(model_name='Claude', base_url="", api_key=API_KEY, model=MODEL)
    
    def process_and_save_part(part_data, part_name, model_components):
        print(f"Begin processing {part_name}")
        results = []
        base_output_path = f"./output/{MODEL}_{part_name}_{MODE}_run{RUN_ID}.jsonl"
        output_path = get_unique_filename(base_output_path)

        if os.path.exists(output_path):
            with open(output_path, 'r', encoding='utf-8') as infile:
                for line in infile:
                    data = json.loads(line)
                    results.append((data.get('response', ''), data))
            print(f"Loaded existing results for {part_name}")
        else:
            with ThreadPoolExecutor(max_workers=WORKERS) as executor:
                futures = [executor.submit(process_prompt, data, model_components) for data in part_data]
                for future in tqdm(futures, desc=f"Processing {part_name}"):
                    result, data = future.result()
                    results.append((result, data))

            save_results_to_file(results, output_path)
        
        accuracy = compute_accuracy_from_outputs(results)
        return output_path, accuracy

    temp_files = []
    output_path, accuracy = process_and_save_part(dataset, SETTING, model_components)
    temp_files.append(output_path)

    csv_summary_path = "token_cost_summary_claude.csv"
    max_tokens = MAX_TOKENS
    budget_tokens = BUDGET_TOKENS
    save_summary_to_csv(
        csv_summary_path,
        MODEL,
        max_tokens,
        budget_tokens,
        len(dataset),
        total_input_tokens,
        total_output_tokens,
        PRICING.get(MODEL, {}),
        accuracy,
        batch_mode=False
    )

def main():
    print(f"Running with MODEL={MODEL}, MODE={MODE}, SETTING={SETTING}")
    print(f"Batch processing: {'ENABLED' if USE_BATCH else 'DISABLED'}")
    
    if USE_BATCH:
        run_batch_processing()
    else:
        run_individual_processing()

if __name__ == '__main__':  
    main()