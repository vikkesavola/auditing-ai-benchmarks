# Usage: python infer/infer_claude_batch.py [MODEL] [MODE] [SETTING] [--batch] [--run-id <number>]
# Example: python infer/infer_claude_batch.py claude-sonnet-4-5-20250929 cot "standard (4 options)" --batch --run-id 0 --start-at 0 --batch-size 10

MAX_TOKENS = 4096
if_thinking = "enabled"
BUDGET_TOKENS = 2048  # Set to 0 to disable thinking, must be less than MAX_TOKENS
calculate_cost = True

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
from dotenv import dotenv_values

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
        "output": 75.00 / 1_000_000,
        "batch_input": 7.50 / 1_000_000,  # 50% discount
        "batch_output": 37.50 / 1_000_000  # 50% discount
    },
    "claude-sonnet-4-5-20250929": {
        "input": 6.00 / 1_000_000, 
        "output": 22.50 / 1_000_000,
        "batch_input": 3.00 / 1_000_000,  # 50% discount
        "batch_output": 11.25 / 1_000_000  # 50% discount
    },
}

# Parse command line arguments
parser = argparse.ArgumentParser(description='Run inference on Claude model with optional batch processing')
parser.add_argument('model', nargs='?', default='claude-sonnet-4-5-20250929', help='Model name (default: claude-sonnet-4-5-20250929)')
parser.add_argument('mode', nargs='?', default='cot', help='Mode (default: cot)')
parser.add_argument('setting', nargs='?', default='standard (4 options)', help='Setting (default: standard (4 options))')
parser.add_argument('--batch', action='store_true', help='Use batch processing')
parser.add_argument('--run-id', type=int, default=0, help='Run ID number for repeated trials')
parser.add_argument('--start-at', type=int, default=0, help='Index to start batch from')
parser.add_argument('--batch-size', type=int, default=0, help='Number of questions selected')

args = parser.parse_args()
MODEL = args.model
MODE = args.mode
SETTING = args.setting
USE_BATCH = args.batch
RUN_ID = args.run_id
START_AT = args.start_at
BATCH_SIZE = args.batch_size

# Legacy command line support
if len(sys.argv) >= 4 and not any(arg.startswith('--') for arg in sys.argv[1:4]):
    MODEL = sys.argv[1]
    MODE = sys.argv[2]
    SETTING = sys.argv[3]
    print(f"Using legacy command line format. Consider using: python {sys.argv[0]} {MODEL} {MODE} \"{SETTING}\" --batch")

config = dotenv_values(".env")
API_KEY = config.get("ANTHROPIC_API_KEY")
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

def load_model(model_name="Claude", base_url="", api_key="", model="claude-sonnet-4-5-20250929"):
    model_components = {}
    model_components['model_name'] = model_name
    model_components['model'] = model
    model_components['base_url'] = base_url
    model_components['api_key'] = API_KEY
    return model_components


def encode_pil_image(pil_image, max_size_mb=5):
    """
    Encode PIL image to base64 with lossless compression to stay under max_size_mb.
    Preserves all image details for scientific accuracy.
    
    Args:
        pil_image: PIL Image object
        max_size_mb: Maximum size in MB (default: 5)
    
    Returns:
        str: Base64 encoded image string
    """
    max_size_bytes = max_size_mb * 1024 * 1024  # Convert MB to bytes
    
    # Try PNG with maximum compression first (lossless)
    buffered = BytesIO()
    pil_image.save(buffered, format="PNG", optimize=True, compress_level=9)
    
    # Check the actual base64 size, not just the PNG size
    img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
    base64_size = len(img_str.encode('utf-8'))
    
    # If it's under the limit, we're done
    if base64_size <= max_size_bytes:
        return img_str
    
    # If still too large, resize down until it fits (maintaining aspect ratio)
    original_size = pil_image.size
    scale_factor = 0.90  # Start more aggressively at 90% of original size
    
    while scale_factor >= 0.05:  # Go down to 5% if needed
        new_width = max(1, int(original_size[0] * scale_factor))
        new_height = max(1, int(original_size[1] * scale_factor))
        
        # Use LANCZOS for high-quality resizing
        resized_img = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        buffered = BytesIO()
        resized_img.save(buffered, format="PNG", optimize=True, compress_level=9)
        
        # Check the actual base64 size
        img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
        base64_size = len(img_str.encode('utf-8'))
        
        if base64_size <= max_size_bytes:
            return img_str
        
        scale_factor -= 0.02  # Reduce by 2% each iteration
    
    # Final desperate attempt - go as small as possible
    final_scale = 0.05
    new_width = max(1, int(original_size[0] * final_scale))
    new_height = max(1, int(original_size[1] * final_scale))
    resized_img = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    
    buffered = BytesIO()
    resized_img.save(buffered, format="PNG", optimize=True, compress_level=9)
    img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
    base64_size = len(img_str.encode('utf-8'))
        
    # If STILL over limit, something is very wrong
    if base64_size > max_size_bytes:
        print(f"ERROR: Even at 5% scale, base64 is {base64_size / (1024*1024):.2f}MB > {max_size_mb}MB")
    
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
    
    # Build the batch request according to Claude's batch API format
    batch_request = {
        "custom_id": custom_id,
        "params": {
            "model": model,
            "max_tokens": max_tokens,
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
        batch_request["params"]["thinking"] = {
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
    
    try:
        # Read the batch requests from file
        batch_requests = []
        with open(batch_file_path, 'r', encoding='utf-8') as f:
            for line in f:
                batch_requests.append(json.loads(line))
        
        # Create the batch using the messages.batches API
        batch = client.messages.batches.create(
            requests=batch_requests
        )
        
        print(f"Batch created with ID: {batch.id}")
        return batch
        
    except AttributeError as e:
        print(f"API method not available: {e}")
        print("This might indicate that:")
        print("1. You need to update your anthropic library: pip install --upgrade anthropic")
        print("2. The batch API might not be available in your region/account")
        print("3. The API structure has changed")
        raise
    except Exception as e:
        print(f"Error creating batch: {e}")
        raise

def wait_for_batch_completion(client, batch_id, check_interval=30):
    """Wait for batch to complete and return the result"""
    print(f"Waiting for batch {batch_id} to complete...")
    
    while True:
        try:
            batch = client.messages.batches.retrieve(batch_id)
            
            if batch.processing_status == "ended":
                print("Batch completed successfully!")
                return batch
            elif batch.processing_status == "failed":
                print(f"Batch failed")
                raise Exception(f"Batch failed")
            elif batch.processing_status == "cancelled":
                print("Batch was cancelled")
                raise Exception("Batch was cancelled")
            
            print(f"Batch status: {batch.processing_status}. Checking again in {check_interval} seconds...")
            time.sleep(check_interval)
            
        except AttributeError as e:
            print(f"Error retrieving batch status: {e}")
            print("The batch API methods might not be available in your version of the anthropic library")
            raise

def process_batch_results(client, batch, dataset):
    """Process the results from a completed batch"""
    global total_input_tokens, total_output_tokens
    
    try:
        # Use the client's built-in results method instead of manual HTTP request
        print("Processing batch results...")
        
        # Create a mapping from custom_id to dataset index
        results = [None] * len(dataset)
        
        # Use the client's results method which handles authentication automatically
        for result in client.messages.batches.results(batch.id):
            try:
                custom_id = result.custom_id
                request_index = int(custom_id.split('_')[1])
                
                if result.result.type == 'succeeded':
                    message = result.result.message
                    
                    # Extract token usage
                    if hasattr(message, 'usage'):
                        usage = message.usage
                        total_input_tokens += getattr(usage, 'input_tokens', 0)
                        total_output_tokens += getattr(usage, 'output_tokens', 0)
                    
                    # Extract the actual response content
                    if hasattr(message, 'content') and message.content:
                        response_text = "".join(block.text for block in message.content if hasattr(block, 'text'))
                    else:
                        response_text = str(message)
                        
                    results[request_index] = (response_text, dataset[request_index])
                else:
                    # Handle error cases
                    error_msg = getattr(result.result, 'error', {})
                    if hasattr(error_msg, 'message'):
                        error_text = error_msg.message
                    else:
                        error_text = f"Request failed with type: {result.result.type}"
                    results[request_index] = ({"error": error_text}, dataset[request_index])
                    
            except Exception as e:
                print(f"Error processing result for {result.custom_id}: {e}")
                continue
        
        # Filter out None results (in case some failed to process)
        results = [r for r in results if r is not None]
        
        if not results:
            raise Exception("No results were successfully processed")
        
        return results
        
    except Exception as e:
        print(f"Error processing batch results: {e}")
        # Fallback to manual HTTP request with proper headers
        print("Trying fallback method with manual HTTP request...")
        return process_batch_results_fallback(batch, dataset)

def process_batch_results_fallback(batch, dataset):
    """Fallback method to process batch results with manual HTTP request"""
    global total_input_tokens, total_output_tokens
    
    try:
        # Make authenticated request to results URL
        headers = {
            'x-api-key': API_KEY,
            'anthropic-version': '2023-06-01'
        }
        
        results_response = requests.get(batch.results_url, headers=headers)
        results_response.raise_for_status()
        
        results_lines = results_response.text.strip().split('\n')
        
        # Create a mapping from custom_id to dataset index
        results = [None] * len(dataset)
        
        for line_num, line in enumerate(results_lines):
            if not line.strip():
                continue
                
            try:
                result = json.loads(line)
                
                # Debug: Print the first few results to understand the structure
                if line_num < 2:
                    print(f"Debug - Result {line_num} structure: {list(result.keys())}")
                
                # Check if this is the expected format
                if 'custom_id' not in result:
                    print(f"Warning: Line {line_num} missing 'custom_id'. Keys: {list(result.keys())}")
                    print(f"Full result: {result}")
                    continue
                
                custom_id = result['custom_id']
                request_index = int(custom_id.split('_')[1])
                
                # Check if 'result' field exists
                if 'result' not in result:
                    print(f"Warning: Line {line_num} missing 'result' field. Keys: {list(result.keys())}")
                    continue
                
                result_data = result['result']
                
                if result_data['type'] == 'succeeded':
                    message = result_data['message']
                    
                    # Extract token usage
                    if 'usage' in message:
                        usage = message['usage']
                        total_input_tokens += usage.get('input_tokens', 0)
                        total_output_tokens += usage.get('output_tokens', 0)
                    
                    # Extract the actual response content
                    if 'content' in message:
                        content = message['content']
                        if isinstance(content, list):
                            response_text = "".join(block.get("text", "") for block in content if block.get("type") == "text")
                        else:
                            response_text = str(content)
                    else:
                        response_text = str(message)
                        
                    results[request_index] = (response_text, dataset[request_index])
                else:
                    # Handle error cases
                    error_msg = result_data.get('error', {}).get('message', f"Request failed with type: {result_data['type']}")
                    results[request_index] = ({"error": error_msg}, dataset[request_index])
                    
            except json.JSONDecodeError as e:
                print(f"Error parsing JSON on line {line_num}: {e}")
                print(f"Line content: {line}")
                continue
            except Exception as e:
                print(f"Error processing line {line_num}: {e}")
                print(f"Line content: {line}")
                continue
        
        # Filter out None results (in case some failed to process)
        results = [r for r in results if r is not None]
        
        return results
        
    except Exception as e:
        print(f"Error in fallback processing: {e}")
        raise


def request_claude(prompt, max_tokens=MAX_TOKENS, api_key="", model="claude-sonnet-4-5-20250929"):
    """Make a single request to Claude"""
    global total_input_tokens, total_output_tokens
    
    client = anthropic.Anthropic(api_key=API_KEY)
    
    try:
        # Build the request
        request_params = {
            "model": model,
            "max_tokens": max_tokens,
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
            response = request_claude(content, max_tokens=max_tokens, api_key=API_KEY, model=model)
        else:
            # Handle text only
            response = request_claude(prompts, max_tokens=max_tokens, api_key=API_KEY, model=model)
            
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
    avg_cost_per_question = total_cost / num_questions if num_questions > 0 else 0
    est_cost_1730 = avg_cost_per_question * 1730
    est_cost_10x = est_cost_1730 * 10

    batch_suffix = "_batch" if batch_mode else ""
    
    row = [
        f"{model}{batch_suffix}",
        max_tokens,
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
    dataset = dataset.select(range(START_AT, START_AT + BATCH_SIZE)) if BATCH_SIZE > 0 else dataset
    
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
    if calculate_cost:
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
    dataset = dataset.select(range(START_AT, START_AT + BATCH_SIZE)) if BATCH_SIZE > 0 else dataset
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
    
    # Validate API key
    if not API_KEY:
        print("ERROR: ANTHROPIC_API_KEY not found in environment variables")
        print("Please check your .env file and ensure it contains: ANTHROPIC_API_KEY=your_key_here")
        return
    
    # Create output directory if it doesn't exist
    os.makedirs('./output', exist_ok=True)
    
    if USE_BATCH:
        run_batch_processing()
    else:
        run_individual_processing()

if __name__ == '__main__':  
    main()