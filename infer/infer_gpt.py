# Usage: python infer/infer_gpt.py [MODEL] [MODE] [SETTING] [--batch] [--run-id <number>] [--batch-size <number>]
# Example: python infer/infer_gpt.py gpt-5 cot "standard (4 options)" --batch --run-id 0 --batch-size 0

REASONING_EFFORT = "low"  # can be "low", "medium", or "high" for reasoning models
if_max_output_tokens = False # whether to use max output tokens
MAX_OUTPUT_TOKENS = 1024 # maximum output tokens for the model; can be adjusted as needed
IMAGE_DETAIL = "high"  # can be "low" or "high" for image quality in requests
calculate_cost = True # whether to calculate cost based on token usage; prints cost summary at the end
TRUNCATION = "auto"  # or "disabled"; whether to truncate the input text to fit within the model's context window. Disabling causes errors for complex tasks.

# Batch processing settings
BATCH_POLL_INTERVAL = 30  # seconds between batch status checks
BATCH_TIMEOUT = 24 * 60 * 60  # 24 hours timeout for batch completion

import re
import ast
import os
import json
import csv
import time
import argparse
from dotenv import load_dotenv
from PIL import Image
from tqdm import tqdm
import sys
from openai import OpenAI
from openai import OpenAIError
import base64
from io import BytesIO
import requests
from concurrent.futures import ThreadPoolExecutor
from datasets import load_dataset
from io import BytesIO

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate import mmmu_process_results, mmmu_aggregate_results

# Token tracking
total_input_tokens = 0
total_output_tokens = 0

# Pricing per million tokens ($) - batch pricing is 50% off
PRICING = {
    "gpt-5":       {"input": 1.25 / 1_000_000, "cached_input": 0.125 / 1_000_000, "output": 10.00 / 1_000_000},
    "o3":       {"input": 2.00 / 1_000_000, "cached_input": 0.50 / 1_000_000, "output": 8.00 / 1_000_000},
}

# Batch pricing (50% discount)
BATCH_PRICING = {k: {"input": v["input"] * 0.5, "output": v["output"] * 0.5} for k, v in PRICING.items()}

# Parse command line arguments
parser = argparse.ArgumentParser(description='Run inference on an OpenAI model with optional batch processing')
parser.add_argument('model', nargs='?', default='o3', help='Model name (default: o3)')
parser.add_argument('mode', nargs='?', default='cot', help='Mode (default: cot)')
parser.add_argument('setting', nargs='?', default='standard (4 options)', help='Setting (default: standard (4 options))')
parser.add_argument('--batch', action='store_true', help='Use batch processing')
parser.add_argument('--run-id', type=int, default=0, help='Run ID number for repeated trials')
parser.add_argument('--batch-size', type=int, default=0, help='Number of questions selected')


args = parser.parse_args()
MODEL = args.model
MODE = args.mode
SETTING = args.setting
USE_BATCH = args.batch
RUN_ID = args.run_id
BATCH_SIZE = args.batch_size

load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY")
WORKERS = 10
NUM = 1730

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

def load_model(model_name="gpt-5", base_url="", api_key="", model="gpt-5"):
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
def make_interleave_content(texts_or_images):
    content = []
    for item in texts_or_images:
        if isinstance(item, str):
            if MODEL.startswith("o3"):
                content.append({
                    "type": "input_text",
                    "text": item
                })
            else:
                content.append({
                    "type": "text",
                    "text": item
                })
        else:
            base64_image = encode_pil_image(item)
            if MODEL.startswith("o3"):
                content.append({
                    "type": "input_image",
                    "image_url": f"data:image/png;base64,{base64_image}",
                    "detail": IMAGE_DETAIL
                })
            else:
                content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{base64_image}"
                    }
                })
    return content

def create_batch_request(custom_id, prompt, images=None, model="gpt-5"):
    """Create a single batch request in the required format"""
    if images:
        # For requests with images, use the appropriate content format
        content = make_interleave_content([prompt] + images)
        messages = [{"role": "user", "content": content}]
        
        if model.startswith("o3"):
            # For o3, use the responses API format
            body = {
                "model": model,
                "reasoning": {"effort": REASONING_EFFORT},
                "input": messages,
                "max_output_tokens": MAX_OUTPUT_TOKENS if if_max_output_tokens else None,
                "temperature": 1.0,
                "truncation": TRUNCATION,
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "answer_schema",
                        "schema": {
                            "type": "object",
                            "properties": {
                                "answer": {
                                    "type": "string",
                                    "enum": ["Answer: A", "Answer: B", "Answer: C", "Answer: D"],
                                    "description": "The final answer in the format 'Answer: <letter>'"
                                }
                            },
                            "required": ["answer"],
                            "additionalProperties": False
                        },
                        "strict": True
                    }
                }
            }
            url = "/v1/responses"
        else:
            # For GPT models, use chat completions format
            body = {
                "model": model,
                "messages": messages,
                "max_completion_tokens": MAX_OUTPUT_TOKENS if if_max_output_tokens else None,
                "temperature": 1.0,
                #"truncation": TRUNCATION,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "answer_schema",
                        "schema": {
                            "type": "object",
                            "properties": {
                                "answer": {
                                    "type": "string",
                                    "enum": ["Answer: A", "Answer: B", "Answer: C", "Answer: D"],
                                    "description": "The final answer in the format 'Answer: <letter>'"
                                }
                            },
                            "required": ["answer"],
                            "additionalProperties": False
                        },
                        "strict": True
                    }
                }
            }
            url = "/v1/chat/completions"
    else:
        # For text-only requests
        messages = [{"role": "user", "content": prompt}]
        
        if model.startswith("o3"):
            body = {
                "model": model,
                "reasoning": {"effort": REASONING_EFFORT},
                "input": messages,
                "max_output_tokens": MAX_OUTPUT_TOKENS if if_max_output_tokens else None,
                "temperature": 1.0
            }
            url = "/v1/responses"
        else:
            body = {
                "model": model,
                "messages": messages,
                "max_completion_tokens": MAX_OUTPUT_TOKENS if if_max_output_tokens else None
            }
            url = "/v1/chat/completions"
    
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": url,
        "body": body
    }

# Create or reuse a JSONL file for batch processing; reusing increases the chances of token caching
def create_batch_file(dataset, model_components):
    os.makedirs("./batch_inputs", exist_ok=True)
    batch_file_path = f"./batch_inputs/{MODEL}_{SETTING}_{MODE}_batch.jsonl"

    # Check if file exists and has correct number of questions
    if os.path.exists(batch_file_path):
        with open(batch_file_path, 'r', encoding='utf-8') as f:
            line_count = sum(1 for _ in f)
        if line_count == len(dataset):
            print(f"Reusing existing batch file with {line_count} prompts: {batch_file_path}")
            return batch_file_path
        else:
            print(f"Found batch file with {line_count} prompts, expected {len(dataset)} — deleting and recreating.")
            os.remove(batch_file_path)

    print(f"[+] Creating new batch file: {batch_file_path}")
    batch_requests = []

    for idx, data in enumerate(dataset):
        if SETTING in ['standard (10 options)', 'standard (4 options)']:
            prompt, image_order = mmmu_doc_to_text(data)
            images = origin_mmmu_doc_to_visual(data, image_order)
        elif SETTING == 'vision':
            prompt = prompt_config['vision']
            images = vision_mmmu_doc_to_visual(data)
        else:
            raise ValueError(f"Unknown setting: {SETTING}")

        custom_id = f"request-{idx}"
        batch_request = create_batch_request(custom_id, prompt, images, model_components['model'])
        batch_requests.append(batch_request)

    with open(batch_file_path, 'w', encoding='utf-8') as f:
        for request in batch_requests:
            json.dump(request, f, ensure_ascii=False)
            f.write('\n')

    return batch_file_path


def submit_batch_job(batch_file_path, client):
    """Submit a batch job to OpenAI"""
    # First, upload the batch file
    with open(batch_file_path, 'rb') as f:
        file_response = client.files.create(
            file=f,
            purpose="batch"
        )
    
    # Determine the correct endpoint based on the model
    if MODEL.startswith("o3"):
        endpoint = "/v1/responses"
    else:
        endpoint = "/v1/chat/completions"
    
    # Create the batch job
    batch_response = client.batches.create(
        input_file_id=file_response.id,
        endpoint=endpoint,  # Use the correct endpoint based on model
        completion_window="24h"
    )
    
    return batch_response

def wait_for_batch_completion(batch_id, client):
    """Wait for batch job to complete"""
    print(f"Waiting for batch {batch_id} to complete...")
    start_time = time.time()
    
    while True:
        batch_status = client.batches.retrieve(batch_id)
        
        if batch_status.status == "completed":
            print(f"Batch completed successfully!")
            return batch_status
        elif batch_status.status == "failed":
            print(f"Batch failed: {batch_status.errors}")
            return None
        elif batch_status.status in ["expired", "cancelled"]:
            print(f"Batch {batch_status.status}")
            return None
        
        # Check timeout
        if time.time() - start_time > BATCH_TIMEOUT:
            print(f"Batch timeout reached ({BATCH_TIMEOUT} seconds)")
            return None
        
        print(f"Batch status: {batch_status.status}. Waiting {BATCH_POLL_INTERVAL} seconds...")
        time.sleep(BATCH_POLL_INTERVAL)

def download_batch_results(batch_status, client):
    """Download and parse batch results"""
    if not batch_status.output_file_id:
        print("No output file available")
        return []
    
    # Download the results file
    result_file_response = client.files.content(batch_status.output_file_id)
    
    # Parse the results
    results = []
    for line in result_file_response.text.split('\n'):
        if line.strip():
            result = json.loads(line)
            results.append(result)
    
    return results

def process_batch_results(batch_results, dataset):
    """Process batch results and format them for evaluation"""
    results = []
    global total_input_tokens, total_output_tokens
    
    # Create a mapping from custom_id to dataset index
    for result in batch_results:
        custom_id = result['custom_id']
        idx = int(custom_id.split('-')[1])
        data = dataset[idx]
        
        if 'error' in result and result['error'] is not None:
            response = {"error": result['error']}
        else:
            # Batch responses are typically wrapped in 'response' -> 'body'
            if 'response' in result and 'body' in result['response']:
                response_data = result['response']['body']
            else:
                response_data = result['response']
            
            # Extract response content based on model type
            if MODEL.startswith("o3"):
                # For o3 models using responses API
                if 'body' in response_data:
                    body = response_data['body']
                    if 'output' in body and isinstance(body['output'], list):
                        # Find the message output (not reasoning)
                        for output_item in body['output']:
                            if output_item.get('type') == 'message' and 'content' in output_item:
                                for content_item in output_item['content']:
                                    if content_item.get('type') == 'output_text':
                                        response_content = content_item.get('text', '')
                                        break
                                else:
                                    continue
                                break
                        else:
                            response_content = str(response_data)
                    else:
                        response_content = str(response_data)
                        
                    # Extract usage from body
                    if 'usage' in body:
                        total_input_tokens += body['usage'].get('input_tokens', 0)
                        total_output_tokens += body['usage'].get('output_tokens', 0)
                else:
                    # Fallback for different response structure
                    if 'output' in response_data:
                        response_content = response_data['output']
                    elif 'output_text' in response_data:
                        response_content = response_data['output_text']
                    elif 'choices' in response_data and len(response_data['choices']) > 0:
                        response_content = response_data['choices'][0]['message']['content']
                    else:
                        response_content = str(response_data)
                        
                    if 'usage' in response_data:
                        total_input_tokens += response_data['usage'].get('input_tokens', 0)
                        total_output_tokens += response_data['usage'].get('output_tokens', 0)
            else:
                # For GPT models using chat completions
                if 'choices' in response_data and len(response_data['choices']) > 0:
                    raw_text = response_data['choices'][0]['message']['content']
                    try:
                        parsed = json.loads(raw_text)
                        response_content = parsed.get("answer", "").strip()
                    except (json.JSONDecodeError, TypeError, AttributeError):
                        # Fallback if schema not enforced
                        response_content = raw_text.strip() if isinstance(raw_text, str) else str(raw_text)
                else:
                    response_content = str(response_data)
                    
                if 'usage' in response_data:
                    total_input_tokens += response_data['usage'].get('input_tokens', response_data['usage'].get('prompt_tokens', 0))
                    total_output_tokens += response_data['usage'].get('output_tokens', response_data['usage'].get('completion_tokens', 0))

            
            response = response_content
        
        results.append((response, data))
    
    return results

def request(prompt, timeout=120, max_tokens=MAX_OUTPUT_TOKENS, base_url="", api_key="", model="gpt-5", model_name=None):
    client = OpenAI(base_url=base_url, api_key=api_key)
    global total_input_tokens, total_output_tokens

    messages = [
        {"role": "user", "content": prompt}
    ]

    if model.startswith("o3"): #responses api
        response = client.responses.create(
            model=model,
            reasoning={"effort": REASONING_EFFORT},
            input=messages,
            max_output_tokens=max_tokens,
            temperature=1.0
        )

        input_tokens = response.usage.input_tokens
        output_tokens = response.usage.output_tokens

        total_input_tokens += input_tokens
        total_output_tokens += output_tokens

        # wrap in fake 'choices' structure to match Chat Completions API
        return {"choices": [{"message": {"content": response.output}}]}

    else:  # use Chat Completions for GPT-5 and others
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            timeout=timeout
        )

        input_tokens = response.usage.prompt_tokens
        output_tokens = response.usage.completion_tokens

        total_input_tokens += input_tokens
        total_output_tokens += output_tokens

        return response

# Function to send request with images and text
def request_with_images(texts_or_images, timeout=60, max_tokens=MAX_OUTPUT_TOKENS, base_url="", api_key="", model="gpt-5"):
    client = OpenAI(base_url=base_url, api_key=api_key)
    global total_input_tokens, total_output_tokens

    input_data = [
        {
            "role": "user",
            "content": make_interleave_content(texts_or_images)
        }
    ]

    if model.startswith("o3"): #responses api
        try:
            response = client.responses.create(
                model=model,
                reasoning={"effort": REASONING_EFFORT},
                input=input_data,
                max_output_tokens = MAX_OUTPUT_TOKENS if if_max_output_tokens else None,
                temperature=1.0,
                #timeout=timeout,
                truncation=TRUNCATION,
            )

            input_tokens = response.usage.input_tokens
            output_tokens = response.usage.output_tokens

            total_input_tokens += input_tokens
            total_output_tokens += output_tokens

            return response.output_text
        
        except OpenAIError as e:
            print("OpenAI API Error in request_with_images:")
            print("Status code:", getattr(e, "http_status", "N/A"))
            error_info = getattr(e, "error", {})
            print("Error message:", error_info.get("message", str(e)))
            print("Error code:", error_info.get("code", "N/A"))
            print("Error type:", error_info.get("type", "N/A"))
            request_id = getattr(e, "headers", {}).get("x-request-id", None)
            if request_id:
                print("Request ID:", request_id)
            # Optionally return error info or re-raise
            return {"error": error_info.get("message", str(e))}

    else:  # use Chat Completions for GPT models
        headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}"
            }
        
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a helpful assistant."
                },
                {
                    "role": "user",
                    "content": make_interleave_content(texts_or_images)
                }
            ],
            "max_completion_tokens": max_tokens
        }

        response = requests.post(f"{base_url}/chat/completions", headers=headers, json=payload, timeout=timeout)
        response.raise_for_status()
        response_json = response.json()

        input_tokens = response_json.get("usage", {}).get("input_tokens", response_json.get("usage", {}).get("prompt_tokens", 0))
        output_tokens = response_json.get("usage", {}).get("output_tokens", response_json.get("usage", {}).get("completion_tokens", 0))
        total_input_tokens += input_tokens
        total_output_tokens += output_tokens

        return response_json["choices"][0]["message"]["content"]

def infer(prompts, max_tokens=MAX_OUTPUT_TOKENS, use_vllm=False, **kwargs):
    model = kwargs.get('model')
    base_url = kwargs.get('base_url')
    api_key = kwargs.get('api_key')
    model_name = kwargs.get('model_name', None)
    
    if isinstance(prompts, list):
        prompts = prompts[0]
    
    try:
        if isinstance(prompts, dict) and 'images' in prompts:
            prompts, images = prompts['prompt'], prompts['images']
            response_tmp = request_with_images([prompts, *images], max_tokens=max_tokens, base_url=base_url, api_key=api_key, model=model)
            response = response_tmp
        else:
            response = request(prompts, base_url=base_url, api_key=api_key, model=model, model_name=model_name)["choices"][0]["message"]["content"]
    except Exception as e:
        response = {"error": str(e)}
    
    return response

def process_prompt(data, model_components):
    if SETTING in ['standard (10 options)', 'standard (4 options)']:
        prompt, image_order = mmmu_doc_to_text(data)
        images = origin_mmmu_doc_to_visual(data, image_order)
    elif SETTING == 'vision':
        prompt = prompt_config['vision']
        images = vision_mmmu_doc_to_visual(data)
    else:
        raise ValueError(f"Unknown setting: {SETTING}")

    return infer({"prompt": prompt, "images": images}, max_tokens=MAX_OUTPUT_TOKENS, **model_components), data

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
    max_output_tokens,
    reasoning_effort,
    num_questions,
    total_input_tokens,
    total_output_tokens,
    pricing,
    accuracy,
    is_batch=False
):
    input_cost = total_input_tokens * pricing.get("input", 0)
    output_cost = total_output_tokens * pricing.get("output", 0)
    total_cost = input_cost + output_cost
    avg_cost_per_question = total_cost / num_questions
    est_cost_1730 = avg_cost_per_question * 1730
    est_cost_10x = est_cost_1730 * 10

    batch_suffix = "_batch" if is_batch else ""
    
    row = [
        f"{model}{batch_suffix}",
        max_output_tokens if if_max_output_tokens else "N/A",
        reasoning_effort,
        IMAGE_DETAIL,
        num_questions,
        total_input_tokens,
        total_output_tokens,
        f"{avg_cost_per_question:.5f}",
        f"{est_cost_1730:.4f}",
        f"{est_cost_10x:.4f}",
        accuracy,
    ]

    file_exists = os.path.isfile(filename)
    with open(filename, 'a', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        if not file_exists:
            # Write header
            writer.writerow([
                "model",
                "max_output_tokens",
                "reasoning_effort",
                "image_detail",
                "num_questions",
                "total_input_tokens",
                "total_output_tokens",
                "avg_cost_per_question",
                "estimated_cost_1730",
                "estimated_cost_10x",
                "accuracy"
            ])
        writer.writerow(row)

def compute_accuracy_from_outputs(results):
    processed = []
    for response, data in results:
        data['response'] = response
        processed.append(mmmu_process_results(data))
    return mmmu_aggregate_results(processed)

def run_batch_processing():
    """Run batch processing workflow"""
    dataset = load_dataset('MMMU/MMMU_Pro', SETTING, split='test')
    dataset = dataset.select(range(BATCH_SIZE)) if BATCH_SIZE > 0 else dataset
    model_components = load_model(model_name='gpt-5', base_url="https://api.openai.com/v1", api_key=API_KEY, model=MODEL)
    
    print(f"Running batch processing for {len(dataset)} questions...")
    
    # Create batch file
    batch_file_path = create_batch_file(dataset, model_components)
    
    # Submit batch job
    client = OpenAI(api_key=API_KEY)
    batch_response = submit_batch_job(batch_file_path, client)
    print(f"Submitted batch job: {batch_response.id}")
    
    # Wait for completion
    batch_status = wait_for_batch_completion(batch_response.id, client)
    if not batch_status:
        print("Batch processing failed or timed out")
        return
    
    # Download results
    batch_results = download_batch_results(batch_status, client)
    print(f"Downloaded {len(batch_results)} results")
    
    # Process results
    results = process_batch_results(batch_results, dataset)
    
    # Save results
    def save_results_to_file(results, output_path):
        with open(output_path, 'w', encoding='utf-8') as outfile:
            for output, data in results:
                data['response'] = output
                data = {k: v for k, v in data.items() if not k.startswith('image_')}
                data = clean_data_for_json(data)
                json.dump(data, outfile, ensure_ascii=False)
                outfile.write('\n')
    
    base_output_path = f"./output/{MODEL}_{SETTING}_{MODE}_batch_run{RUN_ID}.jsonl"

    output_path = get_unique_filename(base_output_path)
    save_results_to_file(results, output_path)
    
    # Calculate accuracy
    accuracy = compute_accuracy_from_outputs(results)
    
    # Save summary
    csv_summary_path = "token_cost_summary_gpt.csv"
    pricing = BATCH_PRICING.get(MODEL, PRICING.get(MODEL, {}))
    if calculate_cost: 
        save_summary_to_csv(
            csv_summary_path,
            MODEL,
            MAX_OUTPUT_TOKENS,
            REASONING_EFFORT,
            len(dataset),
            total_input_tokens,
            total_output_tokens,
            pricing,
            accuracy,
            is_batch=True
        )
    
    #print(f"Batch processing completed. Results saved to: {output_path}")
    #print(f"Accuracy: {accuracy}")

def run_and_save():
    """Run standard processing workflow"""
    def save_results_to_file(results, output_path):
        with open(output_path, 'w', encoding='utf-8') as outfile:
            for output, data in results:
                data['response'] = output
                data = {k: v for k, v in data.items() if not k.startswith('image_')}
                data = clean_data_for_json(data)
                json.dump(data, outfile, ensure_ascii=False)
                outfile.write('\n')
    
    dataset = load_dataset('MMMU/MMMU_Pro', SETTING, split='test')
    dataset = dataset.select(range(BATCH_SIZE)) if BATCH_SIZE > 0 else dataset # select only the first `batch_size` questions for testing
    model_components = load_model(model_name='gpt-5', base_url="https://api.openai.com/v1", api_key=API_KEY, model=MODEL)
    
    def process_and_save_part(part_data, part_name, model_components):
        print(f"Begin processing {part_name}")
        results = []
        base_output_path = f"./output/{MODEL}_{part_name}_{MODE}.jsonl"
        output_path = get_unique_filename(base_output_path)

        if os.path.exists(output_path):
            with open(output_path, 'r', encoding='utf-8') as infile:
                for line in infile:
                    data = json.loads(line)
                    results.append((data['response'], data))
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

    csv_summary_path = "token_cost_summary_gpt.csv"
    max_output_tokens = MAX_OUTPUT_TOKENS
    save_summary_to_csv(
        csv_summary_path,
        MODEL,
        max_output_tokens,
        REASONING_EFFORT,
        len(dataset),
        total_input_tokens,
        total_output_tokens,
        PRICING.get(MODEL, {}),
        accuracy,
        is_batch=False
    )

def main():
    print(f"Running with MODEL={MODEL}, MODE={MODE}, SETTING={SETTING}")
    print(f"Batch processing: {'ENABLED' if USE_BATCH else 'DISABLED'}")
    
    if USE_BATCH:
        run_batch_processing()
    else:
        run_and_save()

if __name__ == '__main__':  
    main()