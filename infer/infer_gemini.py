# Usage: python infer/infer_gemini.py [MODEL] [MODE] [SETTING] [--batch] [--run-id <number>] [--batch-size <number>]
# Example: python infer/infer_gemini.py gemini-2.5-flash cot "standard (4 options)" --batch --run-id 0 --start-at 0 --batch-size 10

THINKING_BUDGET = 2048  # Set to 0 to disable thinking, or -1 to turn on dynamic thinking
calculate_cost = True

import re
import ast
import os
import json
import csv
import argparse
import tempfile
import time
import base64
from dotenv import load_dotenv
from PIL import Image
from tqdm import tqdm
import sys
# Use the NEW SDK imports
from google import genai
from google.genai import types
import enum
import PIL.Image
from concurrent.futures import ThreadPoolExecutor, as_completed
from datasets import load_dataset
from io import BytesIO
from dotenv import dotenv_values

# Import from evaluate.py to compute accuracy
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate import mmmu_process_results, mmmu_aggregate_results

# Initialize global variables for token counts; these will be updated during processing
total_input_tokens = 0
total_output_tokens = 0
total_thoughts_tokens = 0

# Define the model and pricing information
PRICING = {
    "gemini-2.5-pro": { # A safe overestimate: assume paid tier and >200k tokens used
        "input": 2.5 / 1_000_000,    # $2.50 per million tokens input (paid tier >200k tokens)
        "output": 15.0 / 1_000_000,  # $15.00 per million tokens output + thinking tokens
    },
    "gemini-2.5-flash": {
        "input": 0.30 / 1_000_000,    # $0.30 per million tokens input (paid tier)
        "output": 2.50 / 1_000_000,  # $2.50 per million tokens output + thinking tokens
    },
}   
BATCH_PRICING = {
    "gemini-2.5-pro": {
        "input": 1.25 / 1_000_000,    # 50% of 2.5
        "output": 7.5 / 1_000_000,   # 50% of 15.0
    },
    "gemini-2.5-flash": {
        "input": 0.15 / 1_000_000,    # 50% of 0.30
        "output": 1.25 / 1_000_000,  # 50% of 2.50
    },
}

# Add batch-specific globals
BATCH_POLL_INTERVAL = 60  # seconds between batch status checks
BATCH_TIMEOUT = 24 * 60 * 60  # 24 hours timeout

# Parse command line arguments FIRST
parser = argparse.ArgumentParser(description='Run inference on Gemini model with optional batch processing')
parser.add_argument("model", nargs="?", default="gemini-2.5-flash")
parser.add_argument("mode", nargs="?", default="cot")
parser.add_argument("setting", nargs="?", default="standard (4 options)")
parser.add_argument("--batch", action="store_true", help="Use batch processing")
parser.add_argument("--run-id", type=int, default=0, help="Optional run ID for repeated experiments")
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

config = dotenv_values(".env")
API_KEY = config.get("GOOGLE_API_KEY")
# Use the NEW SDK client initialization
client = genai.Client(api_key=API_KEY)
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

def make_interleave_content(texts_or_image_paths):
    content = []
    for text_or_path in texts_or_image_paths:
        content.append(text_or_path)
    return content

# Function to send request with images and text
def request_with_images_gemini(texts_or_image_paths, client, model_name):
    global total_input_tokens, total_output_tokens, total_thoughts_tokens

    contents = []
    for item in texts_or_image_paths:
        if isinstance(item, str):
            if os.path.isfile(item):
                with open(item, 'rb') as f:
                    image_bytes = f.read()
                image_part = types.Part.from_bytes(data=image_bytes, mime_type='image/jpeg')
                contents.append(image_part)
            else:
                contents.append(item)
        elif isinstance(item, Image.Image):
            buf = BytesIO()
            if item.mode == 'RGBA':
                item.save(buf, format='PNG')
                image_bytes = buf.getvalue()
                image_part = types.Part.from_bytes(data=image_bytes, mime_type='image/png')
            else:
                item.save(buf, format='JPEG')
                image_bytes = buf.getvalue()
                image_part = types.Part.from_bytes(data=image_bytes, mime_type='image/jpeg')
            contents.append(image_part)
        elif isinstance(item, bytes):
            image_part = types.Part.from_bytes(data=item, mime_type='image/jpeg')
            contents.append(image_part)
        else:
            raise ValueError("Unsupported image type in request_with_images_gemini")

    # Create response schema with enum for answer options
    response_schema = types.Schema(
        type=types.Type.OBJECT,
        properties={
            "answer": types.Schema(
                type=types.Type.STRING,
                enum=["Answer: A", "Answer: B", "Answer: C", "Answer: D"],
                description="The final answer in the format 'Answer: <letter>'"
            )
        },
        required=["answer"]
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
        total_output_tokens += (
            getattr(usage, "candidates_token_count", 0) +
            getattr(usage, "thoughts_token_count", 0)
        )

    # Parse JSON response and extract the answer field
    try:
        response_json = json.loads(response.text)
        answer = response_json.get("answer", "").strip()
        return answer if answer else response.text.strip()
    except json.JSONDecodeError:
        return response.text.strip()


def process_prompt(data, model):
    if SETTING in ['standard (10 options)', 'standard (4 options)']:
        prompt, image_order = mmmu_doc_to_text(data)
        images = origin_mmmu_doc_to_visual(data, image_order)
    elif SETTING == 'vision':
        prompt = construct_prompt(data) # Fixed: use construct_prompt instead of prompt_config['vision']
        images = vision_mmmu_doc_to_visual(data)

    texts_or_image_paths = [prompt] + images
    try:
        response = request_with_images_gemini(texts_or_image_paths, client, model)
    except Exception as e:
        response = {"error": str(e)}
        print(f"Error occurred: {e}")
    return response, data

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
    thinking_budget,
    num_questions,
    total_input_tokens,
    total_output_tokens,
    accuracy,
    is_batch
):
    # Use batch pricing if batch mode is enabled
    if is_batch:
        model_pricing = BATCH_PRICING.get(model, {})
    else:
        model_pricing = PRICING.get(model, {})
    
    input_price = model_pricing.get("input", 2.5 / 1_000_000) # fallback to 2.5-pro pricing
    output_price = model_pricing.get("output", 15.0 / 1_000_000) # fallback to 2.5-pro pricing

    input_cost = total_input_tokens * input_price
    output_cost = total_output_tokens * output_price
    context_cache_cost = 0.0 # assume no caching
    total_cost = input_cost + output_cost + context_cache_cost

    avg_cost_per_question = total_cost / num_questions
    est_cost_1730 = avg_cost_per_question * 1730
    est_cost_10x = est_cost_1730 * 10
      
    batch_suffix = "_batch" if is_batch else ""
    row = [
        f"{model}{batch_suffix}",
        thinking_budget,
        num_questions,
        total_input_tokens,
        total_output_tokens,
        f"{avg_cost_per_question:.5f}",
        f"{est_cost_1730:.4f}",
        f"{est_cost_10x:.4f}",
        f"{accuracy:.4f}" if accuracy is not None else "N/A",
    ]

    file_exists = os.path.isfile(filename)
    with open(filename, 'a', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        if not file_exists:
            writer.writerow([
                "model",
                "thinking_budget",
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
        if isinstance(response, dict) and 'error' in response:
            data['response'] = ""
        else:
            data['response'] = response
        processed.append(mmmu_process_results(data))
    return mmmu_aggregate_results(processed)

def create_batch_requests_file(dataset, model_name):
    """Create JSONL file for batch processing"""
    os.makedirs("./batch_inputs", exist_ok=True)
    batch_file_path = f"./batch_inputs/{MODEL}_{SETTING}_{MODE}_batch.jsonl"
    cache_file = batch_file_path.replace('.jsonl', '_cache.json')
    
    # Check if file exists and has correct number of questions
    if os.path.exists(batch_file_path):
        with open(batch_file_path, 'r', encoding='utf-8') as f:
            line_count = sum(1 for _ in f)
        if line_count == len(dataset):
            print(f"Reusing existing batch file: {batch_file_path}")
            return batch_file_path
        else:
            print(f"Recreating batch file for {len(dataset)} questions")
            os.remove(batch_file_path)
            # Also remove cache file since input changed
            if os.path.exists(cache_file):
                os.remove(cache_file)
    
    print(f"[+] Creating batch file: {batch_file_path}")
    
    with open(batch_file_path, 'w', encoding='utf-8') as f:
        for idx, data in enumerate(dataset):
            # Process each data point
            if SETTING in ['standard (10 options)', 'standard (4 options)']:
                prompt, image_order = mmmu_doc_to_text(data)
                images = origin_mmmu_doc_to_visual(data, image_order)
            elif SETTING == 'vision':
                prompt = construct_prompt(data)
                images = vision_mmmu_doc_to_visual(data)
            else:
                raise ValueError(f"Unknown setting: {SETTING}")
            
            # Create content parts - fix the role structure for batch API
            parts = []
            
            # Add text content
            if prompt:
                parts.append({"text": prompt})
            
            # Add images if present
            for image in images:
                if isinstance(image, Image.Image):
                    buf = BytesIO()
                    if image.mode == 'RGBA':
                        image.save(buf, format='PNG')
                        mime_type = 'image/png'
                    else:
                        image.save(buf, format='JPEG')
                        mime_type = 'image/jpeg'
                    image_bytes = buf.getvalue()
                    
                    # Add image part
                    parts.append({
                        "inline_data": {
                            "mime_type": mime_type,
                            "data": base64.b64encode(image_bytes).decode('utf-8')
                        }
                    })
            
            # For batch API, use simpler contents structure without explicit roles
            contents = [{
                "role": "user",
                "parts": parts
            }]
            
            # Create generation config with enum response schema
            generation_config = {
                "temperature": 1.0,
                "response_mime_type": "application/json",
                "response_schema": {
                    "type": "OBJECT",
                    "properties": {
                        "answer": {
                            "type": "STRING",
                            "enum": ["Answer: A", "Answer: B", "Answer: C", "Answer: D"],
                            "description": "The final answer in the format 'Answer: <letter>'"
                        }
                    },
                    "required": ["answer"]
                }
            }
            
            # Add thinking config if enabled
            if THINKING_BUDGET > 0:
                generation_config["thinking_config"] = {
                    "thinking_budget": THINKING_BUDGET
                }
            
            # Create batch request in the correct format for Gemini API
            batch_request = {
                "key": f"request-{idx}",
                "request": {
                    "contents": contents,
                    "generation_config": generation_config,
                    "system_instruction": {"parts": [{"text": "Only respond with one of: 'Answer: A', 'Answer: B', 'Answer: C', or 'Answer: D'"}]}

                }
            }
            
            f.write(json.dumps(batch_request) + '\n')
    
    return batch_file_path

def submit_batch_job(client, batch_file_path, model_name):
    """Submit batch job to Gemini API with caching"""
    
    # Create a cache file to store upload/job info
    cache_file = batch_file_path.replace('.jsonl', '_cache.json')
    
    # Check if we have cached upload info
    uploaded_file_name = None
    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'r') as f:
                cache_data = json.load(f)
                uploaded_file_name = cache_data.get('uploaded_file_name')
                print(f"Found cached upload: {uploaded_file_name}")
        except:
            pass
    
    # Upload file if not cached
    if not uploaded_file_name:
        print(f"Uploading batch file")
        try:
            uploaded_file = client.files.upload(
                file=batch_file_path,
                config=types.UploadFileConfig(
                    display_name=f'batch-{MODEL}-{SETTING}-{MODE}',
                    mime_type='application/jsonl'
                )
            )
            uploaded_file_name = uploaded_file.name
            print(f"File uploaded: {uploaded_file_name}")
            
            # Cache the upload info
            cache_data = {
                'uploaded_file_name': uploaded_file_name,
                'model': model_name,
                'setting': SETTING,
                'mode': MODE
            }
            with open(cache_file, 'w') as f:
                json.dump(cache_data, f)
        except Exception as e:
            print(f"Error uploading file: {e}")
            return None
    
    try:
        # Create batch job using the new SDK
        batch_job = client.batches.create(
            model=model_name,
            src=uploaded_file_name,
            config={
                'display_name': f"MMMU_batch_{MODEL}_{SETTING}_{MODE}_{RUN_ID}"
            }
        )
        
        print(f"Batch job created: {batch_job.name}")
        return batch_job
        
    except Exception as e:
        print(f"Error creating batch job: {e}")
        return None

def wait_for_batch_completion(client, batch_job_name):
    """Wait for batch job to complete"""
    print(f"Waiting for batch job {batch_job_name} to complete...")
    start_time = time.time()
    
    while True:
        try:
            batch_job = client.batches.get(name=batch_job_name)
            
            if batch_job.state.name == "JOB_STATE_SUCCEEDED":
                print("Batch job completed successfully!")
                return batch_job
            elif batch_job.state.name == "JOB_STATE_FAILED":
                print(f"Batch job failed: {getattr(batch_job, 'error', 'Unknown error')}")
                return None
            elif batch_job.state.name in ["JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"]:
                print(f"Batch job {batch_job.state.name}")
                return None
            
            # Check timeout
            if time.time() - start_time > BATCH_TIMEOUT:
                print(f"Batch timeout reached")
                return None
            
            print(f"Batch status: {batch_job.state.name}. Checking again in {BATCH_POLL_INTERVAL} seconds...")
            time.sleep(BATCH_POLL_INTERVAL)
            
        except Exception as e:
            print(f"Error checking batch status: {e}")
            time.sleep(BATCH_POLL_INTERVAL)

def process_batch_results(client, completed_batch_job, dataset):
    """Process batch results and extract responses"""
    global total_input_tokens, total_output_tokens
    
    try:
        # Check if results are in a file or inline
        if completed_batch_job.dest and hasattr(completed_batch_job.dest, 'file_name') and completed_batch_job.dest.file_name:
            # Results are in a file
            result_file_name = completed_batch_job.dest.file_name
            print(f"Downloading results from file: {result_file_name}")
            
            file_content = client.files.download(file=result_file_name)
            results_text = file_content.decode('utf-8')
            
            results = []
            processed_keys = set()
            
            for line in results_text.splitlines():
                if line.strip():
                    try:
                        result = json.loads(line)

                        key = result.get('key')
                        if not key or key in processed_keys:
                            continue
                        processed_keys.add(key)
                        
                        idx = int(key.split('-')[1])
                        if idx >= len(dataset):
                            continue
                        data = dataset[idx]
                        
                        if 'response' in result:
                            response_data = result['response']
                            response_text = ""
                            
                            # Extract response text - handle multiple possible structures
                            if 'candidates' in response_data and response_data['candidates']:
                                candidate = response_data['candidates'][0]
                                if 'content' in candidate:
                                    if isinstance(candidate['content'], dict) and 'parts' in candidate['content']:
                                        # New structure: content is an object with parts
                                        for part in candidate['content']['parts']:
                                            if 'text' in part:
                                                response_text += part['text']
                                    elif isinstance(candidate['content'], list):
                                        # Old structure: content is a list of parts
                                        for part in candidate['content']:
                                            if 'text' in part:
                                                response_text += part['text']
                                    else:
                                        # Fallback: content is a string
                                        response_text = str(candidate['content'])
                                elif 'text' in candidate:
                                    response_text = candidate['text']
                                else:
                                    response_text = str(candidate)
                            elif 'text' in response_data:
                                response_text = response_data['text']
                            else:
                                response_text = str(response_data)
                            
                            # Parse JSON response to extract answer field
                            try:
                                response_json = json.loads(response_text)
                                response_text = response_json.get("answer", response_text)
                            except json.JSONDecodeError:
                                pass
                            
                            # Extract usage statistics
                            if 'usageMetadata' in response_data:
                                usage = response_data['usageMetadata']
                                total_input_tokens += usage.get('promptTokenCount', 0)
                                total_output_tokens += (
                                    usage.get('candidatesTokenCount', 0) +
                                    usage.get('thoughtsTokenCount', 0)
                                )
                                
                            results.append((response_text, data))
                            
                        elif 'error' in result:
                            error_msg = result['error']
                            print(f"Error in {key}: {error_msg}")
                            results.append(({"error": str(error_msg)}, data))
                        else:
                            print(f"Unknown result format for {key}: {result}")
                            results.append(({"error": "Unknown result format"}, data))
                            
                    except json.JSONDecodeError as e:
                        print(f"JSON decode error: {e}")
                        continue
                    except Exception as e:
                        print(f"Error processing line: {e}")
                        continue
                        
        elif completed_batch_job.dest and hasattr(completed_batch_job.dest, 'inlined_responses'):
            # Results are inline
            print("Processing inline batch results...")
            results = []
            for i, inline_response in enumerate(completed_batch_job.dest.inlined_responses):
                if i >= len(dataset):
                    break
                data = dataset[i]
                
                if hasattr(inline_response, 'response') and inline_response.response:
                    response_text = inline_response.response.text if hasattr(inline_response.response, 'text') else str(inline_response.response)
                    # Parse JSON response to extract answer field
                    try:
                        response_json = json.loads(response_text)
                        response_text = response_json.get("answer", response_text)
                    except json.JSONDecodeError:
                        pass
                    results.append((response_text, data))
                elif hasattr(inline_response, 'error'):
                    results.append(({"error": str(inline_response.error)}, data))
        else:
            print("No results found in batch job")
            results = []
        
        print(f"Successfully processed {len(results)} results")
        return results
        
    except Exception as e:
        print(f"Error processing batch results: {e}")
        import traceback
        traceback.print_exc()
        return []

def run_batch_processing():
    """Run batch processing workflow"""
    dataset = load_dataset('MMMU/MMMU_Pro', SETTING, split='test')
    dataset = dataset.select(range(START_AT, START_AT + BATCH_SIZE)) if BATCH_SIZE > 0 else dataset
    
    print(f"Running batch processing for {len(dataset)} questions...")
    
    # Check if we already have results
    base_output_path = f"./output/{MODEL}_{SETTING}_{MODE}_batch_run{RUN_ID}.jsonl"
    output_path = get_unique_filename(base_output_path)
    
    if os.path.exists(output_path):
        print(f"[✓] Found existing results: {output_path}")
        print("Loading existing results instead of rerunning batch...")
        
        results = []
        with open(output_path, 'r', encoding='utf-8') as infile:
            for line in infile:
                data = json.loads(line)
                response = data.get('response', '')
                if 'error' in data:
                    response = {'error': data['error']}
                results.append((response, data))
        
        accuracy = compute_accuracy_from_outputs(results)
        print(f"Loaded {len(results)} existing results with accuracy: {accuracy}")
        return
    
    # Create batch file
    batch_file_path = create_batch_requests_file(dataset, MODEL)
    
    # Submit batch job
    batch_job = submit_batch_job(client, batch_file_path, MODEL)
    if not batch_job:
        print("Failed to submit batch job")
        return
    
    # Wait for completion
    completed_batch_job = wait_for_batch_completion(client, batch_job.name)
    if not completed_batch_job:
        print("Batch processing failed")
        return
    
    # Process results
    results = process_batch_results(client, completed_batch_job, dataset)
    
    if not results:
        print("No results to save")
        return
    
    # Save results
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
    
    save_results_to_file(results, output_path)
    
    # Calculate accuracy
    accuracy = compute_accuracy_from_outputs(results)
    
    # Save summary with batch pricing
    csv_summary_path = "token_cost_summary_gemini.csv"
    if calculate_cost:
        save_summary_to_csv(
            csv_summary_path,
            MODEL,
            THINKING_BUDGET,
            len(dataset),
            total_input_tokens,
            total_output_tokens,
            accuracy,
            USE_BATCH
        )
    
    #print(f"Batch processing completed. Results saved to: {output_path}")
    #print(f"Accuracy: {accuracy}")

def run_and_save():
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
    # select only the first `BATCH_SIZE` questions for testing
    dataset = dataset.select(range(START_AT, START_AT + BATCH_SIZE)) if BATCH_SIZE > 0 else dataset
    model = MODEL

    def process_and_save_part(part_data, part_name, model):
        print(f"Begin processing {part_name}")
        results = []
        base_output_path = f"./output/{MODEL}_{part_name}_{MODE}_run{RUN_ID}.jsonl"
        output_path = get_unique_filename(base_output_path)

        if os.path.exists(output_path):
            with open(output_path, 'r', encoding='utf-8') as infile:
                for line in infile:
                    data = json.loads(line)
                    results.append((data['response'], data))
            print(f"Loaded existing results for {part_name}")
        else:
            with ThreadPoolExecutor(max_workers=WORKERS) as executor:
                futures = [executor.submit(process_prompt, data, model) for data in part_data]
                for future in tqdm(futures, desc=f"Processing {part_name}"):
                    result, data = future.result()
                    results.append((result, data))

            save_results_to_file(results, output_path)

        accuracy = compute_accuracy_from_outputs(results)
        return output_path, accuracy

    temp_files = []
    output_path, accuracy = process_and_save_part(dataset, SETTING, model)
    temp_files.append(output_path)

    csv_summary_path = "token_cost_summary_gemini.csv"
    save_summary_to_csv(
        csv_summary_path,
        MODEL,
        THINKING_BUDGET,
        len(dataset),
        total_input_tokens,
        total_output_tokens,
        accuracy,
        USE_BATCH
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