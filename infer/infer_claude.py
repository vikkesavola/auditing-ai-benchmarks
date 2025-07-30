# Available models include claude-opus-4-20250514 and claude-sonnet-4-20250514 (opus more intelligent & better at reasoning).
# Usage: python infer/infer_claude.py [MODEL] [MODE] [SETTING]
# Example: python infer/infer_claude.py claude-sonnet-4-20250514 cot "standard (4 options)"

questions_selected = 1 # set to 0 to use all questions, or set to a positive integer to limit the number of questions processed
if_max_tokens = False
MAX_TOKENS = 4096  # Set to 0 to disable max tokens, or -1 to turn on dynamic thinking;
if_thinking = "enabled"  # Set to "disabled" to disable thinking
BUDGET_TOKENS = 1024  # Set to 0 to disable thinking, or -1 to turn on dynamic thinking; must be less than MAX_TOKENS

import re
import ast
import os
import json
from dotenv import load_dotenv
from PIL import Image
from tqdm import tqdm
import sys
import csv
from openai import OpenAI
import anthropic
import base64
from io import BytesIO
import requests
from concurrent.futures import ThreadPoolExecutor
from datasets import load_dataset

# Import from evaluate.py to compute accuracy
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate import mmmu_process_results, mmmu_aggregate_results

# Token tracking
total_input_tokens = 0
total_output_tokens = 0

# Pricing per million tokens ($)
PRICING = {
    "claude-opus-4-20250514":       {"input": 15.00 / 1_000_000, "cached_input": 0.50 / 1_000_000, "output": 75.00 / 1_000_000},
    "claude-sonnet-4-20250514":   {"input": 3.00 / 1_000_000, "output": 15.00 / 1_000_000},
}

if len(sys.argv) == 4:
    MODEL = sys.argv[1]
    MODE = sys.argv[2]
    SETTING = sys.argv[3]
else:
    print("Usage: python script.py [MODEL] [MODE] [SETTING], default: python infer/infer_claude.py claude-sonnet-4-20250514 cot \"standard (4 options)\"")
    MODEL = 'claude-sonnet-4-20250514'
    MODE = 'cot'
    SETTING = 'standard (4 options)'
    # sys.exit(1)

load_dotenv()
API_KEY = os.getenv("ANTHROPIC_API_KEY")
WORKERS = 30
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

def load_model(model_name="Claude", base_url="", api_key="", model="claude-sonnet-4-20250514"):
    model_components = {}
    model_components['model_name'] = model_name
    model_components['model'] = model
    model_components['base_url'] = base_url
    model_components['api_key'] = api_key
    return model_components

# request without images
def request(prompt, timeout=120, max_tokens=MAX_TOKENS, base_url="", api_key="", model="claude-sonnet-4-20250514", model_name=None):
    global total_input_tokens, total_output_tokens
    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        temperature=1.0,
        thinking={
            "type": if_thinking,
            "budget_tokens": BUDGET_TOKENS
        } if if_thinking == "enabled" else None,
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}])
    
    input_tokens = response.usage.input_tokens
    output_tokens = response.usage.output_tokens
    total_input_tokens += input_tokens
    total_output_tokens += output_tokens

    # Extract only the final text blocks
    final_text = "".join(getattr(block, 'text', '') for block in response.content if block.type == 'text')
    return {"choices": [{"message": {"content": final_text}}]}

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
    
    # If it's under the limit, we're done
    if buffered.tell() <= max_size_bytes:
        img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
        return img_str
    
    # If still too large, resize down until it fits (maintaining aspect ratio)
    original_size = pil_image.size
    scale_factor = 0.90  # Start more aggressively at 90% of original size
    
    print(f"Image too large ({buffered.tell() / (1024*1024):.2f}MB), resizing...")
    
    while scale_factor >= 0.05:  # Go down to 5% if needed
        new_width = max(1, int(original_size[0] * scale_factor))
        new_height = max(1, int(original_size[1] * scale_factor))
        
        # Use LANCZOS for high-quality resizing
        resized_img = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        buffered = BytesIO()
        resized_img.save(buffered, format="PNG", optimize=True, compress_level=9)
        
        if buffered.tell() <= max_size_bytes:
            img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
            print(f"Resized to {new_width}x{new_height} ({scale_factor:.1%}), final size: {buffered.tell() / (1024*1024):.2f}MB")
            return img_str
        
        scale_factor -= 0.01  # Reduce by 1% each iteration for very fine control
    
    # Final desperate attempt - go as small as possible
    final_scale = 0.05
    new_width = max(1, int(original_size[0] * final_scale))
    new_height = max(1, int(original_size[1] * final_scale))
    resized_img = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    
    buffered = BytesIO()
    resized_img.save(buffered, format="PNG", optimize=True, compress_level=9)
    img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
    
    final_size_mb = buffered.tell() / (1024*1024)
    print(f"Final compression: {new_width}x{new_height} ({final_scale:.1%}), size: {final_size_mb:.2f}MB")
    
    # If STILL over limit, something is very wrong - but return it anyway
    if buffered.tell() > max_size_bytes:
        print(f"ERROR: Even at 5% scale, image is {final_size_mb:.2f}MB > {max_size_mb}MB")
    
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

# Function to send request with images and text
def request_with_images(texts_or_image_paths, timeout=60, max_tokens=MAX_TOKENS, api_key="", model="claude-sonnet-4-20250514"):
    global total_input_tokens, total_output_tokens
    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        temperature=1.0,
        thinking={
            "type": if_thinking,
            "budget_tokens": BUDGET_TOKENS
        } if if_thinking == "enabled" else None,
        messages=[
            {
                "role": "user",
                "content": make_interleave_content(texts_or_image_paths)
            }
        ]
    )
    input_tokens = response.usage.input_tokens
    output_tokens = response.usage.output_tokens
    total_input_tokens += input_tokens
    total_output_tokens += output_tokens

    final_text = "".join(getattr(block, 'text', '') for block in response.content if block.type == 'text')
    return {"choices": [{"message": {"content": final_text}}]}
    
    
def infer(prompts, max_tokens=MAX_TOKENS, use_vllm=False, **kwargs):
    model = kwargs.get('model')
    base_url = kwargs.get('base_url')  # ignored unless using proxy
    api_key = kwargs.get('api_key')
    model_name = kwargs.get('model_name', None)

    if isinstance(prompts, list):
        prompts = prompts[0]

    try:
        if isinstance(prompts, dict) and 'images' in prompts:
            prompt_text = prompts['prompt']
            images = prompts['images']
            response_tmp = request_with_images([prompt_text, *images], max_tokens=max_tokens, api_key=api_key, model=model)
        else:
            # Text-only prompt
            response_tmp = request(prompts, base_url=base_url, api_key=api_key, model=model, model_name=model_name)

        # Claude's `Message` object has `.content` that's a list of blocks
        if hasattr(response_tmp, "content"):
            response = "".join(getattr(block, "text", "") for block in response_tmp.content)
        elif hasattr(response_tmp, "completion"):  # older Claude format
            response = response_tmp.completion
        else:
            response = str(response_tmp)

    except Exception as e:
        response = f"error: {str(e)}"

    return response


def process_prompt(data, model_components):
    if SETTING in ['standard (10 options)', 'standard (4 options)']:
        prompt, image_order = mmmu_doc_to_text(data)
        images = origin_mmmu_doc_to_visual(data, image_order)
    elif SETTING == 'vision':
        question = construct_prompt(data)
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
):
    input_cost = total_input_tokens * pricing.get("input", 0)
    output_cost = total_output_tokens * pricing.get("output", 0)
    total_cost = input_cost + output_cost
    avg_cost_per_question = total_cost / num_questions
    est_cost_1730 = avg_cost_per_question * 1730
    est_cost_10x = est_cost_1730 * 10

    row = [
        model,
        max_tokens if if_max_tokens else "N/A",
        budget_tokens if if_thinking == "enabled" else "N/A",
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
                "max_tokens",
                "budget_tokens",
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

def run_and_save():
    def save_results_to_file(results, output_path):
        with open(output_path, 'w', encoding='utf-8') as outfile:
            for output, data in results:
                data['response'] = output
                data = {k: v for k, v in data.items() if not k.startswith('image_')}
                data = clean_data_for_json(data)
                json.dump(data, outfile, ensure_ascii=False)
                outfile.write('\n')
    
    dataset = load_dataset('MMMU/MMMU_Pro', SETTING, split='test')
    dataset = [dataset[5]]
    #dataset = dataset.select(range(questions_selected)) if questions_selected > 0 else dataset # select only the first `questions_selected` questions for testing
    model_components = load_model(model_name='Claude', api_key=API_KEY, model=MODEL)
    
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

    csv_summary_path = "token_cost_summary_claude.csv"
    max_tokens = MAX_TOKENS
    budget_tokens= BUDGET_TOKENS
    save_summary_to_csv(
        csv_summary_path,
        MODEL,
        max_tokens,
        budget_tokens,
        len(dataset),
        total_input_tokens,
        total_output_tokens,
        PRICING.get(MODEL, {}),
        accuracy
    )

def main():
    run_and_save()


if __name__ == '__main__':  
    main()