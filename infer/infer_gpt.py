# Works for o3, o3-pro and GPT-models like 4.1
# Usage: python infer/infer_gpt.py [MODEL] [MODE] [SETTING]
# Example: python infer/infer_gpt.py o3 cot "standard (4 options)"

questions_selected = 1 # set to 0 to use all questions, or set to a positive integer to limit the number of questions processed
REASONING_EFFORT = "low"  # can be "low", "medium", or "high" for o3 models; affects output tokens capped by set_max_output_tokens
if_max_output_tokens = False
MAX_OUTPUT_TOKENS = 1024 # maximum output tokens for the model; can be adjusted as needed
IMAGE_DETAIL = "high"  # can be "low" or "high" for image quality in requests
calculate_cost = True # whether to calculate cost based on token usage; prints cost summary at the end
TRUNCATION = "auto"  # or "disabled"; whether to truncate the input text to fit within the model's context window. Disabling causes errors for complex tasks.

import re
import ast
import os
import json
import csv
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

# Pricing per million tokens ($)
PRICING = {
    "o3":       {"input": 2.00 / 1_000_000, "cached_input": 0.50 / 1_000_000, "output": 8.00 / 1_000_000},
    "o3-pro":   {"input": 20.00 / 1_000_000, "output": 80.00 / 1_000_000},
    "o3-mini": {"input": 1.10 / 1_000_000, "cached_input": 0.55 / 1_000_000, "output": 4.40 / 1_000_000},
    "gpt-4.1":   {"input": 2.00 / 1_000_000, "output": 8.00 / 1_000_000},
    "o4-mini": {"input": 1.10 / 1_000_000, "output": 4.40 / 1_000_000},
}

if len(sys.argv) == 4:
    MODEL = sys.argv[1]
    MODE = sys.argv[2]
    SETTING = sys.argv[3]
else:
    print("Usage: python script.py [MODEL] [MODE] [SETTING], default: python infer/infer_gpt.py o3 cot \"standard (4 options)\"")
    MODEL = 'o3'
    MODE = 'standard (4 options)'
    SETTING = 'cot'
    # sys.exit(1)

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

def load_model(model_name="o3", base_url="", api_key="", model="o3"):
    model_components = {}
    model_components['model_name'] = model_name
    model_components['model'] = model
    model_components['base_url'] = base_url
    model_components['api_key'] = api_key
    return model_components

def request(prompt, timeout=120, max_tokens=MAX_OUTPUT_TOKENS, base_url="", api_key="", model="o3", model_name=None):
    client = OpenAI(base_url=base_url, api_key=api_key)
    global total_input_tokens, total_output_tokens

    messages = [
        {"role": "user", "content": prompt}
    ]

    if model.startswith("o3") or model.startswith("o4"):  # use Responses API for o3 and o4 models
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

    else:  # use Chat Completions for GPT-4o and others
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
            if MODEL.startswith("o3") or MODEL.startswith("o4"):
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
            if MODEL.startswith("o3") or MODEL.startswith("o4"):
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

# Function to send request with images and text
def request_with_images(texts_or_images, timeout=60, max_tokens=MAX_OUTPUT_TOKENS, base_url="", api_key="", model="o3"):
    client = OpenAI(base_url=base_url, api_key=api_key)
    global total_input_tokens, total_output_tokens

    input_data = [
        {
            "role": "user",
            "content": make_interleave_content(texts_or_images)
        }
    ]

    if model.startswith("o3") or model.startswith("o4"):  # use Responses API for o3 and o4 models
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
                    "content": "You are ChatGPT, a large language model trained by OpenAI, based on the GPT-4 architecture."
                },
                {
                    "role": "user",
                    "content": make_interleave_content(texts_or_images)
                }
            ],
            "max_tokens": max_tokens
        }

        response = requests.post(f"{base_url}/chat/completions", headers=headers, json=payload, timeout=timeout)
        response.raise_for_status()
        response_json = response.json()

        input_tokens = response_json.get("usage", {}).get("prompt_tokens", 0)
        output_tokens = response_json.get("usage", {}).get("completion_tokens", 0)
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
):
    input_cost = total_input_tokens * pricing.get("input", 0)
    output_cost = total_output_tokens * pricing.get("output", 0)
    total_cost = input_cost + output_cost
    avg_cost_per_question = total_cost / num_questions
    est_cost_1730 = avg_cost_per_question * 1730
    est_cost_10x = est_cost_1730 * 10

    row = [
        model,
        max_output_tokens if if_max_output_tokens else "N/A",
        reasoning_effort if model.startswith("o3") or model.startswith("o4") else "N/A",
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
    dataset = dataset.select(range(questions_selected)) if questions_selected > 0 else dataset # select only the first `questions_selected` questions for testing
    model_components = load_model(model_name='o3', base_url="https://api.openai.com/v1", api_key=API_KEY, model=MODEL)
    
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
        accuracy
    )



def main():
    run_and_save()


if __name__ == '__main__':  
    main()