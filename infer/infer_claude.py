# Available models include claude-opus-4-20250514 and claude-sonnet-4-20250514 (opus more intelligent & better at reasoning).
# Usage: python infer/infer_claude.py [MODEL] [MODE] [SETTING]
# Example: python infer/infer_claude.py claude-sonnet-4-20250514 cot "standard (4 options)"

only_first_question = True  # Set to True to only process the first question, for testing purposes

import re
import ast
import os
import json
from dotenv import load_dotenv
from PIL import Image
from tqdm import tqdm
import sys
from openai import OpenAI
import anthropic
import base64
from io import BytesIO
import requests
from concurrent.futures import ThreadPoolExecutor
from datasets import load_dataset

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

def request(prompt, timeout=120, max_tokens=1024, base_url="", api_key="", model="claude-sonnet-4-20250514", model_name=None):
    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}])
    return {"choices": [{"message": {"content": response.content}}]}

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

# Function to send request with images and text
def request_with_images(texts_or_image_paths, timeout=60, max_tokens=300, api_key="", model="claude-sonnet-4-20250514"):
    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        messages=[
            {
                "role": "user",
                "content": make_interleave_content(texts_or_image_paths)
            }
        ]
    )
    return {"choices": [{"message": {"content": response.content}}]}
    

def infer(prompts, max_tokens=4096, use_vllm=False, **kwargs):
    model = kwargs.get('model')
    base_url = kwargs.get('base_url')
    api_key = kwargs.get('api_key')
    model_name = kwargs.get('model_name', None)
    
    if isinstance(prompts, list):
        prompts = prompts[0]
    
    try:
        if isinstance(prompts, dict) and 'images' in prompts:
            prompts, images = prompts['prompt'], prompts['images']
            response_tmp = request_with_images([prompts, *images], max_tokens=max_tokens, api_key=api_key, model=model)

            response = response_tmp["choices"][0]["message"]["content"]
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
        question = construct_prompt(data)
        images = vision_mmmu_doc_to_visual(data)

    else:
        raise ValueError(f"Unknown setting: {SETTING}")

    return infer({"prompt": prompt, "images": images}, max_tokens=4096, **model_components), data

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
    if only_first_question: dataset = [dataset[0]]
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


        return output_path

    temp_files = []
    temp_files.append(process_and_save_part(dataset, SETTING, model_components))



def main():
    run_and_save()


if __name__ == '__main__':  
    main()