# Usage: python infer/infer_gemini.py [MODEL] [MODE] [SETTING]
# Example: python infer/infer_gemini.py gemini-2.5-pro cot "standard (4 options)"

only_first_question = True  # Set to True to only process the first question, for testing purposes

import re
import ast
import os
import json
from dotenv import load_dotenv
from PIL import Image
from tqdm import tqdm
import sys
import google.generativeai as genai
import PIL.Image
from concurrent.futures import ThreadPoolExecutor, as_completed
from datasets import load_dataset

safety_settings = [
    {
        "category": "HARM_CATEGORY_DANGEROUS",
        "threshold": "BLOCK_NONE",
    },
    {
        "category": "HARM_CATEGORY_HARASSMENT",
        "threshold": "BLOCK_NONE",
    },
    {
        "category": "HARM_CATEGORY_HATE_SPEECH",
        "threshold": "BLOCK_NONE",
    },
    {
        "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
        "threshold": "BLOCK_NONE",
    },
    {
        "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
        "threshold": "BLOCK_NONE",
    },
]

if len(sys.argv) == 4:
    MODEL = sys.argv[1]
    MODE = sys.argv[2]
    SETTING = sys.argv[3]
else:
    print("Usage: python script.py [MODEL] [MODE] [SETTING], default: python infer_gemini.py gemini-2.5-pro cot \"standard (4 options)\"")
    MODEL = 'gemini-2.5-pro'
    MODE = 'cot'
    SETTING = 'standard (4 options)'
    # sys.exit(1)
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")
WORKERS = 5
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

def load_gemini_model(api_key):
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(f'models/{MODEL}')
    return model

def make_interleave_content(texts_or_image_paths):
    content = []
    for text_or_path in texts_or_image_paths:
        content.append(text_or_path)
    return content

# Function to send request with images and text
def request_with_images_gemini(texts_or_image_paths, model):
    content = make_interleave_content(texts_or_image_paths)
    prompt = content[0]
    image = content[1] if len(content) > 1 else None
    response = model.generate_content(
        [prompt, image],
        generation_config=genai.types.GenerationConfig(
            candidate_count=1,
            temperature=1.0,
        ),
        safety_settings=safety_settings
        )
    # Try accessing response.text and handle the potential ValueError
    response_text = response.text
    return response_text

def process_prompt(data, model):
    if SETTING in ['standard (10 options)', 'standard (4 options)']:
        prompt, image_order = mmmu_doc_to_text(data)
        images = origin_mmmu_doc_to_visual(data, image_order)
    elif SETTING == 'vision':
        prompt = prompt_config['vision']
        images = vision_mmmu_doc_to_visual(data)

    texts_or_image_paths = [prompt] + images
    try:
        response = request_with_images_gemini(texts_or_image_paths, model)
    except Exception as e:
        response = {"error": str(e)}
        print (f"Error occurred: {e}")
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
    model = load_gemini_model(API_KEY)

    def process_and_save_part(part_data, part_name, model):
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
                futures = [executor.submit(process_prompt, data, model) for data in part_data]
                for future in tqdm(futures, desc=f"Processing {part_name}"):
                    result, data = future.result()
                    results.append((result, data))

            save_results_to_file(results, output_path)
        return output_path


    temp_files = []
    temp_files.append(process_and_save_part(dataset, SETTING, model))

def main():
    run_and_save()


if __name__ == '__main__':  
    main()
