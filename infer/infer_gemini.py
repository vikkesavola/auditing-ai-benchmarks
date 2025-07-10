# Usage: python infer/infer_gemini.py [MODEL] [MODE] [SETTING]
# Example: python infer/infer_gemini.py gemini-2.5-pro cot "standard (4 options)"
# Models: gemini-2.5-pro, gemini-2.5-flash

questions_selected = 30 # set to 0 to use all questions, or set to a positive integer to limit the number of questions processed
calculate_cost = True # whether to calculate cost based on token usage; prints cost summary at the end
THINKING_BUDGET = 3*2048  # Set to 0 to disable thinking, or -1 to turn on dynamic thinking; 2048 is a reasonable default

import re
import ast
import os
import json
import csv
from dotenv import load_dotenv
from PIL import Image
from tqdm import tqdm
import sys
from google import genai
from google.genai import types
import PIL.Image
from concurrent.futures import ThreadPoolExecutor, as_completed
from datasets import load_dataset
from io import BytesIO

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
client = genai.Client(api_key = API_KEY)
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
                item.save(buf, format='PNG')  # Preserve transparency
                image_bytes = buf.getvalue()
                image_part = types.Part.from_bytes(data=image_bytes, mime_type='image/png')
            else:
                item.save(buf, format='JPEG')
                image_bytes = buf.getvalue()
                image_part = types.Part.from_bytes(data=image_bytes, mime_type='image/jpeg')
            contents.append(image_part)
            image_part = types.Part.from_bytes(data=image_bytes, mime_type='image/jpeg')
            contents.append(image_part)
        elif isinstance(item, bytes):
            image_part = types.Part.from_bytes(data=item, mime_type='image/jpeg')
            contents.append(image_part)
        else:
            raise ValueError("Unsupported image type in request_with_images_gemini")

    response = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_budget=THINKING_BUDGET),
            system_instruction="End your response for multiple-choice questions with the text 'Answer: <A/B/C/D>'",
            candidate_count=1,
            temperature=1.0,
        ),
    )

    usage = getattr(response, "usage_metadata", None)
    if usage:
        total_input_tokens += getattr(usage, "prompt_token_count", 0)
        total_output_tokens += getattr(usage, "candidates_token_count", 0)

    return response.text

def process_prompt(data, model):
    if SETTING in ['standard (10 options)', 'standard (4 options)']:
        prompt, image_order = mmmu_doc_to_text(data)
        images = origin_mmmu_doc_to_visual(data, image_order)
    elif SETTING == 'vision':
        prompt = prompt_config['vision']
        images = vision_mmmu_doc_to_visual(data)

    texts_or_image_paths = [prompt] + images
    try:
        response = request_with_images_gemini(texts_or_image_paths, client, model)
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

def save_summary_to_csv(
    filename,
    model,
    thinking_budget,
    num_questions,
    total_input_tokens,
    total_output_tokens,
    accuracy,
):

    model_pricing = PRICING.get(model, {})
    input_price = model_pricing.get("input", 2.5 / 1_000_000) # fallback to 2.5-pro pricing
    output_price = model_pricing.get("output", 15.0 / 1_000_000) # fallback to 2.5-pro pricing

    input_cost = total_input_tokens * input_price
    output_cost = total_output_tokens * output_price

    context_cache_cost = 0.0 # probably no caching

    total_cost = input_cost + output_cost + context_cache_cost

    avg_cost_per_question = total_cost / num_questions
    est_cost_1730 = avg_cost_per_question * 1730
    est_cost_10x = est_cost_1730 * 10

    row = [
        model,
        thinking_budget,
        num_questions,
        total_input_tokens,
        total_output_tokens,
        f"{avg_cost_per_question:.5f}",
        f"{est_cost_1730:.4f}",
        f"{est_cost_10x:.4f}",
        f"{accuracy:.4f}" if accuracy is not None else "N/A"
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
    # select only the first `questions_selected` questions for testing
    dataset = dataset.select(range(questions_selected)) if questions_selected > 0 else dataset
    model = MODEL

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
        accuracy
    )


def main():
    run_and_save()


if __name__ == '__main__':  
    main()
