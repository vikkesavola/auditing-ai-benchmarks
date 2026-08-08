# Shared helpers for the per-provider inference scripts: prompt construction,
# image ordering, dataset loading, and result/cost bookkeeping. Each
# infer_<provider>.py owns only what's actually provider-specific (the API
# call, batch-file format, and pricing table).

import ast
import csv
import json
import os
import re
import sys

import yaml
from datasets import load_dataset
from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate import mmmu_process_results, mmmu_aggregate_results


def load_prompt_config(mode, path="prompts.yaml"):
    with open(path, "r") as file:
        return yaml.safe_load(file)[mode]


def replace_images_tokens(input_string):
    image_order = [int(num) for num in re.findall(r'<image\s+(\d+)>', input_string)]
    input_string = re.sub(r'<image\s+\d+>', '<image>', input_string)
    return input_string, image_order


def parse_options(options):
    option_letters = [chr(ord("A") + i) for i in range(len(options))]
    return "\n".join(f"{letter}. {option}" for letter, option in zip(option_letters, options))


def construct_prompt(doc, prompt_config):
    parsed_options = parse_options(ast.literal_eval(str(doc["options"])))
    return f"{doc['question']}\n{parsed_options}\n{prompt_config['standard']}"


def mmmu_doc_to_text(doc, prompt_config):
    return replace_images_tokens(construct_prompt(doc, prompt_config))


def origin_mmmu_doc_to_visual(doc, image_order):
    return [doc[f'image_{idx}'] for idx in image_order]


def vision_mmmu_doc_to_visual(doc):
    return [doc['image']]


def build_prompt_and_images(data, setting, prompt_config):
    """Resolve a dataset row into (prompt_text, images) for the given setting."""
    if setting in ('standard (10 options)', 'standard (4 options)'):
        prompt, image_order = mmmu_doc_to_text(data, prompt_config)
        images = origin_mmmu_doc_to_visual(data, image_order)
    elif setting == 'vision':
        prompt = construct_prompt(data, prompt_config)
        images = vision_mmmu_doc_to_visual(data)
    else:
        raise ValueError(f"Unknown setting: {setting}")
    return prompt, images


def load_sliced_dataset(setting, start_at=0, batch_size=0):
    dataset = load_dataset('MMMU/MMMU_Pro', setting, split='test')
    if batch_size > 0:
        dataset = dataset.select(range(start_at, start_at + batch_size))
    return dataset


def clean_data_for_json(data):
    return {k: v for k, v in data.items() if not isinstance(v, Image.Image)}


def get_unique_filename(base_path):
    if not os.path.exists(base_path):
        return base_path
    base, ext = os.path.splitext(base_path)
    i = 1
    while os.path.exists(f"{base}({i}){ext}"):
        i += 1
    return f"{base}({i}){ext}"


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


def load_existing_results(output_path):
    results = []
    with open(output_path, 'r', encoding='utf-8') as infile:
        for line in infile:
            data = json.loads(line)
            results.append((data.get('response', ''), data))
    return results


def compute_accuracy_from_outputs(results):
    processed = []
    for response, data in results:
        data['response'] = "" if isinstance(response, dict) and 'error' in response else response
        processed.append(mmmu_process_results(data))
    return mmmu_aggregate_results(processed)


def append_csv_row(filename, header, row):
    file_exists = os.path.isfile(filename)
    with open(filename, 'a', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        if not file_exists:
            writer.writerow(header)
        writer.writerow(row)
