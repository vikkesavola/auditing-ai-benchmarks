# Takes the jsonl files in the output directory and computes the per question accuracy for each question
# Can compute overall accuracy or per-model accuracy based on the PER_MODEL flag

import os
import json
import pandas as pd
from collections import defaultdict
from evaluate import mmmu_process_results
import argparse

# Configuration
INPUT_DIR = "./output"  # where the jsonl files are
OUTPUT_DIR = "./results"  # where to save the CSV files
PER_MODEL = True  # Set to True for per-model analysis, False for overall analysis

def extract_model_name(filename):
    """Extract model name from filename (everything before first underscore)."""
    return filename.split('_')[0]

def compute_overall_accuracy():
    """Compute overall per-question accuracy across all models."""
    question_results = defaultdict(list)
    
    for filename in sorted(os.listdir(INPUT_DIR)):
        if filename.endswith(".jsonl"):
            path = os.path.join(INPUT_DIR, filename)
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        data = json.loads(line)
                        processed = mmmu_process_results(data)
                        question_results[processed["id"]].append(processed["if_right"])
                    except (json.JSONDecodeError, KeyError) as e:
                        print(f"Error processing line in {filename}: {e}")
                        continue
    
    # Compute accuracy per question
    rows = []
    for qid, correctness_list in sorted(question_results.items()):
        if correctness_list:  # Only process if we have data
            correct = sum(correctness_list)
            total = len(correctness_list)
            acc = correct / total
            rows.append({
                "id": qid, 
                "num_runs": total, 
                "correct": correct,
                "accuracy": round(acc, 3)
            })
    
    # Write to CSV
    if rows:
        output_path = os.path.join(OUTPUT_DIR, "per_question_accuracy.csv")
        df = pd.DataFrame(rows)
        df.to_csv(output_path, index=False)
        print(f"Wrote overall per-question accuracy to: {output_path}")
        print(f"Processed {len(rows)} questions")
    else:
        print("No data found to process")

def compute_per_model_accuracy():
    """Compute per-question accuracy for each model separately, also printing per-file accuracies."""
    model_question_results = defaultdict(lambda: defaultdict(list))
    models_found = set()
    
    # --- NEW: print per-file accuracies ---
    print("\nPer-file accuracies:")
    for filename in sorted(os.listdir(INPUT_DIR)):
        if not filename.endswith(".jsonl"):
            continue

        model_name = extract_model_name(filename)
        models_found.add(model_name)
        path = os.path.join(INPUT_DIR, filename)

        file_results = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    data = json.loads(line)
                    processed = mmmu_process_results(data)
                    model_question_results[model_name][processed["id"]].append(processed["if_right"])
                    file_results.append(processed["if_right"])
                except (json.JSONDecodeError, KeyError) as e:
                    print(f"Error processing line in {filename}: {e}")
                    continue

        if file_results:
            file_acc = sum(file_results) / len(file_results)
            print(f"  {filename:<40} | {len(file_results):4d} items | avg acc = {file_acc:.3f}")
        else:
            print(f"  {filename:<40} | no valid items")

    # --- Then compute per-model combined accuracies as before ---
    print("\nPer-model combined accuracies:")
    for model_name in sorted(models_found):
        rows = []
        question_results = model_question_results[model_name]
        
        for qid, correctness_list in sorted(question_results.items()):
            if correctness_list:  # Only process if we have data
                correct = sum(correctness_list)
                total = len(correctness_list)
                acc = correct / total
                rows.append({
                    "id": qid,
                    "num_runs": total,
                    "correct": correct,
                    "accuracy": round(acc, 3)
                })
        
        if rows:
            safe_model_name = model_name.replace("/", "-").replace("\\", "-").replace(":", "-")
            output_path = os.path.join(OUTPUT_DIR, f"per_question_accuracy_{safe_model_name}.csv")
            df = pd.DataFrame(rows)
            df.to_csv(output_path, index=False)
            print(f"Wrote per-question accuracy for {model_name} to: {output_path}")
            print(f"  - Processed {len(rows)} questions")
            print(f"  - Average accuracy: {df['accuracy'].mean():.3f}")
        else:
            print(f"No data found for model: {model_name}")

def main():
    """Main function to run the accuracy computation."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    if not os.path.exists(INPUT_DIR):
        print(f"Error: Input directory '{INPUT_DIR}' does not exist")
        return
    
    jsonl_files = [f for f in os.listdir(INPUT_DIR) if f.endswith(".jsonl")]
    if not jsonl_files:
        print(f"Error: No .jsonl files found in '{INPUT_DIR}'")
        return
    
    print(f"Found {len(jsonl_files)} jsonl files in {INPUT_DIR}")
    
    if PER_MODEL:
        print("\nComputing per-model accuracy...")
        compute_per_model_accuracy()
    else:
        print("\nComputing overall accuracy...")
        compute_overall_accuracy()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Compute per-question accuracy from MMMU results')
    parser.add_argument('--per-model', action='store_true', help='Compute per-model accuracy instead of overall')
    parser.add_argument('--input-dir', type=str, default='./output', help='Input directory containing jsonl files')
    parser.add_argument('--output-dir', type=str, default='./results', help='Output directory for CSV files')
    
    args = parser.parse_args()
    
    if args.input_dir:
        INPUT_DIR = args.input_dir
    if args.output_dir:
        OUTPUT_DIR = args.output_dir
    if args.per_model:
        PER_MODEL = True
    
    main()
