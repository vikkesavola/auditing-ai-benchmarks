# Takes the jsonl files in the output directory and computes the per-question
# accuracy for each question, pooled across all models by default, or broken
# out per model with --per-model.

import os
import json
import pandas as pd
from collections import defaultdict
from evaluate import mmmu_process_results
import argparse


def extract_model_name(filename):
    """Extract model name from filename (everything before first underscore)."""
    return filename.split('_')[0]


def compute_overall_accuracy(input_dir, output_dir):
    """Compute overall per-question accuracy across all models."""
    jsonl_files = sorted(f for f in os.listdir(input_dir) if f.endswith(".jsonl"))
    question_results = defaultdict(list)

    for filename in jsonl_files:
        path = os.path.join(input_dir, filename)
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    data = json.loads(line)
                    processed = mmmu_process_results(data)
                    question_results[processed["id"]].append(processed["if_right"])
                except (json.JSONDecodeError, KeyError) as e:
                    print(f"Error processing line in {filename}: {e}")
                    continue

    rows = []
    for qid, correctness_list in sorted(question_results.items()):
        correct = sum(correctness_list)
        total = len(correctness_list)
        rows.append({"id": qid, "num_runs": total, "correct": correct, "accuracy": round(correct / total, 3)})

    if not rows:
        print("No data found to process")
        return

    output_path = os.path.join(output_dir, "per_question_accuracy.csv")
    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"Wrote overall per-question accuracy to: {output_path}")
    print(f"Processed {len(rows)} questions")


def compute_per_model_accuracy(input_dir, output_dir):
    """Compute per-question accuracy for each model separately, also printing per-file accuracies."""
    jsonl_files = sorted(f for f in os.listdir(input_dir) if f.endswith(".jsonl"))
    model_question_results = defaultdict(lambda: defaultdict(list))
    models_found = set()

    print("\nPer-file accuracies:")
    for filename in jsonl_files:
        model_name = extract_model_name(filename)
        models_found.add(model_name)
        path = os.path.join(input_dir, filename)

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

    print("\nPer-model combined accuracies:")
    for model_name in sorted(models_found):
        question_results = model_question_results[model_name]
        rows = []
        for qid, correctness_list in sorted(question_results.items()):
            correct = sum(correctness_list)
            total = len(correctness_list)
            rows.append({"id": qid, "num_runs": total, "correct": correct, "accuracy": round(correct / total, 3)})

        if not rows:
            print(f"No data found for model: {model_name}")
            continue

        safe_model_name = model_name.replace("/", "-").replace("\\", "-").replace(":", "-")
        output_path = os.path.join(output_dir, f"per_question_accuracy_{safe_model_name}.csv")
        df = pd.DataFrame(rows)
        df.to_csv(output_path, index=False)
        print(f"Wrote per-question accuracy for {model_name} to: {output_path}")
        print(f"  - Processed {len(rows)} questions")
        print(f"  - Average accuracy: {df['accuracy'].mean():.3f}")


def main():
    parser = argparse.ArgumentParser(description='Compute per-question accuracy from MMMU results')
    parser.add_argument('--per-model', action='store_true', help='Break accuracy out per model instead of pooling')
    parser.add_argument('--input-dir', type=str, default='./output', help='Input directory containing jsonl files')
    parser.add_argument('--output-dir', type=str, default='./results', help='Output directory for CSV files')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if not os.path.exists(args.input_dir):
        print(f"Error: Input directory '{args.input_dir}' does not exist")
        return

    jsonl_files = [f for f in os.listdir(args.input_dir) if f.endswith(".jsonl")]
    if not jsonl_files:
        print(f"Error: No .jsonl files found in '{args.input_dir}'")
        return

    print(f"Found {len(jsonl_files)} jsonl files in {args.input_dir}")

    if args.per_model:
        print("\nComputing per-model accuracy...")
        compute_per_model_accuracy(args.input_dir, args.output_dir)
    else:
        print("\nComputing overall accuracy...")
        compute_overall_accuracy(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
