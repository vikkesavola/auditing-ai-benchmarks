# Takes the jsonl files in the output directory and computes the per question accuracy for each question
# and reports the results in "./results/per_question_accuracy.csv".
# Does not require the evaluate.py script to be run first.

import os
import json
import pandas as pd
from collections import defaultdict
from evaluate import mmmu_process_results  # assumes evaluate.py is in same folder

INPUT_DIR = "./output"  # where the 10 jsonl files are
OUTPUT_CSV = "./results/per_question_accuracy.csv"

# Accumulate results per question ID
question_results = defaultdict(list)

for filename in sorted(os.listdir(INPUT_DIR)):
    if filename.endswith(".jsonl"):
        path = os.path.join(INPUT_DIR, filename)
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                processed = mmmu_process_results(data)
                question_results[processed["id"]].append(processed["if_right"])

# Compute accuracy per question
rows = []
for qid, correctness_list in sorted(question_results.items()):
    correct = sum(correctness_list)
    total = len(correctness_list)
    acc = correct / total if total > 0 else 0
    rows.append({"id": qid, "num_runs": total, "accuracy": round(acc, 3)})

# Write to CSV
df = pd.DataFrame(rows)
df.to_csv(OUTPUT_CSV, index=False)
print(f"Wrote per-question accuracy to: {OUTPUT_CSV}")