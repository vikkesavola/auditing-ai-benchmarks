# Scores MMMU-Pro model outputs: parses each response into a multiple-choice
# letter, checks it against the answer key, and prints per-domain accuracy.
# Editing an output file with this script fills in 'parsed_pred' and
# 'if_right' in place; per_question_accuracy.py does not require this to be
# run first.

from collections import defaultdict
import re
import ast
import numpy as np
import os
import json

print_results = False  # set to True to print per-domain accuracy breakdowns


def mmmu_process_results(results):
    pred = results['response']
    if isinstance(pred, dict):
        pred = ''

    index2ans, all_choices = get_multi_choice_info(ast.literal_eval(str(results["options"])))
    parsed_pred = parse_multi_choice_response(pred, all_choices, index2ans)

    results['pred_indexs'] = parsed_pred
    results['parsed_pred'] = parsed_pred
    results['if_right'] = parsed_pred == results["answer"]

    return results


def mmmu_aggregate_results(results):
    evaluation_result = {}
    subset_to_eval_samples = defaultdict(list)
    for result in results:
        subset_to_eval_samples[result["subject"]].append(result)
    for subset, sub_eval_samples in subset_to_eval_samples.items():
        judge_dict, metric_dict = evaluate_mmmu(sub_eval_samples)
        metric_dict.update({"num_example": len(sub_eval_samples)})
        evaluation_result[subset] = metric_dict

    printable_results = {}
    for domain, in_domain_cats in DOMAIN_CAT2SUB_CAT.items():
        in_domain_cat_results = {
            cat_name: evaluation_result[cat_name]
            for cat_name in in_domain_cats
            if cat_name in evaluation_result
        }
        in_domain_ins_acc = calculate_ins_level_acc(in_domain_cat_results)
        in_domain_data_num = sum(cat_results["num_example"] for cat_results in in_domain_cat_results.values())
        printable_results["Overall-" + domain] = {
            "num": int(in_domain_data_num),
            "acc": round(in_domain_ins_acc, 3),
        }
        for cat_name, cat_results in in_domain_cat_results.items():
            printable_results[cat_name] = {
                "num": int(cat_results["num_example"]),
                "acc": round(cat_results["acc"], 3),
            }

    all_ins_acc = calculate_ins_level_acc(evaluation_result)
    printable_results["Overall"] = {
        "num": sum(cat_results["num_example"] for cat_results in evaluation_result.values()),
        "acc": round(all_ins_acc, 3),
    }
    if print_results:
        print(printable_results)
    return printable_results["Overall"]["acc"]


##################
# Helper functions written by official MMMU repo.
##################


def calculate_ins_level_acc(results):
    """Calculate the instruction level accuracy for given Subject results
    https://github.com/MMMU-Benchmark/MMMU/blob/51ce7f3e829c16bb44bc5445782686b4c3508794/eval/eval_utils.py#L246
    """
    acc = 0
    ins_num = 0
    for cat_results in results.values():
        acc += cat_results["acc"] * cat_results["num_example"]
        ins_num += cat_results["num_example"]
    if ins_num == 0:
        return 0
    return acc / ins_num


DOMAIN_CAT2SUB_CAT = {
    "Art and Design": ["Art", "Art_Theory", "Design", "Music"],
    "Business": ["Accounting", "Economics", "Finance", "Manage", "Marketing"],
    "Science": [
        "Biology",
        "Chemistry",
        "Geography",
        "Math",
        "Physics",
    ],
    "Health and Medicine": [
        "Basic_Medical_Science",
        "Clinical_Medicine",
        "Diagnostics_and_Laboratory_Medicine",
        "Pharmacy",
        "Public_Health",
    ],
    "Humanities and Social Science": [
        "History",
        "Literature",
        "Sociology",
        "Psychology",
    ],
    "Tech and Engineering": [
        "Agriculture",
        "Architecture_and_Engineering",
        "Computer_Science",
        "Electronics",
        "Energy_and_Power",
        "Materials",
        "Mechanical_Engineering",
    ],
}


def eval_multi_choice(gold_i, pred_i):
    """
    Evaluate a multiple choice instance.
    https://github.com/MMMU-Benchmark/MMMU/blob/51ce7f3e829c16bb44bc5445782686b4c3508794/eval/eval_utils.py#L175
    """
    if isinstance(gold_i, list):
        return pred_i in gold_i
    return gold_i == pred_i


def evaluate_mmmu(samples):
    """
    Batch evaluation for multiple choice questions.
    https://github.com/MMMU-Benchmark/MMMU/blob/51ce7f3e829c16bb44bc5445782686b4c3508794/eval/eval_utils.py#L219
    """
    if len(samples) == 0:
        return {}, {"acc": 0}

    judge_dict = {}
    pred_correct = 0
    for sample in samples:
        correct = eval_multi_choice(sample["answer"], sample["parsed_pred"])
        judge_dict[sample["id"]] = "Correct" if correct else "Wrong"
        pred_correct += correct

    return judge_dict, {"acc": pred_correct / len(samples)}


def parse_multi_choice_response(response, all_choices, index2ans):
    """
    Parse the prediction from the generated response.
    Return the predicted index, e.g., A, B, C, D.
    """

    # Prioritize "Answer: X" format
    last_answer_pos = response.rfind("Answer:")
    if last_answer_pos != -1:
        answer_str = response[last_answer_pos + len("Answer:"):].strip()
        matching_options = [option for option in all_choices if option in answer_str]
        if len(matching_options) == 1:
            return matching_options[0]

    # Try to extract final answer boxed choice only when clearly marked
    final_boxed = re.search(
        r"(?:final answer\s*(?:is|:)?|answer\s*(?:is|:)?|thus\s*(?:the)? answer\s*(?:is|:)?)"
        r"[^A-J\\$]*\\boxed\{([A-J])\}",
        response,
        re.IGNORECASE
    )
    if final_boxed:
        return final_boxed.group(1).upper()

    # Check for standalone boxed answer at the very end — common in Gemini
    trailing_boxed = re.search(r"\\boxed\{([A-J])\}[^A-J]*$", response.strip(), re.IGNORECASE)
    if trailing_boxed:
        return trailing_boxed.group(1).upper()

    # Also check for math-mode version like $\\boxed{B}$ at the very end
    latex_final = re.search(r"\$\\boxed\{([A-J])\}\$[^A-J]*$", response.strip())
    if latex_final:
        return latex_final.group(1).upper()

    # Try matching simple final answer patterns
    final_match = re.search(r"final answer\s*(?:is|:)?\s*([A-J])\b", response, re.IGNORECASE)
    if final_match:
        return final_match.group(1).upper()

    # Original fallback heuristic logic
    if isinstance(response, str):
        for char in [",", ".", "!", "?", ";", ":", "'"]:
            response = response.strip(char)
        response = " " + response + " "
    else:
        print(response)
        response = ""

    index_ans = True
    ans_with_brack = False
    candidates = []

    for choice in all_choices:  # e.g., (A) (B) (C) (D)
        if f"({choice})" in response:
            candidates.append(choice)
            ans_with_brack = True

    if len(candidates) == 0:
        for choice in all_choices:  # e.g., A B C D
            if f"{choice} " in response:
                candidates.append(choice)

    if len(candidates) == 0:
        for choice in all_choices:  # e.g., A. B. C. D.
            if f"{choice}." in response:
                candidates.append(choice)

    if len(candidates) == 0 and len(response.split()) > 5:
        for index, ans in index2ans.items():
            if ans.lower() in response.lower():
                candidates.append(index)
                index_ans = False

    if len(candidates) == 0:
        return 'UNPARSEABLE'
    elif len(candidates) > 1:
        start_indexes = []
        if index_ans:
            if ans_with_brack:
                for can in candidates:
                    start_indexes.append(response.rfind(f"({can})"))
            else:
                for can in candidates:
                    start_indexes.append(response.rfind(f" {can} "))
        else:
            for can in candidates:
                start_indexes.append(response.lower().rfind(index2ans[can].lower()))
        pred_index = candidates[np.argmax(start_indexes)]
    else:
        pred_index = candidates[0]

    return pred_index


def get_multi_choice_info(options):
    """
    Given the list of options for multiple choice question
    Return the index2ans and all_choices
    https://github.com/MMMU-Benchmark/MMMU/blob/51ce7f3e829c16bb44bc5445782686b4c3508794/eval/data_utils.py#L54
    """

    start_chr = "A"
    all_choices = []
    index2ans = {}
    for i, option in enumerate(options):
        index2ans[chr(ord(start_chr) + i)] = option
        all_choices.append(chr(ord(start_chr) + i))

    return index2ans, all_choices


NUM_QUESTIONS = 1730


def check_files(input_dir):
    """Recompute and print accuracy for every raw run file in input_dir,
    writing the parsed prediction and correctness back into each file."""
    pattern = re.compile(r"(?P<model_name>.+)_(?P<setting>standard|vision)_(?P<method>cot|direct)\.jsonl")
    for file_name in os.listdir(input_dir):
        match = pattern.match(file_name)
        if not match:
            continue

        file_path = os.path.join(input_dir, file_name)
        with open(file_path, 'r', encoding='utf-8') as infile:
            results = [json.loads(line) for line in infile]

        if len(results) < 1:
            print(f"Error: {file_path} has {len(results)} results, expected {NUM_QUESTIONS}")
            continue

        processed_results = [mmmu_process_results(result) for result in results]
        accuracy = sum(r['if_right'] for r in processed_results) / len(processed_results) * 100
        print(f"Model: {match['model_name']:<15} Method: {match['method']:<8} "
              f"Setting: {match['setting']:<8} - Accuracy: {accuracy:>6.2f}%")

        with open(file_path, 'w', encoding='utf-8') as outfile:
            for item in processed_results:
                outfile.write(json.dumps(item) + '\n')

        mmmu_aggregate_results(processed_results)


if __name__ == "__main__":
    check_files("./output")
