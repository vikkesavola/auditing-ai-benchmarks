# Usage: python filter_mmmu_questions.py [SETTING] [--output-dir <path>]
# Example: python filter_mmmu_questions.py "standard (4 options)" --output-dir ./filtered_datasets
# This script filters the MMMU-Pro dataset to only include questions with exactly 4 answer options.

import os
import json
import ast
import argparse
from datasets import load_dataset, Dataset
from collections import Counter
import csv

def count_options(options):
    """Count the number of options in a question"""
    try:
        # Handle both string representation and actual lists
        if isinstance(options, str):
            options = ast.literal_eval(options)
        return len(options)
    except:
        return 0

def filter_dataset_by_option_count(dataset, target_count=4):
    """Find questions that DON'T have exactly target_count options"""
    non_matching = []
    stats = Counter()
    
    for idx, item in enumerate(dataset):
        option_count = count_options(item['options'])
        stats[option_count] += 1
        
        if option_count != target_count:
            non_matching.append({
                'index': idx,
                'id': item.get('id', f'question_{idx}'),
                'question': item.get('question', '')[:100],  # First 100 chars
                'option_count': option_count,
                'options': item.get('options', [])
            })
    
    return non_matching, stats

def save_filtered_dataset(filtered_data, output_path):
    """Save filtered dataset to JSONL format"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in filtered_data:
            # Remove image data to save space (optional)
            item_clean = {k: v for k, v in item.items() if not k.startswith('image_')}
            json.dump(item_clean, f, ensure_ascii=False)
            f.write('\n')

def print_statistics(stats, total_count, filtered_count, target_count):
    """Print filtering statistics"""
    print("\n" + "="*60)
    print("FILTERING STATISTICS")
    print("="*60)
    print(f"\nOriginal dataset size: {total_count}")
    print(f"Filtered dataset size (with {target_count} options): {filtered_count}")
    print(f"Removed: {total_count - filtered_count} questions ({100*(total_count - filtered_count)/total_count:.2f}%)")
    
    print("\nDistribution of option counts in original dataset:")
    for option_count in sorted(stats.keys()):
        percentage = 100 * stats[option_count] / total_count
        print(f"  {option_count} options: {stats[option_count]:4d} questions ({percentage:5.2f}%)")
    print("="*60 + "\n")

def main():
    parser = argparse.ArgumentParser(
        description='Filter MMMU-Pro dataset to only include questions with exactly 4 answer options'
    )
    parser.add_argument(
        'setting', 
        nargs='?', 
        default='standard (4 options)',
        help='Dataset setting to filter (default: "standard (4 options)")'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='./filtered_datasets',
        help='Directory to save filtered dataset (default: ./filtered_datasets)'
    )
    parser.add_argument(
        '--target-options',
        type=int,
        default=4,
        help='Target number of options to filter for (default: 4)'
    )
    parser.add_argument(
        '--save-format',
        choices=['jsonl', 'dataset'],
        default='jsonl',
        help='Output format: jsonl or HuggingFace dataset (default: jsonl)'
    )
    
    args = parser.parse_args()
    
    print(f"Loading MMMU-Pro dataset: {args.setting}")
    dataset = load_dataset('MMMU/MMMU_Pro', args.setting, split='test')
    
    print(f"Filtering for questions with exactly {args.target_options} options...")
    filtered_data, stats = filter_dataset_by_option_count(dataset, args.target_options)
    
    # Print statistics
    print_statistics(stats, len(dataset), len(filtered_data), args.target_options)
    
    # Save list of IDs for questions that do NOT have the target number of options
    output_filename = f"indices_to_remove_{args.setting.replace(' ', '_').replace('(', '').replace(')', '')}.txt"
    output_path = os.path.join(args.output_dir, output_filename)

    os.makedirs(args.output_dir, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in filtered_data:
            qid = item.get('id', f'question_{item.get("index", "")}')
            f.write(qid + '\n')

    print(f"Saved {len(filtered_data)} question IDs (non-{args.target_options}-option) to: {output_path}")

    
    # Save statistics to text file
    stats_path = os.path.join(args.output_dir, 'filtering_stats.txt')
    with open(stats_path, 'w', encoding='utf-8') as f:
        f.write(f"Dataset: MMMU-Pro - {args.setting}\n")
        f.write(f"Target option count: {args.target_options}\n")
        f.write(f"Original size: {len(dataset)}\n")
        f.write(f"Filtered size: {len(filtered_data)}\n")
        f.write(f"Removed: {len(dataset) - len(filtered_data)}\n\n")
        f.write("Option count distribution:\n")
        for option_count in sorted(stats.keys()):
            f.write(f"  {option_count} options: {stats[option_count]} questions\n")
    
    print(f"Statistics saved to: {stats_path}")

if __name__ == '__main__':
    main()