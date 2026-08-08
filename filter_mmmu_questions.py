# Identifies MMMU-Pro questions that do NOT have exactly `target_options`
# answer choices, so they can be dropped from a uniform-scoring subset later
# (see remove_questions_from_csv.py).
#
# Usage: python filter_mmmu_questions.py [SETTING] [--output-dir <path>]
# Example: python filter_mmmu_questions.py "standard (4 options)" --output-dir ./filtered_datasets

import os
import ast
import argparse
from datasets import load_dataset
from collections import Counter


def count_options(options):
    """Count the number of options in a question."""
    try:
        if isinstance(options, str):
            options = ast.literal_eval(options)
        return len(options)
    except (ValueError, SyntaxError):
        return 0


def find_non_matching_questions(dataset, target_count=4):
    """Find questions that do NOT have exactly target_count options."""
    non_matching = []
    stats = Counter()

    for idx, item in enumerate(dataset):
        option_count = count_options(item['options'])
        stats[option_count] += 1

        if option_count != target_count:
            non_matching.append({
                'index': idx,
                'id': item.get('id', f'question_{idx}'),
                'option_count': option_count,
            })

    return non_matching, stats


def print_statistics(stats, total_count, removed_count, target_count):
    """Print filtering statistics."""
    kept_count = total_count - removed_count
    print("\n" + "=" * 60)
    print("FILTERING STATISTICS")
    print("=" * 60)
    print(f"\nOriginal dataset size: {total_count}")
    print(f"Kept (exactly {target_count} options): {kept_count}")
    print(f"Removed (other option counts): {removed_count} ({100 * removed_count / total_count:.2f}%)")

    print("\nDistribution of option counts in original dataset:")
    for option_count in sorted(stats.keys()):
        percentage = 100 * stats[option_count] / total_count
        print(f"  {option_count} options: {stats[option_count]:4d} questions ({percentage:5.2f}%)")
    print("=" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='Find MMMU-Pro questions that do not have exactly N answer options'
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
        help='Directory to save filtering results (default: ./filtered_datasets)'
    )
    parser.add_argument(
        '--target-options',
        type=int,
        default=4,
        help='Target number of options to keep (default: 4)'
    )
    args = parser.parse_args()

    print(f"Loading MMMU-Pro dataset: {args.setting}")
    dataset = load_dataset('MMMU/MMMU_Pro', args.setting, split='test')

    print(f"Finding questions without exactly {args.target_options} options...")
    non_matching, stats = find_non_matching_questions(dataset, args.target_options)

    print_statistics(stats, len(dataset), len(non_matching), args.target_options)

    os.makedirs(args.output_dir, exist_ok=True)

    setting_slug = args.setting.replace(' ', '_').replace('(', '').replace(')', '')
    ids_path = os.path.join(args.output_dir, f"indices_to_remove_{setting_slug}.txt")
    with open(ids_path, 'w', encoding='utf-8') as f:
        for item in non_matching:
            f.write(item['id'] + '\n')
    print(f"Saved {len(non_matching)} question IDs to remove (non-{args.target_options}-option) to: {ids_path}")

    stats_path = os.path.join(args.output_dir, 'filtering_stats.txt')
    with open(stats_path, 'w', encoding='utf-8') as f:
        f.write(f"Dataset: MMMU-Pro - {args.setting}\n")
        f.write(f"Target option count: {args.target_options}\n")
        f.write(f"Original size: {len(dataset)}\n")
        f.write(f"Kept (target option count): {len(dataset) - len(non_matching)}\n")
        f.write(f"Removed (other option counts): {len(non_matching)}\n\n")
        f.write("Option count distribution:\n")
        for option_count in sorted(stats.keys()):
            f.write(f"  {option_count} options: {stats[option_count]} questions\n")
    print(f"Statistics saved to: {stats_path}")


if __name__ == '__main__':
    main()
