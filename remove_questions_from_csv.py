# Usage: python remove_questions_from_csv.py <results_csv> <ids_to_remove_txt> --output <output_csv>

import csv
import argparse

def main():
    parser = argparse.ArgumentParser(description="Remove rows from results CSV whose IDs appear in a text file.")
    parser.add_argument("csv_file", help="Input CSV file path")
    parser.add_argument("ids_file", help="Text file containing IDs to remove (one per line)")
    parser.add_argument("--output", default="filtered_results.csv", help="Output CSV path")
    args = parser.parse_args()

    # Load IDs to remove
    with open(args.ids_file, 'r', encoding='utf-8') as f:
        ids_to_remove = {line.strip() for line in f if line.strip()}

    print(f"Loaded {len(ids_to_remove)} IDs to remove")

    # Read input CSV (semicolon-delimited)
    with open(args.csv_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter=';')
        all_rows = list(reader)
        fieldnames = reader.fieldnames

    rows = [row for row in all_rows if row['id'] not in ids_to_remove]
    print(f"Filtered out {len(all_rows) - len(rows)} rows; remaining: {len(rows)}")

    # Write filtered CSV
    with open(args.output, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=';')
        writer.writeheader()
        writer.writerows(rows)

    print(f"Filtered CSV saved to: {args.output}")

if __name__ == "__main__":
    main()
