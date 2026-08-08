# Interactive viewer for MMMU-Pro questions: renders each question's text,
# options, images, and answer key side by side so a shortlist can be checked
# by hand.
#
# Usage: python view_mmmu_questions.py [--ids-file <path>] [--setting <name>] [--start-idx <n>]
# Example: python view_mmmu_questions.py --ids-file ./results/filtered_questions_all_models_0-50_clean.csv

import argparse
import ast
import csv
import json
import traceback

import matplotlib.pyplot as plt
from datasets import load_dataset
from PIL import Image


def load_question_ids(file_path):
    """Load question IDs from either a CSV or TXT file."""
    if file_path.endswith('.csv'):
        with open(file_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f, delimiter=';')
            return [row['id'] for row in reader]

    with open(file_path, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]


def get_images_from_item(item):
    """Extract images from the dataset item (fields image_1 through image_7)."""
    return [item[f'image_{i}'] for i in range(1, 8) if item.get(f'image_{i}') is not None]


def parse_options(options_raw):
    """Parse options from various formats."""
    if isinstance(options_raw, list):
        return options_raw
    if not isinstance(options_raw, str):
        return [str(options_raw)]

    for parser in (ast.literal_eval, json.loads):
        try:
            parsed = parser(options_raw)
            if isinstance(parsed, list):
                return parsed
        except (ValueError, SyntaxError):
            pass

    return [options_raw]


def display_question(item, idx, total, navigation_state):
    """Display a question with its images."""
    plt.close('all')

    def on_key(event):
        if event.key in ('right', 'enter'):
            navigation_state['action'] = 'next'
            plt.close()
        elif event.key == 'left':
            navigation_state['action'] = 'prev'
            plt.close()
        elif event.key in ('escape', 'q'):
            navigation_state['action'] = 'quit'
            plt.close()

    images = get_images_from_item(item)
    question_text = item.get('question', 'No question text')
    question_id = item.get('id', 'Unknown ID')
    options = parse_options(item.get('options', []))
    answer = item.get('answer', 'N/A')

    fig = plt.figure(figsize=(10, 8))
    try:
        if hasattr(fig.canvas.manager, 'window'):
            fig.canvas.manager.window.wm_geometry("+50+50")
    except Exception as e:
        print(f"Warning: Could not set window position: {e}")

    text_height = 0.35 if images else 1.0
    ax_text = fig.add_axes([0.05, 1 - text_height, 0.9, text_height - 0.05])
    ax_text.axis('off')

    text_content = f"Question {idx + 1}/{total} | ID: {question_id}\n\nQ: {question_text}\n\n"
    if isinstance(options, list) and len(options) <= 10:
        text_content += "Options:\n" + "\n".join(f"  {chr(65 + i)}. {opt}" for i, opt in enumerate(options))
    else:
        text_content += f"ERROR: Invalid options format (got {len(options) if isinstance(options, list) else 'non-list'})"
    text_content += f"\n\nCorrect Answer: {answer}\n\n[→/Enter: Next | ←: Previous | Q/Esc: Quit]"

    ax_text.text(0, 1, text_content, fontsize=10, verticalalignment='top', family='monospace', wrap=True)

    if images:
        cols = min(3, len(images))
        rows = (len(images) + cols - 1) // cols
        img_width = 0.9 / cols
        img_height = (1 - text_height) / rows

        for i, img in enumerate(images):
            row, col = divmod(i, cols)
            left = 0.05 + col * img_width
            bottom = (1 - text_height) - (row + 1) * img_height + 0.05
            ax_img = fig.add_axes([left, bottom, img_width * 0.95, img_height * 0.9])
            if isinstance(img, Image.Image):
                ax_img.imshow(img)
            ax_img.axis('off')
            ax_img.set_title(f'Image {i + 1}', fontsize=10)

    fig.canvas.mpl_connect('key_press_event', on_key)
    print(f"Question {idx + 1}/{total} | ID: {question_id} | {len(images)} image(s)")
    plt.show(block=True)


def main():
    parser = argparse.ArgumentParser(description='Interactive viewer for MMMU-Pro questions with images')
    parser.add_argument('--ids-file', type=str, help='Path to a CSV or TXT file containing question IDs to display')
    parser.add_argument('--setting', type=str, default='standard (4 options)', help='Dataset setting')
    parser.add_argument('--start-idx', type=int, default=0, help='Start from this question index')
    parser.add_argument('--max-questions', type=int, default=None, help='Maximum number of questions to display')
    args = parser.parse_args()

    print(f"Loading MMMU-Pro dataset: {args.setting}")
    dataset = load_dataset('MMMU/MMMU_Pro', args.setting, split='test')

    if args.ids_file:
        print(f"Loading question IDs from: {args.ids_file}")
        question_ids = set(load_question_ids(args.ids_file))
        print(f"Found {len(question_ids)} question IDs")
        questions = [item for item in dataset if item['id'] in question_ids]
        print(f"Matched {len(questions)} questions in dataset")
    else:
        questions = list(dataset)
        print(f"Displaying all {len(questions)} questions")

    start_idx = args.start_idx
    end_idx = len(questions) if args.max_questions is None else min(start_idx + args.max_questions, len(questions))
    questions_to_show = questions[start_idx:end_idx]

    print(f"\nShowing questions {start_idx + 1} to {end_idx} ({len(questions_to_show)} total)")
    print("\nControls:")
    print("  - Press → (Right Arrow) or Enter: Next question")
    print("  - Press ← (Left Arrow): Previous question")
    print("  - Press Q or Esc: Quit viewer")
    print("  - Or press Ctrl+C in terminal to exit")
    print("\n" + "=" * 80)

    current_idx = 0
    navigation_state = {'action': 'next'}

    while 0 <= current_idx < len(questions_to_show):
        try:
            display_question(questions_to_show[current_idx], start_idx + current_idx, len(questions), navigation_state)
        except KeyboardInterrupt:
            print("\n\nExiting viewer...")
            break
        except Exception as e:
            print(f"\nError displaying question: {e}")
            traceback.print_exc()
            navigation_state['action'] = 'next'

        if navigation_state['action'] == 'next':
            current_idx += 1
        elif navigation_state['action'] == 'prev':
            current_idx = max(0, current_idx - 1)
        elif navigation_state['action'] == 'quit':
            print("\n\nExiting viewer...")
            break

        navigation_state['action'] = 'next'  # default if the window was closed without a keypress

    print("\nViewer closed.")


if __name__ == '__main__':
    main()
