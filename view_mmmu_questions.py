# Usage: python view_mmmu_questions.py [--ids-file <path>] [--setting <n>] [--start-idx <n>]
# Example: python view_mmmu_questions.py --ids-file filtered_questions_all_models_0-50_clean.csv
# Example: python view_mmmu_questions.py --ids-file ./filtered_datasets/indices_to_remove_standard_4_options.txt

import os
import argparse
from datasets import load_dataset
import matplotlib.pyplot as plt
from PIL import Image
import io
import csv
import ast
import json

def load_question_ids(file_path):
    """Load question IDs from either a CSV or TXT file"""
    question_ids = []
    
    if file_path.endswith('.csv'):
        with open(file_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f, delimiter=';')
            for row in reader:
                question_ids.append(row['id'])
    else:  # Assume .txt file
        with open(file_path, 'r', encoding='utf-8') as f:
            question_ids = [line.strip() for line in f if line.strip()]
    
    return question_ids

def get_image_from_item(item):
    """Extract images from the dataset item"""
    images = []
    
    # Check all possible image fields (image_1 through image_7)
    for i in range(1, 8):
        img_key = f'image_{i}'
        if img_key in item and item[img_key] is not None:
            images.append(item[img_key])
    
    return images

def parse_options(options_raw):
    """Parse options from various formats"""
    if isinstance(options_raw, list):
        return options_raw
    elif isinstance(options_raw, str):
        # Try ast.literal_eval first
        try:
            parsed = ast.literal_eval(options_raw)
            if isinstance(parsed, list):
                return parsed
        except:
            pass
        
        # Try JSON
        try:
            parsed = json.loads(options_raw)
            if isinstance(parsed, list):
                return parsed
        except:
            pass
        
        # If it's a single string, return as single-item list
        return [options_raw]
    else:
        return [str(options_raw)]

def display_question(item, idx, total, navigation_state):
    """Display a question with its images"""
    plt.close('all')
    
    def on_key(event):
        """Handle keyboard events"""
        if event.key == 'right' or event.key == 'enter':
            navigation_state['action'] = 'next'
            plt.close()
        elif event.key == 'left':
            navigation_state['action'] = 'prev'
            plt.close()
        elif event.key == 'escape' or event.key == 'q':
            navigation_state['action'] = 'quit'
            plt.close()
    
    images = get_image_from_item(item)
    num_images = len(images)
    
    # Get question data
    question_text = item.get('question', 'No question text')
    question_id = item.get('id', 'Unknown ID')
    options_raw = item.get('options', [])
    answer = item.get('answer', 'N/A')
    
    # Parse options properly
    options = parse_options(options_raw)
    
    # Create figure with text area at top, images below
    fig = plt.figure(figsize=(10, 8))
    
    try:
        if hasattr(fig.canvas.manager, 'window'):
            fig.canvas.manager.window.wm_geometry("+50+50")
    except Exception as e:
        print(f"Warning: Could not set window position: {e}")
    

    # Calculate layout
    text_height = 0.35  # 35% for text
    if num_images == 0:
        text_height = 1.0
    
    # Text area at top
    ax_text = fig.add_axes([0.05, 1-text_height, 0.9, text_height-0.05])
    ax_text.axis('off')
    
    # Format text content
    text_content = f"Question {idx+1}/{total} | ID: {question_id}\n\n"
    text_content += f"Q: {question_text}\n\n"
    
    if isinstance(options, list) and len(options) <= 10:
        text_content += "Options:\n"
        for i, opt in enumerate(options):
            text_content += f"  {chr(65+i)}. {opt}\n"
    else:
        text_content += f"ERROR: Invalid options format (got {len(options) if isinstance(options, list) else 'non-list'})\n"
    
    text_content += f"\nCorrect Answer: {answer}\n"
    text_content += "\n[→/Enter: Next | ←: Previous | Q/Esc: Quit]"
    
    ax_text.text(0, 1, text_content, fontsize=10, verticalalignment='top', 
                 family='monospace', wrap=True)
    
    # Images area at bottom
    if num_images > 0:
        cols = min(3, num_images)
        rows = (num_images + cols - 1) // cols
        
        # Calculate image area dimensions
        img_width = 0.9 / cols
        img_height = (1 - text_height) / rows
        
        for i, img in enumerate(images):
            row = i // cols
            col = i % cols
            
            left = 0.05 + col * img_width
            bottom = (1 - text_height) - (row + 1) * img_height + 0.05
            
            ax_img = fig.add_axes([left, bottom, img_width * 0.95, img_height * 0.9])
            
            if isinstance(img, Image.Image):
                ax_img.imshow(img)
            ax_img.axis('off')
            ax_img.set_title(f'Image {i+1}', fontsize=10)
    
    fig.canvas.mpl_connect('key_press_event', on_key)
    
    # Print to console
    print(f"\n{'='*80}")
    print(f"Question {idx+1}/{total} | ID: {question_id}")
    print(f"{'='*80}")
    print(f"\nQuestion: {question_text}")
    print(f"\nOptions:")
    if isinstance(options, list) and len(options) <= 10:
        for i, opt in enumerate(options):
            print(f"  {chr(65+i)}. {opt}")
    else:
        print(f"  ERROR: Got {len(options) if isinstance(options, list) else 'non-list'} options")
        print(f"  Raw: {repr(options_raw)[:200]}")
    print(f"\nCorrect Answer: {answer}")
    print(f"Number of images: {num_images}")
    print(f"\n{'='*80}")
    
    plt.show(block=True)

def main():
    parser = argparse.ArgumentParser(
        description='Interactive viewer for MMMU-Pro questions with images'
    )
    parser.add_argument(
        '--ids-file',
        type=str,
        help='Path to CSV or TXT file containing question IDs to display'
    )
    parser.add_argument(
        '--setting',
        type=str,
        default='standard (4 options)',
        help='Dataset setting (default: "standard (4 options)")'
    )
    parser.add_argument(
        '--start-idx',
        type=int,
        default=0,
        help='Start from this question index (default: 0)'
    )
    parser.add_argument(
        '--max-questions',
        type=int,
        default=None,
        help='Maximum number of questions to display (default: all)'
    )
    
    args = parser.parse_args()
    
    # Load dataset
    print(f"Loading MMMU-Pro dataset: {args.setting}")
    dataset = load_dataset('MMMU/MMMU_Pro', args.setting, split='test')
    
    # Filter by IDs if provided
    if args.ids_file:
        print(f"Loading question IDs from: {args.ids_file}")
        question_ids = load_question_ids(args.ids_file)
        print(f"Found {len(question_ids)} question IDs")
        
        # Filter dataset to only include specified IDs
        filtered_dataset = [item for item in dataset if item['id'] in question_ids]
        print(f"Matched {len(filtered_dataset)} questions in dataset")
    else:
        filtered_dataset = list(dataset)
        print(f"Displaying all {len(filtered_dataset)} questions")
    
    # Apply start index and max questions
    start_idx = args.start_idx
    end_idx = len(filtered_dataset)
    
    if args.max_questions:
        end_idx = min(start_idx + args.max_questions, end_idx)
    
    questions_to_show = filtered_dataset[start_idx:end_idx]
    
    print(f"\nShowing questions {start_idx+1} to {end_idx} ({len(questions_to_show)} total)")
    print("\nControls:")
    print("  - Press → (Right Arrow) or Enter: Next question")
    print("  - Press ← (Left Arrow): Previous question")
    print("  - Press Q or Esc: Quit viewer")
    print("  - Or press Ctrl+C in terminal to exit")
    print("\n" + "="*80)
    
    # Display questions with navigation
    current_idx = 0
    navigation_state = {'action': 'next'}
    
    while 0 <= current_idx < len(questions_to_show):
        try:
            item = questions_to_show[current_idx]
            actual_idx = start_idx + current_idx
            
            display_question(item, actual_idx, len(filtered_dataset), navigation_state)
            
            # Handle navigation
            if navigation_state['action'] == 'next':
                current_idx += 1
            elif navigation_state['action'] == 'prev':
                current_idx = max(0, current_idx - 1)
            elif navigation_state['action'] == 'quit':
                print("\n\nExiting viewer...")
                break
            
            navigation_state['action'] = 'next'  # Reset to default
            
        except KeyboardInterrupt:
            print("\n\nExiting viewer...")
            break
        except Exception as e:
            print(f"\nError displaying question: {e}")
            import traceback
            traceback.print_exc()
            response = input("Continue to next question? (y/n): ")
            if response.lower() != 'y':
                break
            current_idx += 1
    
    print("\nViewer closed.")

if __name__ == '__main__':
    main()