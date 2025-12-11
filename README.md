## Models:
- OpenAI: GPT-5
- Google: gemini-2.5-flash
- Anthropic: claude-sonnet-4-5-20250929

# scripts
- run_all.py runs all 3 inference scripts at the same time, splitting the dataset into smaller chunks
- per_question_accuracy.py computes the accuracies per question, taking .jsonl files from ./output and combining the results into ./results/per_question_accuracy.csv
- analyze_results.R Merges per-model accuracy files and filters by difficulty
- filter_mmmu_questions.py filters the dataset to only include questions with exactly 4 answer options
- remove_questions_from_csv automates removing specific items from a scv file by question id
- view_mmmu_questions.py is a UI that shows the items

# Price estimation
- item-specific: image sizes vary, task complexity varies etc.
- batch mode cuts costs ~50 %, but much slower