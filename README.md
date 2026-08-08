# Finding the questions that stump frontier AI models

This is the pipeline I built to find MMMU-Pro questions that three frontier
models all get wrong: GPT-5, Gemini 2.5 Flash, and Claude Sonnet 4.5. It runs
each model over the benchmark, scores every question, and picks out the items the
models consistently miss.

The goal was to collect a set of hard items for a study on human-AI
collaboration. The pipeline did that. The catch was that the items it found were
hard for a reason we had not expected (see [The finding](#the-finding)).

## Context

This came out of a summer research assignment at Aalto University on human-AI
interaction. The larger study was trying to measure how much AI assistance
helps people on tasks that the models cannot solve on their own. My
supervisors had set the outline before I joined, and the main decisions were made
together as a team, based on my recommendations and their expertise.

The full project is written up in [the project report](docs/report.pdf),
including the methods and my role in it.

I handled the benchmark selection. I went through the most popular AI benchmarks
and used McGrew's expanded Cattell-Horn-Carroll (CHC) theory of intelligence to
work out which cognitive abilities each one actually tests. MMMU-Pro covered the
broadest range and was hard enough for both models and people, so I recommended
it over the other candidates we looked at (MMLU, GPQA, ARC-AGI-2, Humanity's Last
Exam, AIME 2024).

I built the pipeline itself. Starting from the MMMU-Pro authors' own code, I wrote
the parts that query the three providers, chose the models, and tuned their
parameters against accuracy and cost on small subsets of the benchmark.

And I did the item selection. I ran the full benchmark ten times per model, wrote
the scoring and filtering logic, and then went through the survivors by hand with
my supervisor, narrowing them from 141 down to 67. That last manual pass is where
we found the problem below.

## The finding

I ran the three models ten times each over the 4-option version of MMMU-Pro and
kept the questions where all three scored at or near zero across all 30 attempts.
These were supposed to be the hard items, the ones AI alone could not do, which
we would then hand to human participants.

When I actually opened those items and worked through them, the reason for the
low scores became clear. The models were not getting them wrong because the
questions were hard. They were getting them wrong because the answer key was
wrong. The ground truths that ship with MMMU-Pro could not be trusted.

That ended the original plan, since the "hard" set was really a set of mislabeled
questions, and the study was redirected. It does leave one useful result: when
three strong, independent models all disagree with the answer key on the same
item, that turns out to be a cheap and fairly reliable way to flag a bad label.
The pipeline works as a rough check on a benchmark's ground truth.

## Method

1. **Run inference.** GPT-5, Gemini 2.5 Flash, and Claude Sonnet 4.5 each
   answer every item in MMMU-Pro's `standard (4 options)` split (1,730 items)
   with chain-of-thought prompting, for 10 independent runs per model. Runs
   are chunked and parallelized, with batch-API mode for GPT and Claude to cut
   cost roughly in half. ([`run_all.py`](run_all.py), [`infer/`](infer/),
   [`prompts.yaml`](prompts.yaml))

2. **Score per question.** Model outputs are parsed into a single multiple-choice
   letter and checked against the answer key, giving a per-question accuracy
   (correct out of 10) for each model.
   ([`per_question_accuracy.py`](per_question_accuracy.py),
   [`evaluate.py`](evaluate.py))

3. **Filter and merge.** The three per-model accuracy tables are merged and
   filtered down to items where every model lands inside a chosen accuracy
   band (e.g. 0-50%), then restricted to the 1,202 items that have exactly four
   answer options so scoring stays uniform. This step took the full set down to
   141 candidates.
   ([`analyze_results.R`](analyze_results.R),
   [`filter_mmmu_questions.py`](filter_mmmu_questions.py),
   [`remove_questions_from_csv.py`](remove_questions_from_csv.py))

4. **Inspect the survivors.** A small viewer shows each surviving item (the
   question, its images, the options, and the answer key) so they can be checked
   by hand. That manual pass is what surfaced the mislabeling and narrowed the
   141 candidates to the 67 items in [`item_list.csv`](item_list.csv).
   ([`view_mmmu_questions.py`](view_mmmu_questions.py))

Many of the final 67 items sit at 0 out of 30 correct across all three models.

## Repository layout

| Path | What it is |
|------|------------|
| [`infer/`](infer/) | Per-provider inference scripts (GPT, Gemini, Claude) plus shared helpers in `common.py` |
| [`run_all.py`](run_all.py) | Orchestrates chunked, parallel inference runs across models |
| [`prompts.yaml`](prompts.yaml) | Prompt templates (chain-of-thought / direct) |
| [`evaluate.py`](evaluate.py) | MMMU answer parsing and correctness scoring |
| [`per_question_accuracy.py`](per_question_accuracy.py) | Aggregates run outputs into per-question accuracy |
| [`analyze_results.R`](analyze_results.R) | Merges models and filters items by difficulty band |
| [`filter_mmmu_questions.py`](filter_mmmu_questions.py) | Identifies MMMU-Pro items that don't have exactly 4 options |
| [`remove_questions_from_csv.py`](remove_questions_from_csv.py) | Drops items by ID from a results CSV |
| [`view_mmmu_questions.py`](view_mmmu_questions.py) | Viewer for inspecting individual items |
| `output/` | Raw model responses (one `.jsonl` per run) |
| `results/` | Per-question and merged accuracy tables |
| [`item_list.csv`](item_list.csv) | Final shortlist of hardest items |

## Running it

Requires Python 3.10+ and API keys for the providers you want to run.

```bash
pip install -r requirements.txt
cp .env.example .env   # then fill in your API keys
```

```bash
# 1. Run inference across models (edit run_all.py to select models / runs)
python run_all.py

# 2. Score per question
python per_question_accuracy.py --per-model

# 3. Merge models and filter by difficulty band (R)
Rscript analyze_results.R

# 4. Identify non-4-option items and drop them from the filtered set
python filter_mmmu_questions.py "standard (4 options)"
python remove_questions_from_csv.py results/filtered_questions.csv \
    filtered_datasets/indices_to_remove_standard_4_options.txt \
    --output results/filtered_questions_clean.csv

# 5. Inspect the hardest survivors
python view_mmmu_questions.py --ids-file results/filtered_questions_clean.csv
```

The Python inference scripts (`infer/infer_*.py`) can also be called directly;
`run_all.py` documents the exact arguments it passes.

## Models evaluated

| Provider | Model |
|----------|-------|
| OpenAI | `gpt-5` |
| Google | `gemini-2.5-flash` |
| Anthropic | `claude-sonnet-4-5-20250929` |

## Data and attribution

The questions come from the MMMU-Pro benchmark
([MMMU/MMMU_Pro on Hugging Face](https://huggingface.co/datasets/MMMU/MMMU_Pro)),
loaded at runtime through the `datasets` library. Any MMMU content that ended up
in this repository's `output/` files is kept under MMMU's own license and is only
here to document the runs behind the finding above. If you want to reuse MMMU
data, follow the dataset's terms, not this repository's license.

## Acknowledgement

Done as a summer research assignment at Aalto University; see
[Context](#context) for what I worked on. The decisions were made together with
my supervisors, and the scoring code builds on the MMMU-Pro authors' own
evaluation code.

## License

Code in this repository is released under the [MIT License](LICENSE). The MMMU
data referenced above is not covered by that license.
