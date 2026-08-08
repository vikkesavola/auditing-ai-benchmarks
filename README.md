# Finding the questions that stump frontier AI models

A pipeline for running multiple frontier vision-language models over a
multimodal benchmark, scoring them per question, and isolating the items that
every model consistently gets wrong.

The original goal was to build a set of genuinely hard items for a study on
human–AI collaboration. The pipeline worked, but the items it surfaced told a
different story than expected — see [The finding](#the-finding).

## Context

This work comes from a summer research assignment at Aalto University on human–AI
interaction. The broader study set out to measure how much AI assistance helps
people on tasks that current models cannot solve on their own. My role was to
build the item-selection pipeline — the machinery that identifies benchmark
questions frontier models reliably fail, which would then form the task set given
to human participants.

The pipeline delivered its shortlist. Inspecting that shortlist by hand is what
produced the finding below, and what ultimately redirected the study.

## The finding

I ran three frontier models (GPT-5, Gemini 2.5 Flash, and Claude Sonnet 4.5)
ten times each over the 4-option subset of **MMMU-Pro**, then filtered down to
the questions where *all three models* scored at or near zero across all 30
attempts.

The plan was to hand those questions to human participants and measure whether
AI assistance helped on problems that AI alone could not solve. But when I
opened the surfaced items and worked through them by hand, a pattern emerged:
the models were not failing because the questions were hard. They were failing
because **the benchmark's ground-truth answers were wrong.**

Items where a strong, independent panel of models unanimously and repeatedly
disagrees with the answer key turn out to be a decent detector for *mislabeled
data* — not for *difficulty*. That made the set unusable for the intended human
study, which was redirected as a result. But the pipeline points to something
more broadly useful: agreement among strong, independent models is a practical,
low-cost signal for finding mislabeled items in a benchmark — a way to audit
ground-truth quality at scale, rather than trusting an answer key by default.

## Method

1. **Filter the dataset.** MMMU-Pro's `standard (4 options)` split contains
   1,730 items with a varying number of answer options. I kept the 1,202 items
   that have exactly four options so scoring is uniform across questions.
   ([`filter_mmmu_questions.py`](filter_mmmu_questions.py))

2. **Run inference.** Each model answers every item with chain-of-thought
   prompting, repeated for 10 independent runs per model. Runs are chunked and
   parallelized, with batch-API variants for GPT and Claude to cut cost roughly
   in half. ([`run_all.py`](run_all.py), [`infer/`](infer/),
   [`prompts.yaml`](prompts.yaml))

3. **Score per question.** Model outputs are parsed into a single multiple-choice
   letter and checked against the answer key, producing a per-question accuracy
   (correct / 10) for each model.
   ([`per_question_accuracy.py`](per_question_accuracy.py),
   [`evaluate.py`](evaluate.py))

4. **Merge and filter by difficulty.** The three per-model files are merged and
   filtered down to items where every model lands inside a chosen accuracy band
   (e.g. 0–50%), ranked hardest first.
   ([`analyze_results.R`](analyze_results.R))

5. **Inspect the survivors.** A small viewer renders each surviving item —
   question, image, options, and answer key — so they can be checked by hand.
   This is the step where the mislabeling became obvious.
   ([`view_mmmu_questions.py`](view_mmmu_questions.py))

The shortlist of hardest items produced by this run is in
[`Item_list.csv`](Item_list.csv); many sit at 0/30 across all three models.

## Repository layout

| Path | What it is |
|------|------------|
| [`filter_mmmu_questions.py`](filter_mmmu_questions.py) | Filters MMMU-Pro to the 4-option items |
| [`infer/`](infer/) | Per-provider inference scripts (GPT, Gemini, Claude; batch + local variants) |
| [`run_all.py`](run_all.py) | Orchestrates chunked, parallel inference runs across models |
| [`prompts.yaml`](prompts.yaml) | Prompt templates (chain-of-thought / direct) |
| [`evaluate.py`](evaluate.py) | MMMU answer parsing and correctness scoring |
| [`per_question_accuracy.py`](per_question_accuracy.py) | Aggregates run outputs into per-question accuracy |
| [`analyze_results.R`](analyze_results.R) | Merges models and filters items by difficulty band |
| [`view_mmmu_questions.py`](view_mmmu_questions.py) | Viewer for inspecting individual items |
| [`remove_questions_from_csv.py`](remove_questions_from_csv.py) | Utility to drop items by ID |
| `output/` | Raw model responses (one `.jsonl` per run) |
| `results/` | Per-question and merged accuracy tables |
| [`Item_list.csv`](Item_list.csv) | Final shortlist of hardest items |

## Running it

Requires Python 3.10+ and API keys for the providers you want to run.

```bash
pip install -r requirements.txt
cp .env.example .env   # then fill in your API keys
```

```bash
# 1. Build the filtered item set
python filter_mmmu_questions.py "standard (4 options)"

# 2. Run inference across models (edit run_all.py to select models / runs)
python run_all.py

# 3. Score per question
python per_question_accuracy.py --per-model

# 4. Merge and filter by difficulty (R)
Rscript analyze_results.R

# 5. Inspect the hardest survivors
python view_mmmu_questions.py --ids-file ./results/filtered_questions_all_models_0-50_clean.csv
```

The Python inference scripts (`infer/infer_*.py`) can also be called directly;
`run_all.py` documents the exact arguments it passes.

## Models evaluated

| Provider | Model |
|----------|-------|
| OpenAI | `gpt-5` |
| Google | `gemini-2.5-flash` |
| Anthropic | `claude-sonnet-4-5-20250929` |

Local self-hosted inference (Transformers / LMDeploy) is also supported via
[`infer/infer_transformers.py`](infer/infer_transformers.py) and
[`infer/infer_lmdeploy.py`](infer/infer_lmdeploy.py); those dependencies are
optional and commented out in [`requirements.txt`](requirements.txt).

## Data and attribution

Questions come from the **MMMU-Pro** benchmark
([MMMU/MMMU_Pro on Hugging Face](https://huggingface.co/datasets/MMMU/MMMU_Pro)),
loaded at runtime via the `datasets` library. Any MMMU content included in this
repository's `output/` files is retained under MMMU's own license and is present
only to document the runs behind the finding above. If you reuse MMMU data,
follow the dataset's terms rather than this repository's license.

## Acknowledgement

Developed as a summer research assignment at Aalto University (see
[Context](#context)). The item-selection pipeline in this repository is my own
contribution to that project.

## License

Code in this repository is released under the [MIT License](LICENSE). The MMMU
data referenced above is not covered by that license.
