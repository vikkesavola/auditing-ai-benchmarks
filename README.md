# Inference scripts:
- Usage: python infer/[SCRIPT].py [MODEL] [MODE] [SETTING]
- two modes: chain of thought ('cot') and 'direct'
- three settings: 'standard (4 options)', 'standard (10 options)' and 'vision'
- outputs found in ./output
- speed depends on parallel workers, internet connection etc.

## infer_gpt.py
- models: o3 and o3-pro as well as GPT models such as 4.1
- reasoning effort and image detail can be set
- setting max_output_tokens cuts costs but causes problems with complex tasks (doesn't always get a response)

## infer_gemini.py
- models: gemini-2.5-pro and gemini-2.5-flash for example
- thinking budget can be set

## infer_claude.py
- models: claude-opus-4-20250514 and claude-sonnet-4-20250514 for example
- thinking budget & max tokens can be set

# per-question accuracy
- uses jsonl files in ./output and combines the results
- outputs the results in ./results/per_question_accuracy.csv

# final 10 runs
- run_all.py runs all 3 at the same time
- inference outputs in ./output
- final evaluation using per_question_accuracy.py -> results found in ./results/per_question_accuracy.csv
- how many concurrent workers per AI?
- stop on failure?
- batch mode: first run creates the batch file, later runs use the same inputs -> token caching

# Price estimation
- item-specific: image sizes vary, task complexity varies etc.
- easiest to estimate by running on a smaller set and taking the average tokens used
- batch mode cuts costs ~50 %, but much slower

## OpenAI models
- o3: even low effort achieves ~90 % accuracy on 30 items
- o4-mini: ~83 % accuracy 30 items
- GPT-4.1: ~80 % accuracy 30 items
- high image detail is more accurate and costs less than low detail (more input tokens, less output tokens)
- batch mode works

## Google models
- gemini-2.5-flash model cheaper than pro, ~87 % accuracy 50 items
- 2.5-pro not much better (85-90 %)
- assume paid tier instead of free
- capping thinking_budget at a certain value
- batch mode works, but doesn't output price estimate correctly

## Anthropic models
- infer_claude.py normal mode, infer_claude_batch.py work in progress but supports batch mode

# Notes:
- Claude inference script hasn't been tested (no free plan, $5 minimum)