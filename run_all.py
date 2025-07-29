import subprocess
import threading

google_model = "gemini-2.5-flash"
openai_model = "o3"
anthropic_model = "claude-sonnet-4-20250514"

num_runs = 10  # Number of runs to execute
stop_on_failure = False

def run_gpt():
    for run_id in range(num_runs):
        print(f"[GPT] Starting run {run_id}...")
        result = subprocess.run(
            ["python", "infer/infer_gpt.py", openai_model, "cot", "standard (4 options)", "--batch", f"--run-id {run_id}"],
            capture_output=True,  # capture stdout and stderr
            text=True             # decode bytes to string
        )

        if result.returncode == 0:
            print(f"Run {run_id} completed successfully.")
        else:
            print(f"Run {run_id} failed with return code {result.returncode}.")
            print("Standard output:")
            print(result.stdout)
            print("Error output:")
            print(result.stderr)
            if stop_on_failure: break

def run_gemini():
    for run_id in range(num_runs):
        print(f"[Gemini] Starting run {run_id}...")
        result = subprocess.run(
            ["python", "infer/infer_gemini.py", google_model, "cot", "standard (4 options)", f"--run-id {run_id}"],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            print(f"[Gemini] Run {run_id} completed successfully.")
        else:
            print(f"[Gemini] Run {run_id} failed with return code {result.returncode}.")
            print("Standard output:")
            print(result.stdout)
            print("Error output:")
            print(result.stderr)
            if stop_on_failure: break

def run_claude():
    for run_id in range(num_runs):
        print(f"[Claude] Starting run {run_id}...")
        result = subprocess.run(
            ["python", "infer/infer_claude_batch.py", anthropic_model, "cot", "standard (4 options)", f"--run-id {run_id}"],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            print(f"[Claude] Run {run_id} completed successfully.")
        else:
            print(f"[Claude] Run {run_id} failed with return code {result.returncode}.")
            print("Standard output:")
            print(result.stdout)
            print("Error output:")
            print(result.stderr)
            if stop_on_failure: break

thread_gpt = threading.Thread(target=run_gpt)
thread_gemini = threading.Thread(target=run_gemini)
thread_claude = threading.Thread(target=run_claude)

# Start both simultaneously
thread_gpt.start()
thread_gemini.start()
thread_claude.start()

# Wait for both to finish
thread_gpt.join()
thread_gemini.join()
thread_claude.join()

print("All runs done")