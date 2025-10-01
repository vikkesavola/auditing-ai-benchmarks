import subprocess
import threading
import time
from datetime import datetime

google_model = "gemini-2.5-flash"
openai_model = "gpt-5"
anthropic_model = "claude-sonnet-4-5-20250929"

num_runs = 2  # Number of runs to execute
batch_size = 5
stop_on_failure = False

# Simple status tracking
status_lock = threading.Lock()
run_status = {
    "GPT": 0,
    "Gemini": 0, 
    "Claude": 0
}

def print_status():
    """Print current completion status"""
    with status_lock:
        timestamp = datetime.now().strftime('%H:%M:%S')
        print(f"\n[{timestamp}] Status: GPT {run_status['GPT']}/{num_runs}, Gemini {run_status['Gemini']}/{num_runs}, Claude {run_status['Claude']}/{num_runs}")

def run_gpt():
    for run_id in range(num_runs):
        print(f"[GPT] Starting run {run_id}...")
        result = subprocess.run(
            ["python", "infer/infer_gpt.py", openai_model, "cot", "standard (4 options)", "--batch", "--run-id", str(run_id), "--batch-size", str(batch_size)],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            with status_lock:
                run_status["GPT"] += 1
            print(f"[GPT] Run {run_id} completed successfully.")
        else:
            print(f"[GPT] Run {run_id} failed with return code {result.returncode}.")
            print(result.stdout)
            print(result.stderr)
            if stop_on_failure:
                break

def run_gemini():
    for run_id in range(num_runs):
        print(f"[Gemini] Starting run {run_id}...")
        result = subprocess.run(
            ["python", "infer/infer_gemini.py", google_model, "cot", "standard (4 options)", "--batch", "--run-id", str(run_id), "--batch-size", str(batch_size)],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            with status_lock:
                run_status["Gemini"] += 1
            print(f"[Gemini] Run {run_id} completed successfully.")
        else:
            print(f"[Gemini] Run {run_id} failed with return code {result.returncode}.")
            print(result.stdout)
            print(result.stderr)
            if stop_on_failure:
                break

def run_claude():
    for run_id in range(num_runs):
        print(f"[Claude] Starting run {run_id}...")
        result = subprocess.run(
            ["python", "infer/infer_claude_batch.py", anthropic_model, "cot", "standard (4 options)", "--batch", "--run-id", str(run_id), "--batch-size", str(batch_size)],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            with status_lock:
                run_status["Claude"] += 1
            print(f"[Claude] Run {run_id} completed successfully.")
        else:
            print(f"[Claude] Run {run_id} failed with return code {result.returncode}.")
            print(result.stdout)
            print(result.stderr)
            if stop_on_failure:
                break

def status_monitor():
    """Print status every 5 minutes"""
    while True:
        time.sleep(300)  # 5 minutes
        with status_lock:
            total_completed = sum(run_status.values())
            if total_completed >= num_runs * 3:  # All done
                break
        print_status()

# Create threads
thread_gpt = threading.Thread(target=run_gpt)
thread_gemini = threading.Thread(target=run_gemini)
thread_claude = threading.Thread(target=run_claude)
status_thread = threading.Thread(target=status_monitor, daemon=True)

print(f"Starting evaluation at {datetime.now().strftime('%H:%M:%S')}")

# Start all threads
status_thread.start()
thread_gpt.start()
thread_gemini.start()
thread_claude.start()

# Wait for completion
thread_gpt.join()
thread_gemini.join()
thread_claude.join()

print_status()
print("All runs done")