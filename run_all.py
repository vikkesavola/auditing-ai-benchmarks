# python run_all.py

import subprocess
import threading
import time
from datetime import datetime

google_model = "gemini-2.5-flash"
openai_model = "gpt-5"
anthropic_model = "claude-sonnet-4-5-20250929"

# Configuration for incremental runs
start_run_id = 9  # Set this to continue from a specific run
num_runs = 1      # Number of runs to execute in this batch
start_at = 0  # Starting index for batch processing
batch_size = 0  # Set to 0 for default batch size
stop_on_failure = False

# Chunking configuration
chunk_size = 350  # Size of each chunk
total_items = 1730  # Total number of items in dataset (change to 1730 for full run)

# Number of parallel GPT processes because GPT tends to be slower
num_parallel_gpt = 3

# Simple status tracking
status_lock = threading.Lock()
run_status = {
    "GPT": 0,
    "Gemini": 0, 
    "Claude": 0
}
chunk_status = {
    "GPT": {"completed": 0, "failed": 0, "total": 0},
    "Gemini": {"completed": 0, "failed": 0, "total": 0},
    "Claude": {"completed": 0, "failed": 0, "total": 0}
}

def print_status():
    """Print current completion status"""
    with status_lock:
        timestamp = datetime.now().strftime('%H:%M:%S')
        gpt_range = f"{start_run_id}-{start_run_id + run_status['GPT'] - 1}" if run_status['GPT'] > 0 else "none"
        gemini_range = f"{start_run_id}-{start_run_id + run_status['Gemini'] - 1}" if run_status['Gemini'] > 0 else "none"
        claude_range = f"{start_run_id}-{start_run_id + run_status['Claude'] - 1}" if run_status['Claude'] > 0 else "none"
        print(f"\n[{timestamp}] Completed runs - GPT: {gpt_range}, Gemini: {gemini_range}, Claude: {claude_range}")
        print(f"  Chunks - GPT: {chunk_status['GPT']['completed']}/{chunk_status['GPT']['total']} (failed: {chunk_status['GPT']['failed']}), "
              f"Gemini: {chunk_status['Gemini']['completed']}/{chunk_status['Gemini']['total']} (failed: {chunk_status['Gemini']['failed']}), "
              f"Claude: {chunk_status['Claude']['completed']}/{chunk_status['Claude']['total']} (failed: {chunk_status['Claude']['failed']})")

def run_gpt_chunk(run_id, chunk_start, actual_chunk_size, chunk_num, num_chunks):
    chunk_end = chunk_start + actual_chunk_size
    print(f"[GPT] Starting run {run_id}, chunk {chunk_num}/{num_chunks} (items {chunk_start}-{chunk_end-1})...")
    result = subprocess.run(
        ["python", "infer/infer_gpt.py", openai_model, "cot", "standard (4 options)", 
         "--batch", "--run-id", str(run_id),"--start-at", str(chunk_start), "--batch-size", str(actual_chunk_size)],
        capture_output=True,
        text=True
    )
    if result.returncode != 0:
        print(f"[GPT] Run {run_id}, chunk {chunk_num}/{num_chunks} FAILED with return code {result.returncode}.")
        print(result.stdout)
        print(result.stderr)
        with status_lock:
            chunk_status["GPT"]["failed"] += 1
        if stop_on_failure:
            return False
        return False
    else:
        print(f"[GPT] Run {run_id}, chunk {chunk_num}/{num_chunks} completed successfully.")
        with status_lock:
            chunk_status["GPT"]["completed"] += 1
        return True

def run_gpt():
    for i in range(num_runs):
        run_id = start_run_id + i
        # Calculate total chunks for this run
        num_chunks = (total_items - start_at + chunk_size - 1) // chunk_size
        with status_lock:
            chunk_status["GPT"]["total"] += num_chunks
        # Process in chunks with parallelization
        chunk_threads = []
        chunk_num = 0
        for chunk_start in range(start_at, total_items, chunk_size):
            chunk_end = min(chunk_start + chunk_size, total_items)
            actual_chunk_size = chunk_end - chunk_start
            chunk_num += 1
            
            # Wait if we already have num_parallel_gpt threads running
            while len([t for t in chunk_threads if t.is_alive()]) >= num_parallel_gpt:
                time.sleep(1)
            
            thread = threading.Thread(target=run_gpt_chunk, args=(run_id, chunk_start, actual_chunk_size, chunk_num, num_chunks))
            thread.start()
            chunk_threads.append(thread)
        
        # Wait for all chunks to complete
        for thread in chunk_threads:
            thread.join()
            
        with status_lock:
            run_status["GPT"] += 1

def run_gemini():
    for i in range(num_runs):
        run_id = start_run_id + i
        # Calculate total chunks for this run
        num_chunks = (total_items - start_at + chunk_size - 1) // chunk_size
        with status_lock:
            chunk_status["Gemini"]["total"] += num_chunks
        # Process in chunks
        for chunk_start in range(start_at, total_items, chunk_size):
            chunk_end = min(chunk_start + chunk_size, total_items)
            actual_chunk_size = chunk_end - chunk_start
            chunk_num = (chunk_start - start_at) // chunk_size + 1
            print(f"[Gemini] Starting run {run_id}, chunk {chunk_num}/{num_chunks} (items {chunk_start}-{chunk_end-1})...")
            result = subprocess.run(
                ["python", "infer/infer_gemini.py", google_model, "cot", "standard (4 options)", 
                 "--run-id", str(run_id), "--start-at", str(chunk_start), "--batch-size", str(actual_chunk_size)],
                capture_output=True,
                text=True
            )
            if result.returncode != 0:
                print(f"[Gemini] Run {run_id}, chunk {chunk_num}/{num_chunks} FAILED with return code {result.returncode}.")
                print(result.stdout)
                print(result.stderr)
                with status_lock:
                    chunk_status["Gemini"]["failed"] += 1
                if stop_on_failure:
                    return
            else:
                print(f"[Gemini] Run {run_id}, chunk {chunk_num}/{num_chunks} completed successfully.")
                with status_lock:
                    chunk_status["Gemini"]["completed"] += 1
        with status_lock:
            run_status["Gemini"] += 1

def run_claude():
    for i in range(num_runs):
        run_id = start_run_id + i
        # Calculate total chunks for this run
        num_chunks = (total_items - start_at + chunk_size - 1) // chunk_size
        with status_lock:
            chunk_status["Claude"]["total"] += num_chunks
        # Process in chunks
        for chunk_start in range(start_at, total_items, chunk_size):
            chunk_end = min(chunk_start + chunk_size, total_items)
            actual_chunk_size = chunk_end - chunk_start
            chunk_num = (chunk_start - start_at) // chunk_size + 1
            print(f"[Claude] Starting run {run_id}, chunk {chunk_num}/{num_chunks} (items {chunk_start}-{chunk_end-1})...")
            result = subprocess.run(
                ["python", "infer/infer_claude_batch.py", anthropic_model, "cot", "standard (4 options)", 
                 "--batch", "--run-id", str(run_id),"--start-at", str(chunk_start), "--batch-size", str(actual_chunk_size)],
                capture_output=True,
                text=True
            )
            if result.returncode != 0:
                print(f"[Claude] Run {run_id}, chunk {chunk_num}/{num_chunks} FAILED with return code {result.returncode}.")
                print(result.stdout)
                print(result.stderr)
                with status_lock:
                    chunk_status["Claude"]["failed"] += 1
                if stop_on_failure:
                    return
            else:
                print(f"[Claude] Run {run_id}, chunk {chunk_num}/{num_chunks} completed successfully.")
                with status_lock:
                    chunk_status["Claude"]["completed"] += 1
        with status_lock:
            run_status["Claude"] += 1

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
# thread_gpt = threading.Thread(target=run_gpt)
# thread_gemini = threading.Thread(target=run_gemini)
thread_claude = threading.Thread(target=run_claude)
status_thread = threading.Thread(target=status_monitor, daemon=True)

print(f"Starting evaluation at {datetime.now().strftime('%H:%M:%S')}")
print(f"Running {num_runs} iterations starting from run_id {start_run_id}")
print(f"Processing in chunks of {chunk_size} items (total: {total_items})")

# Start all threads
status_thread.start()
# thread_gpt.start()
# thread_gemini.start()
thread_claude.start()

# Wait for completion
# thread_gpt.join()
# thread_gemini.join()
thread_claude.join()

print_status()
print(f"Completed runs {start_run_id} through {start_run_id + num_runs - 1}")
print("All runs done")