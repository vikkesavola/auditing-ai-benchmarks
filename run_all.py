# Orchestrates chunked, parallel inference runs across all three providers.
# Each provider script is invoked as a subprocess so a crash in one run
# doesn't take down the others.
#
# Usage: python run_all.py

import subprocess
import threading
import time
from datetime import datetime

PROVIDERS = {
    "GPT": {
        "script": "infer/infer_gpt.py",
        "model": "gpt-5",
        "extra_args": ["--batch"],
        "parallel_chunks": 3,  # GPT is slower per chunk; run several concurrently
    },
    "Gemini": {
        "script": "infer/infer_gemini.py",
        "model": "gemini-2.5-flash",
        "extra_args": [],
        "parallel_chunks": 1,
    },
    "Claude": {
        "script": "infer/infer_claude.py",
        "model": "claude-sonnet-4-5-20250929",
        "extra_args": ["--batch"],
        "parallel_chunks": 1,
    },
}

START_RUN_ID = 0
NUM_RUNS = 1
START_AT = 0
CHUNK_SIZE = 350
TOTAL_ITEMS = 1730
STOP_ON_FAILURE = False

status_lock = threading.Lock()
chunk_status = {name: {"completed": 0, "failed": 0, "total": 0} for name in PROVIDERS}


def run_chunk(name, cfg, run_id, chunk_start, chunk_size, chunk_num, num_chunks):
    print(f"[{name}] Starting run {run_id}, chunk {chunk_num}/{num_chunks} "
          f"(items {chunk_start}-{chunk_start + chunk_size - 1})...")
    result = subprocess.run(
        ["python", cfg["script"], cfg["model"], "cot", "standard (4 options)", *cfg["extra_args"],
         "--run-id", str(run_id), "--start-at", str(chunk_start), "--batch-size", str(chunk_size)],
        capture_output=True, text=True,
    )

    with status_lock:
        if result.returncode != 0:
            print(f"[{name}] Run {run_id}, chunk {chunk_num}/{num_chunks} FAILED:\n{result.stdout}\n{result.stderr}")
            chunk_status[name]["failed"] += 1
            return False
        print(f"[{name}] Run {run_id}, chunk {chunk_num}/{num_chunks} completed successfully.")
        chunk_status[name]["completed"] += 1
        return True


def run_provider(name, cfg):
    for run_id in range(START_RUN_ID, START_RUN_ID + NUM_RUNS):
        chunk_starts = list(range(START_AT, TOTAL_ITEMS, CHUNK_SIZE))
        num_chunks = len(chunk_starts)
        with status_lock:
            chunk_status[name]["total"] += num_chunks

        threads = []
        for chunk_num, chunk_start in enumerate(chunk_starts, start=1):
            if STOP_ON_FAILURE and chunk_status[name]["failed"] > 0:
                break
            chunk_size = min(CHUNK_SIZE, TOTAL_ITEMS - chunk_start)

            while len([t for t in threads if t.is_alive()]) >= cfg["parallel_chunks"]:
                time.sleep(1)
            thread = threading.Thread(
                target=run_chunk, args=(name, cfg, run_id, chunk_start, chunk_size, chunk_num, num_chunks)
            )
            thread.start()
            threads.append(thread)

        for thread in threads:
            thread.join()


def print_status():
    timestamp = datetime.now().strftime('%H:%M:%S')
    with status_lock:
        summary = ", ".join(
            f"{name}: {s['completed']}/{s['total']} (failed: {s['failed']})" for name, s in chunk_status.items()
        )
    print(f"\n[{timestamp}] Chunks - {summary}")


def status_monitor():
    while True:
        time.sleep(300)
        print_status()


def main():
    print(f"Starting evaluation at {datetime.now().strftime('%H:%M:%S')}")
    print(f"Running {NUM_RUNS} run(s) starting from run_id {START_RUN_ID}, "
          f"chunk size {CHUNK_SIZE} of {TOTAL_ITEMS} items")

    threading.Thread(target=status_monitor, daemon=True).start()

    provider_threads = [threading.Thread(target=run_provider, args=(name, cfg)) for name, cfg in PROVIDERS.items()]
    for thread in provider_threads:
        thread.start()
    for thread in provider_threads:
        thread.join()

    print_status()
    print("All runs done")


if __name__ == "__main__":
    main()
