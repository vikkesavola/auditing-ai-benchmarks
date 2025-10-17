from openai import OpenAI
import requests
from dotenv import dotenv_values
import os

config = dotenv_values(".env")
API_KEY = config.get("OPENAI_API_KEY")
client = OpenAI(api_key=API_KEY)

# 🔹 paste your batch ID here
BATCH_ID = "batch_68e43159547081908c39e8daa48bd93f"

# 🔹 destination file
out_path = r"C:\Users\vikke\OneDrive\Tiedostot\Yliopisto\special_assignment\AI-benchmarks\output\gpt_batch_output.jsonl"

# get the batch metadata
batch = client.batches.retrieve(BATCH_ID)

# download its actual output file (same as dashboard download)
file_id = batch.output_file_id
url = f"https://api.openai.com/v1/files/{file_id}/content"
headers = {"Authorization": f"Bearer {API_KEY}"}

r = requests.get(url, headers=headers)
r.raise_for_status()

os.makedirs(os.path.dirname(out_path), exist_ok=True)
with open(out_path, "wb") as f:
    f.write(r.content)

print(f"Saved output to:\n{out_path}")
