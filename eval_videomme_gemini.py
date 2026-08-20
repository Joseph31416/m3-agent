"""Ask Gemini the VideoMME questions for one video and score its answers."""

import os
import re
import time

import pandas as pd
from dotenv import load_dotenv
from google import genai

load_dotenv()

PARQUET_PATH = (
    "/home/tzetzun/maplecg_nfs_public/tzetzun/datasets/VideoMME/videomme/"
    "test-00000-of-00001.parquet"
)
VIDEO_PATH = "/home/tzetzun/maplecg_nfs_public/tzetzun/datasets/VideoMME/data/026dzf-vc5g.mp4"
VIDEO_ID = os.path.basename(VIDEO_PATH).rsplit(".", 1)[0]
MODEL = "gemini-3.7-flash"

df = pd.read_parquet(PARQUET_PATH)
questions = df[df["videoID"] == VIDEO_ID]
print(f"{len(questions)} questions for {VIDEO_ID}")

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

myfile = client.files.upload(file=VIDEO_PATH)
while not myfile.state or myfile.state.name != "ACTIVE":
    print("Processing video...")
    time.sleep(5)
    myfile = client.files.get(name=myfile.name)

n_correct = 0
for _, row in questions.iterrows():
    options = "\n".join(row["options"])
    prompt = (
        f"{row['question']}\n{options}\n\n"
        "Answer with the letter of the correct option only (A, B, C, or D)."
    )

    interaction = client.interactions.create(
        model=MODEL,
        input=[
            {"type": "video", "uri": myfile.uri, "mime_type": myfile.mime_type},
            {"type": "text", "text": prompt},
        ],
    )

    match = re.search(r"\b([ABCD])\b", interaction.output_text)
    predicted = match.group(1) if match else "?"
    correct = predicted == row["answer"]
    n_correct += correct

    print(f"\n--- {row['question_id']} ({row['task_type']}) ---")
    print(row["question"])
    print(f"predicted: {predicted}  gold: {row['answer']}  {'CORRECT' if correct else 'WRONG'}")

print(f"\naccuracy: {n_correct}/{len(questions)}")
