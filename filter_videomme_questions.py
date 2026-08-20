"""Show all VideoMME questions for one video, e.g. `026dzf-vc5g.mp4`."""

import sys

import pandas as pd

PARQUET_PATH = (
    "/home/tzetzun/maplecg_nfs_public/tzetzun/datasets/VideoMME/videomme/"
    "test-00000-of-00001.parquet"
)

video_file = sys.argv[1] if len(sys.argv) > 1 else "026dzf-vc5g.mp4"
video_id = video_file.rsplit(".", 1)[0]  # strip the .mp4 extension

df = pd.read_parquet(PARQUET_PATH)
subset = df[df["videoID"] == video_id]

if subset.empty:
    print(f"No questions found for videoID {video_id!r}")
    sys.exit(1)

first = subset.iloc[0]
print(f"videoID:      {video_id}")
print(f"video_id:     {first['video_id']}")
print(f"duration:     {first['duration']}")
print(f"domain:       {first['domain']} / {first['sub_category']}")
print(f"url:          {first['url']}")
print(f"questions:    {len(subset)}")

for _, row in subset.iterrows():
    print(f"\n--- {row['question_id']} ({row['task_type']}) ---")
    print(row["question"])
    for opt in row["options"]:
        print(f"  {opt}")
    print(f"answer: {row['answer']}")
