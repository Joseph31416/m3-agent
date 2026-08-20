"""Cut the VideoMME mp4s into 30s clips and write the two M3-Agent manifests.

Produces:
  data/clips/<videoID>/{0,1,...}.mp4   the clip files the memorization stages read
  data/data_videomme.jsonl             one line per video, consumed by m3_agent/memorization_*.py
  data/annotations/videomme.json       robot.json-shaped QA file, consumed by both control backends
"""

import argparse
import json
import os
import subprocess

import pandas as pd

# Each clip is handed to the video API whole, and the diarizer is asked for MM:SS
# offsets *within* the clip, so timestamps must restart at zero in every segment.
CLIP_SECONDS = 30
LONG_CLIP_WARN_SECONDS = 45

ANSWER_INSTRUCTION = (
    "Answer with the letter of the correct option only (A, B, C, or D)."
)


def probe_duration(path):
    """Return the duration of a media file in seconds."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return float(out)


def cut_clips(video_path, clip_dir, force=False):
    """Split one video into ~30s clips numbered 0.mp4, 1.mp4, ...

    Uses the segment muxer with a stream copy: one ffmpeg pass for the whole
    video instead of one invocation per segment. Segment boundaries snap to
    keyframes, so clips are 30s give or take a keyframe interval.

    Args:
        video_path (str): Source mp4
        clip_dir (str): Directory to write clips into
        force (bool): Re-cut even if clips already exist

    Returns:
        list: Clip durations in seconds, ordered by clip id
    """
    existing = [f for f in os.listdir(clip_dir)] if os.path.isdir(clip_dir) else []
    if existing and not force:
        return clip_durations(clip_dir)

    os.makedirs(clip_dir, exist_ok=True)
    for f in existing:
        os.remove(os.path.join(clip_dir, f))

    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", video_path,
         "-f", "segment", "-segment_time", str(CLIP_SECONDS),
         "-reset_timestamps", "1",
         "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy",
         os.path.join(clip_dir, "%d.mp4")],
        check=True,
    )
    return clip_durations(clip_dir)


def clip_durations(clip_dir):
    """Durations of every clip in a directory, ordered by clip id."""
    clips = sorted(
        (int(f.split(".")[0]), os.path.join(clip_dir, f))
        for f in os.listdir(clip_dir) if f.endswith(".mp4")
    )
    return [probe_duration(path) for _, path in clips]


def build_question(row):
    """Render one VideoMME row as a self-contained multiple-choice prompt."""
    options = "\n".join(str(opt) for opt in row["options"])
    return f"{row['question']}\n{options}\n\n{ANSWER_INSTRUCTION}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_dir", type=str,
                        default="/home/tzetzun/maplecg_nfs_public/tzetzun/datasets/VideoMME/data2")
    parser.add_argument("--parquet", type=str,
                        default="/home/tzetzun/maplecg_nfs_public/tzetzun/datasets/VideoMME/videomme/test-00000-of-00001.parquet")
    parser.add_argument("--clip_root", type=str, default="data/clips")
    parser.add_argument("--intermediate_root", type=str, default="data/intermediate_outputs")
    parser.add_argument("--mem_root", type=str, default="data/memory_graphs")
    parser.add_argument("--out_jsonl", type=str, default="data/data_videomme.jsonl")
    parser.add_argument("--out_annotations", type=str, default="data/annotations/videomme.json")
    parser.add_argument("--videos", type=str, default=None,
                        help="comma-separated videoIDs to restrict to, for smoke tests")
    parser.add_argument("--no_cut", action="store_true", help="only rebuild the manifests")
    parser.add_argument("--force_cut", action="store_true", help="re-cut videos that already have clips")
    args = parser.parse_args()

    video_ids = sorted(
        f[:-4] for f in os.listdir(args.video_dir) if f.endswith(".mp4")
    )
    df = pd.read_parquet(args.parquet)
    with_questions = set(df["videoID"].unique())

    missing = [v for v in video_ids if v not in with_questions]
    if missing:
        print(f"warning: {len(missing)} videos have no questions in the parquet: {missing}")
    video_ids = [v for v in video_ids if v in with_questions]

    if args.videos:
        wanted = {v.strip() for v in args.videos.split(",") if v.strip()}
        video_ids = [v for v in video_ids if v in wanted]

    manifest, annotations, total_clips = [], {}, 0

    for i, video_id in enumerate(video_ids, 1):
        video_path = os.path.join(args.video_dir, f"{video_id}.mp4")
        clip_dir = os.path.join(args.clip_root, video_id)
        mem_path = os.path.join(args.mem_root, f"{video_id}.pkl")

        if args.no_cut:
            durations = clip_durations(clip_dir) if os.path.isdir(clip_dir) else []
        else:
            durations = cut_clips(video_path, clip_dir, force=args.force_cut)
        total_clips += len(durations)

        long_clips = [(j, d) for j, d in enumerate(durations) if d > LONG_CLIP_WARN_SECONDS]
        if long_clips:
            print(f"  {video_id}: {len(long_clips)} clip(s) over {LONG_CLIP_WARN_SECONDS}s "
                  f"(sparse keyframes), longest {max(d for _, d in long_clips):.0f}s")

        manifest.append({
            "id": video_id,
            "video_path": video_path,
            "clip_path": clip_dir,
            "mem_path": mem_path,
            # The code reads sample["intermediate_outputs"]; the README's
            # "intermediate_path" key is wrong.
            "intermediate_outputs": os.path.join(args.intermediate_root, video_id),
        })

        rows = df[df["videoID"] == video_id]
        first = rows.iloc[0]
        annotations[video_id] = {
            "video_path": video_path,
            "mem_path": mem_path,
            "duration": first["duration"],
            "domain": first["domain"],
            "sub_category": first["sub_category"],
            "qa_list": [
                {
                    "question_id": row["question_id"],
                    "question": build_question(row),
                    "answer": row["answer"],
                    "options": [str(opt) for opt in row["options"]],
                    "task_type": row["task_type"],
                    "duration": row["duration"],
                }
                for _, row in rows.iterrows()
            ],
        }
        print(f"[{i}/{len(video_ids)}] {video_id}: {len(durations)} clips, "
              f"{len(annotations[video_id]['qa_list'])} questions", flush=True)

    os.makedirs(os.path.dirname(args.out_jsonl), exist_ok=True)
    os.makedirs(os.path.dirname(args.out_annotations), exist_ok=True)
    with open(args.out_jsonl, "w") as f:
        for sample in manifest:
            f.write(json.dumps(sample) + "\n")
    with open(args.out_annotations, "w") as f:
        json.dump(annotations, f, indent=2)

    n_questions = sum(len(v["qa_list"]) for v in annotations.values())
    print(f"\n{len(manifest)} videos, {total_clips} clips, {n_questions} questions")
    print(f"wrote {args.out_jsonl} and {args.out_annotations}")


if __name__ == "__main__":
    main()
