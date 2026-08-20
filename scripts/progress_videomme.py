"""Read-only status of the VideoMME M3-Agent run: clips, intermediates, graphs, answers."""

import argparse
import glob
import json
import os


def load_answers(results_path, annotations):
    """Count answered and correct questions per videoID.

    Result rows key off question_id (VideoMME's numeric "007-1" form), so the
    annotations are used to map each question back to its video.

    Args:
        results_path (str): Path to the control jsonl
        annotations (dict): Parsed data/annotations/videomme.json

    Returns:
        tuple: (answered per video, correct per video)
    """
    qid_to_video = {
        qa["question_id"]: video_id
        for video_id, video in annotations.items()
        for qa in video["qa_list"]
    }

    answered, correct = {}, {}
    if not os.path.exists(results_path):
        return answered, correct

    with open(results_path) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            video_id = qid_to_video.get(row["question_id"], "?")
            answered[video_id] = answered.get(video_id, 0) + 1
            correct[video_id] = correct.get(video_id, 0) + bool(row.get("correct"))
    return answered, correct


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_file", type=str, default="data/data_videomme.jsonl")
    parser.add_argument("--annotations", type=str, default="data/annotations/videomme.json")
    parser.add_argument("--results", type=str, default="data/results/videomme.jsonl")
    args = parser.parse_args()

    with open(args.data_file) as f:
        samples = [json.loads(line) for line in f if line.strip()]

    annotations = json.load(open(args.annotations)) if os.path.exists(args.annotations) else {}
    answered, correct = load_answers(args.results, annotations)

    header = f"{'video':<16}{'clips':>7}{'faces':>7}{'voices':>8}{'mem':>6}{'answered':>10}{'correct':>9}"
    print(header)
    print("-" * len(header))

    n_clips = n_faces = n_voices = n_mem = n_answered = n_correct = n_questions = 0

    for sample in samples:
        video_id = sample["id"]
        clips = len(glob.glob(os.path.join(sample["clip_path"], "*.mp4")))
        faces = len(glob.glob(os.path.join(sample["intermediate_outputs"], "clip_*_faces.json")))
        voices = len(glob.glob(os.path.join(sample["intermediate_outputs"], "clip_*_voices.json")))
        mem = os.path.exists(sample["mem_path"])
        total_q = len(annotations.get(video_id, {}).get("qa_list", []))
        done_q = answered.get(video_id, 0)
        right_q = correct.get(video_id, 0)

        n_clips += clips
        n_faces += faces
        n_voices += voices
        n_mem += mem
        n_answered += done_q
        n_correct += right_q
        n_questions += total_q

        print(f"{video_id:<16}{clips:>7}{faces:>7}{voices:>8}{'yes' if mem else '-':>6}"
              f"{f'{done_q}/{total_q}':>10}{f'{right_q}/{done_q}' if done_q else '-':>9}")

    mem_col = f"{n_mem}/{len(samples)}"
    answered_col = f"{n_answered}/{n_questions}"
    correct_col = f"{n_correct}/{n_answered}" if n_answered else "-"

    print("-" * len(header))
    print(f"{'TOTAL':<16}{n_clips:>7}{n_faces:>7}{n_voices:>8}{mem_col:>6}"
          f"{answered_col:>10}{correct_col:>9}")

    if n_answered:
        print(f"\naccuracy so far: {n_correct / n_answered:.1%}")


if __name__ == "__main__":
    main()
