"""Answer the VideoMME multiple-choice questions from M3-Agent memory graphs.

Drives mmagent.retrieve.answer_with_retrieval (the paper's prompting agent:
prompt_generate_action_with_plan -> search -> prompt_answer_with_retrieval_final)
over the memory graphs built by m3_agent/memorization_memory_graphs.py, then
scores each answer by exact option-letter match against the VideoMME gold label.

Use m3_agent/control.py instead when running the local M3-Agent-Control model
under vLLM; both read the same data/annotations/videomme.json.
"""

import argparse
import json
import logging
import os
import re
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import os
import sys

# The scripts also read configs/ by relative path, so they must run from the
# repo root; put it on sys.path too since the repo ships no setup.py.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mmagent.videograph
from mmagent.retrieve import answer_with_retrieval
from mmagent.utils.chat_api import generate_messages, get_response_with_retry
from mmagent.utils.general import load_video_graph

# Graphs pickled by older code reference the top-level module name.
sys.modules["videograph"] = mmagent.videograph

logger = logging.getLogger(__name__)
processing_config = json.load(open("configs/processing_config.json"))
control_model = processing_config.get("control_model", "gpt-4o-2024-11-20")

LETTERS = ["A", "B", "C", "D"]
EXTRACT_PROMPT = """A model was asked the following multiple-choice question about a video and gave a free-form answer. Map that answer onto exactly one option.

Question and options:
{question}

Model answer:
{answer}

Reply with a single letter (A, B, C or D) and nothing else."""

write_lock = threading.Lock()


def extract_letter(final_answer, question):
    """Map a free-form agent answer onto an option letter.

    Tries a cheap regex first and falls back to one model call, which is what
    makes an otherwise well-reasoned but verbose answer scoreable.

    Args:
        final_answer (str): The agent's answer text
        question (str): The rendered question, including the options

    Returns:
        str: One of "A"/"B"/"C"/"D", or "" if it could not be determined
    """
    if not final_answer:
        return ""

    stripped = final_answer.strip()
    # "A", "A.", "(A)", "Answer: B" -- an answer that is already just a choice
    match = re.match(r"^\W*([ABCD])\b", stripped)
    if match:
        return match.group(1)
    # A lone letter anywhere in a one-line answer
    matches = re.findall(r"\b([ABCD])\b", stripped)
    if len(set(matches)) == 1:
        return matches[0]

    try:
        messages = generate_messages([{
            "type": "text",
            "content": EXTRACT_PROMPT.format(question=question, answer=final_answer),
        }])
        response = get_response_with_retry(control_model, messages)[0]
        match = re.search(r"\b([ABCD])\b", response or "")
        return match.group(1) if match else ""
    except Exception as e:
        logger.error(f"Failed to extract an option letter: {e}")
        return ""


def answer_question(video_graph, qa):
    """Run the retrieval agent on one question and score it.

    Args:
        video_graph (VideoGraph): Memory graph for this question's video
        qa (dict): One entry of a qa_list

    Returns:
        dict: The qa entry plus prediction, correctness and the retrieval trace
    """
    result = dict(qa)
    try:
        final_answer, (memories, responses) = answer_with_retrieval(
            video_graph,
            qa["question"],
            topk=processing_config["topk"],
            max_retrieval_steps=processing_config["max_retrieval_steps"],
            route_switch=processing_config["route_switch"],
            multiple_queries=processing_config["multiple_queries"],
            threshold=processing_config["retrieval_threshold"],
            model=control_model,
        )
        result["response"] = final_answer
        result["responses"] = responses
    except Exception as e:
        logger.error(f"Failed to answer {qa['question_id']}: {e}")
        result["response"] = ""
        result["responses"] = []
        result["error"] = str(e)

    result["predicted"] = extract_letter(result["response"], qa["question"])
    result["correct"] = result["predicted"] == qa["answer"]
    return result


def summarize(results):
    """Accuracy overall and split by duration bucket and task type."""
    def accuracy(rows):
        return {"correct": sum(r["correct"] for r in rows), "total": len(rows),
                "accuracy": round(sum(r["correct"] for r in rows) / len(rows), 4) if rows else None}

    by_duration, by_task = defaultdict(list), defaultdict(list)
    for r in results:
        by_duration[r.get("duration", "unknown")].append(r)
        by_task[r.get("task_type", "unknown")].append(r)

    return {
        "overall": accuracy(results),
        "unparsed": sum(1 for r in results if not r["predicted"]),
        "by_duration": {k: accuracy(v) for k, v in sorted(by_duration.items())},
        "by_task_type": {k: accuracy(v) for k, v in sorted(by_task.items())},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_file", type=str, default="data/annotations/videomme.json")
    parser.add_argument("--output", type=str, default="data/results/videomme.jsonl")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--only_video", type=str, default=None,
                        help="restrict to one videoID, for smoke tests")
    args = parser.parse_args()

    datas = json.load(open(args.data_file))
    if args.only_video:
        datas = {args.only_video: datas[args.only_video]}

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # Resume: never re-answer a question already on disk.
    done, previous = set(), []
    if os.path.exists(args.output):
        with open(args.output) as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    previous.append(row)
                    done.add(row["question_id"])
        print(f"resuming, {len(done)} question(s) already answered")

    results = list(previous)
    out = open(args.output, "a")

    for video_id, video in datas.items():
        pending = [qa for qa in video["qa_list"] if qa["question_id"] not in done]
        if not pending:
            continue
        if not os.path.exists(video["mem_path"]):
            print(f"skip {video_id}: no memory graph at {video['mem_path']}")
            continue

        # Loaded once per video; retrieval only reads from it.
        video_graph = load_video_graph(video["mem_path"])
        video_graph.refresh_equivalences()

        with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
            for result in executor.map(lambda qa: answer_question(video_graph, qa), pending):
                with write_lock:
                    out.write(json.dumps(result, ensure_ascii=False) + "\n")
                    out.flush()
                results.append(result)
                mark = "OK " if result["correct"] else "XX "
                print(f"{mark} {video_id} {result['question_id']} "
                      f"pred={result['predicted'] or '?'} gold={result['answer']}", flush=True)

    out.close()

    summary = summarize(results)
    summary_path = args.output.replace(".jsonl", "_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print("\n" + json.dumps(summary, indent=2))
    print(f"wrote {args.output} and {summary_path}")


if __name__ == "__main__":
    main()
