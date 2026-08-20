# Copyright (2025) Bytedance Ltd. and/or its affiliates

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os
import json
import logging
import argparse
import pickle

import os
import sys

# The scripts also read configs/ by relative path, so they must run from the
# repo root; put it on sys.path too since the repo ships no setup.py.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mmagent.videograph import VideoGraph
from mmagent.utils.video_processing import process_video_clip
from mmagent.utils.general import iter_clips, load_samples, log_failure
from mmagent.face_processing import process_faces
from mmagent.voice_processing import process_voices

logger = logging.getLogger(__name__)
processing_config = json.load(open("configs/processing_config.json"))
memory_config = json.load(open("configs/memory_config.json"))

# The two backends expose the same generate_memories/process_memories signature,
# so switching is a single config flag: "memorization_backend": "gemini" | "qwen".
memorization_backend = processing_config.get("memorization_backend", "gemini")
if memorization_backend == "qwen":
    from mmagent.memory_processing_qwen import process_memories, generate_memories
else:
    from mmagent.memory_processing import process_memories, generate_memories

preprocessing = []

def process_segment(
    video_graph,
    base64_video,
    base64_frames,
    base64_audio,
    clip_id,
    sample,
    clip_path
):
    save_path = sample["intermediate_outputs"]
    
    id2voices = process_voices(
        video_graph,
        base64_audio,
        base64_video,
        save_path=os.path.join(save_path, f"clip_{clip_id}_voices.json"),
        preprocessing=[],
    )

    id2faces = process_faces(
        video_graph,
        base64_frames,
        save_path=os.path.join(save_path, f"clip_{clip_id}_faces.json"),
        preprocessing=[],
    )

    episodic_memories, semantic_memories = generate_memories(
        base64_video,
        base64_frames,
        id2faces,
        id2voices,
        clip_path,
    )

    process_memories(video_graph, episodic_memories, clip_id, type="episodic")
    process_memories(video_graph, semantic_memories, clip_id, type="semantic")

def streaming_process_video(video_graph, sample):
    """Build a memory graph for one video, one clip at a time.

    Clips must be visited in order: the graph is built incrementally and each
    clip's faces/voices are matched against the nodes accumulated so far, so
    out-of-order clips change identity clustering.

    Args:
        video_graph (VideoGraph): Graph object to store video information
        sample (dict): One line of the data file

    Returns:
        None: Updates video_graph in place and pickles it to sample["mem_path"]
    """
    for clip_id, clip_path in iter_clips(sample):
        try:
            base64_video, base64_frames, base64_audio = process_video_clip(clip_path)

            # Process frames for this interval
            if base64_frames:
                process_segment(
                    video_graph,
                    base64_video,
                    base64_frames,
                    base64_audio,
                    clip_id,
                    sample,
                    clip_path
                )
        except Exception as e:
            # Skip the clip but keep the graph: a hole is better than losing the video
            log_failure(f"memory_graph {clip_path}: {e}")

    video_graph.refresh_equivalences()
    os.makedirs(os.path.dirname(sample["mem_path"]), exist_ok=True)
    with open(sample["mem_path"], "wb") as f:
        pickle.dump(video_graph, f)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_file", type=str, default="data/data.jsonl")
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    args = parser.parse_args()

    samples = load_samples(args.data_file, args.num_shards, args.shard_id)
    for i, sample in enumerate(samples):
        if os.path.exists(sample["mem_path"]):
            continue
        logger.info(f"[{i + 1}/{len(samples)}] memory graph for {sample['id']}")
        print(f"[shard {args.shard_id}] [{i + 1}/{len(samples)}] {sample['id']}", flush=True)
        try:
            video_graph = VideoGraph(**memory_config)
            streaming_process_video(video_graph, sample)
        except Exception as e:
            log_failure(f"memory_graph video {sample['id']}: {e}")
