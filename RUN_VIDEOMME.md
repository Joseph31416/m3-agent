# Running M3-Agent end-to-end on VideoMME

Runbook for the mp4s in `/home/tzetzun/maplecg_nfs_public/tzetzun/datasets/VideoMME/data2`,
scored against their multiple-choice questions in `videomme/test-00000-of-00001.parquet`.
(That path is the default in `scripts/prepare_videomme.py`; override with `--video_dir`.)

Backends are configured in `configs/processing_config.json`. Current setup:
**M3-Agent-Memorization** (local) writes memories, **Gemini** does ASR/diarization,
**GPT** runs the control agent, and **OpenAI embeddings** index the memory graph.
See [Backend switches](#backend-switches) for every knob.

## Prerequisites

```bash
cd /home/tzetzun/m3-agent
conda activate m3-agent
mkdir -p logs data/results
```

`.env` must hold `GEMINI_API_KEY` and `OPENAI_API_KEY`. Model routing lives in
`configs/api_config.json` (`gemini-1.5-pro-002` → `gemini-3.7-flash`, `gpt-4o-2024-11-20` → `gpt-5.5`).

All commands must run from the repo root — the code reads `configs/*.json` by relative path.

## The five stages

### 1. Cut clips and build the manifests

```bash
python scripts/prepare_videomme.py
```

Cuts every video into ~30s clips (`data/clips/<videoID>/{0,1,...}.mp4`, one ffmpeg pass per video,
stream copy) and writes `data/data_videomme.jsonl` + `data/annotations/videomme.json`.
Adds ~5 GB — check `df -h /` first, the root filesystem runs hot.

Any clip longer than 45s is printed: the segment muxer cuts on keyframes, so a video with sparse
keyframes produces oversized clips. Re-encode those with
`-c:v libx264 -force_key_frames "expr:gte(t,n_forced*30)"` if it matters.

### 2. Intermediate outputs — faces and voices

```bash
seq 0 7 | xargs -P 8 -I {} \
  python m3_agent/memorization_intermediate_outputs.py \
      --data_file data/data_videomme.jsonl --num_shards 8 --shard_id {} \
      2>&1 | tee -a logs/intermediate.log
```

Per clip: insightface detects and clusters faces (CPU), and Gemini transcribes + diarizes the audio
before ERes2NetV2 embeds each speaker turn (GPU). Writes
`data/intermediate_outputs/<videoID>/clip_<i>_{faces,voices}.json`.

### 3. Memory graphs

```bash
seq 0 7 | xargs -P 8 -I {} \
  python m3_agent/memorization_memory_graphs.py \
      --data_file data/data_videomme.jsonl --num_shards 8 --shard_id {} \
      2>&1 | tee -a logs/memory_graphs.log
```

Re-reads stage 2's JSONs, turns faces/voices into graph nodes, asks Gemini for episodic + semantic
memories per clip, embeds them, and resolves `Equivalence: <face_x>, <voice_y>` lines into
characters. Writes `data/memory_graphs/<videoID>.pkl`.

### 4. Inspect a graph (optional)

```bash
python visualization.py --mem_path data/memory_graphs/1tidNDIpKSY.pkl --clip_id 0
```

### 5. Control — answer and score

```bash
python m3_agent/control_videomme.py --num_workers 8
```

Runs the retrieval agent per question and scores by option letter. Writes
`data/results/videomme.jsonl` (with the full retrieval trace) and
`data/results/videomme_summary.json` (accuracy overall, by duration bucket, by task type).

## Tracking progress

```bash
watch -n 60 python scripts/progress_videomme.py
```

```
video             clips  faces  voices   mem  answered  correct
1tidNDIpKSY           2      2       2   yes       3/3      3/3
```

Recoverable per-clip failures are appended to `logs/memorization_failed.log`; nothing is silently
dropped. Every stage is idempotent — rerun the same command after a crash and it resumes
(clip JSON exists → skip clip; `mem_path` exists → skip video; `question_id` in results → skip).

Note that a voices count below the faces count is normal: clips with no speech ≥2s write `[]`.

## What each stage maps to in the code

| Stage | Driver | Work happens in | Artifacts |
|---|---|---|---|
| Cut clips | `scripts/prepare_videomme.py` | ffmpeg segment muxer | `data/clips/<videoID>/*.mp4` |
| Manifests | `scripts/prepare_videomme.py` | pandas over the parquet | `data/data_videomme.jsonl`, `data/annotations/videomme.json` |
| Decode clip | `m3_agent/memorization_intermediate_outputs.py` | `process_video_clip` in `mmagent/utils/video_processing.py` | in-memory: base64 video, 150 frames @ fps 5, 16 kHz wav |
| Face detect + cluster | same | `mmagent/face_processing.py` → `mmagent/src/face_extraction.py` (insightface buffalo_l), `mmagent/src/face_clustering.py` (hdbscan) | `clip_<i>_faces.json` |
| ASR + diarization + voice embeddings | same | `mmagent/voice_processing.py`: Gemini `prompt_audio_segmentation`, then ERes2NetV2 | `clip_<i>_voices.json` |
| Faces/voices → nodes | `m3_agent/memorization_memory_graphs.py` | `search_img_nodes` / `search_voice_nodes` / `add_*_node` in `mmagent/videograph.py` | in the pickle |
| Episodic + semantic memory | same | `mmagent/memory_processing.py` `generate_memories` → `prompt_generate_full_memory` | in the pickle |
| Embed + insert | same | `process_memories` → `parallel_get_embedding` → `add_text_node` / `add_edge` | in the pickle |
| Identity resolution | same | `VideoGraph.refresh_equivalences` (union-find over `Equivalence:` lines) | `data/memory_graphs/<videoID>.pkl` |
| Retrieval + answer | `m3_agent/control_videomme.py` | `answer_with_retrieval` in `mmagent/retrieve.py`: `prompt_generate_action_with_plan` → `search` → `prompt_answer_with_retrieval_final` | `data/results/videomme.jsonl` |
| Score | same | `extract_letter`, exact match vs the parquet gold letter | `data/results/videomme_summary.json` |

## Smoke test

One 60s video, 2 clips, 3 questions — roughly 25 API calls. Already run and passing (3/3):

```bash
python scripts/prepare_videomme.py --videos 1tidNDIpKSY \
    --out_jsonl data/smoke_videomme.jsonl --out_annotations data/annotations/videomme_smoke.json
python m3_agent/memorization_intermediate_outputs.py --data_file data/smoke_videomme.jsonl
python m3_agent/memorization_memory_graphs.py        --data_file data/smoke_videomme.jsonl
python visualization.py --mem_path data/memory_graphs/1tidNDIpKSY.pkl --clip_id 0
python m3_agent/control_videomme.py --data_file data/annotations/videomme_smoke.json \
    --output data/results/videomme_smoke.jsonl --num_workers 3
```

## Backend switches

Every backend choice lives in **`configs/processing_config.json`**. Nothing else needs editing.

| Role | Config key | Options | Current | Read by |
|---|---|---|---|---|
| Memory generation | `memorization_backend` | `qwen` \| `gemini` | **qwen** (M3-Agent-Memorization) | `m3_agent/memorization_memory_graphs.py` (import dispatch, ~line 32) |
| Memory prompt | `memorization_prompt` | `full` \| `sft` | **sft** | `mmagent/memory_processing_qwen.py` (`MEMORY_PROMPTS`) |
| ASR + diarization | `asr_backend` | `qwen` \| `gemini` | **gemini** | `mmagent/voice_processing.py` (`diarize_audio`) |
| Control / QA agent | `control_backend` | `api` \| `vllm` | **api** | choice of entry point: `m3_agent/control_videomme.py` vs `m3_agent/control.py` |
| Local checkpoint | `ckpt` | path | `/home/tzetzun/models/M3-Agent-Memorization` | `mmagent/utils/chat_qwen.py` |
| API model aliases | `memorization_model`, `control_model`, `embedding_model` | keys of `configs/api_config.json` | — | `mmagent/utils/chat_api.py` |

**Embeddings are API-only.** `text-embedding-3-large` has no local substitute here — Qwen2.5-Omni has
no embedding head — so `parallel_get_embedding` in `mmagent/memory_processing*.py` and
`mmagent/retrieve.py` always calls OpenAI. `.env` must stay populated even in a "local" run.

### The two client modules

| | API | Local |
|---|---|---|
| Module | `mmagent/utils/chat_api.py` | `mmagent/utils/chat_qwen.py` |
| Entry points | `generate_messages`, `get_response(model, messages)`, `get_response_with_retry` | same names, minus the `model` argument |
| Video input | base64 inline, or Files API above 15 MB | **path only** — reading a video's audio track needs a real file |
| Audio input | base64 | base64 data URI or path |

### Re-running after a switch

Each stage caches its output, so flipping a flag does **not** invalidate earlier work. To force a rebuild:

- change `asr_backend` → delete `data/intermediate_outputs/*/clip_*_voices.json`
- change `face_cluster_min_size` → delete `data/intermediate_outputs/*/clip_*_faces.json`
- change `memorization_backend` or `memorization_prompt` → delete `data/memory_graphs/*.pkl`
- change the control model → delete or rename `data/results/videomme.jsonl`

### Later: M3-Agent's own checkpoints

**Memorization fine-tune** — download `ByteDance-Seed/M3-Agent-Memorization`, point `ckpt` at it, and
set `memorization_prompt` to `sft`. Everything else stays. This is the checkpoint trained to write
episodic memories in terms of `<face_x>`/`<voice_x>` IDs (see [Known gaps](#known-gaps)).

**Control model under vLLM** — needs a separate env (`vllm==0.8.4` pins `transformers==4.51.0`,
which conflicts with the installed 5.15.0):

```bash
conda create -n m3-control python=3.11 && conda activate m3-control
pip install -r requirements.txt && pip install transformers==4.51.0 vllm==0.8.4 numpy==1.26.4
huggingface-cli download ByteDance-Seed/M3-Agent-Control --local-dir models/M3-Agent-Control
python m3_agent/control.py --data_file data/annotations/videomme.json --eval_mode mcq
```

`control.py` reads the same annotations file, takes its checkpoint from `control_ckpt`, and
`--eval_mode mcq` scores by option letter instead of the M3-Bench GPT judge. Needs both GPUs
(`tensor_parallel_size=2`).

## Known gaps

Measured on `068rdc75mHM` clip 1 (2 face identities, 5 voice identities) with base Qwen2.5-Omni-7B:

- **Episodic memories carry no feature IDs: 0/10 lines.** Semantic memories do (5/9), and face↔voice
  equivalence resolves correctly (`character_0 = face_5 + voice_0`). But because episodic lines say
  "a man with glasses" instead of `<face_5>`, `process_memories` creates no episodic→identity edges,
  so character-scoped retrieval over episodic memory is weakened. Gemini used IDs in every episodic
  line. Closing this is exactly what the M3-Agent-Memorization fine-tune is for.
- **Qwen ASR timestamps are a uniform 2-second grid**, not real boundaries — transcript text matches
  Gemini's closely, but the timings are fabricated. Those timestamps slice the waveform for speaker
  embeddings, so voice identities fragment (one speaker split across 3 nodes on one test clip).
  `parse_timestamp` in `mmagent/voice_processing.py` accepts Qwen's `HH:MM:SS.mmm` and normalises to
  `MM:SS`, so nothing crashes — but set `asr_backend` to `gemini` if speaker identity matters.

## Tuning notes

- `face_cluster_min_size` (default here: **5**) is how many detections of the same face make an
  identity. The upstream repo hardcodes 20, which suits continuously-framed robot footage; on
  fast-cut web video it clusters nearly everything to noise and yields zero face nodes. Changing it
  requires deleting `clip_*_faces.json` (clustering is cached there), not the voices files.
- `topk` (2) and `max_retrieval_steps` (5) bound how much memory the control agent may pull per
  question.
- `logging` is `INFO`; setting it to `DETAIL` makes the memorization modules build a matplotlib
  figure per clip, which is only useful in a notebook.
- `qwen_device_map` / `qwen_attn_implementation` / `qwen_max_new_tokens` tune the local model. Each
  shard loads its own ~18 GB copy, so pin shards to free GPUs with `CUDA_VISIBLE_DEVICES` and keep
  the shard count at or below the number of free cards.
