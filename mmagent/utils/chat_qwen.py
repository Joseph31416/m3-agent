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
"""Local Qwen2.5-Omni client, the offline counterpart of utils/chat_api.py.

Mirrors chat_api's generate_messages/get_response/get_response_with_retry so the
memorization and ASR stages can switch between the two with a config flag.

Note the asymmetry with chat_api: Qwen's loader reads video and audio from a
path or a data URI itself, and reading a video's audio track requires a real
file, so video inputs must be passed as clip paths rather than base64.
"""
import json
import logging
import os

import torch
from transformers import (
    GenerationConfig,
    Qwen2_5OmniProcessor,
    Qwen2_5OmniThinkerForConditionalGeneration,
)
from qwen_omni_utils import process_mm_info

# Configure logging
logger = logging.getLogger(__name__)

processing_config = json.load(open("configs/processing_config.json"))
temp = processing_config["temperature"]
MAX_RETRIES = processing_config["max_retries"]

CKPT = processing_config.get("ckpt", "/home/tzetzun/models/M3-Agent-Memorization")
DEVICE_MAP = processing_config.get("qwen_device_map", "auto")
ATTN_IMPLEMENTATION = processing_config.get("qwen_attn_implementation", "flash_attention_2")
MAX_NEW_TOKENS = processing_config.get("qwen_max_new_tokens", 4096)
SYSTEM_PROMPT = "You are an expert in video understanding."

# Keyed by checkpoint path. ASR and memory generation run in separate processes
# (stages 2 and 3), so in practice only one entry is ever populated.
_models = {}


def _load(ckpt=None):
    """Load a thinker and its processor once per checkpoint, on first use.

    Only the thinker is loaded. On the full omni checkpoint that skips the talker
    and token2wav speech-synthesis stacks, which this pipeline never asks for;
    M3-Agent-Memorization ships as a thinker already.

    Args:
        ckpt (str): Checkpoint path, defaulting to the configured one

    Returns:
        tuple: (thinker, processor)
    """
    ckpt = ckpt or CKPT
    if ckpt not in _models:
        logger.info(f"Loading Qwen2.5-Omni thinker from {ckpt}")
        thinker = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            ckpt,
            dtype="auto",
            device_map=DEVICE_MAP,
            attn_implementation=ATTN_IMPLEMENTATION,
        )
        thinker.eval()
        _models[ckpt] = (thinker, Qwen2_5OmniProcessor.from_pretrained(ckpt))
    return _models[ckpt]


def _has_audio_track(path):
    """Whether a video file carries an audio stream.

    use_audio_in_video=True makes the loader assert on a silent video, so this
    decides the flag per call rather than assuming every clip has sound.
    """
    try:
        import av

        with av.open(path) as container:
            return any(stream.type == "audio" for stream in container.streams)
    except Exception as e:
        logger.warning(f"Could not probe audio track of {path}: {e}")
        return False


def _use_audio_in_video(messages):
    """True when every video in the conversation has audio worth feeding in."""
    videos = [
        ele["video"]
        for message in messages
        for ele in message["content"]
        if isinstance(message["content"], list) and ele.get("type") == "video"
    ]
    if not videos:
        return False
    return all(isinstance(v, str) and _has_audio_track(v) for v in videos)


def get_response(messages, timeout=None, ckpt=None):
    """Generate a response from a local Qwen2.5-Omni thinker.

    Args:
        messages (list): Output of generate_messages
        timeout: Unused, accepted so the signature matches chat_api.get_response
        ckpt (str): Checkpoint to use, defaulting to processing_config["ckpt"]

    Returns:
        tuple: (response text, total tokens used)
    """
    thinker, processor = _load(ckpt)

    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    use_audio_in_video = _use_audio_in_video(messages)

    audios, images, videos = process_mm_info(messages, use_audio_in_video=use_audio_in_video)
    inputs = processor(
        text=text,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=use_audio_in_video,
    )
    inputs = inputs.to(thinker.device).to(thinker.dtype)

    # The configured temperature is effectively zero, so sample only when the
    # caller actually asks for randomness. transformers 5.x rejects generation
    # kwargs alongside a GenerationConfig, so everything goes in the config.
    generation_config = GenerationConfig(
        pad_token_id=151643,
        bos_token_id=151644,
        eos_token_id=151645,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=temp >= 1e-3,
        temperature=temp if temp >= 1e-3 else None,
    )

    with torch.no_grad():
        generation = thinker.generate(
            **inputs,
            generation_config=generation_config,
            use_audio_in_video=use_audio_in_video,
        )
        generate_ids = generation[:, inputs.input_ids.size(1):]
        response = processor.batch_decode(
            generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        token_count = len(generation[0])

    # Clean up
    del generation
    del generate_ids
    del inputs
    torch.cuda.empty_cache()

    return response, token_count


def get_response_with_retry(messages, timeout=None, ckpt=None):
    """Retry get_response, mirroring chat_api.get_response_with_retry.

    Args:
        messages (list): Output of generate_messages
        timeout: Unused, accepted for signature parity
        ckpt (str): Checkpoint to use, defaulting to processing_config["ckpt"]

    Returns:
        tuple: (response text, total tokens used)

    Raises:
        Exception: If every attempt fails
    """
    for i in range(MAX_RETRIES):
        try:
            return get_response(messages, ckpt=ckpt)
        except Exception as e:
            logger.error(f"Qwen generation failed, retry {i + 1}/{MAX_RETRIES}: {e}")
            torch.cuda.empty_cache()
    raise Exception(f"Failed to get a response after {MAX_RETRIES} retries")


def _as_str(content):
    """Base64 payloads reach us as either str or bytes; the loaders want str."""
    return content.decode("utf-8") if isinstance(content, bytes) else content


def generate_messages(inputs):
    """Build a Qwen2.5-Omni conversation from mixed inputs.

    Accepts the same input dicts as chat_api.generate_messages. Images and audio
    may be base64; video must be a path, because reading a video's audio track
    needs a real file.

    Args:
        inputs (list): Input dictionaries with 'type' and 'content' keys

    Returns:
        list: Messages accepted by the processor's chat template
    """
    content = []
    for input in inputs:
        if not input["content"]:
            logger.warning("empty content, skip")
            continue

        if input["type"] == "text":
            content.append({"type": "text", "text": input["content"]})

        elif input["type"] in ["images/jpeg", "images/png"]:
            img_format = input["type"].split("/")[1]
            for img in input["content"]:
                # Images arrive either bare or paired with a label such as "<face_1>:".
                if isinstance(img, str):
                    content.append({"type": "image", "image": f"data:image/{img_format};base64,{img}"})
                else:
                    content.append({"type": "text", "text": img[0]})
                    content.append({
                        "type": "image",
                        "image": f"data:image/{img_format};base64,{_as_str(img[1])}",
                    })

        elif input["type"] in ["video_url", "video_base64/mp4", "video_base64/webm"]:
            video = _as_str(input["content"])
            if not (os.path.exists(video) or video.startswith(("http://", "https://", "file://"))):
                raise ValueError(
                    "Qwen2.5-Omni reads video from a path or URL, not base64, because "
                    "extracting the audio track requires a real file. Pass the clip path."
                )
            content.append({"type": "video", "video": video})

        elif input["type"] in ["audio_base64/mp3", "audio_base64/wav"]:
            audio_format = input["type"].split("/")[1]
            content.append({
                "type": "audio",
                "audio": f"data:audio/{audio_format};base64,{_as_str(input['content'])}",
            })

        else:
            raise ValueError(f"Invalid input type: {input['type']}")

    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": content},
    ]
