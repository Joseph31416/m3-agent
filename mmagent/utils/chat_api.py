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
import base64
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from time import sleep
import logging

from dotenv import load_dotenv
from google import genai
from openai import OpenAI

# Configure logging
logger = logging.getLogger(__name__)

# Disable httpx logging
logging.getLogger("httpx").setLevel(logging.CRITICAL)
# Disable urllib3 logging (which httpx uses)
logging.getLogger("urllib3").setLevel(logging.CRITICAL)
# Disable httpcore logging (which httpx uses)
logging.getLogger("httpcore").setLevel(logging.CRITICAL)

# api utils

load_dotenv()

processing_config = json.load(open("configs/processing_config.json"))
temp = processing_config["temperature"]

# Maps the model names used across the codebase to {provider, model, qpm, temperature}.
# API keys are never stored here; they come from .env.
config = json.load(open("configs/api_config.json"))

MAX_RETRIES = 5
MAX_OUTPUT_TOKENS = 8192
DEFAULT_QPM = 8
SYSTEM_PROMPT = "You are an expert in video understanding."
# Inline video is capped well under the ~20MB request limit; larger clips go
# through the Files API instead.
VIDEO_INLINE_MAX_BYTES = 15 * 1024 * 1024
FILE_ACTIVE_POLL_SECONDS = 5

_openai_client = None
_gemini_client = None


def _model_config(model):
    """Look up a model's routing entry in configs/api_config.json.

    Args:
        model (str): Model identifier used by the calling code

    Returns:
        dict: Routing entry with at least a "provider" key

    Raises:
        KeyError: If the model is not registered
    """
    try:
        return config[model]
    except KeyError:
        raise KeyError(
            f"Model '{model}' is not registered in configs/api_config.json. "
            f"Registered models: {sorted(config.keys())}"
        ) from None


def _client(provider):
    """Get the shared client for a provider, building it on first use.

    Args:
        provider (str): Either "openai" or "gemini"

    Returns:
        The provider's SDK client

    Raises:
        RuntimeError: If the provider's API key is missing from the environment
    """
    global _openai_client, _gemini_client

    if provider == "openai":
        if _openai_client is None:
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY is not set (expected in .env)")
            _openai_client = OpenAI(api_key=api_key)
        return _openai_client

    if provider == "gemini":
        if _gemini_client is None:
            api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY is not set (expected in .env)")
            _gemini_client = genai.Client(api_key=api_key)
        return _gemini_client

    raise ValueError(f"Unknown provider: {provider}")


def _decoded_size(b64):
    """Approximate the byte size a base64 string decodes to, without decoding it."""
    return len(b64) * 3 // 4


def _upload_media(client, b64, mime_type):
    """Upload base64 media through the Gemini Files API and wait until it is usable.

    Args:
        client: Gemini client
        b64 (str): Base64 encoded media
        mime_type (str): Mime type of the media

    Returns:
        The uploaded file, in the ACTIVE state
    """
    buffer = io.BytesIO(base64.b64decode(b64))
    file = client.files.upload(file=buffer, config={"mime_type": mime_type})
    while not file.state or file.state.name != "ACTIVE":
        logger.debug(f"Waiting for {file.name} to become ACTIVE")
        sleep(FILE_ACTIVE_POLL_SECONDS)
        file = client.files.get(name=file.name)
    return file


def _to_gemini_input(client, messages, timeout=None):
    """Convert generated messages into Gemini interaction content blocks.

    Args:
        client: Gemini client, used for the Files API fallback on large videos
        messages (dict): Output of generate_messages
        timeout: Unused, kept for symmetry with the OpenAI adapter

    Returns:
        list: Content blocks accepted by client.interactions.create
    """
    content = []
    for part in messages["parts"]:
        kind = part["kind"]

        if kind == "text":
            content.append({"type": "text", "text": part["text"]})
            continue

        if kind not in ("image", "audio", "video"):
            raise ValueError(f"Invalid message part: {kind}")

        block = {"type": kind}
        if part.get("mime_type"):
            block["mime_type"] = part["mime_type"]

        if "url" in part:
            block["uri"] = part["url"]
        elif kind == "video" and _decoded_size(part["b64"]) > VIDEO_INLINE_MAX_BYTES:
            file = _upload_media(client, part["b64"], part["mime_type"])
            block["uri"] = file.uri
            block["mime_type"] = file.mime_type
        else:
            block["data"] = part["b64"]

        content.append(block)

    return content


def _to_openai_input(model, messages):
    """Convert generated messages into OpenAI Responses input items.

    Args:
        model (str): Model identifier, used for error messages
        messages (dict): Output of generate_messages

    Returns:
        list: Input items accepted by client.responses.create

    Raises:
        ValueError: If the messages carry video or audio, which the Responses API
            has no content type for
    """
    content = []
    for part in messages["parts"]:
        kind = part["kind"]

        if kind == "text":
            content.append({"type": "input_text", "text": part["text"]})
        elif kind == "image":
            url = part["url"] if "url" in part else f"data:{part['mime_type']};base64,{part['b64']}"
            content.append({"type": "input_image", "image_url": url, "detail": "high"})
        else:
            raise ValueError(
                f"Model '{model}' is served by the OpenAI Responses API, which has no "
                f"'{kind}' input content type. Route this call to a Gemini model instead."
            )

    return [{"role": "user", "content": content}]


def _openai_response(entry, model, messages, timeout):
    """Get a chat response from the OpenAI Responses API.

    Args:
        entry (dict): Routing entry for the model
        model (str): Model identifier to send to the API
        messages (dict): Output of generate_messages
        timeout (int): Request timeout in seconds

    Returns:
        tuple: (response text, total tokens used)
    """
    client = _client("openai")
    kwargs = {
        "model": model,
        "input": _to_openai_input(model, messages),
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "timeout": timeout,
    }
    if messages.get("system"):
        kwargs["instructions"] = messages["system"]

    # An explicit null in the config means "do not send temperature at all", which
    # reasoning models require.
    temperature = entry["temperature"] if "temperature" in entry else temp
    if temperature is not None:
        kwargs["temperature"] = temperature

    try:
        response = client.responses.create(**kwargs)
    except Exception as e:
        if "temperature" not in kwargs or "temperature" not in str(e).lower():
            raise
        logger.warning(f"{model} rejected the temperature parameter, retrying without it: {e}")
        kwargs.pop("temperature")
        response = client.responses.create(**kwargs)

    return response.output_text, response.usage.total_tokens if response.usage else 0


def _gemini_response(entry, model, messages, timeout):
    """Get a chat response from the Gemini interactions API.

    Note that this SDK's generation_config has no temperature field, so
    configs/processing_config.json's temperature does not apply to Gemini models.

    Args:
        entry (dict): Routing entry for the model
        model (str): Model identifier to send to the API
        messages (dict): Output of generate_messages
        timeout (int): Request timeout in seconds

    Returns:
        tuple: (response text, total tokens used)
    """
    client = _client("gemini")
    kwargs = {
        "model": model,
        "input": _to_gemini_input(client, messages),
        "generation_config": {"max_output_tokens": MAX_OUTPUT_TOKENS},
        "timeout": timeout,
    }
    if messages.get("system"):
        kwargs["system_instruction"] = messages["system"]

    interaction = client.interactions.create(**kwargs)
    usage = interaction.usage

    return interaction.output_text, (usage.total_tokens or 0) if usage else 0


def get_response(model, messages, timeout=30):
    """Get chat completion response from specified model.

    Args:
        model (str): Model identifier
        messages (dict): Messages built by generate_messages

    Returns:
        tuple: (response content, total tokens used)
    """
    entry = _model_config(model)
    provider = entry["provider"]
    api_model = entry.get("model", model)

    if provider == "openai":
        return _openai_response(entry, api_model, messages, timeout)
    if provider == "gemini":
        return _gemini_response(entry, api_model, messages, timeout)
    raise ValueError(f"Unknown provider '{provider}' configured for model '{model}'")

def get_response_with_retry(model, messages, timeout=30):
    """Retry get_response up to MAX_RETRIES times with error handling.

    Args:
        model (str): Model identifier
        messages (dict): Messages built by generate_messages

    Returns:
        tuple: (response content, total tokens used)

    Raises:
        Exception: If all retries fail
    """
    for i in range(MAX_RETRIES):
        try:
            return get_response(model, messages, timeout)
        except Exception as e:
            sleep(20)
            logger.warning(f"Retry {i} times, exception: {e} from message {messages}")
            continue
    raise Exception(f"Failed to get response after {MAX_RETRIES} retries")

def parallel_get_response(model, messages, timeout=30):
    """Process multiple messages in parallel using ThreadPoolExecutor.
    Messages are processed in batches, with each batch completing before starting the next.

    Args:
        model (str): Model identifier
        messages (list): List of message lists to process

    Returns:
        tuple: (list of responses, total tokens used)
    """
    batch_size = _model_config(model).get("qpm", DEFAULT_QPM)
    responses = []
    total_tokens = 0

    for i in range(0, len(messages), batch_size):
        batch = messages[i:i + batch_size]
        with ThreadPoolExecutor(max_workers=len(batch)) as executor:
            batch_responses = list(executor.map(lambda msg: get_response_with_retry(model, msg, timeout), batch))

        # Extract answers and tokens from batch responses
        batch_answers = [response[0] for response in batch_responses]
        batch_tokens = [response[1] for response in batch_responses]

        responses.extend(batch_answers)
        total_tokens += sum(batch_tokens)

    return responses, total_tokens


def get_embedding(model, text, timeout=15):
    """Get embedding for text using specified model.

    Args:
        model (str): Model identifier
        text (str): Text to embed

    Returns:
        tuple: (embedding vector, total tokens used)
    """
    entry = _model_config(model)
    if entry["provider"] != "openai":
        raise ValueError(
            f"Embeddings are only served through OpenAI, but '{model}' is configured "
            f"for provider '{entry['provider']}'."
        )

    client = _client("openai")
    response = client.embeddings.create(input=text, model=entry.get("model", model), timeout=timeout)
    return response.data[0].embedding, response.usage.total_tokens


def get_embedding_with_retry(model, text, timeout=15):
    """Retry get_embedding up to MAX_RETRIES times with error handling.

    Args:
        model (str): Model identifier
        text (str): Text to embed

    Returns:
        tuple: (embedding vector, total tokens used)

    Raises:
        Exception: If all retries fail
    """
    for i in range(MAX_RETRIES):
        try:
            return get_embedding(model, text, timeout)
        except Exception as e:
            sleep(20)
            logger.warning(f"Retry {i} times, exception: {e} from get embedding")
            continue
    raise Exception(f"Failed to get embedding after {MAX_RETRIES} retries")

def parallel_get_embedding(model, texts, timeout=15):
    """Process multiple texts in parallel to get embeddings.

    Args:
        model (str): Model identifier
        texts (list): List of texts to embed

    Returns:
        tuple: (list of embeddings, total tokens used)
    """
    batch_size = _model_config(model).get("qpm", DEFAULT_QPM)
    embeddings = []
    total_tokens = 0

    # Process texts in batches
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        max_workers = len(batch)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(lambda x: get_embedding_with_retry(model, x, timeout), batch))

        # Split batch results into embeddings and tokens
        batch_embeddings = [result[0] for result in results]
        batch_tokens = [result[1] for result in results]

        embeddings.extend(batch_embeddings)
        total_tokens += sum(batch_tokens)

    return embeddings, total_tokens

def get_whisper(model, file_path):
    """Transcribe audio file using Whisper model.

    Args:
        model (str): Model identifier
        file_path (str): Path to audio file

    Returns:
        str: Transcription text
    """
    entry = _model_config(model)
    if entry["provider"] != "openai":
        raise ValueError(
            f"Transcription is only served through OpenAI, but '{model}' is configured "
            f"for provider '{entry['provider']}'."
        )

    client = _client("openai")
    with open(file_path, "rb") as file:
        return client.audio.transcriptions.create(model=entry.get("model", model), file=file).text

def get_whisper_with_retry(model, file_path):
    """Retry Whisper transcription with error handling.

    Args:
        model (str): Model identifier
        file_path (str): Path to audio file

    Returns:
        str: Transcription text

    Raises:
        Exception: If all retries fail
    """
    for i in range(MAX_RETRIES):
        try:
            return get_whisper(model, file_path)
        except Exception as e:
            sleep(20)
            logger.warning(f"Retry {i} times, exception: {e}")
    raise Exception(f"Failed to get response after {MAX_RETRIES} retries")

def parallel_get_whisper(model, file_paths):
    """Process multiple audio files in parallel using Whisper model.

    Args:
        model (str): Model identifier
        file_paths (list): List of audio file paths

    Returns:
        list: List of transcription results
    """
    batch_size = _model_config(model).get("qpm", DEFAULT_QPM)
    responses = []

    for i in range(0, len(file_paths), batch_size):
        batch = file_paths[i:i + batch_size]
        max_workers = len(batch)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            batch_responses = list(executor.map(lambda x: get_whisper_with_retry(model, x), batch))

        responses.extend(batch_responses)

    return responses

def _as_str(content):
    """Base64 payloads reach us as either str or bytes; the APIs want str."""
    return content.decode("utf-8") if isinstance(content, bytes) else content

def generate_messages(inputs):
    """Generate a provider-neutral message from mixed inputs.

    The result is only ever handed back to get_response, which adapts it to either
    the OpenAI Responses API or the Gemini interactions API.

    Args:
        inputs (list): List of input dictionaries with 'type' and 'content' keys
        type can be:
            "text" - text content
            "image/jpeg", "image/png" - base64 encoded images
            "video/mp4", "video/webm" - base64 encoded videos
            "video_url" - video URL
            "audio/mp3", "audio/wav" - base64 encoded audio
        content should be a string for text,
        a list of base64 encoded media for images/video/audio,
        or a string (url) for video_url
        inputs are like:
        [
            {
                "type": "video_base64/mp4",
                "content": <base64>
            },
            {
                "type": "text",
                "content": "Describe the video content."
            },
            ...
        ]

    Returns:
        dict: {"system": <system prompt>, "parts": [<part>, ...]}, where each part is
            {"kind": "text", "text": str} or
            {"kind": "image"|"video"|"audio", "b64": str, "mime_type": str} or
            {"kind": "video", "url": str}
    """
    parts = []
    for input in inputs:
        if not input["content"]:
            logger.warning("empty content, skip")
            continue
        if input["type"] == "text":
            parts.append({"kind": "text", "text": input["content"]})
        elif input["type"] in ["images/jpeg", "images/png"]:
            mime_type = f"image/{input['type'].split('/')[1]}"
            for img in input["content"]:
                # Images arrive either bare or paired with a label such as "<face_1>:".
                if isinstance(img, str):
                    parts.append({"kind": "image", "b64": img, "mime_type": mime_type})
                else:
                    parts.append({"kind": "text", "text": img[0]})
                    parts.append({"kind": "image", "b64": _as_str(img[1]), "mime_type": mime_type})
        elif input["type"] == "video_url":
            parts.append({"kind": "video", "url": input["content"]})
        elif input["type"] in ["video_base64/mp4", "video_base64/webm"]:
            video_format = input["type"].split("/")[1]
            parts.append({
                "kind": "video",
                "b64": _as_str(input["content"]),
                "mime_type": f"video/{video_format}",
            })
        elif input["type"] in ["audio_base64/mp3", "audio_base64/wav"]:
            audio_format = input["type"].split("/")[1]
            parts.append({
                "kind": "audio",
                "b64": _as_str(input["content"]),
                "mime_type": f"audio/{audio_format}",
            })
        else:
            raise ValueError(f"Invalid input type: {input['type']}")
    return {"system": SYSTEM_PROMPT, "parts": parts}

def print_messages(messages):
    for part in messages["parts"]:
        if part["kind"] == "text":
            logger.debug(part["text"])
