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
import struct
import json
import os
import logging
import torchaudio
import torch
from io import BytesIO
from speakerlab.process.processor import FBank
from speakerlab.utils.builder import dynamic_import

from pydub import AudioSegment
from .prompts import prompt_audio_segmentation
from .utils.chat_api import generate_messages, get_response
from .utils.general import validate_and_fix_json, normalize_embedding
import io

processing_config = json.load(open("configs/processing_config.json"))

MAX_RETRIES = processing_config["max_retries"]


def parse_timestamp(timestamp):
    """Parse a speech-segment timestamp into seconds.

    The prompt asks for MM:SS, but models answer in whatever format they like --
    Qwen2.5-Omni returns HH:MM:SS.mmm -- so accept H:M:S, M:S and bare seconds
    rather than dropping segments that are otherwise fine.

    Args:
        timestamp (str): Timestamp as returned by the ASR model

    Returns:
        float: Seconds, or None if it could not be parsed
    """
    if isinstance(timestamp, (int, float)):
        return float(timestamp)
    if not isinstance(timestamp, str):
        return None

    parts = timestamp.strip().split(":")
    try:
        values = [float(p) for p in parts]
    except ValueError:
        return None

    if len(values) == 1:
        seconds = values[0]
    elif len(values) == 2:
        seconds = values[0] * 60 + values[1]
    elif len(values) == 3:
        seconds = values[0] * 3600 + values[1] * 60 + values[2]
    else:
        return None
    return seconds if seconds >= 0 else None


def format_timestamp(seconds):
    """Render seconds back as MM:SS, the canonical form downstream expects."""
    total = int(seconds)
    return f"{total // 60:02d}:{total % 60:02d}"
# ASR and diarization run either on the local omni model or through the video API.
asr_backend = processing_config.get("asr_backend", "gemini")
asr_model = processing_config.get("memorization_model", "gemini-1.5-pro-002")
# ASR runs on its own checkpoint: the memorization fine-tune is tuned for writing
# memories, not transcribing, so pointing this at base Qwen2.5-Omni keeps them apart.
asr_ckpt = processing_config.get("asr_ckpt") or None

pretrained_state = torch.load("models/pretrained_eres2netv2.ckpt", map_location='cpu')
model = {
    'obj': 'speakerlab.models.eres2net.ERes2NetV2.ERes2NetV2',
    'args': {
        'feat_dim': 80,
        'embedding_size': 192,
    },
}
embedding_model = dynamic_import(model['obj'])(**model['args'])
embedding_model.load_state_dict(pretrained_state)
embedding_model.to(torch.device('cuda'))
embedding_model.eval()
feature_extractor = FBank(80, sample_rate=16000, mean_nor=True)

def get_embedding(wav):

    def load_wav(wav_file, obj_fs=16000):
        wav, fs = torchaudio.load(wav_file)
        if fs != obj_fs:
            wav, fs = torchaudio.sox_effects.apply_effects_tensor(
                wav, fs, effects=[['rate', str(obj_fs)]]
            )
        if wav.shape[0] > 1:
            wav = wav[0, :].unsqueeze(0)
        return wav
    
    def compute_embedding(wav_file, save=True):
        wav = load_wav(wav_file)
        feat = feature_extractor(wav).unsqueeze(0).to(torch.device('cuda'))
        with torch.no_grad():
            embedding = embedding_model(feat).detach().squeeze(0).cpu().numpy()
        return embedding

    return compute_embedding(wav)

@torch.no_grad()
def generate(wav):
    wav = base64.b64decode(wav)
    wav_file = BytesIO(wav)
    emb = get_embedding(wav_file)
    return emb

@torch.no_grad()
def get_audio_embeddings(audio_segments):
    res = []
    for wav in audio_segments:
        completion = generate(wav.decode("utf-8"))
        bytes_data = struct.pack('f' * len(completion), *completion)
        res.append(bytes_data)
        
    return res


# Configure logging
logger = logging.getLogger(__name__)


def process_voices(video_graph, base64_audio, base64_video, save_path, preprocessing=[]):
    def get_audio_segments(base64_audio, dialogs):
        # Decode base64 audio into bytes
        audio_data = base64.b64decode(base64_audio)
        
        # Create BytesIO object to hold audio data
        audio_io = io.BytesIO(audio_data)
        audio = AudioSegment.from_wav(audio_io)
        
        audio_segments = []
        for start_time, end_time in dialogs:
            start_seconds = parse_timestamp(start_time)
            end_seconds = parse_timestamp(end_time)
            if start_seconds is None or end_seconds is None:
                audio_segments.append(None)
                continue

            start_time_msec = int(start_seconds * 1000)
            end_time_msec = int(end_seconds * 1000)

            if start_time_msec >= end_time_msec:
                audio_segments.append(None)
                continue

            # Extract segment
            if end_time_msec > len(audio):  # AudioSegment uses milliseconds
                audio_segments.append(None)
                continue
            
            segment = audio[start_time_msec:end_time_msec]
        
            # Export segment to bytes buffer
            with io.BytesIO() as segment_buffer:
                segment.export(segment_buffer, format='wav')
                segment_buffer.seek(0)
                audio_segments.append(base64.b64encode(segment_buffer.getvalue()))
        
        return audio_segments

    def diarize_audio(base64_video, filter=None):
        if asr_backend == "qwen":
            # The local model listens to the extracted waveform directly; it needs
            # no video, and the audio is already 16kHz mono where it wants it.
            from .utils.chat_qwen import (
                generate_messages as qwen_generate_messages,
                get_response_with_retry as qwen_get_response,
            )
            input = [
                {
                    "type": "audio_base64/wav",
                    "content": base64_audio.decode("utf-8"),
                },
                {
                    "type": "text",
                    "content": prompt_audio_segmentation,
                },
            ]
            messages = qwen_generate_messages(input)
            ask = lambda: qwen_get_response(messages, ckpt=asr_ckpt)[0]
        else:
            input = [
                {
                    "type": "video_base64/mp4",
                    "content": base64_video.decode("utf-8"),
                },
                {
                    "type": "text",
                    "content": prompt_audio_segmentation,
                },
            ]
            messages = generate_messages(input)
            ask = lambda: get_response(asr_model, messages, timeout=30)[0]

        asrs = None
        for i in range(MAX_RETRIES):
            response = ask()
            asrs = validate_and_fix_json(response)
            if isinstance(asrs, list):
                break
            logger.warning(f"Malformed diarization response, retry {i + 1}/{MAX_RETRIES}")
            asrs = None
        if asrs is None:
            raise Exception("Failed to diarize audio")

        parsed = []
        for asr in asrs:
            # Drop anything that is not a usable segment rather than failing the clip.
            if not isinstance(asr, dict) or not asr.get("asr"):
                logger.warning(f"Skipping malformed speech segment: {asr}")
                continue
            start_seconds = parse_timestamp(asr.get("start_time"))
            end_seconds = parse_timestamp(asr.get("end_time"))
            if start_seconds is None or end_seconds is None or end_seconds <= start_seconds:
                logger.warning(f"Skipping speech segment with bad timestamps: {asr}")
                continue

            # Normalise to MM:SS so the rest of the pipeline sees one format
            # regardless of which ASR backend produced the segment.
            asr["start_time"] = format_timestamp(start_seconds)
            asr["end_time"] = format_timestamp(end_seconds)
            asr["duration"] = end_seconds - start_seconds
            parsed.append(asr)

        return [asr for asr in parsed if filter(asr)]

    def get_normed_audio_embeddings(audios):
        """
        Get normalized audio embeddings for a list of base64 audio strings
        
        Args:
            base64_audios (list): List of base64 encoded audio strings
            
        Returns:
            list: List of normalized audio embeddings
        """
        audio_segments = [audio["audio_segment"] for audio in audios]
        embeddings = get_audio_embeddings(audio_segments)
        normed_embeddings = [normalize_embedding(embedding) for embedding in embeddings]
        for audio, embedding in zip(audios, normed_embeddings):
            audio["embedding"] = embedding
        return audios

    def create_audio_segments(base64_audio, asrs):
        dialogs = [(asr["start_time"], asr["end_time"]) for asr in asrs]
        audio_segments = get_audio_segments(base64_audio, dialogs)
        for asr, audio_segment in zip(asrs, audio_segments):
            asr["audio_segment"] = audio_segment

        return asrs

    def filter_duration_based(audio):
        min_duration = processing_config["min_duration_for_audio"]
        return audio["duration"] >= min_duration
    
    def update_videograph(video_graph, audios):
        id2audios = {}
        
        for audio in audios:
            audio_info = {
                "embeddings": [audio["embedding"]],
                "contents": [audio["asr"]]
            }
            matched_nodes = video_graph.search_voice_nodes(audio_info)
            if len(matched_nodes) > 0:
                matched_node = matched_nodes[0][0]
                video_graph.update_node(matched_node, audio_info)
                audio["matched_node"] = matched_node
            else:
                matched_node = video_graph.add_voice_node(audio_info)
                audio["matched_node"] = matched_node
                
            if matched_node not in id2audios:
                id2audios[matched_node] = []
            id2audios[matched_node].append(audio)

        return id2audios

    if not base64_audio:
        return {}

    # Check if intermediate results exist
    try:
        with open(save_path, "r") as f:
            audios = json.load(f)
        for audio in audios:
            audio["audio_segment"] = audio["audio_segment"].encode("utf-8")
    except Exception as e:
        asrs = diarize_audio(base64_video, filter=filter_duration_based)
        audios = create_audio_segments(base64_audio, asrs)
        audios = [audio for audio in audios if audio["audio_segment"] is not None]

        if len(audios) > 0:
            audios = get_normed_audio_embeddings(audios)

        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        with open(save_path, "w") as f:
            for audio in audios:
                audio["audio_segment"] = audio["audio_segment"].decode("utf-8")
            json.dump(audios, f)
            for audio in audios:
                audio["audio_segment"] = audio["audio_segment"].encode("utf-8")
        
        logger.info(f"Write voice detection results to {save_path}")
    
    if "voice" in preprocessing:
        return
    
    if len(audios) == 0:
        return {}

    id2audios = update_videograph(video_graph, audios)

    return id2audios
if __name__ == "__main__":
    pass