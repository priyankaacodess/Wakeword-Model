#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import random
import wave
from pathlib import Path
from typing import Dict

import yaml
from tqdm import tqdm

from wakeword.elevenlabs import ElevenLabsClient, ElevenLabsConfig


def jitter_settings(settings: Dict[str, float], amount: float = 0.05) -> Dict[str, float]:
    out = dict(settings)
    for k, v in settings.items():
        if not isinstance(v, (int, float)):
            continue
        delta = random.uniform(-amount, amount)
        out[k] = min(1.0, max(0.0, v + delta))
    return out


def save_pcm_as_wav(pcm_bytes: bytes, path: Path, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--copies", type=int, default=1, help="Copies per text/voice")
    parser.add_argument("--jitter", action="store_true", help="Jitter voice settings")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    eleven = cfg["elevenlabs"]
    api_key_env = eleven.get("api_key_env", "ELEVENLABS_API_KEY")
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing env var: {api_key_env}")

    base_settings = eleven.get("voice_settings", {"stability": 0.6, "similarity_boost": 0.7})

    client = ElevenLabsClient(
        ElevenLabsConfig(
            api_key=api_key,
            model_id=eleven.get("model_id", "eleven_multilingual_v2"),
            output_format=eleven.get("output_format", "pcm_16000"),
            enable_logging=bool(eleven.get("enable_logging", False)),
            voice_settings=base_settings,
        )
    )

    out_dir = Path(cfg.get("output_dir", "data/positive"))
    voice_ids = cfg.get("voice_ids", [])
    variations = cfg.get("variations", [])

    if not voice_ids:
        raise RuntimeError("No voice_ids in config/config.yaml")
    if not variations:
        raise RuntimeError("No variations in config/config.yaml")

    tasks = []
    for voice_id in voice_ids:
        for text in variations:
            for i in range(args.copies):
                tasks.append((voice_id, text, i))

    for voice_id, text, i in tqdm(tasks, desc="Generating", total=len(tasks)):
        if args.jitter:
            client.cfg.voice_settings = jitter_settings(base_settings)

        pcm = client.tts_pcm(text=text, voice_id=voice_id)
        safe_text = (
            text.lower()
            .replace(" ", "_")
            .replace(",", "")
            .replace("!", "")
            .replace("?", "")
        )
        fname = f"{voice_id}_{safe_text}_{i:03d}.wav"
        save_pcm_as_wav(pcm, out_dir / fname)


if __name__ == "__main__":
    main()
