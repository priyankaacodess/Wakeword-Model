from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional

import requests


@dataclass
class ElevenLabsConfig:
    api_key: str
    model_id: str = "eleven_multilingual_v2"
    output_format: str = "pcm_16000"
    enable_logging: bool = False
    voice_settings: Optional[Dict[str, float]] = None


class ElevenLabsClient:
    def __init__(self, cfg: ElevenLabsConfig) -> None:
        self.cfg = cfg

    @classmethod
    def from_env(
        cls,
        api_key_env: str = "ELEVENLABS_API_KEY",
        model_id: str = "eleven_multilingual_v2",
        output_format: str = "pcm_16000",
        enable_logging: bool = False,
        voice_settings: Optional[Dict[str, float]] = None,
    ) -> "ElevenLabsClient":
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise RuntimeError(f"Missing env var: {api_key_env}")
        cfg = ElevenLabsConfig(
            api_key=api_key,
            model_id=model_id,
            output_format=output_format,
            enable_logging=enable_logging,
            voice_settings=voice_settings or {"stability": 0.6, "similarity_boost": 0.7},
        )
        return cls(cfg)

    def list_voices(self) -> Dict:
        url = "https://api.elevenlabs.io/v1/voices"
        resp = requests.get(url, headers={"xi-api-key": self.cfg.api_key}, timeout=60)
        resp.raise_for_status()
        return resp.json()

    def tts_pcm(self, text: str, voice_id: str) -> bytes:
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
        params = []
        if self.cfg.enable_logging is False:
            params.append("enable_logging=false")
        if self.cfg.output_format:
            params.append(f"output_format={self.cfg.output_format}")
        if params:
            url += "?" + "&".join(params)

        payload = {
            "text": text,
            "model_id": self.cfg.model_id,
            "voice_settings": self.cfg.voice_settings,
        }
        headers = {
            "xi-api-key": self.cfg.api_key,
            "Content-Type": "application/json",
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=120)
        resp.raise_for_status()
        return resp.content
