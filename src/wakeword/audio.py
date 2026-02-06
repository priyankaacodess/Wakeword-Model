from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Generator, Tuple

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


@dataclass
class AudioData:
    samples: np.ndarray
    sample_rate: int


def load_wav(path: str, target_sr: int = 16000) -> AudioData:
    sr, data = wavfile.read(path)
    if data.ndim > 1:
        data = data.mean(axis=1)

    # Convert to float32 in [-1, 1]
    if data.dtype == np.int16:
        audio = data.astype(np.float32) / 32768.0
    elif data.dtype == np.float32 or data.dtype == np.float64:
        audio = data.astype(np.float32)
    else:
        audio = data.astype(np.float32)

    if sr != target_sr:
        gcd = math.gcd(sr, target_sr)
        up = target_sr // gcd
        down = sr // gcd
        audio = resample_poly(audio, up, down).astype(np.float32)
        sr = target_sr

    return AudioData(samples=audio, sample_rate=sr)


def save_wav(path: str, audio: np.ndarray, sample_rate: int = 16000) -> None:
    audio = np.clip(audio, -1.0, 1.0)
    int16 = (audio * 32767.0).astype(np.int16)
    wavfile.write(path, sample_rate, int16)


def frame_audio(
    audio: np.ndarray,
    frame_size: int = 1280,
    hop: int | None = None,
) -> Generator[np.ndarray, None, None]:
    if hop is None:
        hop = frame_size

    for start in range(0, len(audio) - frame_size + 1, hop):
        yield audio[start : start + frame_size]


def pcm16_from_float(audio: np.ndarray) -> np.ndarray:
    audio = np.clip(audio, -1.0, 1.0)
    return (audio * 32767.0).astype(np.int16)


def float_from_pcm16(pcm: np.ndarray) -> np.ndarray:
    return pcm.astype(np.float32) / 32768.0
