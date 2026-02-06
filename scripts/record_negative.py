#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
from scipy.io import wavfile


def record_wav(path: Path, duration: float, sample_rate: int = 16000) -> None:
    frames = int(duration * sample_rate)
    audio = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="int16")
    sd.wait()
    wavfile.write(path, sample_rate, audio)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/negative")
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Recording negative samples. Speak anything EXCEPT the wake word.")
    time.sleep(1.0)

    for i in range(args.count):
        path = out_dir / f"neg_{int(time.time())}_{i:03d}.wav"
        print(f"Recording {i + 1}/{args.count} -> {path}")
        record_wav(path, args.duration)
        time.sleep(0.3)


if __name__ == "__main__":
    main()
