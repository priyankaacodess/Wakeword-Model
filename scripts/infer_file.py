#!/usr/bin/env python3
from __future__ import annotations

import argparse

import numpy as np
from openwakeword.model import Model

from wakeword.audio import load_wav, frame_audio, pcm16_from_float


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/hey_buddy.tflite")
    parser.add_argument("--wav", required=True)
    args = parser.parse_args()

    model = Model(wakeword_models=[args.model])
    audio = load_wav(args.wav, target_sr=16000).samples
    pcm = pcm16_from_float(audio)

    max_score = 0.0
    for frame in frame_audio(pcm, frame_size=1280, hop=1280):
        scores = model.predict(frame)
        score = max(scores.values()) if scores else 0.0
        max_score = max(max_score, score)

    print(f"Max score: {max_score:.3f}")


if __name__ == "__main__":
    main()
