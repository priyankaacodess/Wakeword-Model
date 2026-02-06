#!/usr/bin/env python3
from __future__ import annotations

import argparse
import queue
import sys
import time
from typing import Optional

import numpy as np
import sounddevice as sd
from openwakeword.model import Model

from wakeword.detection import DetectionConfig, WakeWordDetector


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/hey_buddy.tflite")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--consecutive", type=int, default=2)
    parser.add_argument("--cooldown", type=float, default=1.5)
    parser.add_argument("--label", default=None, help="Wake word label (optional)")
    parser.add_argument("--device", type=int, default=None)
    args = parser.parse_args()

    model = Model(wakeword_models=[args.model])

    key = args.label
    if not key:
        if hasattr(model, "wakeword_models") and isinstance(model.wakeword_models, dict) and model.wakeword_models:
            key = next(iter(model.wakeword_models.keys()))
        else:
            dummy = np.zeros(1280, dtype=np.int16)
            scores = model.predict(dummy)
            if scores:
                key = next(iter(scores.keys()))
            else:
                key = "wakeword"

    detector = WakeWordDetector(
        DetectionConfig(
            threshold=args.threshold,
            consecutive_hits=args.consecutive,
            cooldown_seconds=args.cooldown,
        )
    )

    q: queue.Queue[np.ndarray] = queue.Queue()

    def callback(indata, frames, time_info, status):
        if status:
            print(status, file=sys.stderr)
        q.put(indata.copy())

    sample_rate = 16000
    block_size = 1280  # 80 ms

    with sd.InputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="int16",
        blocksize=block_size,
        callback=callback,
        device=args.device,
    ):
        print("Listening... Say 'hey buddy' to trigger.")
        while True:
            frame = q.get()
            if frame.ndim > 1:
                frame = frame[:, 0]

            scores = model.predict(frame)
            score = scores.get(key, 0.0)
            if detector.update(scores, key):
                print(f"Wake word detected (score={score:.3f}) -> do task")
                # TODO: replace with your task


if __name__ == "__main__":
    main()
