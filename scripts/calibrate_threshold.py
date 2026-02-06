#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from openwakeword.model import Model

from wakeword.audio import load_wav, frame_audio, pcm16_from_float


def max_score_for_file(model: Model, path: Path) -> float:
    audio = load_wav(str(path), target_sr=16000).samples
    pcm = pcm16_from_float(audio)
    max_score = 0.0
    for frame in frame_audio(pcm, frame_size=1280, hop=1280):
        scores = model.predict(frame)
        if scores:
            max_score = max(max_score, max(scores.values()))
    return max_score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/hey_buddy.tflite")
    parser.add_argument("--positive", default="data/positive")
    parser.add_argument("--negative", default="data/negative")
    parser.add_argument("--target-far", type=float, default=0.01)
    args = parser.parse_args()

    model = Model(wakeword_models=[args.model])

    pos_files = sorted(Path(args.positive).glob("*.wav"))
    neg_files = sorted(Path(args.negative).glob("*.wav"))
    if not pos_files:
        raise RuntimeError("No positive wav files found")
    if not neg_files:
        raise RuntimeError("No negative wav files found")

    pos_scores = np.array([max_score_for_file(model, p) for p in pos_files])
    neg_scores = np.array([max_score_for_file(model, n) for n in neg_files])

    thresholds = np.arange(0.1, 0.91, 0.01)
    best = None

    for t in thresholds:
        frr = np.mean(pos_scores < t)  # miss rate on positives
        far = np.mean(neg_scores >= t)  # false accepts on negatives
        score = frr + far
        if best is None or score < best[0]:
            best = (score, t, frr, far)

    print(f"Best (min FRR+FAR) threshold={best[1]:.2f} FRR={best[2]:.3f} FAR={best[3]:.3f}")

    # Target FAR-based threshold
    candidates = []
    for t in thresholds:
        frr = np.mean(pos_scores < t)
        far = np.mean(neg_scores >= t)
        if far <= args.target_far:
            candidates.append((t, frr, far))

    if candidates:
        t, frr, far = min(candidates, key=lambda x: x[0])
        print(f"Target FAR<= {args.target_far:.3f}: threshold={t:.2f} FRR={frr:.3f} FAR={far:.3f}")
    else:
        print("No threshold meets target FAR. Collect more negative data or retrain.")


if __name__ == "__main__":
    main()
