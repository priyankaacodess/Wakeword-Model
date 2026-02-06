#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import yaml
from audiomentations import (
    AddBackgroundNoise,
    AddGaussianNoise,
    Gain,
    PitchShift,
    Shift,
    TimeStretch,
    Compose,
)

from wakeword.audio import load_wav, save_wav


def build_augmenter(cfg: dict) -> Compose:
    ops = []

    if cfg.get("add_gaussian_noise", True):
        ops.append(AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.01, p=0.5))
    if cfg.get("time_stretch", True):
        ops.append(TimeStretch(min_rate=0.9, max_rate=1.1, p=0.5))
    if cfg.get("pitch_shift", True):
        ops.append(PitchShift(min_semitones=-1.0, max_semitones=1.0, p=0.5))
    if cfg.get("gain", True):
        ops.append(Gain(min_gain_db=-6, max_gain_db=6, p=0.5))
    if cfg.get("shift", True):
        ops.append(Shift(min_shift=-0.1, max_shift=0.1, p=0.5))

    noise_dir = cfg.get("background_noise_dir")
    if cfg.get("add_background_noise", False) and noise_dir and Path(noise_dir).exists():
        noise_files = list(Path(noise_dir).glob("*.wav"))
        if noise_files:
            ops.append(AddBackgroundNoise(sounds_path=noise_dir, min_snr_db=5, max_snr_db=20, p=0.5))

    return Compose(ops)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--in", dest="in_dir", default="data/positive")
    parser.add_argument("--out", dest="out_dir", default="data/augmented")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    aug_cfg = cfg.get("augmentation", {})
    copies = int(aug_cfg.get("copies_per_clip", 4))

    augmenter = build_augmenter(aug_cfg)

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wavs = sorted(in_dir.glob("*.wav"))
    if not wavs:
        raise RuntimeError(f"No wavs found in {in_dir}")

    for wav in wavs:
        audio = load_wav(str(wav), target_sr=16000).samples
        for i in range(copies):
            augmented = augmenter(audio, sample_rate=16000)
            # Ensure fixed length by trimming or padding to original length
            if len(augmented) > len(audio):
                augmented = augmented[: len(audio)]
            elif len(augmented) < len(audio):
                pad = len(audio) - len(augmented)
                augmented = np.pad(augmented, (0, pad), mode="constant")

            out_path = out_dir / f"{wav.stem}_aug_{i:03d}.wav"
            save_wav(str(out_path), augmented, sample_rate=16000)


if __name__ == "__main__":
    main()
