# Wakeword: "hey buddy" (openWakeWord)

This repo scaffolds a local, end-to-end pipeline to:
1) generate a wake-word dataset with ElevenLabs,
2) augment it for robustness,
3) calibrate thresholds,
4) run a live mic listener that triggers on "hey buddy".

> Note: Training a custom openWakeWord model uses the official openWakeWord training notebooks. This repo prepares the dataset and a strong inference loop. Once you export a `.tflite` model, drop it into `models/hey_buddy.tflite` and run the listener.

## 1) Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

If `pip install -e .` fails with a pyproject editable error on older pip, upgrade pip:

```bash
python -m pip install --upgrade pip
```

## 2) Configure ElevenLabs

Export your API key:

```bash
export ELEVENLABS_API_KEY="YOUR_KEY"
```

List voices and pick IDs:

```bash
python scripts/list_voices.py
```

Update `config/config.yaml` with your `voice_ids` and any text variations you want.

## 3) Generate Positive Samples (ElevenLabs)

```bash
python scripts/gen_positive.py --copies 6 --jitter
```

Outputs to `data/positive/`.

Tip: more voices + more variations = better generalization.

## 4) Add Your Own Voice (Recommended)

Record real clips of **you** saying “hey buddy” at different distances and volumes.
Put them in `data/positive/` too. This drastically improves real-world accuracy.

## 5) Record Negative Samples

Record anything except the wake word:

```bash
python scripts/record_negative.py --duration 5 --count 50
```

Optional: Add background noise WAV files to `data/noise/`.

## 6) Augment Positive Samples

```bash
python scripts/augment.py
```

Outputs to `data/augmented/`. Use these in training to improve robustness.

## 7) Train the Model (openWakeWord)

Use the official openWakeWord **automatic training** notebook (Colab or local Jupyter). Feed it:
- Positives: `data/positive/` + `data/augmented/`
- Negatives: `data/negative/`

Export the model as `models/hey_buddy.tflite`.

## 8) Calibrate Threshold

```bash
python scripts/calibrate_threshold.py \
  --positive data/positive \
  --negative data/negative \
  --model models/hey_buddy.tflite
```

Use the recommended threshold for live detection.

## 9) Live Mic Detection

```bash
python scripts/infer_mic.py --model models/hey_buddy.tflite --threshold 0.5
```

When you say “hey buddy”, it should print a trigger line.

If you see no triggers and the model key is different, pass `--label <wakeword_name>`.

---

## Files

- `scripts/gen_positive.py`: generates positive samples via ElevenLabs.
- `scripts/record_negative.py`: records negative samples from mic.
- `scripts/augment.py`: data augmentation.
- `scripts/calibrate_threshold.py`: recommends detection threshold.
- `scripts/infer_mic.py`: live wake-word listener.
- `scripts/infer_file.py`: offline test for a WAV file.

## Troubleshooting

- If detection misses your voice, add 20–50 recordings of **your** voice and retrain.
- If false triggers happen, raise the threshold or add more negative data.
- Always use 16 kHz mono WAV for training/inference.
