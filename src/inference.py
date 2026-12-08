"""Inference for the Messy Mashup genre classifier (fine-tuned Audio Spectrogram Transformer).

This is the sliding-window inference from notebooks/messy-mashup-final.ipynb, moved into a reusable module:
audio is resampled to 16 kHz, cut into 10-second crops (3 time shifts x 12 crops = 36 crops), each crop is
peak-normalised and scored by AST, and the crop logits are averaged, weighted by each crop's top softmax
probability. The class with the highest averaged logit is the prediction.

Usage
-----
Single file:
    python -m src.inference --checkpoint ast_model_2.pth --audio clip.wav

Whole test set -> submission CSV (same format as the competition):
    python -m src.inference --checkpoint ast_model_2.pth --test-csv messy_mashup/test.csv \
        --data-root messy_mashup --out submission.csv

The trained checkpoint is not stored in this repo (it is ~345 MB).
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

import librosa
import numpy as np
import torch
from transformers import ASTFeatureExtractor, ASTForAudioClassification

BASE_CHECKPOINT = "MIT/ast-finetuned-audioset-10-10-0.4593"
SAMPLE_RATE = 16_000
CLIP_SECONDS = 10
GENRES = ["blues", "classical", "country", "disco", "hiphop",
          "jazz", "metal", "pop", "reggae", "rock"]
ID2LABEL = dict(enumerate(GENRES))


@dataclass
class Prediction:
    genre: str
    probabilities: dict[str, float]


def load_model(checkpoint: str | None, device: str | torch.device | None = None):
    """Build AST with a 10-genre head and load fine-tuned weights from a state_dict file.

    checkpoint=None loads only the AudioSet base with an untrained head (useful for smoke tests, not for real use).
    """
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    extractor = ASTFeatureExtractor.from_pretrained(BASE_CHECKPOINT)
    model = ASTForAudioClassification.from_pretrained(
        BASE_CHECKPOINT,
        num_labels=len(GENRES),
        id2label=ID2LABEL,
        label2id={g: i for i, g in ID2LABEL.items()},
        ignore_mismatched_sizes=True,
    )
    if checkpoint:
        state = torch.load(checkpoint, map_location=device)
        model.load_state_dict(state)
    model.to(device).eval()
    return model, extractor, device


def make_crops(audio: np.ndarray, sr: int = SAMPLE_RATE, shifts: int = 3, crops_per_shift: int = 12):
    """Return the list of 10-second crops used for test-time averaging (zero-pads clips shorter than 10 s)."""
    crop_len = CLIP_SECONDS * sr
    if len(audio) < crop_len:
        audio = np.pad(audio, (0, crop_len - len(audio)))
    step = max((len(audio) - crop_len) // (crops_per_shift - 1), 1)
    crops = []
    for s in range(shifts):
        shifted = np.roll(audio, int((len(audio) / shifts) * s))
        for i in range(crops_per_shift):
            seg = shifted[i * step: i * step + crop_len]
            if len(seg) < crop_len:  # can only happen at the very end of short clips
                seg = np.pad(seg, (0, crop_len - len(seg)))
            crops.append(seg / (np.max(np.abs(seg)) + 1e-6))
    return crops


@torch.no_grad()
def predict_waveform(audio: np.ndarray, model, extractor, device, batch_size: int = 12) -> Prediction:
    """Predict the genre of a 16 kHz mono waveform."""
    crops = make_crops(audio)
    logits_list = []
    for i in range(0, len(crops), batch_size):
        inputs = extractor(crops[i:i + batch_size], sampling_rate=SAMPLE_RATE, return_tensors="pt")
        logits_list.append(model(inputs["input_values"].to(device)).logits.float().cpu())
    logits = torch.cat(logits_list)                      # [n_crops, 10]
    weights = torch.softmax(logits, dim=1).max(dim=1).values  # confidence of each crop
    final = (logits * weights[:, None]).sum(0) / weights.sum()
    probs = torch.softmax(final, dim=0)
    return Prediction(
        genre=ID2LABEL[int(final.argmax())],
        probabilities={g: round(float(probs[i]), 4) for i, g in ID2LABEL.items()},
    )


def predict_file(path: str, model, extractor, device) -> Prediction:
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    return predict_waveform(audio, model, extractor, device)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="fine-tuned AST state_dict (.pth)")
    ap.add_argument("--audio", help="a single audio file to classify")
    ap.add_argument("--test-csv", help="competition test.csv with columns id, filename")
    ap.add_argument("--data-root", default=".", help="folder that test.csv filenames are relative to")
    ap.add_argument("--out", default="submission.csv")
    args = ap.parse_args()
    if not (args.audio or args.test_csv):
        ap.error("pass --audio or --test-csv")

    model, extractor, device = load_model(args.checkpoint)

    if args.audio:
        pred = predict_file(args.audio, model, extractor, device)
        print(pred.genre)
        for g, p in sorted(pred.probabilities.items(), key=lambda kv: -kv[1])[:3]:
            print(f"  {g:<10} {p:.3f}")

    if args.test_csv:
        import pandas as pd
        from tqdm import tqdm

        test_df = pd.read_csv(args.test_csv)
        genres = [predict_file(os.path.join(args.data_root, f), model, extractor, device).genre
                  for f in tqdm(test_df["filename"])]
        pd.DataFrame({"id": test_df["id"], "genre": genres}).to_csv(args.out, index=False)
        print(f"wrote {len(genres)} predictions to {args.out}")


if __name__ == "__main__":
    main()
