"""Download the out-of-domain test set (dair-ai/emotion, tweets) and save it in GoEmotions format.

Run ONCE on the Snellius LOGIN node (it has internet), from the repo root:
    source jobs/env.sh
    python utils/download_ood.py

Writes data/ood/dair_emotion_test.csv with the same columns as the GoEmotions CSVs
(text, example_very_unclear, 28 emotion columns) plus `dair_label`. Each tweet has one
label (sadness, joy, love, anger, fear, surprise); all six are also GoEmotions labels,
so the matching GoEmotions column is set to 1. generate.py can then run on it unchanged.
"""
import os

import pandas as pd
from datasets import load_dataset

GOEMOTIONS_LABELS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion",
    "curiosity", "desire", "disappointment", "disapproval", "disgust", "embarrassment",
    "excitement", "fear", "gratitude", "grief", "joy", "love", "nervousness", "optimism",
    "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral",
]


def to_goemotions_format(texts, label_ids, label_names):
    """One row per text, a 0/1 column per GoEmotions label, the dair label set to 1."""
    df = pd.DataFrame({"text": texts, "example_very_unclear": False})
    for name in GOEMOTIONS_LABELS:
        df[name] = 0
    df["dair_label"] = [label_names[i] for i in label_ids]
    for name in set(df["dair_label"]):
        if name not in GOEMOTIONS_LABELS:
            raise ValueError(f"dair label {name!r} is not a GoEmotions label")
        df.loc[df["dair_label"] == name, name] = 1
    return df


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(repo_root, "data", "ood")
    os.makedirs(out_dir, exist_ok=True)

    ds = load_dataset("dair-ai/emotion", "split")
    test = ds["test"]
    label_names = test.features["label"].names   # ['sadness', 'joy', 'love', 'anger', 'fear', 'surprise']
    df = to_goemotions_format(test["text"], test["label"], label_names)

    out_path = os.path.join(out_dir, "dair_emotion_test.csv")
    df.to_csv(out_path, index=False)
    print(f"saved {len(df)} tweets to {out_path}")
    print(df["dair_label"].value_counts().to_string())


if __name__ == "__main__":
    main()
