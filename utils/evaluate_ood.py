"""Out-of-domain evaluation: GoEmotions (Reddit) -> dair-ai/emotion (tweets).

Main score: EXACT labels. The model predicts GoEmotions labels as usual; we score only the
6 labels the tweets have (sadness, joy, love, anger, fear, surprise), with their exact names,
and compute the in-domain baseline on the same 6 labels. Secondary check: Ekman level (below).

GoEmotions has 28 labels, the tweets have 6 (sadness, joy, love, anger, fear, surprise).
To compare them, both the gold labels and the predictions are mapped to Ekman's basic
emotions with the official GoEmotions mapping (e.g. admiration/gratitude/love -> joy,
annoyance/disapproval -> anger). We score the 5 Ekman emotions that BOTH datasets have:
anger, fear, joy, sadness, surprise (the tweets have no disgust and no neutral).

The in-domain baseline is computed the same way (same mapping, same 5 emotions) on the
existing GoEmotions predictions, so the drop = in-domain Ekman-F1 - out-of-domain Ekman-F1.

    python utils/evaluate_ood.py                    # all models, 0-shot, 3 folds
    python utils/evaluate_ood.py --tag 0-shot --models llama-3b-instruct llama-3b-instruct-ft-lora

Writes results/ood/<model>_<data>-<tag>.json and results/ood/ood_results.csv
"""
import argparse
import csv
import json
import os
from collections import Counter

import numpy as np
from sklearn.metrics import f1_score

GOEMOTIONS_LABELS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion",
    "curiosity", "desire", "disappointment", "disapproval", "disgust", "embarrassment",
    "excitement", "fear", "gratitude", "grief", "joy", "love", "nervousness", "optimism",
    "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral",
]
# Official GoEmotions Ekman mapping (ekman_mapping.json); neutral stays neutral
EKMAN_MAPPING = {
    "anger": ["anger", "annoyance", "disapproval"],
    "disgust": ["disgust"],
    "fear": ["fear", "nervousness"],
    "joy": ["joy", "amusement", "approval", "excitement", "gratitude", "love", "optimism",
            "relief", "pride", "admiration", "desire", "caring"],
    "sadness": ["sadness", "disappointment", "embarrassment", "grief", "remorse"],
    "surprise": ["surprise", "realization", "confusion", "curiosity"],
    "neutral": ["neutral"],
}
TO_EKMAN = {fine: coarse for coarse, fines in EKMAN_MAPPING.items() for fine in fines}
EKMAN = list(EKMAN_MAPPING)                                   # 7 groups incl. neutral
SHARED = ["anger", "fear", "joy", "sadness", "surprise"]      # Ekman groups in both datasets
DAIR = ["sadness", "joy", "love", "anger", "fear", "surprise"]  # exact labels of the tweet data
DEFAULT_MODELS = ["qwen-0.5b-instruct", "qwen-1.7b", "llama-3b-instruct",
                  "qwen-0.5b-instruct-ft-lora", "qwen-1.7b-ft-lora", "llama-3b-instruct-ft-lora"]


def to_ekman_matrix(label_id_lists):
    """[[ids], ...] (GoEmotions label ids) -> (n, 7) 0/1 matrix over the Ekman groups."""
    y = np.zeros((len(label_id_lists), len(EKMAN)), dtype=int)
    for row, ids in enumerate(label_id_lists):
        for i in ids:
            y[row, EKMAN.index(TO_EKMAN[GOEMOTIONS_LABELS[i]])] = 1
    return y


def to_fine_matrix(label_id_lists):
    """[[ids], ...] -> (n, 28) 0/1 matrix over the GoEmotions labels."""
    y = np.zeros((len(label_id_lists), len(GOEMOTIONS_LABELS)), dtype=int)
    for row, ids in enumerate(label_id_lists):
        y[row, list(ids)] = 1
    return y


def score_file(path):
    """Exact-label (6 dair labels) and Ekman scores for one prediction file (one fold)."""
    d = list(json.load(open(path)).values())
    gf = to_fine_matrix([v["label"] for v in d])
    pf = to_fine_matrix([v["predicted_label"] for v in d])
    dc = [GOEMOTIONS_LABELS.index(x) for x in DAIR]
    g6, p6 = gf[:, dc], pf[:, dc]
    has6 = g6.sum(1) > 0
    exact = {
        "macro_f1_exact": float(f1_score(g6, p6, average="macro", zero_division=0)),
        "hit_rate_exact": float((g6[has6] & p6[has6]).any(1).mean()),
        "per_label_f1_exact": dict(zip(DAIR, map(float, f1_score(g6, p6, average=None, zero_division=0)))),
        "no_valid_label_rate": float((pf.sum(1) == 0).mean()),
    }
    g = to_ekman_matrix([v["label"] for v in d])
    p = to_ekman_matrix([v["predicted_label"] for v in d])
    cols = [EKMAN.index(e) for e in SHARED]
    gs, ps = g[:, cols], p[:, cols]
    has_gold = gs.sum(1) > 0               # comments with at least one shared emotion
    return {
        "n": len(d), **exact,
        "macro_f1_shared": float(f1_score(gs, ps, average="macro", zero_division=0)),
        "micro_f1_shared": float(f1_score(gs, ps, average="micro", zero_division=0)),
        # share of texts (with a shared gold emotion) whose gold emotion is among the predicted ones
        "hit_rate": float((gs[has_gold] & ps[has_gold]).any(1).mean()),
        "neutral_predicted_rate": float(p[:, EKMAN.index("neutral")].mean()),
        "per_emotion_f1": dict(zip(SHARED, map(float, f1_score(gs, ps, average=None, zero_division=0)))),
    }, d


def summarise(paths):
    folds, raw = [], []
    for path in paths:
        s, d = score_file(path)
        folds.append(s)
        raw += [v["generated_string"] for v in d]
    mean = lambda k: float(np.mean([f[k] for f in folds]))
    sd = lambda k: float(np.std([f[k] for f in folds], ddof=1)) if len(folds) > 1 else 0.0
    return {
        "n_folds": len(folds), "n_texts_per_fold": folds[0]["n"],
        "macro_f1_exact": {"mean": mean("macro_f1_exact"), "std": sd("macro_f1_exact")},
        "hit_rate_exact": mean("hit_rate_exact"),
        "no_valid_label_rate": mean("no_valid_label_rate"),
        "per_label_f1_exact": {x: float(np.mean([f["per_label_f1_exact"][x] for f in folds])) for x in DAIR},
        "macro_f1_shared": {"mean": mean("macro_f1_shared"), "std": sd("macro_f1_shared")},
        "micro_f1_shared": {"mean": mean("micro_f1_shared"), "std": sd("micro_f1_shared")},
        "hit_rate": mean("hit_rate"),
        "neutral_predicted_rate": mean("neutral_predicted_rate"),
        "per_emotion_f1": {e: float(np.mean([f["per_emotion_f1"][e] for f in folds])) for e in SHARED},
        "top_answers": Counter(s.strip()[:40] for s in raw).most_common(10),
    }


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--tag", default="0-shot", help="in-domain tag, e.g. 0-shot or few-shot-28-shuffled")
    parser.add_argument("--ood_tag", default=None,
                        help="out-of-domain tag if different, e.g. dair-labels-0-shot (default: same as --tag)")
    parser.add_argument("--data", default="dair-emotion")
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--predictions_path", default=os.path.join(repo_root, "predictions"))
    parser.add_argument("--results_path", default=os.path.join(repo_root, "results", "ood"))
    args = parser.parse_args()
    os.makedirs(args.results_path, exist_ok=True)

    ood_tag = args.ood_tag or args.tag
    rows = []
    for model in args.models:
        ood_paths = [os.path.join(args.predictions_path, "ood", f"{model}_{args.data}-{ood_tag}_{f}.json")
                     for f in range(args.folds)]
        ind_paths = [os.path.join(args.predictions_path, f"{model}_{args.tag}_{f}.json") for f in range(args.folds)]
        if not all(map(os.path.exists, ood_paths)):
            print(f"skip {model}: missing out-of-domain predictions ({ood_paths[0]} ...)")
            continue
        ood = summarise(ood_paths)
        ind = summarise(ind_paths) if all(map(os.path.exists, ind_paths)) else None

        out = {"model": model, "in_domain_tag": args.tag, "ood_tag": ood_tag, "data": args.data,
               "out_of_domain": ood, "in_domain": ind,
               "drop_exact": (ind["macro_f1_exact"]["mean"] - ood["macro_f1_exact"]["mean"]) if ind else None,
               "drop_ekman": (ind["macro_f1_shared"]["mean"] - ood["macro_f1_shared"]["mean"]) if ind else None}
        with open(os.path.join(args.results_path, f"{model}_{args.data}-{ood_tag}.json"), "w") as f:
            json.dump(out, f, indent=2)

        rows.append({
            "model": model, "ood_tag": ood_tag, "data": args.data, "n_folds": ood["n_folds"],
            "in_domain_exact_macro_f1": round(ind["macro_f1_exact"]["mean"], 4) if ind else "",
            "ood_exact_macro_f1": round(ood["macro_f1_exact"]["mean"], 4),
            "ood_exact_macro_f1_std": round(ood["macro_f1_exact"]["std"], 4),
            "drop_exact": round(out["drop_exact"], 4) if ind else "",
            "ood_hit_rate_exact": round(ood["hit_rate_exact"], 4),
            "ood_no_valid_label": round(ood["no_valid_label_rate"], 4),
            "ood_neutral_predicted": round(ood["neutral_predicted_rate"], 4),
            **{f"ood_f1_{x}": round(ood["per_label_f1_exact"][x], 4) for x in DAIR},
            "in_domain_ekman_macro_f1": round(ind["macro_f1_shared"]["mean"], 4) if ind else "",
            "ood_ekman_macro_f1": round(ood["macro_f1_shared"]["mean"], 4),
            "drop_ekman": round(out["drop_ekman"], 4) if ind else "",
        })

    if not rows:
        raise SystemExit("No out-of-domain predictions found.")
    csv_path = os.path.join(args.results_path, "ood_results.csv")
    new_file = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:   # appended, so the 28-label and 6-label runs end up in one table
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new_file:
            writer.writeheader()
        writer.writerows(rows)

    print(f"\nOut-of-domain run: {ood_tag}   (main score: macro-F1 over the exact labels {', '.join(DAIR)})")
    print(f"{'model':28} {'in-domain':>10} {'out-of-domain':>15} {'drop':>7} {'hit rate':>9} {'no label':>9} {'neutral':>8} {'| Ekman in/out':>15}")
    for r in rows:
        print(f"{r['model']:28} {str(r['in_domain_exact_macro_f1']):>10} "
              f"{r['ood_exact_macro_f1']:>8} ± {r['ood_exact_macro_f1_std']:<5} {str(r['drop_exact']):>7} "
              f"{r['ood_hit_rate_exact']:>9} {r['ood_no_valid_label']:>9} {r['ood_neutral_predicted']:>8} "
              f"| {r['in_domain_ekman_macro_f1']} / {r['ood_ekman_macro_f1']}")
    print(f"\nsaved {csv_path}")


if __name__ == "__main__":
    main()
