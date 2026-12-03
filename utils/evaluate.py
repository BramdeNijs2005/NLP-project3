"""Evaluate one generate.py run from its prediction files and save the scores.

Called automatically at the end of jobs/generate.sh. Can also be run by hand from any folder:
    python utils/evaluate.py --model_name llama-3b-instruct --tag few-shot-28-shuffled

Reads   <predictions_path>/<model_name>_<tag>_<fold>.json   (one file per fold)
Writes  <results_path>/<model_name>_<tag>.json   per-fold scores, mean/std, per-label F1, run info
        <results_path>/results.csv               one row per evaluated run (appended)
"""
import argparse
import csv
import glob
import json
import os
import subprocess
from collections import Counter
from datetime import datetime

import numpy as np
from sklearn.metrics import f1_score

from eval_analysis_utils import evaluate_predictions, to_multi_hot

LABEL_NAMES = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion",
    "curiosity", "desire", "disappointment", "disapproval", "disgust", "embarrassment",
    "excitement", "fear", "gratitude", "grief", "joy", "love", "nervousness", "optimism",
    "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral",
]


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--tag", required=True, help="e.g. 0-shot, few-shot-28-shuffled")
    # Defaults are relative to the repo root, so the script works from any folder
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--predictions_path", default=os.path.join(repo_root, "predictions"))
    parser.add_argument("--results_path", default=os.path.join(repo_root, "results"))
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.predictions_path, f"{args.model_name}_{args.tag}_[0-9]*.json")))
    if not files:
        raise SystemExit(f"No prediction files found for {args.model_name}_{args.tag} in {args.predictions_path}")

    # Per-fold scores with the shared evaluation function
    per_fold = evaluate_predictions(args.predictions_path, args.model_name, args.tag, print_results=True)
    metrics = ["accuracy", "precision", "recall", "f1", "micro_f1"]
    summary = {m: {"mean": float(np.mean([r[m] for r in per_fold.values()])),
                   "std": float(np.std([r[m] for r in per_fold.values()], ddof=1)) if len(per_fold) > 1 else 0.0}
               for m in metrics}

    # Pooled over all folds: per-label F1 and what the model actually answers
    gold, pred, raw = [], [], []
    for f in files:
        for v in json.load(open(f)).values():
            gold.append(v["label"]); pred.append(v["predicted_label"]); raw.append(v["generated_string"])
    g, p = to_multi_hot(gold), to_multi_hot(pred)
    per_label = dict(zip(LABEL_NAMES, map(float, f1_score(g, p, average=None, zero_division=0))))
    invalid = sum(1 for s in raw if not any(name in s.lower() for name in LABEL_NAMES))
    behaviour = {
        "n_comments": len(gold),
        "labels_per_answer": float(p.sum(axis=1).mean()),
        "labels_per_comment_gold": float(g.sum(axis=1).mean()),
        # answers without any valid label; the parser scores these as neutral
        "invalid_answer_rate": invalid / len(raw),
        "neutral_predicted_rate": float(p[:, LABEL_NAMES.index("neutral")].mean()),
        "neutral_gold_rate": float(g[:, LABEL_NAMES.index("neutral")].mean()),
        "top_answers": Counter(s.strip()[:40] for s in raw).most_common(10),
    }

    run_info = {
        "model_name": args.model_name,
        "tag": args.tag,
        "folds": sorted(per_fold),
        "git_commit": git_commit(),   # identifies the prompt/code version that produced the predictions
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
    }

    os.makedirs(args.results_path, exist_ok=True)
    out_json = os.path.join(args.results_path, f"{args.model_name}_{args.tag}.json")
    with open(out_json, "w") as f:
        json.dump({"run": run_info, "summary": summary, "per_fold": per_fold,
                   "behaviour": behaviour, "per_label_f1": per_label}, f, indent=2)

    row = {**{k: v for k, v in run_info.items() if k != "folds"}, "n_folds": len(per_fold),
           "macro_f1_mean": round(summary["f1"]["mean"], 4), "macro_f1_std": round(summary["f1"]["std"], 4),
           "micro_f1_mean": round(summary["micro_f1"]["mean"], 4),
           "exact_match_mean": round(summary["accuracy"]["mean"], 4),
           "invalid_answer_rate": round(behaviour["invalid_answer_rate"], 4),
           "neutral_predicted_rate": round(behaviour["neutral_predicted_rate"], 4)}
    out_csv = os.path.join(args.results_path, "results.csv")
    new_file = not os.path.exists(out_csv)
    with open(out_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)

    print(f"\n{args.model_name} {args.tag}: macro-F1 {summary['f1']['mean']:.3f} ± {summary['f1']['std']:.3f} | "
          f"micro-F1 {summary['micro_f1']['mean']:.3f} | invalid answers {behaviour['invalid_answer_rate']:.1%} | "
          f"neutral predicted {behaviour['neutral_predicted_rate']:.1%} (gold {behaviour['neutral_gold_rate']:.1%})")
    print(f"saved {out_json} and appended to {out_csv}")


if __name__ == "__main__":
    main()
