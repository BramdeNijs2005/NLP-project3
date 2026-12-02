import os
import json
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import MultiLabelBinarizer

NUM_LABELS = 28


def to_multi_hot(label_lists, num_labels=NUM_LABELS):
    """Turn lists of label ids (e.g. [[3, 27], [], [0]]) into a 0/1 matrix of shape (n, num_labels).
    A single int is treated as a one-label list; an empty list (unparseable output) stays all zeros."""
    label_lists = [[l] if isinstance(l, (int, np.integer)) else l for l in label_lists]
    return MultiLabelBinarizer(classes=list(range(num_labels))).fit_transform(label_lists)


def evaluate_predictions(output_path, model_name, instruction_type, print_results=True):
    """A function that processes the predictions given the path you have used to save
    the predictions and the model name and instruction type you have used,
    and returns the classification scores for each assessed fold.

    Multi-label: "label" and "predicted_label" are lists of label ids per example.
    "accuracy" is exact match (all 28 labels must be correct)."""
    predictions = os.listdir(output_path)
    predictions = [p for p in predictions if (model_name + "_") in p and instruction_type in p]

    #Load predictions
    predictions_list = [(p.split("_")[-1].replace(".json", ""), json.load(open(f"{output_path}/{p}", "r"))) for p in predictions]

    dict_performance = {}
    p = []
    for i in range(len(predictions_list)):
        fold, predictions = predictions_list[i]
        p.append(predictions)

        preds = []
        gold = []
        for v in predictions.values():
            preds.append(v["predicted_label"])
            gold.append(v["label"])

        gold = to_multi_hot(gold)
        preds = to_multi_hot(preds)

        dict_performance[fold] = {
            "accuracy": accuracy_score(gold, preds),
            "precision": precision_score(gold, preds, average="macro", zero_division=0),
            "recall": recall_score(gold, preds, average="macro", zero_division=0),
            "f1": f1_score(gold, preds, average="macro", zero_division=0),
            "micro_f1": f1_score(gold, preds, average="micro", zero_division=0),
            "unparseable_rate": float((preds.sum(axis=1) == 0).mean()),
        }

    if print_results:
        for fold, result in dict_performance.items():
            print(f"Fold {fold}:")
            print(f"Accuracy (exact match): {result['accuracy']}")
            print(f"Precision: {result['precision']}")
            print(f"Recall: {result['recall']}")
            print(f"F1: {result['f1']}")
            print(f"Micro F1: {result['micro_f1']}")
            print(f"Unparseable: {result['unparseable_rate']}")
            print("--------------------------------")

    return dict_performance
