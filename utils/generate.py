"""
Multi-label emotion classification on GoEmotions with an instruction-tuned LLM.

Adapted from the AG News (single-label, A/B/C/D) example. Main differences:
  * Multi-label: the model answers with one or more emotion NAMES (comma-separated)
    instead of a single letter, and the parser returns a list of label ids.
  * Label granularity: the full 28 GoEmotions labels, or the 7 Ekman groups
    (much easier for small models).
  * Evaluation: micro/macro F1, precision, recall, exact-match accuracy, Jaccard,
    and per-label scores instead of plain accuracy.
"""
