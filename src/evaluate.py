"""Sequence-level scoring, as in the Telemanom paper.

- A labelled anomaly counts as a true positive if ANY flagged range overlaps it.
- A labelled anomaly with no overlapping flag is a false negative.
- A flagged range that overlaps no labelled anomaly is a false positive.
Point-wise accuracy would be meaningless here: anomalies are a few % of timesteps.
"""


def _overlaps(a, b) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def score_channel(predicted, labelled):
    tp = sum(any(_overlaps(l, p) for p in predicted) for l in labelled)
    fn = len(labelled) - tp
    fp = sum(not any(_overlaps(p, l) for l in labelled) for p in predicted)
    return {"tp": tp, "fp": fp, "fn": fn}


def summarise(counts: dict) -> dict:
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {**counts, "precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}
