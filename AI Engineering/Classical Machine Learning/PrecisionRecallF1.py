"""
PRECISION, RECALL, AND F1 SCORE
================================

1. WHAT ARE PRECISION AND RECALL?
---------------------------------
These metrics are essential for classification, especially when classes are
imbalanced or when the cost of false positives and false negatives differs.

Confusion Matrix:
                Predicted +
                Predicted -
Actual +        TP          FN
Actual -        FP          TN

Precision:
    Of all positive predictions, how many were actually positive?
        Precision = TP / (TP + FP)

Recall (Sensitivity / True Positive Rate):
    Of all actual positives, how many did we correctly identify?
        Recall = TP / (TP + FN)

F1 Score:
    Harmonic mean of precision and recall. Balances both.
        F1 = 2 * (Precision * Recall) / (Precision + Recall)

In AI Engineering:
- Fraud detection: prefer high recall (catch frauds) even at lower precision.
- Spam filter: prefer high precision (don't mark important emails as spam).
- Medical diagnosis: trade-off depends on disease severity and test cost.

2. CORE CONCEPTS
----------------
A. Precision
   Focuses on prediction quality. High precision means few false alarms.

B. Recall
   Focuses on coverage of actual positives. High recall means few misses.

C. Trade-off
   Often increasing precision lowers recall and vice versa. The F1 score
   captures a single balanced measure.

D. F-beta Score
   Generalisation of F1 where β controls emphasis:
   - β < 1: more weight on precision.
   - β > 1: more weight on recall.
        Fβ = (1 + β²) * (Precision * Recall) / (β² * Precision + Recall)

E. Macro / Weighted / Micro Averaging
   For multi-class problems, average per-class metrics.

3. CODE IMPLEMENTATION
----------------------
"""

from typing import List, Tuple


# ---------------------------------------------------------------------------
# Metric calculations
# ---------------------------------------------------------------------------
def compute_confusion_components(y_true: List[int], y_pred: List[int], positive_label: int = 1) -> Tuple[int, int, int, int]:
    """Return (TP, FP, FN, TN)."""
    tp = sum(1 for a, p in zip(y_true, y_pred) if a == positive_label and p == positive_label)
    fp = sum(1 for a, p in zip(y_true, y_pred) if a != positive_label and p == positive_label)
    fn = sum(1 for a, p in zip(y_true, y_pred) if a == positive_label and p != positive_label)
    tn = sum(1 for a, p in zip(y_true, y_pred) if a != positive_label and p != positive_label)
    return tp, fp, fn, tn


def precision(y_true: List[int], y_pred: List[int], positive_label: int = 1) -> float:
    tp, fp, _, _ = compute_confusion_components(y_true, y_pred, positive_label)
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def recall(y_true: List[int], y_pred: List[int], positive_label: int = 1) -> float:
    tp, _, fn, _ = compute_confusion_components(y_true, y_pred, positive_label)
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


def f1_score(y_true: List[int], y_pred: List[int], positive_label: int = 1) -> float:
    p = precision(y_true, y_pred, positive_label)
    r = recall(y_true, y_pred, positive_label)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def fbeta_score(y_true: List[int], y_pred: List[int], beta: float, positive_label: int = 1) -> float:
    p = precision(y_true, y_pred, positive_label)
    r = recall(y_true, y_pred, positive_label)
    if p + r == 0:
        return 0.0
    beta_sq = beta ** 2
    return (1 + beta_sq) * p * r / (beta_sq * p + r)


# ---------------------------------------------------------------------------
# Demo: Medical test scenario
# ---------------------------------------------------------------------------
def demo_medical_test():
    """
    Disease screening: 100 patients, 10 actually sick.
    Model predicts 8 sick patients, of whom 6 are truly sick.
    """
    y_true = [1] * 10 + [0] * 90
    y_pred = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0] + [0] * 88 + [1, 1]

    tp, fp, fn, tn = compute_confusion_components(y_true, y_pred)
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    print("Medical Test Demo")
    print(f"  TP = {tp}, FP = {fp}, FN = {fn}, TN = {tn}")
    print(f"  Precision = {p:.2%}")
    print(f"  Recall    = {r:.2%}")
    print(f"  F1 Score  = {f1:.2%}")
    print("  Interpretation: Caught most sick patients but with some false alarms.")


# ---------------------------------------------------------------------------
# Demo: Precision vs Recall trade-off
# ---------------------------------------------------------------------------
def demo_tradeoff():
    """Show how a stricter classifier can increase precision at cost of recall."""
    y_true = [1, 0, 1, 1, 0, 1, 0, 0, 1, 0]

    # Model A: predicts more positives
    y_pred_a = [1, 1, 1, 1, 0, 1, 0, 0, 1, 0]
    # Model B: predicts fewer positives (stricter)
    y_pred_b = [1, 0, 1, 0, 0, 1, 0, 0, 1, 0]

    print("\nPrecision vs Recall Trade-off")
    print(f"{'Model':<10} | {'Precision':<10} | {'Recall':<10} | {'F1':<10}")
    print("-" * 50)
    for name, pred in [("A (loose)", y_pred_a), ("B (strict)", y_pred_b)]:
        print(f"{name:<10} | {precision(y_true, pred):<10.2%} | {recall(y_true, pred):<10.2%} | {f1_score(y_true, pred):<10.2%}")


# ---------------------------------------------------------------------------
# Demo: F-beta score
# ---------------------------------------------------------------------------
def demo_fbeta():
    """Compare F1, F0.5 (precision-focused), and F2 (recall-focused)."""
    y_true = [1, 0, 1, 1, 0, 1, 0, 0, 1, 0]
    y_pred = [1, 1, 1, 1, 0, 1, 0, 0, 1, 0]

    f1 = f1_score(y_true, y_pred)
    f05 = fbeta_score(y_true, y_pred, beta=0.5)
    f2 = fbeta_score(y_true, y_pred, beta=2.0)

    print("\nF-beta Scores")
    print(f"  F1   (balanced)       = {f1:.2%}")
    print(f"  F0.5 (precision bias) = {f05:.2%}")
    print(f"  F2   (recall bias)    = {f2:.2%}")


# ---------------------------------------------------------------------------
# Demo: Multi-class metrics (macro-average)
# ---------------------------------------------------------------------------
def demo_multiclass():
    """Compute macro precision, recall, F1 for a 3-class problem."""
    y_true = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0]
    y_pred = [0, 1, 2, 0, 1, 1, 0, 2, 2, 0]

    precisions = []
    recalls = []
    f1s = []

    for label in sorted(set(y_true)):
        # Treat current label as positive, all others as negative
        binary_true = [1 if y == label else 0 for y in y_true]
        binary_pred = [1 if p == label else 0 for p in y_pred]
        precisions.append(precision(binary_true, binary_pred))
        recalls.append(recall(binary_true, binary_pred))
        f1s.append(f1_score(binary_true, binary_pred))

    macro_precision = sum(precisions) / len(precisions)
    macro_recall = sum(recalls) / len(recalls)
    macro_f1 = sum(f1s) / len(f1s)

    print("\nMulti-class Macro-average Demo")
    print(f"  Macro Precision = {macro_precision:.2%}")
    print(f"  Macro Recall    = {macro_recall:.2%}")
    print(f"  Macro F1        = {macro_f1:.2%}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_medical_test()
    demo_tradeoff()
    demo_fbeta()
    demo_multiclass()
