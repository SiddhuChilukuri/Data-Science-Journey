"""
ROC CURVE AND AUC
=================

1. WHAT IS ROC-AUC?
-------------------
ROC (Receiver Operating Characteristic) curve plots the True Positive Rate
(Recall) against the False Positive Rate at various classification thresholds.

AUC (Area Under the Curve) summarises the ROC curve into a single number:
- 1.0   = perfect classifier
- 0.5   = random guessing
- < 0.5 = worse than random (rare in practice)

In AI Engineering:
- Evaluate ranking ability of models (e.g., fraud detection, ad click prediction).
- Compare models independent of a single threshold.
- Useful when class distribution is imbalanced.

2. CORE CONCEPTS
----------------
A. True Positive Rate (TPR / Recall / Sensitivity)
        TPR = TP / (TP + FN)

B. False Positive Rate (FPR)
        FPR = FP / (FP + TN)

C. ROC Curve
   Plot TPR (y-axis) vs FPR (x-axis) as the classification threshold varies.
   Lowering the threshold → more positives predicted → higher TPR and FPR.

D. AUC Interpretation
   AUC can be interpreted as the probability that the model ranks a randomly
   chosen positive instance higher than a randomly chosen negative instance.

E. When to Use ROC vs Precision-Recall
   - ROC-AUC is good for balanced datasets or when both classes matter.
   - PR-AUC is better for highly imbalanced datasets where the positive class is rare.

3. CODE IMPLEMENTATION
----------------------
Manual implementation of ROC curve and AUC using the trapezoidal rule.
"""

from typing import List, Tuple


# ---------------------------------------------------------------------------
# ROC and AUC
# ---------------------------------------------------------------------------
def compute_roc_curve(
    y_true: List[int], scores: List[float]
) -> Tuple[List[float], List[float], List[float]]:
    """
    Compute ROC curve points given true labels and predicted scores.
    Returns (thresholds, fpr_list, tpr_list).
    """
    # Combine and sort by score descending
    paired = sorted(zip(scores, y_true), key=lambda x: x[0], reverse=True)

    n_positive = sum(y_true)
    n_negative = len(y_true) - n_positive

    tp = 0
    fp = 0
    fpr_list = [0.0]
    tpr_list = [0.0]
    thresholds = [float("inf")]

    prev_score = None
    for score, label in paired:
        if score != prev_score and prev_score is not None:
            thresholds.append(prev_score)
            fpr_list.append(fp / n_negative)
            tpr_list.append(tp / n_positive)

        if label == 1:
            tp += 1
        else:
            fp += 1
        prev_score = score

    # Add final point
    thresholds.append(prev_score)
    fpr_list.append(fp / n_negative)
    tpr_list.append(tp / n_positive)

    return thresholds, fpr_list, tpr_list


def compute_auc(fpr: List[float], tpr: List[float]) -> float:
    """Compute AUC using the trapezoidal rule."""
    auc = 0.0
    for i in range(1, len(fpr)):
        width = fpr[i] - fpr[i - 1]
        height = (tpr[i] + tpr[i - 1]) / 2
        auc += width * height
    return auc


# ---------------------------------------------------------------------------
# Demo: Basic ROC-AUC
# ---------------------------------------------------------------------------
def demo_basic_roc():
    """Compute ROC-AUC for a small example."""
    y_true = [0, 0, 1, 1]
    scores = [0.1, 0.4, 0.35, 0.8]

    thresholds, fpr, tpr = compute_roc_curve(y_true, scores)
    auc = compute_auc(fpr, tpr)

    print("Basic ROC-AUC Demo")
    print(f"  Labels:  {y_true}")
    print(f"  Scores:  {scores}")
    print(f"{'Threshold':>12} | {'FPR':>8} | {'TPR':>8}")
    print("-" * 35)
    for th, fp, tp in zip(thresholds, fpr, tpr):
        print(f"{th:>12.3f} | {fp:>8.3f} | {tp:>8.3f}")
    print(f"  AUC = {auc:.4f}")


# ---------------------------------------------------------------------------
# Demo: Compare a good and bad model
# ---------------------------------------------------------------------------
def demo_model_comparison():
    """Compare two scoring models using AUC."""
    y_true = [0, 0, 0, 0, 1, 1, 1, 1]
    good_scores = [0.1, 0.2, 0.3, 0.4, 0.65, 0.75, 0.85, 0.95]
    random_scores = [0.5, 0.3, 0.8, 0.2, 0.6, 0.4, 0.7, 0.1]

    _, fpr_good, tpr_good = compute_roc_curve(y_true, good_scores)
    _, fpr_random, tpr_random = compute_roc_curve(y_true, random_scores)

    auc_good = compute_auc(fpr_good, tpr_good)
    auc_random = compute_auc(fpr_random, tpr_random)

    print("\nModel Comparison Demo")
    print(f"  Good model AUC  = {auc_good:.4f}")
    print(f"  Random model AUC = {auc_random:.4f}")


# ---------------------------------------------------------------------------
# Demo: AUC as probability of ranking
# ---------------------------------------------------------------------------
def demo_ranking_probability():
    """
    AUC interpretation: probability that a random positive is scored higher
    than a random negative.
    """
    y_true = [0, 0, 0, 1, 1, 1]
    scores = [0.1, 0.3, 0.5, 0.6, 0.7, 0.9]

    positive_scores = [s for s, y in zip(scores, y_true) if y == 1]
    negative_scores = [s for s, y in zip(scores, y_true) if y == 0]

    wins = 0
    total = 0
    for pos in positive_scores:
        for neg in negative_scores:
            total += 1
            if pos > neg:
                wins += 1

    empirical_auc = wins / total
    _, fpr, tpr = compute_roc_curve(y_true, scores)
    computed_auc = compute_auc(fpr, tpr)

    print("\nAUC as Ranking Probability")
    print(f"  Empirical P(pos_score > neg_score) = {empirical_auc:.4f}")
    print(f"  Computed AUC                       = {computed_auc:.4f}")


# ---------------------------------------------------------------------------
# Demo: Threshold selection
# ---------------------------------------------------------------------------
def demo_threshold_selection():
    """
    Choose a threshold that balances TPR and FPR for a given business need.
    """
    y_true = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1]
    scores = [0.05, 0.1, 0.2, 0.3, 0.4, 0.45, 0.6, 0.7, 0.85, 0.95]

    thresholds, fpr, tpr = compute_roc_curve(y_true, scores)

    print("\nThreshold Selection Demo")
    print(f"{'Threshold':>12} | {'TPR':>8} | {'FPR':>8}")
    print("-" * 35)
    for th, fp, tp in zip(thresholds, fpr, tpr):
        print(f"{th:>12.3f} | {tp:>8.3f} | {fp:>8.3f}")
    print("  Lower threshold → more positives flagged → higher TPR and FPR")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_basic_roc()
    demo_model_comparison()
    demo_ranking_probability()
    demo_threshold_selection()
