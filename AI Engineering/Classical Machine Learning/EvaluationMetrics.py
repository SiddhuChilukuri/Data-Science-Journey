"""
EVALUATION METRICS
==================

1. WHAT ARE EVALUATION METRICS?
-------------------------------
Evaluation metrics quantify how well a machine learning model performs. The
choice of metric depends on the problem type (regression vs classification) and
the business or engineering goals.

In AI Engineering:
- Choose the right metric before training; it drives model selection and tuning.
- Different metrics reveal different failure modes (e.g., accuracy can hide
  class imbalance problems).
- Metrics guide A/B testing and production monitoring.

2. CORE CONCEPTS
----------------
A. Regression Metrics
   - Mean Squared Error (MSE): average squared difference; penalises large errors.
   - Root Mean Squared Error (RMSE): square root of MSE; same units as target.
   - Mean Absolute Error (MAE): average absolute difference; robust to outliers.
   - R-squared (R²): proportion of variance explained by the model.

B. Classification Metrics
   - Accuracy: fraction of correct predictions.
   - Confusion Matrix: TP, TN, FP, FN.
   - Precision, Recall, F1 (covered in PrecisionRecallF1.py).
   - ROC-AUC (covered in ROCAUC.py).

C. Why Accuracy Can Mislead
   In imbalanced datasets (e.g., 99% negatives), a model that predicts the
majority class every time achieves 99% accuracy but is useless.

D. Choosing Metrics
   - Regression: RMSE/MAE depending on outlier sensitivity.
   - Balanced classification: accuracy + F1.
   - Imbalanced classification: precision, recall, F1, ROC-AUC, PR-AUC.

3. CODE IMPLEMENTATION
----------------------
Manual implementations of common regression and classification metrics.
"""

import math
from typing import List, Dict


# ---------------------------------------------------------------------------
# Regression Metrics
# ---------------------------------------------------------------------------
def mean_squared_error(y_true: List[float], y_pred: List[float]) -> float:
    """MSE = average of squared errors."""
    return sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / len(y_true)


def root_mean_squared_error(y_true: List[float], y_pred: List[float]) -> float:
    """RMSE = sqrt(MSE)."""
    return math.sqrt(mean_squared_error(y_true, y_pred))


def mean_absolute_error(y_true: List[float], y_pred: List[float]) -> float:
    """MAE = average of absolute errors."""
    return sum(abs(a - b) for a, b in zip(y_true, y_pred)) / len(y_true)


def r2_score(y_true: List[float], y_pred: List[float]) -> float:
    """R² = 1 - SS_res / SS_tot."""
    mean_y = sum(y_true) / len(y_true)
    ss_tot = sum((y - mean_y) ** 2 for y in y_true)
    ss_res = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))
    return 1 - ss_res / ss_tot if ss_tot > 0 else 0.0


def mean_absolute_percentage_error(y_true: List[float], y_pred: List[float]) -> float:
    """MAPE = average of |actual - pred| / |actual|."""
    return sum(abs((a - b) / a) for a, b in zip(y_true, y_pred)) / len(y_true)


# ---------------------------------------------------------------------------
# Classification Metrics
# ---------------------------------------------------------------------------
def accuracy(y_true: List[int], y_pred: List[int]) -> float:
    """Fraction of correct predictions."""
    return sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)


def confusion_matrix(y_true: List[int], y_pred: List[int], labels: List[int] = None) -> Dict:
    """Build a confusion matrix as a dictionary."""
    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))
    matrix = {actual: {predicted: 0 for predicted in labels} for actual in labels}
    for actual, predicted in zip(y_true, y_pred):
        matrix[actual][predicted] += 1
    return matrix


def balanced_accuracy(y_true: List[int], y_pred: List[int]) -> float:
    """Average of recall per class; useful for imbalanced data."""
    labels = sorted(set(y_true))
    recalls = []
    for label in labels:
        actual = [1 if y == label else 0 for y in y_true]
        predicted = [1 if p == label else 0 for p in y_pred]
        tp = sum(1 for a, p in zip(actual, predicted) if a == 1 and p == 1)
        fn = sum(1 for a, p in zip(actual, predicted) if a == 1 and p == 0)
        recalls.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
    return sum(recalls) / len(recalls)


# ---------------------------------------------------------------------------
# Demo: Regression metrics
# ---------------------------------------------------------------------------
def demo_regression_metrics():
    y_true = [100, 200, 300, 400, 500]
    y_pred = [110, 190, 310, 390, 520]

    print("Regression Metrics Demo")
    print(f"  Actual:    {y_true}")
    print(f"  Predicted: {y_pred}")
    print(f"  MSE   = {mean_squared_error(y_true, y_pred):.2f}")
    print(f"  RMSE  = {root_mean_squared_error(y_true, y_pred):.2f}")
    print(f"  MAE   = {mean_absolute_error(y_true, y_pred):.2f}")
    print(f"  R²    = {r2_score(y_true, y_pred):.4f}")
    print(f"  MAPE  = {mean_absolute_percentage_error(y_true, y_pred):.2%}")


# ---------------------------------------------------------------------------
# Demo: Classification metrics with confusion matrix
# ---------------------------------------------------------------------------
def demo_classification_metrics():
    y_true = [1, 0, 1, 1, 0, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 1, 0, 0, 1, 1, 0, 1, 0]

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    acc = accuracy(y_true, y_pred)
    b_acc = balanced_accuracy(y_true, y_pred)

    print("\nClassification Metrics Demo")
    print(f"  Actual:    {y_true}")
    print(f"  Predicted: {y_pred}")
    print(f"  Accuracy          = {acc:.2%}")
    print(f"  Balanced Accuracy = {b_acc:.2%}")
    print("  Confusion Matrix:")
    print(f"           Pred 0  Pred 1")
    print(f"    Actual 0   {cm[0][0]:>3}     {cm[0][1]:>3}")
    print(f"    Actual 1   {cm[1][0]:>3}     {cm[1][1]:>3}")


# ---------------------------------------------------------------------------
# Demo: Why accuracy fails on imbalanced data
# ---------------------------------------------------------------------------
def demo_imbalanced_accuracy():
    """
    95% negatives, 5% positives. A dumb classifier always predicting 0
    gets 95% accuracy but misses all positives.
    """
    y_true = [0] * 95 + [1] * 5
    y_pred = [0] * 100  # Always predict negative

    acc = accuracy(y_true, y_pred)
    b_acc = balanced_accuracy(y_true, y_pred)

    print("\nImbalanced Data Warning")
    print(f"  Dataset: 95 negatives, 5 positives")
    print(f"  Model always predicts negative")
    print(f"  Accuracy          = {acc:.2%}  ← looks good!")
    print(f"  Balanced Accuracy = {b_acc:.2%}  ← reveals the problem")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_regression_metrics()
    demo_classification_metrics()
    demo_imbalanced_accuracy()
