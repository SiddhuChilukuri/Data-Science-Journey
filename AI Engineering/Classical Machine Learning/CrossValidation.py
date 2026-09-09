"""
CROSS-VALIDATION
================

1. WHAT IS CROSS-VALIDATION?
----------------------------
Cross-validation is a technique to assess how well a machine learning model will
generalise to unseen data. Instead of relying on a single train-test split, the
data is divided into multiple folds, and the model is trained and evaluated several
times.

In AI Engineering:
- Get a more reliable estimate of model performance.
- Compare models and tune hyperparameters without leaking test data.
- Reduce the chance of getting a lucky or unlucky train-test split.

2. CORE CONCEPTS
----------------
A. Hold-out Validation
   Split data into train and test once. Fast but sensitive to split quality.

B. K-Fold Cross-Validation
   - Divide data into k equal folds.
   - For each fold i, train on all folds except i, validate on fold i.
   - Average the k validation scores.

C. Stratified K-Fold
   Preserves the percentage of samples for each class in every fold.
   Important for imbalanced classification.

D. Leave-One-Out (LOO)
   Extreme case where k = number of samples. Computationally expensive but
   useful for very small datasets.

E. When to Use
   - Always when comparing models or tuning hyperparameters.
   - Final evaluation should still be done on a held-out test set that was not
     used during model selection.

3. CODE IMPLEMENTATION
----------------------
Manual K-Fold cross-validation applied to a simple classifier.
"""

import random
import math
from typing import List, Callable, Tuple


# ---------------------------------------------------------------------------
# Simple k-NN classifier for demonstration
# ---------------------------------------------------------------------------
def euclidean_distance(a: List[float], b: List[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def knn_predict(
    train_X: List[List[float]], train_y: List[int], x: List[float], k: int = 3
) -> int:
    """Predict class label by majority vote of k nearest neighbours."""
    distances = [(euclidean_distance(x, tx), ty) for tx, ty in zip(train_X, train_y)]
    distances.sort(key=lambda pair: pair[0])
    neighbours = [label for _, label in distances[:k]]
    return max(set(neighbours), key=lambda label: (neighbours.count(label), label))


# ---------------------------------------------------------------------------
# K-Fold Cross-Validation
# ---------------------------------------------------------------------------
def kfold_split(n: int, k: int) -> List[List[int]]:
    """Return k lists of indices representing folds."""
    indices = list(range(n))
    random.shuffle(indices)

    fold_size = n // k
    folds = []
    for i in range(k):
        start = i * fold_size
        end = start + fold_size if i < k - 1 else n
        folds.append(indices[start:end])
    return folds


def cross_validate(
    X: List[List[float]],
    y: List[int],
    model_train_predict: Callable,
    k: int = 5,
) -> List[float]:
    """
    Perform k-fold cross-validation.
    model_train_predict(train_X, train_y, val_X) -> val_predictions
    """
    n = len(X)
    folds = kfold_split(n, k)
    fold_scores = []

    for fold_idx in range(k):
        val_indices = folds[fold_idx]
        train_indices = [i for j, fold in enumerate(folds) if j != fold_idx for i in fold]

        train_X = [X[i] for i in train_indices]
        train_y = [y[i] for i in train_indices]
        val_X = [X[i] for i in val_indices]
        val_y = [y[i] for i in val_indices]

        val_preds = model_train_predict(train_X, train_y, val_X)
        accuracy = sum(a == b for a, b in zip(val_y, val_preds)) / len(val_y)
        fold_scores.append(accuracy)

    return fold_scores


def knn_model_fn(train_X: List[List[float]], train_y: List[int], val_X: List[List[float]]) -> List[int]:
    return [knn_predict(train_X, train_y, x, k=3) for x in val_X]


# ---------------------------------------------------------------------------
# Demo: K-Fold CV on synthetic data
# ---------------------------------------------------------------------------
def generate_synthetic_data(n: int = 100) -> Tuple[List[List[float]], List[int]]:
    """Generate two-class 2D data."""
    random.seed(42)
    X = []
    y = []
    for _ in range(n // 2):
        X.append([random.gauss(2, 1), random.gauss(2, 1)])
        y.append(0)
    for _ in range(n // 2):
        X.append([random.gauss(6, 1), random.gauss(6, 1)])
        y.append(1)
    return X, y


def demo_kfold():
    X, y = generate_synthetic_data(100)
    k = 5
    scores = cross_validate(X, y, knn_model_fn, k=k)

    print(f"K-Fold Cross-Validation Demo (k={k})")
    for i, score in enumerate(scores, 1):
        print(f"  Fold {i} accuracy: {score:.2%}")
    print(f"  Mean CV accuracy: {sum(scores) / len(scores):.2%}")


# ---------------------------------------------------------------------------
# Demo: Compare train-test split vs CV
# ---------------------------------------------------------------------------
def demo_single_split_vs_cv():
    """Show that a single split can give a different estimate than CV."""
    X, y = generate_synthetic_data(100)
    random.seed(1)

    # Single 80-20 split
    indices = list(range(len(X)))
    random.shuffle(indices)
    split = int(0.8 * len(X))
    train_idx, test_idx = indices[:split], indices[split:]

    train_X = [X[i] for i in train_idx]
    train_y = [y[i] for i in train_idx]
    test_X = [X[i] for i in test_idx]
    test_y = [y[i] for i in test_idx]

    single_preds = knn_model_fn(train_X, train_y, test_X)
    single_acc = sum(a == b for a, b in zip(test_y, single_preds)) / len(test_y)

    cv_scores = cross_validate(X, y, knn_model_fn, k=5)
    cv_mean = sum(cv_scores) / len(cv_scores)

    print("\nSingle Split vs Cross-Validation")
    print(f"  Single train-test accuracy: {single_acc:.2%}")
    print(f"  5-fold CV mean accuracy:    {cv_mean:.2%}")
    print("  CV gives a more robust estimate by averaging over multiple splits.")


# ---------------------------------------------------------------------------
# Demo: Stratified K-Fold concept
# ---------------------------------------------------------------------------
def stratified_kfold_split(y: List[int], k: int) -> List[List[int]]:
    """
    Create folds that preserve class distribution.
    """
    from collections import defaultdict
    class_indices = defaultdict(list)
    for i, label in enumerate(y):
        class_indices[label].append(i)

    folds = [[] for _ in range(k)]
    for label, indices in class_indices.items():
        random.shuffle(indices)
        for i, idx in enumerate(indices):
            folds[i % k].append(idx)

    return folds


def demo_stratified_kfold():
    """Compare regular vs stratified folds on imbalanced data."""
    # Imbalanced data: 90 class 0, 10 class 1
    y = [0] * 90 + [1] * 10
    X = [[float(label)] for label in y]

    random.seed(42)
    regular_folds = kfold_split(len(y), k=5)
    random.seed(42)
    stratified_folds = stratified_kfold_split(y, k=5)

    def class_distribution(folds, fold_idx):
        labels = [y[i] for i in folds[fold_idx]]
        return sum(labels), len(labels) - sum(labels)

    print("\nStratified K-Fold Demo (90 class 0, 10 class 1)")
    print("Regular fold class distribution (1s, 0s):")
    for i, fold in enumerate(regular_folds):
        ones, zeros = class_distribution([fold], 0)
        print(f"  Fold {i+1}: ({ones}, {zeros})")

    print("Stratified fold class distribution (1s, 0s):")
    for i, fold in enumerate(stratified_folds):
        ones, zeros = class_distribution([fold], 0)
        print(f"  Fold {i+1}: ({ones}, {zeros})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    random.seed(42)
    demo_kfold()
    demo_single_split_vs_cv()
    demo_stratified_kfold()
