"""
SUPPORT VECTOR MACHINES (SVM)
=============================

1. WHAT IS AN SVM?
------------------
A Support Vector Machine is a supervised learning algorithm that finds the
optimal hyperplane to separate classes. "Optimal" means the hyperplane has the
largest possible distance (margin) to the nearest training samples of any class.

In AI Engineering:
- Effective in high-dimensional spaces.
- Widely used in text classification, image recognition, and bioinformatics.
- Kernel trick allows non-linear decision boundaries.

2. CORE CONCEPTS
----------------
A. Hyperplane
   In 2D, a line that separates two classes. In higher dimensions, a hyperplane.
   Equation: w·x + b = 0

B. Margin
   The distance between the hyperplane and the nearest data points from each class.
   SVM maximises this margin.

C. Support Vectors
   The data points that lie closest to the decision boundary. They "support" the
hyperplane; removing other points does not change it.

D. Hard Margin vs Soft Margin
   - Hard margin: requires all points to be classified correctly (no outliers).
   - Soft margin: allows some misclassification via slack variables to handle
     noisy data better.

E. Hinge Loss
   L = max(0, 1 - y_i(w·x_i + b))
   Penalises points that are on the wrong side or too close to the margin.

F. Kernel Trick
   Maps data into a higher-dimensional space where it becomes linearly separable.
   Common kernels: Linear, Polynomial, RBF (Radial Basis Function).

3. CODE IMPLEMENTATION
----------------------
A simple linear SVM trained with subgradient descent on hinge loss.
"""

import math
import random
from typing import List


# ---------------------------------------------------------------------------
# Linear SVM with hinge loss (soft margin via regularisation)
# ---------------------------------------------------------------------------
def dot_product(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def fit_svm(
    X: List[List[float]],
    y: List[int],
    learning_rate: float = 0.01,
    epochs: int = 1000,
    lambda_reg: float = 0.01,
) -> (List[float], float):
    """
    Train a linear SVM using subgradient descent.
    Labels y must be -1 or +1.
    Returns (weights, bias).
    """
    n_samples = len(X)
    n_features = len(X[0])

    random.seed(42)
    weights = [random.uniform(-0.01, 0.01) for _ in range(n_features)]
    bias = 0.0

    for epoch in range(epochs):
        for xi, yi in zip(X, y):
            # Check if the point violates the margin
            condition = yi * (dot_product(weights, xi) + bias)

            if condition < 1:
                # Misclassified or inside margin: update both weights and bias
                for j in range(n_features):
                    weights[j] = weights[j] * (1 - learning_rate * lambda_reg) + learning_rate * yi * xi[j]
                bias += learning_rate * yi
            else:
                # Correctly classified outside margin: only regularise weights
                for j in range(n_features):
                    weights[j] = weights[j] * (1 - learning_rate * lambda_reg)

    return weights, bias


def predict_svm(X: List[List[float]], weights: List[float], bias: float) -> List[int]:
    """Predict class labels (+1 or -1)."""
    return [1 if dot_product(weights, x) + bias >= 0 else -1 for x in X]


def accuracy(y_true: List[int], y_pred: List[int]) -> float:
    return sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)


# ---------------------------------------------------------------------------
# Demo: Linearly separable 2D data
# ---------------------------------------------------------------------------
def demo_linear_svm():
    """Train a linear SVM on simple 2D binary classification data."""
    X = [
        [1, 2], [2, 3], [2, 1], [3, 2],  # class -1
        [6, 5], [5, 6], [7, 7], [6, 7],  # class +1
    ]
    y = [-1, -1, -1, -1, 1, 1, 1, 1]

    weights, bias = fit_svm(X, y, learning_rate=0.1, epochs=1000, lambda_reg=0.01)
    preds = predict_svm(X, weights, bias)

    print("Linear SVM Demo")
    print(f"  Learned weights: {weights}")
    print(f"  Learned bias: {bias:.4f}")
    print(f"  Training accuracy: {accuracy(y, preds):.2%}")

    # New prediction
    new_point = [5.5, 5.5]
    pred = predict_svm([new_point], weights, bias)[0]
    print(f"  Prediction for {new_point}: {'Class +1' if pred == 1 else 'Class -1'}")


# ---------------------------------------------------------------------------
# Demo: Kernel concept (non-linear separation)
# ---------------------------------------------------------------------------
def demo_kernel_concept():
    """
    Show how a non-linearly separable 1D problem becomes linearly separable
    in 2D using the feature mapping φ(x) = [x, x^2].
    """
    X_1d = [-3, -2, -1, 1, 2, 3]
    y = [-1, -1, -1, 1, 1, 1]

    # Map to 2D: x -> [x, x^2]
    X_2d = [[x, x ** 2] for x in X_1d]

    weights, bias = fit_svm(X_2d, y, learning_rate=0.1, epochs=2000, lambda_reg=0.01)
    preds = predict_svm(X_2d, weights, bias)

    print("\nKernel Concept Demo")
    print(f"  Original 1D data: {X_1d}")
    print(f"  Mapped to 2D: {X_2d}")
    print(f"  Training accuracy after mapping: {accuracy(y, preds):.2%}")
    print("  Non-linear 1D problem became linearly separable in 2D.")


# ---------------------------------------------------------------------------
# Demo: Margin calculation
# ---------------------------------------------------------------------------
def demo_margin():
    """Compute the geometric margin of a sample from the learned hyperplane."""
    X = [[1, 2], [2, 3], [6, 5], [7, 7]]
    y = [-1, -1, 1, 1]
    weights, bias = fit_svm(X, y, learning_rate=0.1, epochs=1000, lambda_reg=0.01)

    norm_w = math.sqrt(sum(w ** 2 for w in weights))
    print("\nMargin Demo")
    for x, label in zip(X, y):
        distance = abs(dot_product(weights, x) + bias) / norm_w
        print(f"  Point {x}, label {label}: distance from hyperplane = {distance:.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_linear_svm()
    demo_kernel_concept()
    demo_margin()
