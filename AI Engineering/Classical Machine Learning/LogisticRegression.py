"""
LOGISTIC REGRESSION
===================

1. WHAT IS LOGISTIC REGRESSION?
-------------------------------
Logistic regression is a classification algorithm that predicts the probability
of an input belonging to a particular class. Despite its name, it is used for
classification, not regression.

For binary classification:
    P(y=1 | x) = σ(β0 + β1*x1 + β2*x2 + ...)

where σ(z) = 1 / (1 + exp(-z)) is the sigmoid function. The output is squeezed
between 0 and 1, making it interpretable as a probability.

In AI Engineering:
- Baseline binary classifier (spam detection, churn prediction, disease diagnosis).
- Interpretable model: coefficients indicate log-odds impact of each feature.
- Output probabilities are useful for ranking and threshold tuning.

2. CORE CONCEPTS
----------------
A. Sigmoid Function
   σ(z) = 1 / (1 + e^(-z))
   Maps any real number to (0, 1).

B. Log-Odds (Logit)
   log(p / (1 - p)) = β^T x
   This linear relationship in log-odds space is why it's called regression.

C. Decision Boundary
   Predict class 1 if σ(β^T x) >= 0.5, else class 0.
   The boundary is where β^T x = 0.

D. Loss Function: Binary Cross-Entropy
   L = -[y log(ŷ) + (1-y) log(1 - ŷ)]
   Measures how far predicted probabilities are from true labels.

E. Gradient Descent
   We iteratively update β to minimise the average cross-entropy loss.

3. CODE IMPLEMENTATION
----------------------
Manual implementation of logistic regression with gradient descent.
"""

import math
import random
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Sigmoid and helpers
# ---------------------------------------------------------------------------
def sigmoid(z: float) -> float:
    """Numerically stable sigmoid function."""
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    else:
        exp_z = math.exp(z)
        return exp_z / (1 + exp_z)


def dot_product(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def add_bias(X: List[List[float]]) -> List[List[float]]:
    """Add a column of 1s for the intercept."""
    return [[1.0] + row for row in X]


# ---------------------------------------------------------------------------
# Logistic Regression
# ---------------------------------------------------------------------------
def fit_logistic_regression(
    X: List[List[float]],
    y: List[int],
    learning_rate: float = 0.1,
    epochs: int = 5000,
) -> List[float]:
    """
    Fit binary logistic regression using gradient descent.
    X: features (without bias), y: labels in {0, 1}
    Returns learned coefficients [β0, β1, ...].
    """
    X_b = add_bias(X)
    n_samples = len(X_b)
    n_features = len(X_b[0])

    # Initialize weights randomly
    random.seed(42)
    beta = [random.uniform(-0.1, 0.1) for _ in range(n_features)]

    for epoch in range(epochs):
        # Compute gradients
        gradients = [0.0] * n_features
        for xi, yi in zip(X_b, y):
            z = dot_product(beta, xi)
            pred = sigmoid(z)
            error = pred - yi
            for j in range(n_features):
                gradients[j] += error * xi[j]

        # Average and update
        for j in range(n_features):
            beta[j] -= learning_rate * gradients[j] / n_samples

    return beta


def predict_proba(X: List[List[float]], beta: List[float]) -> List[float]:
    """Return predicted probabilities for class 1."""
    X_b = add_bias(X)
    return [sigmoid(dot_product(beta, xi)) for xi in X_b]


def predict(X: List[List[float]], beta: List[float], threshold: float = 0.5) -> List[int]:
    """Return class predictions using threshold."""
    probs = predict_proba(X, beta)
    return [1 if p >= threshold else 0 for p in probs]


def accuracy(y_true: List[int], y_pred: List[int]) -> float:
    return sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)


# ---------------------------------------------------------------------------
# Demo: Exam pass prediction from study hours
# ---------------------------------------------------------------------------
def demo_exam_prediction():
    """
    Predict whether a student passes (1) or fails (0) based on study hours.
    """
    # Study hours
    X = [[1], [2], [3], [4], [5], [6], [7], [8], [9], [10]]
    # Passed or not
    y = [0, 0, 0, 0, 1, 0, 1, 1, 1, 1]

    beta = fit_logistic_regression(X, y, learning_rate=0.5, epochs=3000)
    probs = predict_proba(X, beta)
    preds = predict(X, beta)

    print("Logistic Regression Demo: Exam Pass Prediction")
    print(f"  Learned coefficients: β0 = {beta[0]:.4f}, β1 = {beta[1]:.4f}")
    print(f"  Accuracy: {accuracy(y, preds):.2%}")
    print("  Hours | Actual | Predicted Probability")
    for hours, actual, prob in zip(X, y, probs):
        print(f"  {hours[0]:>5} | {actual:>6} | {prob:.4f}")


# ---------------------------------------------------------------------------
# Demo: Sigmoid shape
# ---------------------------------------------------------------------------
def demo_sigmoid():
    """Print sigmoid values across a range of inputs."""
    print("\nSigmoid Function")
    for z in [-5, -2, -1, 0, 1, 2, 5]:
        print(f"  σ({z:>2}) = {sigmoid(z):.4f}")


# ---------------------------------------------------------------------------
# Demo: Decision boundary concept
# ---------------------------------------------------------------------------
def demo_decision_boundary():
    """
    Two-feature example: predict whether a customer buys based on
    income (lakhs) and age.
    """
    random.seed(42)
    X = [
        [20, 22], [25, 25], [30, 30], [35, 35],
        [40, 40], [50, 45], [60, 50], [70, 55]
    ]
    y = [0, 0, 0, 0, 1, 1, 1, 1]

    beta = fit_logistic_regression(X, y, learning_rate=0.1, epochs=5000)
    preds = predict(X, beta)

    print("\nDecision Boundary Concept (Income vs Age)")
    print(f"  Learned coefficients: β0={beta[0]:.4f}, β1={beta[1]:.4f}, β2={beta[2]:.4f}")
    print(f"  Accuracy: {accuracy(y, preds):.2%}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_sigmoid()
    demo_exam_prediction()
    demo_decision_boundary()
