"""
REGULARISATION
==============

1. WHAT IS REGULARISATION?
--------------------------
Regularisation is a technique used to prevent overfitting by adding a penalty to
the model's loss function. It discourages the model from learning overly complex
patterns or relying on very large coefficients.

In AI Engineering:
- Essential for training models with many features or limited data.
- Used in linear/logistic regression (Ridge, Lasso, Elastic Net).
- Also appears in deep learning as L2 weight decay, dropout, and early stopping.
- Helps improve generalisation on unseen data.

2. CORE CONCEPTS
----------------
A. Overfitting Recap
   A model with large coefficients can fit training noise, leading to poor
generalisation. Regularisation keeps coefficients small.

B. L2 Regularisation (Ridge)
   Penalty term: λ * Σ β_j²
   - Shrinks coefficients smoothly toward zero.
   - Handles multicollinearity well.
   - Also called weight decay in neural networks.

C. L1 Regularisation (Lasso)
   Penalty term: λ * Σ |β_j|
   - Can shrink some coefficients exactly to zero.
   - Performs automatic feature selection.

D. Elastic Net
   Combines L1 and L2 penalties.
        Penalty = α * L1 + (1 - α) * L2

E. Effect of Regularisation Strength (λ)
   - λ = 0: ordinary least squares; may overfit.
   - Small λ: slight shrinkage.
   - Large λ: heavy shrinkage; may underfit.

F. Bias-Variance Link
   Regularisation increases bias slightly but reduces variance significantly.

3. CODE IMPLEMENTATION
----------------------
Ridge (L2) and Lasso (L1) regularised linear regression from scratch using
gradient descent.
"""

import random
import math
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def mean(values: List[float]) -> float:
    return sum(values) / len(values)


def predict(X: List[List[float]], weights: List[float]) -> List[float]:
    """Linear prediction: y = w0 + w1*x1 + ..."""
    return [sum(xi * wi for xi, wi in zip([1.0] + row, weights)) for row in X]


def mse(y_true: List[float], y_pred: List[float]) -> float:
    return sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / len(y_true)


def standardise(X: List[List[float]]) -> Tuple[List[List[float]], List[float], List[float]]:
    """Standardise each feature to zero mean and unit variance."""
    n_features = len(X[0])
    means = [mean([row[j] for row in X]) for j in range(n_features)]
    stds = [math.sqrt(sum((row[j] - means[j]) ** 2 for row in X) / len(X)) for j in range(n_features)]
    stds = [s if s > 1e-10 else 1.0 for s in stds]

    X_scaled = [[(row[j] - means[j]) / stds[j] for j in range(n_features)] for row in X]
    return X_scaled, means, stds


# ---------------------------------------------------------------------------
# Ridge Regression (L2) via Gradient Descent
# ---------------------------------------------------------------------------
def fit_ridge(
    X: List[List[float]],
    y: List[float],
    lambda_reg: float = 0.1,
    learning_rate: float = 0.05,
    epochs: int = 2000,
) -> List[float]:
    """
    Fit linear regression with L2 regularisation.
    weights[0] is bias, not regularised.
    """
    n_samples = len(X)
    n_features = len(X[0])
    random.seed(42)
    weights = [random.uniform(-0.1, 0.1) for _ in range(n_features + 1)]

    for _ in range(epochs):
        # Compute predictions
        y_pred = predict(X, weights)

        # Gradients for bias
        grad_b = sum(y_pred[i] - y[i] for i in range(n_samples)) / n_samples
        weights[0] -= learning_rate * grad_b

        # Gradients for weights with L2 penalty
        for j in range(n_features):
            feature_col = [row[j] for row in X]
            grad = sum((y_pred[i] - y[i]) * feature_col[i] for i in range(n_samples)) / n_samples
            grad += lambda_reg * weights[j + 1]
            weights[j + 1] -= learning_rate * grad

    return weights


# ---------------------------------------------------------------------------
# Lasso Regression (L1) via Subgradient Descent
# ---------------------------------------------------------------------------
def fit_lasso(
    X: List[List[float]],
    y: List[float],
    lambda_reg: float = 0.1,
    learning_rate: float = 0.05,
    epochs: int = 2000,
) -> List[float]:
    """
    Fit linear regression with L1 regularisation.
    weights[0] is bias, not regularised.
    """
    n_samples = len(X)
    n_features = len(X[0])
    random.seed(42)
    weights = [random.uniform(-0.1, 0.1) for _ in range(n_features + 1)]

    for _ in range(epochs):
        y_pred = predict(X, weights)

        # Bias gradient
        grad_b = sum(y_pred[i] - y[i] for i in range(n_samples)) / n_samples
        weights[0] -= learning_rate * grad_b

        # Weight gradients with L1 subgradient
        for j in range(n_features):
            feature_col = [row[j] for row in X]
            grad = sum((y_pred[i] - y[i]) * feature_col[i] for i in range(n_samples)) / n_samples
            l1_subgrad = lambda_reg if weights[j + 1] > 0 else (-lambda_reg if weights[j + 1] < 0 else 0)
            grad += l1_subgrad
            weights[j + 1] -= learning_rate * grad

    return weights


# ---------------------------------------------------------------------------
# Demo: Ridge vs Ordinary Least Squares with correlated features
# ---------------------------------------------------------------------------
def demo_ridge():
    """
    Generate data from y = 5 + 2*x1 + 3*x2 + noise.
    Add a redundant feature x3 = x1 + small noise to simulate multicollinearity.
    Compare OLS and Ridge coefficients.
    """
    random.seed(42)
    n = 100
    X = []
    y = []
    for _ in range(n):
        x1 = random.gauss(0, 1)
        x2 = random.gauss(0, 1)
        x3 = x1 + random.gauss(0, 0.05)  # highly correlated with x1
        target = 5 + 2 * x1 + 3 * x2 + random.gauss(0, 0.5)
        X.append([x1, x2, x3])
        y.append(target)

    X_scaled, _, _ = standardise(X)

    # OLS (lambda=0)
    weights_ols = fit_ridge(X_scaled, y, lambda_reg=0.0)
    # Ridge
    weights_ridge = fit_ridge(X_scaled, y, lambda_reg=1.0)

    print("Ridge Regression Demo")
    print("True coefficients: β0=5, β1=2, β2=3, β3=0 (x3 is redundant)")
    print(f"  OLS weights:    {['%.3f' % w for w in weights_ols]}")
    print(f"  Ridge weights:  {['%.3f' % w for w in weights_ridge]}")
    print("  Notice Ridge shrinks x3 (redundant feature) more than OLS.")


# ---------------------------------------------------------------------------
# Demo: Lasso feature selection
# ---------------------------------------------------------------------------
def demo_lasso():
    """
    Generate data where only x1 and x2 matter; x3, x4 are noise.
    Show Lasso drives irrelevant feature weights toward zero.
    """
    random.seed(42)
    n = 100
    X = []
    y = []
    for _ in range(n):
        x1 = random.gauss(0, 1)
        x2 = random.gauss(0, 1)
        x3 = random.gauss(0, 1)
        x4 = random.gauss(0, 1)
        target = 5 + 2 * x1 - 1.5 * x2 + random.gauss(0, 0.5)
        X.append([x1, x2, x3, x4])
        y.append(target)

    X_scaled, _, _ = standardise(X)

    weights_ridge = fit_ridge(X_scaled, y, lambda_reg=0.5)
    weights_lasso = fit_lasso(X_scaled, y, lambda_reg=0.5)

    print("\nLasso Feature Selection Demo")
    print("True coefficients: β0=5, β1=2, β2=-1.5, β3=0, β4=0")
    print(f"  Ridge weights: {['%.3f' % w for w in weights_ridge]}")
    print(f"  Lasso weights: {['%.3f' % w for w in weights_lasso]}")
    print("  Lasso tends to set irrelevant feature weights closer to zero.")


# ---------------------------------------------------------------------------
# Demo: Effect of lambda on coefficients
# ---------------------------------------------------------------------------
def demo_lambda_effect():
    """Show how increasing lambda shrinks coefficients in Ridge."""
    random.seed(42)
    n = 100
    X, y = [], []
    for _ in range(n):
        x = random.gauss(0, 1)
        target = 3 + 4 * x + random.gauss(0, 1)
        X.append([x])
        y.append(target)

    X_scaled, _, _ = standardise(X)

    print("\nEffect of Lambda on Ridge Coefficients")
    print(f"{'Lambda':>10} | {'β0 (bias)':>10} | {'β1 (weight)':>12}")
    print("-" * 40)
    for lam in [0.0, 0.1, 1.0, 10.0, 100.0]:
        # Use a smaller learning rate for large lambda to keep gradient descent stable
        lr = 0.1 if lam <= 1.0 else 0.005
        epochs = 3000 if lam <= 1.0 else 10000
        weights = fit_ridge(X_scaled, y, lambda_reg=lam, learning_rate=lr, epochs=epochs)
        print(f"{lam:>10.1f} | {weights[0]:>10.3f} | {weights[1]:>12.3f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    random.seed(42)
    demo_ridge()
    demo_lasso()
    demo_lambda_effect()
