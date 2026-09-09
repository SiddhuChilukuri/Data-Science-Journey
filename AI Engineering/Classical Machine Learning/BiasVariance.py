"""
BIAS-VARIANCE TRADEOFF
======================

1. WHAT IS BIAS-VARIANCE TRADEOFF?
----------------------------------
Bias and variance are two sources of prediction error in machine learning models:

- Bias: Error from overly simplistic assumptions. High bias causes underfitting;
  the model fails to capture patterns in the data.

- Variance: Error from sensitivity to small fluctuations in the training set.
  High variance causes overfitting; the model memorises noise as if it were signal.

- Irreducible Error: Noise inherent in the data that no model can remove.

Total expected prediction error:
    E[(y - ŷ)^2] = Bias² + Variance + Irreducible Error

In AI Engineering:
- Diagnosing whether to add capacity (reduce bias) or add regularisation/data
  (reduce variance).
- Model selection: simple baseline vs complex neural network.
- Understanding overfitting in deep learning and the need for dropout, early
  stopping, and data augmentation.

2. CORE CONCEPTS
----------------
A. Underfitting (High Bias)
   - Model too simple.
   - High training error and high test error.
   - Examples: linear model for non-linear data.

B. Overfitting (High Variance)
   - Model too complex relative to data.
   - Low training error, high test error.
   - Examples: very deep decision tree, high-degree polynomial.

C. The Trade-off
   - Increasing model complexity reduces bias but increases variance.
   - Goal: find the sweet spot that minimises total error.

D. Mitigation Strategies
   - High bias: use a more complex model, add features, reduce regularisation.
   - High variance: get more data, use regularisation, simplify model, ensemble.

3. CODE IMPLEMENTATION
----------------------
Simulation showing how a simple vs complex model behaves on repeated samples.
"""

import random
import math
from typing import List, Callable


# ---------------------------------------------------------------------------
# Data generation: y = sin(2πx) + noise
# ---------------------------------------------------------------------------
def true_function(x: float) -> float:
    return math.sin(2 * math.pi * x)


def generate_data(n: int, noise_std: float = 0.3) -> (List[float], List[float]):
    """Generate noisy samples from y = sin(2πx) + noise."""
    random.seed(None)
    xs = [random.random() for _ in range(n)]
    ys = [true_function(x) + random.gauss(0, noise_std) for x in xs]
    return xs, ys


# ---------------------------------------------------------------------------
# Models of increasing complexity
# ---------------------------------------------------------------------------
def fit_constant(xs: List[float], ys: List[float]) -> Callable[[float], float]:
    """Constant model: predicts the mean."""
    mean_y = sum(ys) / len(ys)
    return lambda x: mean_y


def fit_linear(xs: List[float], ys: List[float]) -> Callable[[float], float]:
    """Simple linear regression y = a + bx."""
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n

    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    denominator = sum((x - mean_x) ** 2 for x in xs)

    if denominator == 0:
        return lambda x: mean_y

    b = numerator / denominator
    a = mean_y - b * mean_x
    return lambda x: a + b * x


def fit_polynomial(xs: List[float], ys: List[float], degree: int) -> Callable[[float], float]:
    """
    Fit a polynomial of given degree using least squares (normal equation).
    For simplicity, supports degree 1 and 2.
    """
    if degree == 1:
        return fit_linear(xs, ys)

    # Build design matrix for degree 2: columns [1, x, x^2]
    X = [[1, x, x * x] for x in xs]
    Xt = [[row[i] for row in X] for i in range(3)]

    # X^T X
    XtX = [[sum(Xt[i][k] * Xt[j][k] for k in range(len(xs))) for j in range(3)] for i in range(3)]
    # X^T y
    Xty = [sum(Xt[i][k] * ys[k] for k in range(len(xs))) for i in range(3)]

    # Solve 3x3 linear system using Cramer's rule
    def det3(m):
        return (
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        )

    det = det3(XtX)
    if abs(det) < 1e-10:
        return lambda x: sum(ys) / len(ys)

    coeffs = []
    for i in range(3):
        M = [row[:] for row in XtX]
        M[i] = Xty
        coeffs.append(det3(M) / det)

    return lambda x: coeffs[0] + coeffs[1] * x + coeffs[2] * x * x


# ---------------------------------------------------------------------------
# Simulation: estimate bias and variance
# ---------------------------------------------------------------------------
def simulate_bias_variance(n_trials: int = 100, train_size: int = 15, degree: int = 1):
    """
    Train model on many random samples, then estimate average prediction,
    bias^2, variance, and MSE at test points.
    """
    random.seed(42)
    test_points = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    # Collect predictions at each test point across trials
    predictions_at_points = {x: [] for x in test_points}

    for _ in range(n_trials):
        xs, ys = generate_data(train_size)
        if degree == 0:
            model = fit_constant(xs, ys)
        elif degree == 1:
            model = fit_linear(xs, ys)
        else:
            model = fit_polynomial(xs, ys, degree)

        for x in test_points:
            predictions_at_points[x].append(model(x))

    print(f"\nModel degree: {degree if degree > 0 else 'constant'}, Trials: {n_trials}")
    print(f"{'x':>5} | {'Avg Pred':>10} | {'True':>10} | {'Bias^2':>10} | {'Variance':>10} | {'MSE':>10}")
    print("-" * 70)

    total_mse = 0
    for x in test_points:
        preds = predictions_at_points[x]
        avg_pred = sum(preds) / len(preds)
        true_val = true_function(x)
        bias_sq = (avg_pred - true_val) ** 2
        variance = sum((p - avg_pred) ** 2 for p in preds) / len(preds)
        mse = bias_sq + variance + (0.3 ** 2)  # irreducible error ~ noise_std^2
        total_mse += mse
        print(f"{x:>5.2f} | {avg_pred:>10.4f} | {true_val:>10.4f} | {bias_sq:>10.4f} | {variance:>10.4f} | {mse:>10.4f}")

    print(f"  Average MSE across test points: {total_mse / len(test_points):.4f}")


# ---------------------------------------------------------------------------
# Demo: Compare constant, linear, and polynomial models
# ---------------------------------------------------------------------------
def demo_bias_variance_tradeoff():
    print("Bias-Variance Tradeoff Simulation")
    print("True function: y = sin(2πx) with Gaussian noise")
    simulate_bias_variance(n_trials=100, train_size=15, degree=0)  # high bias
    simulate_bias_variance(n_trials=100, train_size=15, degree=1)  # moderate
    simulate_bias_variance(n_trials=100, train_size=15, degree=2)  # lower bias, more variance


# ---------------------------------------------------------------------------
# Demo: Effect of training set size
# ---------------------------------------------------------------------------
def demo_training_size_effect():
    """Show how more data reduces variance for a flexible model."""
    random.seed(42)
    test_x = 0.5
    true_val = true_function(test_x)
    n_trials = 50

    print("\nEffect of Training Set Size (degree-2 polynomial at x=0.5)")
    print(f"{'Train Size':>12} | {'Avg Pred':>10} | {'Bias^2':>10} | {'Variance':>10}")
    print("-" * 55)

    for train_size in [5, 15, 50, 200]:
        preds = []
        for _ in range(n_trials):
            xs, ys = generate_data(train_size)
            model = fit_polynomial(xs, ys, degree=2)
            preds.append(model(test_x))

        avg_pred = sum(preds) / len(preds)
        bias_sq = (avg_pred - true_val) ** 2
        variance = sum((p - avg_pred) ** 2 for p in preds) / len(preds)
        print(f"{train_size:>12} | {avg_pred:>10.4f} | {bias_sq:>10.4f} | {variance:>10.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_bias_variance_tradeoff()
    demo_training_size_effect()
