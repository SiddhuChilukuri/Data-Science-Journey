"""
LINEAR REGRESSION
=================

1. WHAT IS LINEAR REGRESSION?
-----------------------------
Linear regression models the relationship between one or more input features (X)
and a continuous target variable (y) by fitting a straight line (or hyperplane)
through the data.

For a single feature:
    y = β0 + β1 * x

For multiple features:
    y = β0 + β1*x1 + β2*x2 + ... + βn*xn

In AI Engineering:
- Baseline model for regression tasks (house prices, sales forecasting).
- Feature importance: coefficients show direction and magnitude of feature effects.
- Foundation for more complex models like polynomial regression and regularised regression.

2. CORE CONCEPTS
----------------
A. Ordinary Least Squares (OLS)
   Finds the line that minimises the sum of squared residuals (errors):
        Loss = Σ(y_i - ŷ_i)^2

B. Normal Equation (closed-form solution)
   β = (X^T X)^(-1) X^T y
   This directly computes the best coefficients without iteration.

C. Residuals
   The vertical distance between actual and predicted values:
        residual = y_i - ŷ_i

D. R-squared (Coefficient of Determination)
   Measures how well the model explains the variance in y:
        R² = 1 - SS_res / SS_tot
   Ranges from 0 to 1; higher is better.

E. Assumptions
   - Linear relationship between X and y.
   - Errors are independent and normally distributed.
   - Homoscedasticity: constant error variance.

3. CODE IMPLEMENTATION
----------------------
Manual implementation of matrix operations + normal equation.
"""

import math
import random
from typing import List


# ---------------------------------------------------------------------------
# Matrix helpers (no NumPy)
# ---------------------------------------------------------------------------
def transpose(matrix: List[List[float]]) -> List[List[float]]:
    """Return the transpose of a matrix."""
    return [list(row) for row in zip(*matrix)]


def matmul(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    """Multiply two matrices."""
    rows_a, cols_a = len(A), len(A[0])
    rows_b, cols_b = len(B), len(B[0])
    if cols_a != rows_b:
        raise ValueError("Incompatible matrix dimensions")
    result = [[0.0] * cols_b for _ in range(rows_a)]
    for i in range(rows_a):
        for j in range(cols_b):
            result[i][j] = sum(A[i][k] * B[k][j] for k in range(cols_a))
    return result


def matvec(A: List[List[float]], v: List[float]) -> List[float]:
    """Multiply a matrix by a column vector."""
    return [sum(a * vi for a, vi in zip(row, v)) for row in A]


def inverse_2x2(matrix: List[List[float]]) -> List[List[float]]:
    """Inverse of a 2x2 matrix."""
    a, b = matrix[0]
    c, d = matrix[1]
    det = a * d - b * c
    if abs(det) < 1e-12:
        raise ValueError("Matrix is singular")
    return [[d / det, -b / det], [-c / det, a / det]]


def add_bias_column(X: List[List[float]]) -> List[List[float]]:
    """Prepend a column of 1s to X for the intercept β0."""
    return [[1.0] + row for row in X]


# ---------------------------------------------------------------------------
# Linear Regression using Normal Equation
# ---------------------------------------------------------------------------
def fit_linear_regression(X: List[List[float]], y: List[float]) -> List[float]:
    """
    Fit linear regression using the normal equation.
    X is a list of samples (without bias column); y is the target.
    Returns coefficients [β0, β1, β2, ...].
    """
    X_b = add_bias_column(X)
    Xt = transpose(X_b)
    XtX = matmul(Xt, X_b)
    Xty = matvec(Xt, y)

    # Only 2x2 inverse implemented for the single-feature case in this demo.
    if len(XtX) == 2:
        XtX_inv = inverse_2x2(XtX)
    else:
        raise NotImplementedError("This demo only supports 1-feature regression.")

    beta = matvec(XtX_inv, Xty)
    return beta


def predict(X: List[List[float]], beta: List[float]) -> List[float]:
    """Predict using learned coefficients."""
    X_b = add_bias_column(X)
    return matvec(X_b, beta)


def r2_score(y_true: List[float], y_pred: List[float]) -> float:
    """Compute R-squared."""
    mean_y = sum(y_true) / len(y_true)
    ss_tot = sum((yi - mean_y) ** 2 for yi in y_true)
    ss_res = sum((yi - pi) ** 2 for yi, pi in zip(y_true, y_pred))
    return 1 - ss_res / ss_tot if ss_tot > 0 else 0.0


def mean_squared_error(y_true: List[float], y_pred: List[float]) -> float:
    """Compute MSE."""
    return sum((yi - pi) ** 2 for yi, pi in zip(y_true, y_pred)) / len(y_true)


# ---------------------------------------------------------------------------
# Demo: Predict house prices from square footage
# ---------------------------------------------------------------------------
def demo_house_prices():
    """
    Synthetic dataset: house price (in lakhs) vs square footage (in 100 sq ft).
    True relationship: price = 50 + 0.7 * sqft
    """
    random.seed(42)
    X = [[x] for x in range(30, 210, 10)]  # 30, 40, ..., 200
    y = [50 + 0.7 * x[0] + random.gauss(0, 5) for x in X]

    beta = fit_linear_regression(X, y)
    y_pred = predict(X, beta)

    print("Linear Regression Demo: House Prices")
    print(f"  Learned coefficients: β0 = {beta[0]:.4f}, β1 = {beta[1]:.4f}")
    print(f"  True coefficients:    β0 = 50.0000, β1 = 0.7000")
    print(f"  R² score: {r2_score(y, y_pred):.4f}")
    print(f"  MSE: {mean_squared_error(y, y_pred):.4f}")
    print(f"  Prediction for 150 sqft house: {predict([[150]], beta)[0]:.2f} lakhs")


# ---------------------------------------------------------------------------
# Demo: Multiple-feature concept (using normal equation formula)
# ---------------------------------------------------------------------------
def demo_multiple_regression_concept():
    """
    Show the multiple regression equation conceptually:
    price = β0 + β1*sqft + β2*bedrooms
    We generate data from a known 3-coefficient model.
    """
    random.seed(1)
    # [sqft, bedrooms]
    X = [[100, 2], [120, 2], [150, 3], [180, 3], [200, 4], [250, 4]]
    y = [60 + 0.5 * x[0] + 10 * x[1] + random.gauss(0, 3) for x in X]

    print("\nMultiple Regression Concept")
    print(f"  Features: [sqft, bedrooms]")
    print(f"  Targets: {[round(v, 2) for v in y]}")
    print("  The normal equation β = (X^T X)^(-1) X^T y extends naturally to more features.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_house_prices()
    demo_multiple_regression_concept()
