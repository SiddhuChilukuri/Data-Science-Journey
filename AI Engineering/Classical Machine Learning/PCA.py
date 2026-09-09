"""
PRINCIPAL COMPONENT ANALYSIS (PCA)
==================================

1. WHAT IS PCA?
---------------
PCA is an unsupervised dimensionality reduction technique that transforms data
into a new coordinate system where the greatest variance lies along the first
axis (first principal component), the second greatest variance along the second
axis, and so on.

In AI Engineering:
- Reduce feature dimensions for visualisation and faster training.
- Remove multicollinearity and noise.
- Preprocessing step before clustering or classification.
- Image compression and feature extraction.

2. CORE CONCEPTS
----------------
A. Variance Maximisation
   Principal components are directions that capture the maximum variance in data.

B. Orthogonality
   Each principal component is orthogonal (uncorrelated) to the others.

C. Covariance Matrix
   For centred data X, the covariance matrix is C = (X^T X) / (n - 1).
   PCA finds the eigenvectors and eigenvalues of this matrix.

D. Eigenvectors and Eigenvalues
   - Eigenvectors: directions of the principal components.
   - Eigenvalues: amount of variance captured along each direction.

E. Dimensionality Reduction
   Project data onto the top-k eigenvectors to reduce dimensions while preserving
as much variance as possible.

F. Explained Variance Ratio
   The proportion of total variance captured by each component:
        λ_i / Σλ_j

3. CODE IMPLEMENTATION
----------------------
A 2D PCA implementation from scratch to visualise and reduce dimensions.
"""

import math
import random
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Matrix helpers
# ---------------------------------------------------------------------------
def mean(values: List[float]) -> float:
    return sum(values) / len(values)


def transpose(matrix: List[List[float]]) -> List[List[float]]:
    return [list(row) for row in zip(*matrix)]


def matmul(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    rows_a, cols_a = len(A), len(A[0])
    rows_b, cols_b = len(B), len(B[0])
    if cols_a != rows_b:
        raise ValueError("Incompatible dimensions")
    return [[sum(A[i][k] * B[k][j] for k in range(cols_a)) for j in range(cols_b)] for i in range(rows_a)]


def subtract_vector(a: List[float], b: List[float]) -> List[float]:
    return [x - y for x, y in zip(a, b)]


def scale_vector(v: List[float], scalar: float) -> List[float]:
    return [x * scalar for x in v]


def dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def norm(v: List[float]) -> float:
    return math.sqrt(sum(x ** 2 for x in v))


def normalise(v: List[float]) -> List[float]:
    n = norm(v)
    return [x / n for x in v]


# ---------------------------------------------------------------------------
# Covariance matrix for 2D data
# ---------------------------------------------------------------------------
def covariance_matrix_2d(X: List[List[float]]) -> List[List[float]]:
    """Compute covariance matrix for 2D data (assumes n-1 denominator)."""
    n = len(X)
    x_vals = [row[0] for row in X]
    y_vals = [row[1] for row in X]

    mean_x = mean(x_vals)
    mean_y = mean(y_vals)

    cov_xx = sum((x - mean_x) ** 2 for x in x_vals) / (n - 1)
    cov_yy = sum((y - mean_y) ** 2 for y in y_vals) / (n - 1)
    cov_xy = sum((x - mean_x) * (y - mean_y) for x, y in zip(x_vals, y_vals)) / (n - 1)

    return [[cov_xx, cov_xy], [cov_xy, cov_yy]]


# ---------------------------------------------------------------------------
# Eigenvalues and eigenvectors for a 2x2 symmetric matrix
# ---------------------------------------------------------------------------
def eigen_2x2(matrix: List[List[float]]) -> List[Tuple[float, List[float]]]:
    """Compute eigenvalues and eigenvectors of a 2x2 symmetric matrix."""
    a, b = matrix[0][0], matrix[0][1]
    d = matrix[1][1]

    # Characteristic equation: λ^2 - (a+d)λ + (ad - b^2) = 0
    trace = a + d
    det = a * d - b * b

    lambda1 = (trace + math.sqrt(trace * trace - 4 * det)) / 2
    lambda2 = (trace - math.sqrt(trace * trace - 4 * det)) / 2

    # Eigenvectors
    def eigenvector(lam):
        if abs(b) > 1e-10:
            v = [lam - d, b]
        else:
            v = [1, 0] if abs(a - lam) < 1e-10 else [0, 1]
        return normalise(v)

    v1 = eigenvector(lambda1)
    v2 = eigenvector(lambda2)

    return [(lambda1, v1), (lambda2, v2)]


# ---------------------------------------------------------------------------
# PCA: reduce 2D to 1D
# ---------------------------------------------------------------------------
def centre_data(X: List[List[float]]) -> List[List[float]]:
    """Subtract the mean from each column."""
    means = [mean(col) for col in transpose(X)]
    return [subtract_vector(row, means) for row in X]


def fit_pca_2d(X: List[List[float]]) -> Tuple[List[Tuple[float, List[float]]], List[List[float]]]:
    """Return (eigenvalue/eigenvector pairs, centred data)."""
    X_centred = centre_data(X)
    cov = covariance_matrix_2d(X_centred)
    eig = eigen_2x2(cov)
    # Sort by eigenvalue descending
    eig.sort(key=lambda pair: pair[0], reverse=True)
    return eig, X_centred


def project_onto_component(X_centred: List[List[float]], component: List[float]) -> List[float]:
    """Project each centred point onto a principal component (1D)."""
    return [dot(row, component) for row in X_centred]


def reconstruct_from_1d(scores: List[float], component: List[float], means: List[float]) -> List[List[float]]:
    """Reconstruct approximate 2D points from 1D scores."""
    return [add_vectors(scale_vector(component, s), means) for s in scores]


def add_vectors(a: List[float], b: List[float]) -> List[float]:
    return [x + y for x, y in zip(a, b)]


# ---------------------------------------------------------------------------
# Demo: Simple 2D PCA
# ---------------------------------------------------------------------------
def demo_pca_2d():
    """Apply PCA to 2D correlated data and reduce to 1 dimension."""
    random.seed(42)
    X = []
    for _ in range(50):
        x = random.gauss(5, 2)
        y = 2 * x + random.gauss(0, 1)
        X.append([x, y])

    eig, X_centred = fit_pca_2d(X)
    lambda1, pc1 = eig[0]
    lambda2, pc2 = eig[1]

    total_variance = lambda1 + lambda2
    explained_ratio_pc1 = lambda1 / total_variance

    print("PCA Demo (2D data)")
    print(f"  Eigenvalue 1 (PC1): {lambda1:.4f}")
    print(f"  Eigenvalue 2 (PC2): {lambda2:.4f}")
    print(f"  PC1 direction: {pc1}")
    print(f"  PC2 direction: {pc2}")
    print(f"  Variance explained by PC1: {explained_ratio_pc1:.2%}")

    # Project to 1D and reconstruct
    means = [mean(col) for col in transpose(X)]
    scores = project_onto_component(X_centred, pc1)
    reconstructed = reconstruct_from_1d(scores, pc1, means)

    # Compute reconstruction error
    mse = sum((x - r[0]) ** 2 + (y - r[1]) ** 2 for (x, y), r in zip(X, reconstructed)) / len(X)
    print(f"  Reconstruction MSE after 1D projection: {mse:.4f}")


# ---------------------------------------------------------------------------
# Demo: Decorrelation concept
# ---------------------------------------------------------------------------
def demo_decorrelation():
    """Show that covariance between projected components is near zero."""
    X = [[1, 2], [2, 4], [3, 6], [4, 8], [5, 10]]  # perfectly correlated 2D
    eig, X_centred = fit_pca_2d(X)
    pc1, pc2 = eig[0][1], eig[1][1]

    scores1 = project_onto_component(X_centred, pc1)
    scores2 = project_onto_component(X_centred, pc2)

    mean1 = mean(scores1)
    mean2 = mean(scores2)
    cov = sum((a - mean1) * (b - mean2) for a, b in zip(scores1, scores2)) / (len(scores1) - 1)

    print("\nDecorrelation Demo")
    print(f"  Original data covariance between x and y is high.")
    print(f"  Covariance of PC1 scores and PC2 scores: {cov:.6f} (≈ 0)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    random.seed(42)
    demo_pca_2d()
    demo_decorrelation()
