"""
CORRELATION
===========

1. WHAT IS CORRELATION?
-----------------------
Correlation measures the strength and direction of a linear relationship between
two variables. It answers questions like:
- "As study hours increase, do exam scores tend to increase?"
- "Is there a relationship between advertising spend and sales?"

Correlation does NOT imply causation. Two variables may be correlated because
one causes the other, a third variable affects both, or purely by chance.

In AI Engineering:
- Feature selection: remove highly correlated features to reduce multicollinearity.
- Exploratory data analysis (EDA): understand relationships between variables.
- Detecting data leakage: target and feature should not be spuriously correlated.

2. CORE CONCEPTS
----------------
A. Pearson Correlation Coefficient (r)
   Measures linear correlation between two continuous variables.
   Range: -1 to +1.
   - +1: perfect positive linear relationship.
   - 0: no linear relationship.
   - -1: perfect negative linear relationship.

   Formula:
        r = Cov(X, Y) / (σ_X * σ_Y)
   where Cov(X, Y) = E[(X - μ_X)(Y - μ_Y)]

B. Covariance
   Indicates the direction of the relationship:
   - Positive covariance: X and Y tend to be above/below their means together.
   - Negative covariance: when X is above its mean, Y tends to be below its mean.
   Covariance magnitude is hard to interpret, so we standardise it into correlation.

C. Spearman Rank Correlation
   Measures monotonic (not necessarily linear) relationships.
   Useful when data is ordinal or non-linearly related.

D. Correlation vs Causation
   - Ice cream sales correlate with drowning incidents (both increase in summer).
   - Correlation alerts us to patterns; experiments establish causation.

E. Pitfalls
   - Outliers can heavily influence Pearson correlation.
   - Correlation only captures linear trends.
   - Zero correlation does not mean no relationship (e.g., X vs X^2).

3. CODE IMPLEMENTATIONS
-----------------------
"""

import random
import math
from typing import List, Tuple


# ---------------------------------------------------------------------------
# A. Pearson Correlation
# ---------------------------------------------------------------------------
def mean(values: List[float]) -> float:
    return sum(values) / len(values)


def covariance(xs: List[float], ys: List[float]) -> float:
    """Population covariance of two variables."""
    n = len(xs)
    x_mean = mean(xs)
    y_mean = mean(ys)
    return sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / n


def standard_deviation(values: List[float]) -> float:
    """Population standard deviation."""
    m = mean(values)
    var = sum((x - m) ** 2 for x in values) / len(values)
    return math.sqrt(var)


def pearson_correlation(xs: List[float], ys: List[float]) -> float:
    """
    Compute Pearson correlation coefficient manually.
    r = Cov(X, Y) / (σ_X * σ_Y)
    """
    cov = covariance(xs, ys)
    std_x = standard_deviation(xs)
    std_y = standard_deviation(ys)

    if std_x == 0 or std_y == 0:
        raise ValueError("Standard deviation of one variable is zero.")

    return cov / (std_x * std_y)


def demo_pearson():
    """Compute Pearson correlation on study hours vs exam scores."""
    study_hours = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    exam_scores = [35, 45, 50, 65, 70, 78, 82, 88, 90, 95]

    r = pearson_correlation(study_hours, exam_scores)
    print(f"Study Hours vs Exam Scores:")
    print(f"  Pearson r = {r:.4f}")
    print(f"  Interpretation: {'Strong positive' if r > 0.7 else 'Moderate positive' if r > 0.3 else 'Weak or no'} linear relationship")


# ---------------------------------------------------------------------------
# B. Perfect Positive, Perfect Negative, and No Correlation
# ---------------------------------------------------------------------------
def demo_correlation_types():
    """Show examples of different correlation patterns."""
    x = list(range(-10, 11))  # -10 to 10

    positive = [2 * xi + 5 for xi in x]
    negative = [-3 * xi + 10 for xi in x]
    no_relation = [random.uniform(-50, 50) for _ in x]

    print("\nTypes of Correlation:")
    print(f"  Perfect positive:  r = {pearson_correlation(x, positive):.4f}")
    print(f"  Perfect negative:  r = {pearson_correlation(x, negative):.4f}")
    print(f"  No linear relation: r = {pearson_correlation(x, no_relation):.4f}")


# ---------------------------------------------------------------------------
# C. Spearman Rank Correlation (Manual)
# ---------------------------------------------------------------------------
def rank(values: List[float]) -> List[float]:
    """Assign ranks to values (1 = smallest). Handles ties by averaging ranks."""
    sorted_indices = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0] * len(values)
    i = 0
    while i < len(sorted_indices):
        j = i
        # Find group of ties
        while j + 1 < len(sorted_indices) and values[sorted_indices[j + 1]] == values[sorted_indices[i]]:
            j += 1
        # Average rank for ties
        avg_rank = (i + 1 + j + 1) / 2
        for k in range(i, j + 1):
            ranks[sorted_indices[k]] = avg_rank
        i = j + 1
    return ranks


def spearman_correlation(xs: List[float], ys: List[float]) -> float:
    """Compute Spearman rank correlation."""
    rank_x = rank(xs)
    rank_y = rank(ys)
    return pearson_correlation(rank_x, rank_y)


def demo_spearman():
    """
    Spearman captures monotonic (not necessarily linear) relationships.
    Example: X vs X^3 is perfectly monotonic but not linear over a wide range.
    """
    x = list(range(-5, 6))
    y_cubic = [xi ** 3 for xi in x]

    r_pearson = pearson_correlation(x, y_cubic)
    r_spearman = spearman_correlation(x, y_cubic)

    print("\nLinear vs Monotonic Relationship:")
    print(f"  X vs X^3:")
    print(f"    Pearson r  = {r_pearson:.4f}")
    print(f"    Spearman r = {r_spearman:.4f}")


# ---------------------------------------------------------------------------
# D. Sensitivity to Outliers
# ---------------------------------------------------------------------------
def demo_outlier_effect():
    """Show how a single outlier can distort Pearson correlation."""
    x = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    y_clean = [2, 4, 6, 8, 10, 12, 14, 16, 18]  # Perfect linear

    r_clean = pearson_correlation(x, y_clean)

    # Add an outlier
    x_with_outlier = x + [10]
    y_with_outlier = y_clean + [100]
    r_with_outlier = pearson_correlation(x_with_outlier, y_with_outlier)

    print("\nEffect of Outliers:")
    print(f"  Without outlier:  r = {r_clean:.4f}")
    print(f"  With outlier:     r = {r_with_outlier:.4f}")


# ---------------------------------------------------------------------------
# E. Correlation Matrix
# ---------------------------------------------------------------------------
def correlation_matrix(data: List[List[float]]) -> List[List[float]]:
    """
    Compute Pearson correlation matrix for a list of variables.
    Each inner list is one variable's observations.
    """
    n_vars = len(data)
    matrix = [[0.0] * n_vars for _ in range(n_vars)]

    for i in range(n_vars):
        for j in range(n_vars):
            matrix[i][j] = pearson_correlation(data[i], data[j])

    return matrix


def demo_correlation_matrix():
    """Show correlation matrix among height, weight, and shoe size (simulated)."""
    # Simulate data: height and weight are positively correlated; shoe size
    # is correlated with height but less directly with weight.
    n = 100
    random.seed(42)

    height = [160 + random.gauss(0, 10) for _ in range(n)]
    weight = [50 + 0.8 * (h - 160) + random.gauss(0, 5) for h in height]
    shoe_size = [7 + 0.05 * h + random.gauss(0, 0.5) for h in height]

    variables = [height, weight, shoe_size]
    labels = ["Height", "Weight", "Shoe Size"]
    matrix = correlation_matrix(variables)

    print("\nCorrelation Matrix:")
    print(f"{'':>12} | {'Height':>10} | {'Weight':>10} | {'Shoe Size':>10}")
    print("-" * 50)
    for i, label in enumerate(labels):
        row = " | ".join(f"{matrix[i][j]:>10.3f}" for j in range(len(labels)))
        print(f"{label:>12} | {row}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    random.seed(42)
    demo_pearson()
    demo_correlation_types()
    demo_spearman()
    demo_outlier_effect()
    demo_correlation_matrix()
