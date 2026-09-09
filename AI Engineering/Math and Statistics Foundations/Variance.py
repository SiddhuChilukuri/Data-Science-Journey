"""
VARIANCE AND STANDARD DEVIATION
===============================

1. WHAT IS VARIANCE?
--------------------
Variance measures how spread out the values of a random variable are around its
mean. A low variance means values cluster close to the mean; a high variance
means they are spread out over a wider range.

Standard deviation is simply the square root of variance, expressed in the same
units as the original data, which makes it easier to interpret.

In AI Engineering:
- Variance appears in bias-variance trade-off (model overfitting/underfitting).
- It measures uncertainty in predictions.
- Portfolio optimisation and risk analysis depend on variance.

2. CORE CONCEPTS
----------------
A. Population Variance
   Var(X) = E[(X - μ)^2] = E[X^2] - (E[X])^2
   where μ = E[X].

B. Sample Variance
   When we estimate variance from a sample, we use Bessel's correction (n-1)
   to make it unbiased:
        s^2 = Σ(x_i - x̄)^2 / (n - 1)

C. Standard Deviation
   σ = sqrt(Var(X))
   s = sqrt(s^2)

D. Variance of a Sum
   Var(aX + b) = a^2 Var(X)
   Var(X + Y) = Var(X) + Var(Y) + 2Cov(X, Y)
   If X and Y are independent: Var(X + Y) = Var(X) + Var(Y)

E. Chebyshev's Inequality
   For any distribution with finite mean μ and variance σ^2:
        P(|X - μ| >= kσ) <= 1 / k^2
   This gives a universal bound on how far values can deviate from the mean.

3. CODE IMPLEMENTATIONS
-----------------------
"""

import random
import math
from typing import List


# ---------------------------------------------------------------------------
# A. Population vs Sample Variance
# ---------------------------------------------------------------------------
def population_variance(values: List[float]) -> float:
    """Variance of an entire population: divides by n."""
    mean = sum(values) / len(values)
    return sum((x - mean) ** 2 for x in values) / len(values)


def sample_variance(values: List[float]) -> float:
    """Unbiased sample variance: divides by n - 1 (Bessel's correction)."""
    n = len(values)
    if n < 2:
        raise ValueError("Need at least two values for sample variance.")
    mean = sum(values) / n
    return sum((x - mean) ** 2 for x in values) / (n - 1)


def standard_deviation(values: List[float], sample: bool = False) -> float:
    """Standard deviation of values; set sample=True for sample std dev."""
    var = sample_variance(values) if sample else population_variance(values)
    return math.sqrt(var)


def demo_variances():
    """Compare population and sample variance/standard deviation."""
    data = [12, 15, 18, 21, 24]
    pop_var = population_variance(data)
    samp_var = sample_variance(data)
    pop_std = standard_deviation(data, sample=False)
    samp_std = standard_deviation(data, sample=True)

    print(f"Data: {data}")
    print(f"  Population variance  = {pop_var:.4f}")
    print(f"  Sample variance      = {samp_var:.4f}")
    print(f"  Population std dev   = {pop_std:.4f}")
    print(f"  Sample std dev       = {samp_std:.4f}")


# ---------------------------------------------------------------------------
# B. Variance via E[X^2] - (E[X])^2
# ---------------------------------------------------------------------------
def variance_via_expectation(values: List[float]) -> float:
    """Population variance computed as E[X^2] - (E[X])^2."""
    n = len(values)
    ex = sum(values) / n
    ex2 = sum(x ** 2 for x in values) / n
    return ex2 - ex ** 2


def demo_expectation_formula():
    """Verify Var(X) = E[X^2] - (E[X])^2 on a die distribution."""
    die_rolls = [random.randint(1, 6) for _ in range(100_000)]
    var_direct = population_variance(die_rolls)
    var_exp = variance_via_expectation(die_rolls)

    print(f"\nDie rolls (n=100k):")
    print(f"  Var(X) direct              = {var_direct:.4f}")
    print(f"  Var(X) = E[X^2] - E[X]^2   = {var_exp:.4f}")
    print(f"  Theoretical variance of die = {35 / 12:.4f}")


# ---------------------------------------------------------------------------
# C. Variance of Sum and Scaling
# ---------------------------------------------------------------------------
def demo_sum_and_scale():
    """
    Verify:
      Var(2X) = 4 Var(X)
      Var(X + Y) = Var(X) + Var(Y) for independent X, Y
    """
    n = 30_000
    X = [random.random() for _ in range(n)]          # Uniform(0,1)
    Y = [random.random() for _ in range(n)]          # Uniform(0,1)

    var_x = population_variance(X)
    var_y = population_variance(Y)
    var_2x = population_variance([2 * x for x in X])
    var_x_plus_y = population_variance([x + y for x, y in zip(X, Y)])

    print(f"\nVariance properties (Uniform(0,1) samples):")
    print(f"  Var(X)            = {var_x:.6f}  (theory 1/12 ≈ 0.0833)")
    print(f"  Var(2X)           = {var_2x:.6f}  (should ≈ 4 * Var(X) = {4 * var_x:.6f})")
    print(f"  Var(X + Y)        = {var_x_plus_y:.6f}  (should ≈ Var(X)+Var(Y) = {var_x + var_y:.6f})")


# ---------------------------------------------------------------------------
# D. Effect of Spread on Variance
# ---------------------------------------------------------------------------
def demo_spread():
    """Show that wider-spread data has larger variance."""
    narrow = [49, 50, 51, 50, 50]
    wide = [10, 90, 50, 30, 70]

    print(f"\nEffect of spread:")
    print(f"  Narrow data {narrow}: variance = {population_variance(narrow):.2f}")
    print(f"  Wide data   {wide}: variance = {population_variance(wide):.2f}")


# ---------------------------------------------------------------------------
# E. Chebyshev's Inequality Demo
# ---------------------------------------------------------------------------
def demo_chebyshev():
    """
    Chebyshev: P(|X - μ| >= kσ) <= 1/k^2.
    Test on an exponential distribution which is skewed.
    """
    lam = 0.5
    # Generate exponential samples by inverse transform
    samples = [-math.log(1 - random.random()) / lam for _ in range(100_000)]

    mean = sum(samples) / len(samples)
    var = population_variance(samples)
    std = math.sqrt(var)

    print(f"\nChebyshev's Inequality (Exponential lambda={lam}):")
    print(f"  Empirical mean = {mean:.3f}, std = {std:.3f}")
    for k in [2, 3, 4]:
        empirical = sum(1 for x in samples if abs(x - mean) >= k * std) / len(samples)
        bound = 1 / (k ** 2)
        print(f"  k={k}: Empirical P(|X-μ| >= {k}σ) = {empirical:.4f}, Chebyshev bound <= {bound:.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    random.seed(42)
    demo_variances()
    demo_expectation_formula()
    demo_sum_and_scale()
    demo_spread()
    demo_chebyshev()
