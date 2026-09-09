"""
HYPOTHESIS TESTING
==================

1. WHAT IS HYPOTHESIS TESTING?
------------------------------
Hypothesis testing is a statistical method used to decide whether there is
enough evidence in a sample to support a claim about a population parameter.
It helps us move beyond "the sample looks different" to "is this difference
statistically significant?"

In AI Engineering:
- A/B testing for model variants, UI changes, or recommendation algorithms.
- Determining if a new feature improves a metric.
- Validating assumptions before deploying a model.

2. CORE CONCEPTS
----------------
A. The Two Hypotheses
   - Null Hypothesis (H0): The default assumption, usually "no effect" or
     "no difference".
   - Alternative Hypothesis (H1 or Ha): The claim we want to find evidence for.

B. Test Statistic
   A number computed from the sample data that summarises the evidence against H0.

C. Significance Level (α)
   The threshold for deciding whether the result is unusual enough to reject H0.
   Common values: 0.05, 0.01, 0.10.

D. p-value
   The probability of observing a test statistic at least as extreme as the one
   observed, assuming H0 is true.
   - Small p-value (≤ α): Reject H0.
   - Large p-value (> α): Fail to reject H0.

E. Type I and Type II Errors
   - Type I Error: Rejecting H0 when it is actually true (false positive).
   - Type II Error: Failing to reject H0 when it is actually false (false negative).

F. One-Tailed vs Two-Tailed Tests
   - One-tailed: Tests for an effect in one direction.
   - Two-tailed: Tests for an effect in either direction.

G. Z-Test vs T-Test
   - Z-test: Used when population variance is known or sample size is large.
   - T-test: Used when population variance is unknown and sample size is small.

3. CODE IMPLEMENTATIONS
-----------------------
"""

import random
import math
from typing import Tuple


# ---------------------------------------------------------------------------
# A. Z-Test for a Population Proportion
# ---------------------------------------------------------------------------
def z_test_proportion(
    successes: int, n: int, p0: float, alpha: float = 0.05, two_tailed: bool = True
) -> Tuple[float, float, str]:
    """
    Test H0: p = p0 against H1: p != p0 (two-tailed) or p > p0 / p < p0.
    Returns (z_statistic, p_value, decision).
    """
    p_hat = successes / n
    se = math.sqrt(p0 * (1 - p0) / n)
    z = (p_hat - p0) / se

    if two_tailed:
        p_value = 2 * (1 - normal_cdf(abs(z)))
        decision = "Reject H0" if p_value < alpha else "Fail to reject H0"
    else:
        p_value = 1 - normal_cdf(z)
        decision = "Reject H0" if p_value < alpha else "Fail to reject H0"

    return z, p_value, decision


def normal_cdf(x: float) -> float:
    """Approximate the standard normal CDF using the error function."""
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def demo_z_test_proportion():
    """
    Example: A model is claimed to have 70% accuracy. In 200 samples, it
    correctly predicts 160. Is the accuracy significantly different from 70%?
    """
    successes, n, p0 = 160, 200, 0.70
    z, p_value, decision = z_test_proportion(successes, n, p0)

    print("A. Z-Test for Proportion")
    print(f"  Observed accuracy = {successes}/{n} = {successes / n:.4f}")
    print(f"  H0: p = {p0}")
    print(f"  Z-statistic = {z:.4f}")
    print(f"  p-value     = {p_value:.4f}")
    print(f"  Decision (α=0.05): {decision}")


# ---------------------------------------------------------------------------
# B. One-Sample Z-Test for a Mean
# ---------------------------------------------------------------------------
def z_test_mean(
    sample_mean: float, mu0: float, sigma: float, n: int, alpha: float = 0.05
) -> Tuple[float, float, str]:
    """
    Test H0: μ = μ0 when population standard deviation is known.
    Two-tailed test.
    """
    se = sigma / math.sqrt(n)
    z = (sample_mean - mu0) / se
    p_value = 2 * (1 - normal_cdf(abs(z)))
    decision = "Reject H0" if p_value < alpha else "Fail to reject H0"
    return z, p_value, decision


def demo_z_test_mean():
    """
    Example: A battery is supposed to last μ = 500 hours with σ = 20.
    A sample of 40 batteries has mean 495 hours. Is there a significant drop?
    """
    sample_mean, mu0, sigma, n = 495, 500, 20, 40
    z, p_value, decision = z_test_mean(sample_mean, mu0, sigma, n)

    print("\nB. Z-Test for Mean")
    print(f"  Sample mean = {sample_mean}, H0: μ = {mu0}, σ = {sigma}, n = {n}")
    print(f"  Z-statistic = {z:.4f}")
    print(f"  p-value     = {p_value:.4f}")
    print(f"  Decision (α=0.05): {decision}")


# ---------------------------------------------------------------------------
# C. Type I and Type II Error Simulation
# ---------------------------------------------------------------------------
def simulate_errors(n_trials: int = 10_000):
    """
    Simulate coin flips under H0: p=0.5 to demonstrate Type I error rate.
    Using α=0.05, we expect to falsely reject H0 about 5% of the time.
    """
    alpha = 0.05
    type_i_count = 0
    n = 100  # flips per trial
    p0 = 0.5

    for _ in range(n_trials):
        successes = sum(1 for _ in range(n) if random.random() < p0)
        _, p_value, _ = z_test_proportion(successes, n, p0, alpha=alpha)
        if p_value < alpha:
            type_i_count += 1

    empirical_type_i_rate = type_i_count / n_trials
    print(f"\nC. Type I Error Simulation")
    print(f"  Simulated {n_trials} trials under H0: p=0.5")
    print(f"  Empirical Type I error rate = {empirical_type_i_rate:.4f}")
    print(f"  Expected rate (α)           = {alpha:.4f}")


# ---------------------------------------------------------------------------
# D. T-Statistic (Concept + Manual Critical Value Check)
# ---------------------------------------------------------------------------
def t_statistic(sample: list, mu0: float) -> float:
    """
    Compute the t-statistic for a one-sample t-test.
    t = (x̄ - μ0) / (s / sqrt(n))
    """
    n = len(sample)
    mean = sum(sample) / n
    sample_var = sum((x - mean) ** 2 for x in sample) / (n - 1)
    s = math.sqrt(sample_var)
    se = s / math.sqrt(n)
    return (mean - mu0) / se


def demo_t_test():
    """
    Example: 10 test scores. H0: μ = 75.
    For a small sample with unknown variance, we use the t-statistic.
    """
    scores = [72, 78, 81, 74, 69, 85, 77, 76, 80, 73]
    mu0 = 75
    t = t_statistic(scores, mu0)

    # Critical t-value for df=9, two-tailed α=0.05 (approximately 2.262)
    critical_value = 2.262

    print(f"\nD. One-Sample T-Test")
    print(f"  Sample: {scores}")
    print(f"  H0: μ = {mu0}")
    print(f"  t-statistic = {t:.4f}")
    print(f"  Critical value (α=0.05, df=9, two-tailed) = ±{critical_value}")
    print(f"  Decision: {'Reject H0' if abs(t) > critical_value else 'Fail to reject H0'}")


# ---------------------------------------------------------------------------
# E. A/B Test Concept: Compare Two Proportions
# ---------------------------------------------------------------------------
def two_proportion_z_test(
    successes_a: int, n_a: int, successes_b: int, n_b: int, alpha: float = 0.05
) -> Tuple[float, float, str]:
    """
    Test H0: p_A = p_B using pooled proportion.
    """
    p_a = successes_a / n_a
    p_b = successes_b / n_b
    p_pooled = (successes_a + successes_b) / (n_a + n_b)

    se = math.sqrt(p_pooled * (1 - p_pooled) * (1 / n_a + 1 / n_b))
    z = (p_a - p_b) / se
    p_value = 2 * (1 - normal_cdf(abs(z)))
    decision = "Reject H0" if p_value < alpha else "Fail to reject H0"

    return z, p_value, decision


def demo_ab_test():
    """
    Model A: 300/1000 correct. Model B: 340/1000 correct.
    Is Model B significantly better?
    """
    z, p_value, decision = two_proportion_z_test(300, 1000, 340, 1000)

    print(f"\nE. Two-Proportion Z-Test (A/B Test)")
    print(f"  Model A accuracy = 300/1000 = 0.300")
    print(f"  Model B accuracy = 340/1000 = 0.340")
    print(f"  Z-statistic = {z:.4f}")
    print(f"  p-value     = {p_value:.4f}")
    print(f"  Decision (α=0.05): {decision}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    random.seed(42)
    demo_z_test_proportion()
    demo_z_test_mean()
    simulate_errors()
    demo_t_test()
    demo_ab_test()
