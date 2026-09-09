"""
CONFIDENCE INTERVALS
====================

1. WHAT IS A CONFIDENCE INTERVAL?
----------------------------------
A confidence interval (CI) gives a range of plausible values for an unknown
population parameter, based on sample data. Instead of saying "the estimate is
exactly 0.42", we say "we are 95% confident the true value lies between 0.38
and 0.46".

Important interpretation: A 95% CI means that if we repeated the sampling process
many times, about 95% of the intervals we construct would contain the true
population parameter.

In AI Engineering:
- Reporting uncertainty in model performance metrics (accuracy, AUC, etc.).
- A/B testing: "Model B improved click-through rate by 2-5%".
- Estimating confidence in predictions and parameter estimates.

2. CORE CONCEPTS
----------------
A. CI for a Population Mean (σ known)
   x̄ ± z*(σ / sqrt(n))
   where z* is the critical value for the desired confidence level.

B. CI for a Population Mean (σ unknown, use t-distribution)
   x̄ ± t*(s / sqrt(n))
   where s is the sample standard deviation and t* depends on degrees of freedom.

C. CI for a Population Proportion
   p̂ ± z* * sqrt(p̂(1 - p̂) / n)
   Common for classification accuracy, conversion rates, click rates.

D. Margin of Error
   The quantity added/subtracted from the point estimate to form the interval.
   Margin of Error = critical_value * standard_error.

E. Factors Affecting CI Width
   - Higher confidence level → wider interval.
   - Larger sample size → narrower interval.
   - Greater variability → wider interval.

3. CODE IMPLEMENTATIONS
-----------------------
"""

import random
import math
from typing import Tuple


# ---------------------------------------------------------------------------
# A. CI for Mean (Population σ Known)
# ---------------------------------------------------------------------------
def ci_mean_sigma_known(
    sample_mean: float, sigma: float, n: int, confidence: float = 0.95
) -> Tuple[float, float]:
    """
    Confidence interval for population mean when σ is known.
    """
    z_star = z_critical(confidence)
    se = sigma / math.sqrt(n)
    margin = z_star * se
    return sample_mean - margin, sample_mean + margin


def z_critical(confidence: float) -> float:
    """
    Return the two-tailed z critical value for a given confidence level.
    Uses an approximate inverse normal CDF.
    """
    alpha = 1 - confidence
    # Approximate inverse CDF for standard normal
    p = 1 - alpha / 2
    return inverse_normal_cdf(p)


def inverse_normal_cdf(p: float) -> float:
    """
    Approximate inverse standard normal CDF using the Beasley-Springer-Moro
    algorithm. Good enough for educational use.
    """
    if p <= 0 or p >= 1:
        raise ValueError("p must be in (0, 1)")

    a1 = -39.6968302866538
    a2 = 220.946098424521
    a3 = -275.928510446969
    a4 = 138.357751867269
    a5 = -30.6647980661472
    a6 = 2.50662827745924

    b1 = -54.4760987982241
    b2 = 161.585836858065
    b3 = -155.698979859887
    b4 = 66.8013118877200
    b5 = -13.2806816858857

    c1 = -0.00778489400243029
    c2 = -0.322396458441136
    c3 = -2.40075827716184
    c4 = -2.54973253934373
    c5 = 4.37466414146497
    c6 = 2.93816398269878

    d1 = 0.00778469570904146
    d2 = 0.322467129070040
    d3 = 2.44513413714300
    d4 = 3.75440866190742

    p_low = 0.02425
    p_high = 1 - p_low

    if p < p_low:
        q = math.sqrt(-2 * math.log(p))
        x = (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / (
            ((((d1 * q + d2) * q + d3) * q + d4) * q + 1)
        )
        return x
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        x = ((((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q) / (
            (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1)
        )
        return x
    else:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / (
            ((((d1 * q + d2) * q + d3) * q + d4) * q + 1)
        )
        return x


def demo_ci_mean_known_sigma():
    """
    Battery life example: sample mean = 510 hours, σ = 20, n = 40.
    Build a 95% CI for true mean battery life.
    """
    sample_mean, sigma, n = 510, 20, 40
    lower, upper = ci_mean_sigma_known(sample_mean, sigma, n)
    print("A. CI for Mean (σ known)")
    print(f"  Sample mean = {sample_mean}, σ = {sigma}, n = {n}")
    print(f"  95% CI for μ: [{lower:.2f}, {upper:.2f}]")


# ---------------------------------------------------------------------------
# B. CI for Mean (σ Unknown, use t-distribution)
# ---------------------------------------------------------------------------
def ci_mean_sigma_unknown(
    sample: list, confidence: float = 0.95
) -> Tuple[float, float]:
    """
    Confidence interval for population mean when σ is unknown.
    Uses a t critical value approximation for common confidence levels.
    """
    n = len(sample)
    mean = sum(sample) / n
    sample_var = sum((x - mean) ** 2 for x in sample) / (n - 1)
    s = math.sqrt(sample_var)
    se = s / math.sqrt(n)

    t_star = t_critical(n - 1, confidence)
    margin = t_star * se
    return mean - margin, mean + margin


def t_critical(df: int, confidence: float) -> float:
    """
    Return an approximate t critical value for common confidence levels.
    For df > 30, t critical ≈ z critical.
    """
    if df > 30:
        return z_critical(confidence)

    alpha = 1 - confidence
    # Approximate lookup for 90%, 95%, 99% two-tailed
    lookup = {
        0.90: {1: 6.314, 5: 2.015, 10: 1.812, 20: 1.725, 30: 1.697},
        0.95: {1: 12.706, 5: 2.571, 10: 2.228, 20: 2.086, 30: 2.042},
        0.99: {1: 63.657, 5: 4.032, 10: 3.169, 20: 2.845, 30: 2.750},
    }
    level_table = lookup.get(confidence, lookup[0.95])
    closest_df = min(level_table.keys(), key=lambda d: abs(d - df))
    return level_table[closest_df]


def demo_ci_mean_unknown_sigma():
    """Build a 95% CI from a small sample of test scores."""
    scores = [72, 78, 81, 74, 69, 85, 77, 76, 80, 73]
    lower, upper = ci_mean_sigma_unknown(scores)
    print("\nB. CI for Mean (σ unknown, t-distribution)")
    print(f"  Sample: {scores}")
    print(f"  95% CI for μ: [{lower:.2f}, {upper:.2f}]")


# ---------------------------------------------------------------------------
# C. CI for Population Proportion
# ---------------------------------------------------------------------------
def ci_proportion(
    successes: int, n: int, confidence: float = 0.95
) -> Tuple[float, float]:
    """Confidence interval for a population proportion."""
    p_hat = successes / n
    z = z_critical(confidence)
    se = math.sqrt(p_hat * (1 - p_hat) / n)
    margin = z * se
    return p_hat - margin, p_hat + margin


def demo_ci_proportion():
    """
    Model accuracy: 160 correct out of 200. Build a 95% CI for true accuracy.
    """
    successes, n = 160, 200
    lower, upper = ci_proportion(successes, n)
    print("\nC. CI for Proportion")
    print(f"  Observed accuracy = {successes}/{n} = {successes / n:.4f}")
    print(f"  95% CI for p: [{lower:.4f}, {upper:.4f}]")


# ---------------------------------------------------------------------------
# D. Simulation: Coverage Probability of a 95% CI
# ---------------------------------------------------------------------------
def simulate_coverage(n_simulations: int = 10_000, n_sample: int = 50):
    """
    Generate samples from Normal(100, 15^2). For each, build a 95% CI using the
    known population σ. Count how often the true mean (100) is captured.
    Should be close to 95%.
    """
    mu_true = 100
    sigma = 15

    captured = 0
    for _ in range(n_simulations):
        sample = [random.gauss(mu_true, sigma) for _ in range(n_sample)]
        sample_mean = sum(sample) / n_sample
        lower, upper = ci_mean_sigma_known(sample_mean, sigma, n_sample)
        if lower <= mu_true <= upper:
            captured += 1

    coverage = captured / n_simulations
    print(f"\nD. Coverage Probability Simulation")
    print(f"  True μ = {mu_true}, σ = {sigma}, sample size = {n_sample}")
    print(f"  Simulated coverage of 95% CI = {coverage:.4f}")


# ---------------------------------------------------------------------------
# E. Effect of Sample Size on CI Width
# ---------------------------------------------------------------------------
def demo_sample_size_effect():
    """Show how increasing sample size narrows the confidence interval."""
    p_hat = 0.42
    print("\nE. Effect of Sample Size on Proportion CI Width")
    print(f"  Observed proportion p̂ = {p_hat}")
    for n in [50, 200, 1000]:
        lower, upper = ci_proportion(int(p_hat * n), n)
        width = upper - lower
        print(f"  n = {n:>4}: 95% CI = [{lower:.4f}, {upper:.4f}], width = {width:.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    random.seed(42)
    demo_ci_mean_known_sigma()
    demo_ci_mean_unknown_sigma()
    demo_ci_proportion()
    simulate_coverage()
    demo_sample_size_effect()
