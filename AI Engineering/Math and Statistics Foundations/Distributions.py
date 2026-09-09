"""
DISTRIBUTIONS
=============

1. WHAT IS A PROBABILITY DISTRIBUTION?
--------------------------------------
A probability distribution describes how the probabilities of a random variable
are spread over its possible values. It gives us the likelihood of every
possible outcome.

In AI Engineering, distributions are everywhere:
- Model outputs (softmax probabilities over classes).
- Noise in data (often assumed Gaussian).
- Word counts, click rates, failure rates.
- Generative models learn distributions over data.

2. CORE CONCEPTS
----------------
A. Discrete vs Continuous
   - Discrete random variable: Countable outcomes (e.g., number of heads).
     Described by a Probability Mass Function (PMF): P(X = x).
   - Continuous random variable: Uncountable outcomes (e.g., height).
     Described by a Probability Density Function (PDF): f(x), where probability
     is the area under the curve over an interval.

B. Cumulative Distribution Function (CDF)
   - F(x) = P(X ≤ x)
   - Applies to both discrete and continuous variables.

C. Common Distributions
   - Bernoulli(p): Single trial with success probability p.
   - Binomial(n, p): Number of successes in n independent Bernoulli trials.
   - Uniform(a, b): Every value in range equally likely.
   - Normal(μ, σ²): Bell curve; extremely common in nature and ML.
   - Poisson(λ): Number of events in a fixed interval with rate λ.
   - Exponential(λ): Time between events in a Poisson process.

D. Key Properties
   - Mean (Expected Value): Long-run average.
   - Variance: Spread of the distribution.
   - Standard Deviation: sqrt(variance).

3. CODE IMPLEMENTATIONS
-----------------------
Manual implementations + empirical verification from simulation.
"""

import random
import math
from collections import Counter
from typing import List, Dict, Callable


# ---------------------------------------------------------------------------
# A. Bernoulli and Binomial Distributions
# ---------------------------------------------------------------------------
def bernoulli_trial(p: float) -> int:
    """Return 1 with probability p, else 0."""
    return 1 if random.random() < p else 0


def binomial_trial(n: int, p: float) -> int:
    """Sum of n independent Bernoulli(p) trials."""
    return sum(bernoulli_trial(p) for _ in range(n))


def binomial_pmf(n: int, p: float, k: int) -> float:
    """Exact PMF of Binomial(n, p): P(X = k)."""
    return math.comb(n, k) * (p ** k) * ((1 - p) ** (n - k))


def bernoulli_demo():
    """Simulate biased coin flips and compare empirical frequency with p."""
    p = 0.35
    n = 10_000
    outcomes = [bernoulli_trial(p) for _ in range(n)]
    empirical = sum(outcomes) / n
    print(f"Bernoulli(p={p}): Empirical P(X=1) = {empirical:.4f}, Theoretical p = {p}")


def binomial_demo():
    """Simulate Binomial(n=10, p=0.3) and compare with theoretical PMF."""
    n, p = 10, 0.3
    trials = 50_000
    counts = Counter(binomial_trial(n, p) for _ in range(trials))

    print(f"\nBinomial(n={n}, p={p}) distribution:")
    print(f"{'k':>3} | {'Empirical':>10} | {'Theoretical':>12}")
    print("-" * 35)
    for k in sorted(counts):
        empirical = counts[k] / trials
        theoretical = binomial_pmf(n, p, k)
        print(f"{k:>3} | {empirical:>10.4f} | {theoretical:>12.4f}")


# ---------------------------------------------------------------------------
# B. Uniform Distribution
# ---------------------------------------------------------------------------
def uniform_demo():
    """Simulate discrete uniform die rolls and continuous uniform [0,1)."""
    discrete_rolls = [random.randint(1, 6) for _ in range(12_000)]
    continuous_samples = [random.random() for _ in range(12_000)]

    discrete_counts = Counter(discrete_rolls)
    print("\nDiscrete Uniform (die):")
    for face in sorted(discrete_counts):
        print(f"  Face {face}: {discrete_counts[face] / len(discrete_rolls):.4f}")

    in_first_half = sum(1 for x in continuous_samples if 0 <= x < 0.5) / len(continuous_samples)
    print(f"\nContinuous Uniform [0,1): P(0 <= X < 0.5) = {in_first_half:.4f}")


# ---------------------------------------------------------------------------
# C. Normal (Gaussian) Distribution
# ---------------------------------------------------------------------------
def box_muller(mu: float = 0.0, sigma: float = 1.0) -> float:
    """
    Generate one Normal(mu, sigma^2) sample using the Box-Muller transform.
    This is how to sample normal variables without external libraries.
    """
    u1 = random.random()
    u2 = random.random()
    z0 = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
    return mu + sigma * z0


def normal_pdf(x: float, mu: float = 0.0, sigma: float = 1.0) -> float:
    """Probability Density Function of Normal(mu, sigma^2)."""
    return (1 / (sigma * math.sqrt(2 * math.pi))) * math.exp(-0.5 * ((x - mu) / sigma) ** 2)


def normal_demo():
    """Simulate Normal(50, 10^2) and compare empirical mean/std with theory."""
    mu, sigma = 50.0, 10.0
    samples = [box_muller(mu, sigma) for _ in range(50_000)]

    empirical_mean = sum(samples) / len(samples)
    empirical_std = math.sqrt(sum((x - empirical_mean) ** 2 for x in samples) / len(samples))

    print(f"\nNormal(mu={mu}, sigma={sigma}):")
    print(f"  Empirical mean = {empirical_mean:.3f}, Theoretical mean = {mu}")
    print(f"  Empirical std  = {empirical_std:.3f}, Theoretical std = {sigma}")

    # Estimate P(mu - sigma <= X <= mu + sigma) ~ 68%
    within_one_sigma = sum(1 for x in samples if mu - sigma <= x <= mu + sigma) / len(samples)
    print(f"  P({mu - sigma} <= X <= {mu + sigma}) = {within_one_sigma:.4f} (theory ~0.6827)")


# ---------------------------------------------------------------------------
# D. Poisson Distribution
# ---------------------------------------------------------------------------
def poisson_pmf(k: int, lam: float) -> float:
    """Exact PMF of Poisson(lambda): P(X = k)."""
    return (math.exp(-lam) * (lam ** k)) / math.factorial(k)


def poisson_sample(lam: float) -> int:
    """Generate a Poisson(lambda) sample using inverse transform."""
    l = math.exp(-lam)
    k = 0
    p = 1.0
    while True:
        k += 1
        p *= random.random()
        if p <= l:
            return k - 1


def poisson_demo():
    """Simulate Poisson(lambda=3) and compare empirical PMF with theory."""
    lam = 3.0
    trials = 30_000
    counts = Counter(poisson_sample(lam) for _ in range(trials))

    print(f"\nPoisson(lambda={lam}):")
    print(f"{'k':>3} | {'Empirical':>10} | {'Theoretical':>12}")
    print("-" * 35)
    for k in sorted(counts)[:12]:
        empirical = counts[k] / trials
        theoretical = poisson_pmf(k, lam)
        print(f"{k:>3} | {empirical:>10.4f} | {theoretical:>12.4f}")


# ---------------------------------------------------------------------------
# E. Exponential Distribution
# ---------------------------------------------------------------------------
def exponential_sample(lam: float) -> float:
    """Generate Exponential(lambda) sample via inverse transform."""
    u = random.random()
    return -math.log(1 - u) / lam


def exponential_demo():
    """Simulate Exponential(lambda=0.5); mean should be 1/lambda."""
    lam = 0.5
    samples = [exponential_sample(lam) for _ in range(30_000)]
    empirical_mean = sum(samples) / len(samples)

    print(f"\nExponential(lambda={lam}):")
    print(f"  Empirical mean = {empirical_mean:.3f}, Theoretical mean = {1 / lam:.3f}")


# ---------------------------------------------------------------------------
# F. Empirical Distribution Function
# ---------------------------------------------------------------------------
def empirical_cdf(samples: List[float], x: float) -> float:
    """Fraction of samples less than or equal to x."""
    return sum(1 for s in samples if s <= x) / len(samples)


def empirical_cdf_demo():
    """Build an empirical CDF from normal samples and evaluate at a point."""
    samples = [box_muller(0, 1) for _ in range(10_000)]
    for point in [-1, 0, 1, 2]:
        print(f"  Empirical P(X <= {point}) = {empirical_cdf(samples, point):.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    random.seed(42)
    bernoulli_demo()
    binomial_demo()
    uniform_demo()
    normal_demo()
    poisson_demo()
    exponential_demo()

    print("\nEmpirical CDF of Standard Normal at selected points:")
    empirical_cdf_demo()
