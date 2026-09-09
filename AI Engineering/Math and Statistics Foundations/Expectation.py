"""
EXPECTATION (EXPECTED VALUE)
============================

1. WHAT IS EXPECTATION?
-----------------------
The expected value of a random variable X, denoted E[X], is the long-run average
value we would expect to see over infinitely many repetitions of an experiment.
It represents the "centre of gravity" of a probability distribution.

In AI Engineering:
- Expected loss is what models minimise during training.
- Reinforcement learning optimises expected cumulative reward.
- Expected value is used in decision theory, A/B testing, and risk analysis.

2. CORE CONCEPTS
----------------
A. Discrete Random Variable
   E[X] = Σ x * P(X = x)
   Multiply each possible value by its probability and sum.

B. Continuous Random Variable
   E[X] = ∫ x * f(x) dx
   where f(x) is the probability density function.

C. Function of a Random Variable
   E[g(X)] = Σ g(x) * P(X = x)    (discrete)
   This is useful for losses, utilities, transformations.

D. Linearity of Expectation
   E[aX + bY + c] = aE[X] + bE[Y] + c
   Holds regardless of whether X and Y are independent.

E. Law of Total Expectation
   E[X] = E[E[X | Y]]
   Useful when conditioning on another variable.

F. Indicator Random Variables
   An indicator I_A equals 1 if event A occurs, else 0.
   E[I_A] = P(A)
   This bridges expectation and probability elegantly.

3. CODE IMPLEMENTATIONS
-----------------------
"""

import random
import math
from collections import Counter
from typing import List, Dict


# ---------------------------------------------------------------------------
# A. Expected Value from a Probability Distribution
# ---------------------------------------------------------------------------
def expected_value_discrete(pmf: Dict[float, float]) -> float:
    """
    Compute E[X] from a discrete PMF given as {value: probability}.
    """
    return sum(x * prob for x, prob in pmf.items())


def expected_value_function(pmf: Dict[float, float], func) -> float:
    """
    Compute E[g(X)] for a function g given a discrete PMF.
    """
    return sum(func(x) * prob for x, prob in pmf.items())


def dice_pmf() -> Dict[int, float]:
    """PMF of a fair 6-sided die."""
    return {k: 1 / 6 for k in range(1, 7)}


def demo_discrete_expectation():
    """Compute E[die roll] and E[die roll squared]."""
    pmf = dice_pmf()
    ev = expected_value_discrete(pmf)
    ev_squared = expected_value_function(pmf, lambda x: x ** 2)

    print(f"Fair die: E[X] = {ev:.4f}  (theory 3.5)")
    print(f"Fair die: E[X^2] = {ev_squared:.4f}  (theory 91/6 ≈ 15.1667)")


# ---------------------------------------------------------------------------
# B. Empirical Expected Value from Data
# ---------------------------------------------------------------------------
def sample_mean(values: List[float]) -> float:
    """Estimate E[X] from observed samples."""
    return sum(values) / len(values)


def demo_empirical_mean():
    """Estimate expected value of a loaded die from simulation."""
    # Loaded die PMF biased toward 6
    loaded_pmf = {1: 0.05, 2: 0.05, 3: 0.1, 4: 0.1, 5: 0.2, 6: 0.5}
    theoretical_mean = expected_value_discrete(loaded_pmf)

    # Sample from the loaded die
    faces = list(loaded_pmf.keys())
    probs = list(loaded_pmf.values())

    def roll_loaded():
        r = random.random()
        cumulative = 0.0
        for face, p in zip(faces, probs):
            cumulative += p
            if r <= cumulative:
                return face

    sample = [roll_loaded() for _ in range(50_000)]
    empirical_mean = sample_mean(sample)

    print(f"\nLoaded die:")
    print(f"  Theoretical E[X] = {theoretical_mean:.4f}")
    print(f"  Empirical mean   = {empirical_mean:.4f}")


# ---------------------------------------------------------------------------
# C. Linearity of Expectation
# ---------------------------------------------------------------------------
def demo_linearity():
    """
    Verify E[2X + 3Y + 5] = 2E[X] + 3E[Y] + 5 using simulated dice.
    X = fair die, Y = fair die.
    """
    n = 30_000
    X = [random.randint(1, 6) for _ in range(n)]
    Y = [random.randint(1, 6) for _ in range(n)]

    lhs_values = [2 * x + 3 * y + 5 for x, y in zip(X, Y)]
    lhs = sample_mean(lhs_values)
    rhs = 2 * sample_mean(X) + 3 * sample_mean(Y) + 5

    print(f"\nLinearity of Expectation:")
    print(f"  E[2X + 3Y + 5] (empirical) = {lhs:.4f}")
    print(f"  2E[X] + 3E[Y] + 5          = {rhs:.4f}")


# ---------------------------------------------------------------------------
# D. Expected Value and Decision Making
# ---------------------------------------------------------------------------
def demo_decision_making():
    """
    Choose between two investments using expected profit.
    Investment A: 80% chance of Rs. 100 profit, 20% chance of Rs. 50 loss.
    Investment B: 50% chance of Rs. 300 profit, 50% chance of Rs. 120 loss.
    """
    investment_a = {100: 0.8, -50: 0.2}
    investment_b = {300: 0.5, -120: 0.5}

    ev_a = expected_value_discrete(investment_a)
    ev_b = expected_value_discrete(investment_b)

    print(f"\nExpected profit:")
    print(f"  Investment A = {ev_a:.2f}")
    print(f"  Investment B = {ev_b:.2f}")
    print(f"  Better choice: {'A' if ev_a > ev_b else 'B'}")


# ---------------------------------------------------------------------------
# E. Law of Total Expectation
# ---------------------------------------------------------------------------
def demo_total_expectation():
    """
    A student takes an exam. With probability 0.3 they studied hard,
    with probability 0.7 they did not.
    If they studied, expected score = 85.
    If they did not, expected score = 60.
    Use law of total expectation to find overall expected score.
    """
    p_studied = 0.3
    p_not_studied = 0.7
    e_given_studied = 85
    e_given_not_studied = 60

    overall_expected = p_studied * e_given_studied + p_not_studied * e_given_not_studied
    print(f"\nLaw of Total Expectation:")
    print(f"  E[Score | Studied] = {e_given_studied}")
    print(f"  E[Score | Not studied] = {e_given_not_studied}")
    print(f"  E[Score] = {overall_expected:.2f}")


# ---------------------------------------------------------------------------
# F. Indicator Variables: Expecting Probabilities
# ---------------------------------------------------------------------------
def demo_indicator_expectation():
    """
    Roll two dice. Let I = 1 if sum >= 10, else 0.
    E[I] = P(sum >= 10).
    """
    n = 50_000
    indicator_sum = [1 if random.randint(1, 6) + random.randint(1, 6) >= 10 else 0 for _ in range(n)]
    empirical_ei = sample_mean(indicator_sum)

    # Theoretical P(sum >= 10): sums 10,11,12 → 3+2+1 = 6 / 36
    theoretical = 6 / 36

    print(f"\nIndicator expectation (sum of two dice >= 10):")
    print(f"  E[I] empirical  = {empirical_ei:.4f}")
    print(f"  P(sum >= 10)    = {theoretical:.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    random.seed(42)
    demo_discrete_expectation()
    demo_empirical_mean()
    demo_linearity()
    demo_decision_making()
    demo_total_expectation()
    demo_indicator_expectation()
