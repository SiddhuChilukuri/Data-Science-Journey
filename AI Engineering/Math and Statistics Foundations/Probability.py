"""
PROBABILITY
===========

1. WHAT IS PROBABILITY?
-----------------------
Probability is the branch of mathematics that measures how likely an event is
to occur. It quantifies uncertainty on a scale from 0 (impossible) to 1 (certain).

In AI Engineering, probability is foundational because:
- Machine learning models output probabilities (e.g., class confidence scores).
- Bayes' theorem powers Bayesian models, spam filters, and recommendation systems.
- Random variables and distributions model data-generating processes.
- Reinforcement learning and generative models rely heavily on probabilistic reasoning.

2. CORE CONCEPTS
----------------
A. Experiment & Sample Space
   - Experiment: A procedure that produces a random outcome (e.g., rolling a die).
   - Sample Space (S or Ω): The set of all possible outcomes.
     Example: Rolling a 6-sided die → S = {1, 2, 3, 4, 5, 6}

B. Event
   - An event is a subset of the sample space.
     Example: Event A = "roll an even number" → A = {2, 4, 6}

C. Probability of an Event
   - For equally likely outcomes:
         P(A) = Number of favourable outcomes / Total number of outcomes
   - Axioms of Probability:
     1. 0 ≤ P(A) ≤ 1
     2. P(S) = 1
     3. For mutually exclusive events, P(A ∪ B) = P(A) + P(B)

D. Types of Probability
   - Theoretical: Derived from reasoning (fair coin P(Heads) = 0.5).
   - Empirical: Estimated from observed data (1000 flips → 512 heads → ~0.512).
   - Subjective: Personal belief or expert judgment.

E. Conditional Probability
   - The probability of A given that B has occurred:
         P(A | B) = P(A ∩ B) / P(B), where P(B) > 0

F. Independence
   - Two events are independent if the occurrence of one does not affect the other:
         P(A | B) = P(A)
   - Equivalently: P(A ∩ B) = P(A) * P(B)

G. Bayes' Theorem
   - Describes how to update beliefs given new evidence:
         P(A | B) = P(B | A) * P(A) / P(B)
   - Terms:
     P(A)      = Prior (initial belief)
     P(B | A)  = Likelihood (evidence given hypothesis)
     P(A | B)  = Posterior (updated belief)
     P(B)      = Marginal likelihood (total probability of evidence)

H. Random Variables
   - A variable whose value depends on the outcome of a random phenomenon.
   - Discrete: Countable values (e.g., number of heads in 10 flips).
   - Continuous: Any value in a range (e.g., height, temperature).

I. Probability Mass Function (PMF) vs Probability Density Function (PDF)
   - PMF: P(X = x) for discrete variables.
   - PDF: f(x) for continuous variables; probability is area under the curve.

J. Law of Large Numbers
   - As the number of trials increases, the empirical average converges to the
     expected value. This is why more data usually gives better estimates.

3. CODE IMPLEMENTATIONS
-----------------------
Below are practical implementations of the concepts above.
"""

import random
import math
from collections import Counter
from typing import List, Dict


# ---------------------------------------------------------------------------
# Helper: Simulate an experiment many times
# ---------------------------------------------------------------------------
def run_trials(experiment, n: int) -> List:
    """Run an experiment n times and return the outcomes."""
    return [experiment() for _ in range(n)]


# ---------------------------------------------------------------------------
# A. Basic Probability with a Fair Die
# ---------------------------------------------------------------------------
def roll_die() -> int:
    """Simulate rolling a fair 6-sided die."""
    return random.randint(1, 6)


def estimate_event_probability(n: int = 10_000) -> Dict[str, float]:
    """
    Estimate probabilities for die events using empirical frequencies.
    Events:
      - A: roll an even number
      - B: roll a number >= 5
      - A ∩ B: roll an even number >= 5 (i.e., 6)
    """
    outcomes = run_trials(roll_die, n)

    count_a = sum(1 for x in outcomes if x in {2, 4, 6})       # even
    count_b = sum(1 for x in outcomes if x >= 5)              # >= 5
    count_a_and_b = sum(1 for x in outcomes if x in {6})       # even and >= 5

    return {
        "P(A) even": count_a / n,
        "P(B) >= 5": count_b / n,
        "P(A ∩ B)": count_a_and_b / n,
        "P(A ∪ B)": (count_a + count_b - count_a_and_b) / n,
    }


# ---------------------------------------------------------------------------
# B. Conditional Probability
# ---------------------------------------------------------------------------
def estimate_conditional_probability(n: int = 10_000) -> Dict[str, float]:
    """
    Estimate P(Even | >= 5) and compare with P(Even).
    Theoretical: P(Even | >= 5) = 1/2 because {5, 6} contains one even outcome.
    """
    outcomes = run_trials(roll_die, n)

    ge_five = [x for x in outcomes if x >= 5]
    even_given_ge_five = sum(1 for x in ge_five if x % 2 == 0) / len(ge_five)

    return {
        "P(Even | >= 5)": even_given_ge_five,
        "P(Even)": sum(1 for x in outcomes if x % 2 == 0) / n,
    }


# ---------------------------------------------------------------------------
# C. Independence: Coin Flips
# ---------------------------------------------------------------------------
def flip_coin() -> str:
    """Simulate a fair coin flip."""
    return random.choice(["H", "T"])


def estimate_independence(n: int = 10_000) -> Dict[str, float]:
    """
    Demonstrate independence with two consecutive coin flips.
    P(Second = H | First = H) should equal P(Second = H) ≈ 0.5
    """
    trials = [(flip_coin(), flip_coin()) for _ in range(n)]

    first_heads = [t for t in trials if t[0] == "H"]
    second_heads_given_first_heads = sum(1 for t in first_heads if t[1] == "H") / len(first_heads)

    return {
        "P(2nd = H | 1st = H)": second_heads_given_first_heads,
        "P(2nd = H)": sum(1 for t in trials if t[1] == "H") / n,
    }


# ---------------------------------------------------------------------------
# D. Bayes' Theorem: Medical Test Example
# ---------------------------------------------------------------------------
def bayes_medical_test():
    """
    Classic Bayes example:
      - Disease prevalence P(Disease) = 1%
      - Test sensitivity P(Test+ | Disease) = 95%
      - False positive rate P(Test+ | No Disease) = 5%

    Question: What is P(Disease | Test+)?
    """
    p_disease = 0.01
    p_no_disease = 1 - p_disease
    p_test_pos_given_disease = 0.95
    p_test_pos_given_no_disease = 0.05

    # Total probability of testing positive
    p_test_pos = (
        p_test_pos_given_disease * p_disease
        + p_test_pos_given_no_disease * p_no_disease
    )

    # Bayes' theorem
    p_disease_given_test_pos = (
        p_test_pos_given_disease * p_disease / p_test_pos
    )

    print(f"P(Disease)                 = {p_disease:.4f}")
    print(f"P(Test+ | Disease)         = {p_test_pos_given_disease:.4f}")
    print(f"P(Test+ | No Disease)      = {p_test_pos_given_no_disease:.4f}")
    print(f"P(Test+)                   = {p_test_pos:.4f}")
    print(f"P(Disease | Test+)         = {p_disease_given_test_pos:.4f}")

    return p_disease_given_test_pos


# ---------------------------------------------------------------------------
# E. Discrete Random Variable: Sum of Two Dice
# ---------------------------------------------------------------------------
def sum_two_dice() -> int:
    """Simulate rolling two dice and returning their sum."""
    return roll_die() + roll_die()


def dice_sum_distribution(n: int = 100_000) -> Dict[int, float]:
    """
    Empirical PMF of the sum of two dice.
    Theoretical peaks at 7 with probability 6/36 = 1/6.
    """
    sums = run_trials(sum_two_dice, n)
    counts = Counter(sums)
    pmf = {s: counts[s] / n for s in sorted(counts)}
    return pmf


# ---------------------------------------------------------------------------
# F. Law of Large Numbers
# ---------------------------------------------------------------------------
def demonstrate_law_of_large_numbers():
    """
    Show that as the number of coin flips increases, the proportion of heads
    converges to the theoretical probability of 0.5.
    """
    trial_counts = [10, 100, 1_000, 10_000, 100_000]
    results = []

    for n in trial_counts:
        flips = run_trials(flip_coin, n)
        heads_ratio = sum(1 for f in flips if f == "H") / n
        results.append((n, heads_ratio))

    return results


# ---------------------------------------------------------------------------
# G. Permutations & Combinations
# ---------------------------------------------------------------------------
def factorial(n: int) -> int:
    """Compute n! recursively."""
    if n <= 1:
        return 1
    return n * factorial(n - 1)


def permutations(n: int, r: int) -> int:
    """Number of ways to arrange r items from a set of n items: n! / (n-r)!."""
    return math.factorial(n) // math.factorial(n - r)


def combinations(n: int, r: int) -> int:
    """Number of ways to choose r items from n without regard to order: n! / (r!(n-r)!)."""
    return math.factorial(n) // (math.factorial(r) * math.factorial(n - r))


# ---------------------------------------------------------------------------
# Main: Run all demonstrations
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    random.seed(42)  # Reproducible results

    print("=" * 60)
    print("A. Basic Die Probabilities")
    print("=" * 60)
    for label, prob in estimate_event_probability().items():
        print(f"  {label}: {prob:.4f}")

    print("\n" + "=" * 60)
    print("B. Conditional Probability")
    print("=" * 60)
    for label, prob in estimate_conditional_probability().items():
        print(f"  {label}: {prob:.4f}")

    print("\n" + "=" * 60)
    print("C. Independence of Coin Flips")
    print("=" * 60)
    for label, prob in estimate_independence().items():
        print(f"  {label}: {prob:.4f}")

    print("\n" + "=" * 60)
    print("D. Bayes' Theorem (Medical Test)")
    print("=" * 60)
    bayes_medical_test()

    print("\n" + "=" * 60)
    print("E. Distribution of Sum of Two Dice")
    print("=" * 60)
    pmf = dice_sum_distribution()
    for value, prob in pmf.items():
        print(f"  Sum = {value}: P = {prob:.4f}")

    print("\n" + "=" * 60)
    print("F. Law of Large Numbers")
    print("=" * 60)
    for n, ratio in demonstrate_law_of_large_numbers():
        print(f"  Flips = {n:>7}: Heads ratio = {ratio:.4f}")

    print("\n" + "=" * 60)
    print("G. Permutations & Combinations")
    print("=" * 60)
    print(f"  Permutations P(5, 2) = {permutations(5, 2)}")
    print(f"  Combinations C(5, 2)   = {combinations(5, 2)}")
