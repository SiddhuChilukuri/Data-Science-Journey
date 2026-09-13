"""
PROBABILITY
===========

-- How likely is it for event to occur
-- 0 (impossible) - 1 (certain)

-- Probability in AI
    1. ML Models always output probability
    2. Models Update probabilities based on new data
    3. Data patterns instead of simply memorizing each data points
    4. ChatGPT - predicts what is the probable next word

-- Experiment : procedure that produces a random outcome (rolling a dice)

-- Sample Space : set of all possible outcomes S = {1,2,3,4,5,6}

-- Event : Subset of a Sample Space E = {2,4,6}

-- Probability of an Event : For equally likely outcomes P(A) = Number of favourable outcomes / Total number of outcomes

-- Axioms of Probability:
     1. 0 <= P(A) <= 1
     2. P(S) = 1
     3. For mutually exclusive events, P(A U B) = P(A) + P(B)

-- Types of Probability:
     1. Theoretical: Derived from reasoning (fair coin P(Heads) = 0.5).
     2. Empirical: Estimated from observed data (1000 flips -> 512 heads -> ~0.512).
     3. Subjective: Personal belief or expert judgment.

-- Conditional Probability : The probability of A given that B has occurred: P(A | B) = P(A ∩ B) / P(B), where P(B) > 0
     1. If 2 are independent events then P(A | B) = P(A) hence P(A ∩ B) = P(A) * P(B)

-- Bayes' Theorem (Spam Filter Example):
     1. Describes how to update beliefs given new evidence:
         P(Spam | "WINNER") = P("WINNER" | Spam) * P(Spam) / P("WINNER")

     2. Terms:
         P(Spam)              = Prior = Your belief before seeing evidence.
                              = Historically, 20% of your emails are spam. Before looking at the words in a new email, the probability it is spam is 20%.

         P("WINNER" | Spam)   = Likelihood = If your hypothesis is true, how likely is this evidence?
                              = If the email actually IS spam, what is the probability it contains the word "WINNER"? (e.g., 50% of spam bots use this word).

         P("WINNER")          = Marginal likelihood = How common is this evidence overall?
                              = What is the total probability of ANY email containing the word "WINNER"? (This includes true spam plus normal emails that happen to use the word, e.g., 14% of all emails).

         P(Spam | "WINNER")   = Posterior = Your updated belief after seeing the evidence.
                              = Given that the email contains the word "WINNER", what is the actual probability that it is spam? (Because normal people sometimes say WINNER, it's 71.4%, not 100%).

-- Random Variables : A random variable is a bridge between the physical world and math. Math needs numbers to calculate things,
                     but the real world has concepts like "Heads or Tails" or "Raining or Sunny". A random variable X assigns a number to a random outcome.
                     1. Discrete: You can count the possible values - The number of spam emails you get today. It can be 0, 1, 2, or 50. It cannot be 2.73 spam emails.
                     2. Continuous: The values are measured, not counted. They can take any value within a range - The exact time it takes to run a mile. It could be 8.5 minutes, 8.51 minutes, or 8.51342 minutes.

-- Probability Mass Function (PMF) vs Probability Density Function (PDF):
     PMF: P(X = x) for discrete variables. - Each Value has a probability
     PDF: f(x) for continuous variables. - Probability is area under the curve.

-- Law of Large Numbers:
     As the number of trials increases, the empirical average converges to the
     expected value. This is why more data usually gives better estimates.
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
    count_b = sum(1 for x in outcomes if x >= 5)               # >= 5
    count_a_and_b = sum(1 for x in outcomes if x in {6})       # even and >= 5

    return {
        "P(A) even": count_a / n,
        "P(B) >= 5": count_b / n,
        "P(A ∩ B)": count_a_and_b / n,
        "P(A U B)": (count_a + count_b - count_a_and_b) / n,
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
# D. Bayes' Theorem: Spam Filter Example
# ---------------------------------------------------------------------------
def bayes_spam_filter():
    """
    Classic Bayes example (Spam Filter):
      - P(Spam) = 20%
      - P("WINNER" | Spam) = 50%
      - P("WINNER" | Normal) = 5%

    Question: What is P(Spam | "WINNER")?
    """
    p_spam = 0.20
    p_normal = 1 - p_spam
    p_winner_given_spam = 0.50
    p_winner_given_normal = 0.05

    # Total probability of seeing the word "WINNER" (Marginal)
    p_winner = (
        p_winner_given_spam * p_spam
        + p_winner_given_normal * p_normal
    )

    # Bayes' theorem (Posterior)
    p_spam_given_winner = (
        p_winner_given_spam * p_spam / p_winner
    )

    print(f"P(Spam)                = {p_spam:.4f}")
    print(f"P('WINNER' | Spam)     = {p_winner_given_spam:.4f}")
    print(f"P('WINNER' | Normal)   = {p_winner_given_normal:.4f}")
    print(f"P('WINNER')            = {p_winner:.4f}")
    print(f"P(Spam | 'WINNER')     = {p_spam_given_winner:.4f}")

    return p_spam_given_winner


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
if _name_ == "_main_":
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
    print("D. Bayes' Theorem (Spam Filter)")
    print("=" * 60)
    bayes_spam_filter()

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