"""
BAYESIAN BASICS
===============

1. WHAT IS BAYESIAN INFERENCE?
------------------------------
Bayesian inference is a way of updating our beliefs about a hypothesis as we
gather more evidence. Instead of treating parameters as fixed unknowns, we treat
them as random variables with probability distributions representing our
uncertainty.

In AI Engineering:
- Bayesian optimisation for hyperparameter tuning.
- Probabilistic machine learning (e.g., Bayesian Neural Networks).
- Spam filters and recommender systems.
- A/B testing with continuous updates.
- Conjugate priors for efficient online learning.

2. CORE CONCEPTS
----------------
A. Bayes' Theorem
   P(H | E) = P(E | H) * P(H) / P(E)

   - P(H):     Prior — our belief before seeing evidence.
   - P(E | H): Likelihood — probability of evidence if hypothesis is true.
   - P(E):     Marginal likelihood — total probability of evidence.
   - P(H | E): Posterior — updated belief after seeing evidence.

B. Prior, Posterior, and the Updating Cycle
   As we collect more data, the prior is transformed into a posterior. That
   posterior can then become the prior for the next round of data.

C. Conjugate Priors
   A prior and likelihood are "conjugate" when the posterior has the same
   family as the prior. Example: Beta prior + Binomial likelihood → Beta posterior.

   For a Beta(α, β) prior and observing k successes in n trials:
        Posterior = Beta(α + k, β + n - k)

D. Bayesian vs Frequentist
   - Frequentist: Parameters are fixed; probability is long-run frequency.
   - Bayesian: Parameters have distributions; probability represents belief.

3. CODE IMPLEMENTATIONS
-----------------------
"""

import random
import math
from typing import List, Tuple


# ---------------------------------------------------------------------------
# A. Bayes' Theorem: Coin Fairness
# ---------------------------------------------------------------------------
def demo_bayes_coin():
    """
    You have two coins:
      - Fair coin: P(Heads) = 0.5
      - Biased coin: P(Heads) = 0.9
    You randomly pick one (prior P(Fair) = 0.5) and observe Heads.
    What is the posterior probability that the coin is fair?
    """
    prior_fair = 0.5
    prior_biased = 0.5

    likelihood_heads_given_fair = 0.5
    likelihood_heads_given_biased = 0.9

    # Total probability of observing Heads
    p_heads = (
        likelihood_heads_given_fair * prior_fair
        + likelihood_heads_given_biased * prior_biased
    )

    posterior_fair = (likelihood_heads_given_fair * prior_fair) / p_heads
    posterior_biased = (likelihood_heads_given_biased * prior_biased) / p_heads

    print("A. Bayes' Theorem: Coin Fairness")
    print(f"  Prior P(Fair) = {prior_fair}")
    print(f"  Observed: Heads")
    print(f"  Posterior P(Fair | Heads) = {posterior_fair:.4f}")
    print(f"  Posterior P(Biased | Heads) = {posterior_biased:.4f}")


# ---------------------------------------------------------------------------
# B. Beta-Binomial Conjugate Prior
# ---------------------------------------------------------------------------
def beta_mean(alpha: float, beta: float) -> float:
    """Mean of Beta(alpha, beta) distribution."""
    return alpha / (alpha + beta)


def beta_update(alpha: float, beta: float, successes: int, trials: int) -> Tuple[float, float]:
    """
    Update a Beta(alpha, beta) prior after observing `successes` in `trials`.
    Returns (new_alpha, new_beta).
    """
    return alpha + successes, beta + trials - successes


def demo_beta_binomial():
    """
    Start with a uniform prior Beta(1, 1). Flip a coin 100 times, observe
    70 heads. Update belief about the coin's bias.
    """
    alpha, beta = 1, 1  # Uniform prior
    successes, trials = 70, 100

    posterior_alpha, posterior_beta = beta_update(alpha, beta, successes, trials)
    posterior_mean = beta_mean(posterior_alpha, posterior_beta)

    print("\nB. Beta-Binomial Conjugate Prior")
    print(f"  Prior: Beta({alpha}, {beta}) → mean = {beta_mean(alpha, beta):.4f}")
    print(f"  Observed: {successes}/{trials} heads")
    print(f"  Posterior: Beta({posterior_alpha}, {posterior_beta}) → mean = {posterior_mean:.4f}")


# ---------------------------------------------------------------------------
# C. Sequential Bayesian Updating
# ---------------------------------------------------------------------------
def demo_sequential_update():
    """
    Show how beliefs update after every new observation (online learning).
    Start with Beta(1,1), flip a coin 20 times and update after each flip.
    """
    alpha, beta = 1, 1
    # True coin bias = 0.65
    true_bias = 0.65
    random.seed(42)
    flips = ["H" if random.random() < true_bias else "T" for _ in range(20)]

    print("\nC. Sequential Bayesian Updating (true bias = 0.65)")
    print(f"{'Flip':>5} | {'Result':>6} | {'Posterior Mean':>16}")
    print("-" * 35)

    for i, flip in enumerate(flips, start=1):
        alpha, beta = beta_update(alpha, beta, 1 if flip == "H" else 0, 1)
        if i in [1, 5, 10, 15, 20]:
            print(f"{i:>5} | {flip:>6} | {beta_mean(alpha, beta):>16.4f}")


# ---------------------------------------------------------------------------
# D. Bayesian Decision Making
# ---------------------------------------------------------------------------
def demo_bayesian_decision():
    """
    Decide whether to launch a feature based on A/B test data.
    Prior: Beta(2, 2) (slightly optimistic conversion rate).
    Variant A: 30 conversions out of 100.
    Variant B: 45 conversions out of 100.
    Compute posterior probability that B is better than A.
    """
    prior_alpha, prior_beta = 2, 2

    # Posterior distributions
    alpha_a, beta_a = beta_update(prior_alpha, prior_beta, 30, 100)
    alpha_b, beta_b = beta_update(prior_alpha, prior_beta, 45, 100)

    # Monte Carlo estimate: P(B_rate > A_rate)
    n_samples = 50_000
    random.seed(42)

    def sample_beta(a: float, b: float) -> float:
        """Sample from Beta(a,b) using the relationship with Gamma distribution."""
        # Gamma(alpha, 1) sample via Marsaglia-Tsang for shape >= 1
        # For simplicity, use the fact that Beta(a,b) ~ Y/(Y+Z) where Y~Gamma(a), Z~Gamma(b)
        y = random.gammavariate(a, 1.0)
        z = random.gammavariate(b, 1.0)
        return y / (y + z)

    count_better = sum(
        1 for _ in range(n_samples)
        if sample_beta(alpha_b, beta_b) > sample_beta(alpha_a, beta_a)
    )
    prob_b_better = count_better / n_samples

    print("\nD. Bayesian A/B Test Decision")
    print(f"  Variant A: 30/100 → Posterior Beta({alpha_a}, {beta_a})")
    print(f"  Variant B: 45/100 → Posterior Beta({alpha_b}, {beta_b})")
    print(f"  P(B conversion rate > A) ≈ {prob_b_better:.4f}")
    print(f"  Recommendation: {'Launch B' if prob_b_better > 0.95 else 'Collect more data'}")


# ---------------------------------------------------------------------------
# E. Bayes' Theorem for Classification
# ---------------------------------------------------------------------------
def demo_naive_bayes_spam():
    """
    Simple spam filter using Bayes' theorem.
    Given an email contains the word "free", estimate P(Spam | 'free').
    """
    p_spam = 0.2  # Prior probability of spam
    p_ham = 0.8

    p_free_given_spam = 0.6  # Likelihood
    p_free_given_ham = 0.1

    p_free = p_free_given_spam * p_spam + p_free_given_ham * p_ham
    p_spam_given_free = (p_free_given_spam * p_spam) / p_free

    print("\nE. Naive Bayes Spam Filter")
    print(f"  Prior P(Spam) = {p_spam}")
    print(f"  Likelihood P('free' | Spam) = {p_free_given_spam}")
    print(f"  Likelihood P('free' | Ham) = {p_free_given_ham}")
    print(f"  Posterior P(Spam | 'free') = {p_spam_given_free:.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    random.seed(42)
    demo_bayes_coin()
    demo_beta_binomial()
    demo_sequential_update()
    demo_bayesian_decision()
    demo_naive_bayes_spam()
