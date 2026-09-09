"""
EVALUATION (LLM-SPECIFIC)
==========================

1. WHY EVALUATION MATTERS FOR LLMs
------------------------------------
Evaluating LLM applications is challenging because outputs are open-ended text.
A good evaluation strategy combines automatic metrics, model-based judges, and
human review to ensure the system is helpful, accurate, safe, and aligned.

In AI Engineering:
- Prevents regressions when changing models, prompts, or data.
- Measures business outcomes (user satisfaction, task completion).
- Identifies failure modes like hallucinations, bias, and toxicity.

2. CORE CONCEPTS
----------------
A. Automated Metrics
   - Perplexity: how surprised the model is by test data (lower is better).
   - BLEU / ROUGE: n-gram overlap with reference outputs.
   - BERTScore: semantic similarity using contextual embeddings.

B. Task-Based Evaluation
   - Did the agent complete the task?
   - Did the model use tools correctly?
   - Is the output in the correct format (JSON, SQL, code)?

C. Safety and Fairness
   - Toxicity detection.
   - Bias evaluation across demographics.
   - Privacy leakage checks.

D. Human Evaluation
   - Relevance, helpfulness, correctness, coherence, verbosity.
   - Side-by-side (A/B) testing.

E. A/B Testing in Production
   - Run two versions simultaneously and compare real user outcomes.

F. Evaluation Datasets
   - Gold-standard Q&A pairs.
   - Adversarial examples.
   - Domain-specific test sets.

3. CODE IMPLEMENTATION
----------------------
Implement perplexity, output format validation, and a simple evaluation runner.
"""

import math
from typing import List, Dict, Callable


# ---------------------------------------------------------------------------
# Perplexity
# ---------------------------------------------------------------------------
def perplexity(probabilities: List[float]) -> float:
    """
    Perplexity measures how well a model predicts a sequence.
    Lower perplexity = better prediction.
    Perplexity = exp(-average log probability)
    """
    log_probs = [math.log(p) for p in probabilities if p > 0]
    avg_log_prob = sum(log_probs) / len(log_probs)
    return math.exp(-avg_log_prob)


# ---------------------------------------------------------------------------
# Format validation
# ---------------------------------------------------------------------------
def is_valid_json_like(output: str) -> bool:
    """Check if output starts and ends like a JSON object or array."""
    stripped = output.strip()
    return (stripped.startswith("{") and stripped.endswith("}")) or \
           (stripped.startswith("[") and stripped.endswith("]"))


def is_valid_sql(output: str) -> bool:
    """Very basic SQL keyword check."""
    sql_keywords = ["select", "from", "where", "insert", "update", "delete"]
    return any(kw in output.lower() for kw in sql_keywords)


# ---------------------------------------------------------------------------
# Evaluation runner
# ---------------------------------------------------------------------------
class LLMEvaluator:
    def __init__(self):
        self.metrics: Dict[str, Callable[[str, str], float]] = {}

    def add_metric(self, name: str, func: Callable[[str, str], float]):
        self.metrics[name] = func

    def evaluate(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        results = {}
        for name, func in self.metrics.items():
            scores = [func(pred, ref) for pred, ref in zip(predictions, references)]
            results[name] = sum(scores) / len(scores) if scores else 0.0
        return results


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def exact_match_score(pred: str, ref: str) -> float:
    return 1.0 if pred.strip().lower() == ref.strip().lower() else 0.0


def length_ratio(pred: str, ref: str) -> float:
    """Prefer outputs that are not too short or too long relative to reference."""
    pred_len = max(1, len(pred.split()))
    ref_len = max(1, len(ref.split()))
    ratio = min(pred_len, ref_len) / max(pred_len, ref_len)
    return ratio


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------
def demo_perplexity():
    # Example: model assigns high probabilities to correct tokens
    good_probs = [0.9, 0.85, 0.88, 0.92]
    bad_probs = [0.3, 0.2, 0.25, 0.15]

    print("Perplexity Demo")
    print(f"  High-confidence probabilities: {good_probs}")
    print(f"  Perplexity: {perplexity(good_probs):.4f}")
    print(f"  Low-confidence probabilities: {bad_probs}")
    print(f"  Perplexity: {perplexity(bad_probs):.4f}")
    print("  Lower perplexity means the model is more confident about the correct sequence.")


def demo_format_validation():
    outputs = [
        '{"name": "Alice", "age": 30}',
        'SELECT * FROM users WHERE age > 18',
        'The answer is 42',
    ]

    print("\nFormat Validation")
    for out in outputs:
        json_ok = is_valid_json_like(out)
        sql_ok = is_valid_sql(out)
        print(f"  Output: {out[:50]}")
        print(f"    Valid JSON-like: {json_ok}, Contains SQL keywords: {sql_ok}")


def demo_evaluation_runner():
    predictions = [
        "Paris is the capital of France.",
        "The speed of light is 299,792,458 m/s.",
    ]
    references = [
        "Paris is the capital of France.",
        "Light travels at 299,792,458 metres per second.",
    ]

    evaluator = LLMEvaluator()
    evaluator.add_metric("exact_match", exact_match_score)
    evaluator.add_metric("length_ratio", length_ratio)

    results = evaluator.evaluate(predictions, references)

    print("\nEvaluation Runner Results")
    for metric, score in results.items():
        print(f"  {metric}: {score:.4f}")


def demo_evaluation_checklist():
    print("\nLLM Evaluation Checklist")
    items = [
        "Define clear task and success criteria",
        "Build a representative test dataset",
        "Use multiple metrics (automatic + judge + human)",
        "Test edge cases and adversarial inputs",
        "Evaluate for hallucinations and factual errors",
        "Check output format compliance",
        "Measure latency and cost, not just quality",
        "Run A/B tests before production rollout",
    ]
    for item in items:
        print(f"  [ ] {item}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_perplexity()
    demo_format_validation()
    demo_evaluation_runner()
    demo_evaluation_checklist()
