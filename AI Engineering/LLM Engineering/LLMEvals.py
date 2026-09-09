"""
LLM EVALS
=========

1. WHAT ARE LLM EVALS?
----------------------
LLM evaluations ("evals") are methods for measuring the quality, safety, and
performance of large language models and LLM-powered applications. Unlike
classification metrics, LLM outputs are free-form text, so evaluation is more
nuanced.

In AI Engineering:
- Used to compare models, prompts, and system versions.
- Detect regressions when updating prompts or models.
- Measure hallucinations, helpfulness, correctness, and safety.

2. CORE CONCEPTS
----------------
A. Reference-Based Metrics
   Compare output to a reference answer.
   - Exact match, BLEU, ROUGE, METEOR.

B. Reference-Free Metrics
   Evaluate output without a gold standard.
   - Perplexity, fluency, coherence, factual consistency.

C. Model-Based Evaluation
   Use another (often stronger) LLM to judge outputs.
   - LLM-as-a-judge with rubrics.
   - Pairwise comparison.

D. Human Evaluation
   Human annotators rate responses on relevance, helpfulness, safety, tone.

E. Task-Specific Benchmarks
   - MMLU: knowledge across subjects.
   - HumanEval: code generation.
   - GSM8K: math reasoning.
   - TruthfulQA: truthfulness.

F. RAG-Specific Evals
   - Retrieval accuracy.
   - Faithfulness: is the answer supported by retrieved context?
   - Answer relevance.

3. CODE IMPLEMENTATION
----------------------
Implement exact match, BLEU-style n-gram overlap, ROUGE-L, and a simple
LLM-as-a-judge mock evaluator.
"""

from typing import List, Dict
from collections import Counter


# ---------------------------------------------------------------------------
# Exact match
# ---------------------------------------------------------------------------
def exact_match(prediction: str, reference: str) -> bool:
    return prediction.strip().lower() == reference.strip().lower()


# ---------------------------------------------------------------------------
# BLEU-like n-gram precision (simplified)
# ---------------------------------------------------------------------------
def get_ngrams(tokens: List[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def bleu_score(prediction: str, reference: str, max_n: int = 4) -> float:
    """
    Simplified BLEU: average n-gram precision without brevity penalty.
    """
    pred_tokens = prediction.lower().split()
    ref_tokens = reference.lower().split()

    if not pred_tokens or not ref_tokens:
        return 0.0

    scores = []
    for n in range(1, max_n + 1):
        if len(pred_tokens) < n or len(ref_tokens) < n:
            continue
        pred_ngrams = get_ngrams(pred_tokens, n)
        ref_ngrams = get_ngrams(ref_tokens, n)

        matches = sum((pred_ngrams & ref_ngrams).values())
        total = sum(pred_ngrams.values())
        scores.append(matches / total if total > 0 else 0.0)

    return sum(scores) / len(scores) if scores else 0.0


# ---------------------------------------------------------------------------
# ROUGE-L (longest common subsequence based F1)
# ---------------------------------------------------------------------------
def longest_common_subsequence(a: List[str], b: List[str]) -> int:
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[m][n]


def rouge_l(prediction: str, reference: str) -> float:
    pred_tokens = prediction.lower().split()
    ref_tokens = reference.lower().split()
    lcs = longest_common_subsequence(pred_tokens, ref_tokens)
    if lcs == 0:
        return 0.0
    precision = lcs / len(pred_tokens) if pred_tokens else 0.0
    recall = lcs / len(ref_tokens) if ref_tokens else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


# ---------------------------------------------------------------------------
# Mock LLM-as-a-judge
# ---------------------------------------------------------------------------
def mock_llm_judge(prediction: str, reference: str, criteria: List[str]) -> Dict[str, int]:
    """Simulate an LLM judging output on a 1-5 scale."""
    scores = {}
    pred_lower = prediction.lower()
    ref_lower = reference.lower()

    # Simple heuristic scoring
    for criterion in criteria:
        if criterion == "correctness":
            score = 5 if exact_match(prediction, reference) or ref_lower in pred_lower else 3
        elif criterion == "fluency":
            score = 4 if len(pred_lower.split()) > 2 else 2
        elif criterion == "relevance":
            score = 5 if any(word in pred_lower for word in ref_lower.split()) else 2
        elif criterion == "helpfulness":
            score = 4 if len(pred_lower) > 20 else 2
        else:
            score = 3
        scores[criterion] = score
    return scores


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------
def demo_reference_metrics():
    prediction = "The cat sat on the mat"
    reference = "The cat sat on the mat"

    print("Reference-Based Evaluation Metrics")
    print(f"  Prediction: {prediction}")
    print(f"  Reference:  {reference}")
    print(f"  Exact Match: {exact_match(prediction, reference)}")
    print(f"  BLEU: {bleu_score(prediction, reference):.4f}")
    print(f"  ROUGE-L: {rouge_l(prediction, reference):.4f}")

    prediction2 = "A cat is sitting on a mat"
    print(f"\n  Prediction: {prediction2}")
    print(f"  Exact Match: {exact_match(prediction2, reference)}")
    print(f"  BLEU: {bleu_score(prediction2, reference):.4f}")
    print(f"  ROUGE-L: {rouge_l(prediction2, reference):.4f}")


def demo_llm_judge():
    prediction = "The Eiffel Tower was completed in 1889 and stands 330 metres tall."
    reference = "The Eiffel Tower was built in 1889 and is 330 metres tall."
    criteria = ["correctness", "fluency", "relevance", "helpfulness"]

    scores = mock_llm_judge(prediction, reference, criteria)

    print("\nLLM-as-a-Judge Evaluation")
    print(f"  Prediction: {prediction}")
    print(f"  Reference:  {reference}")
    for criterion, score in scores.items():
        print(f"  {criterion}: {score}/5")


def demo_benchmark_concepts():
    print("\nCommon LLM Benchmarks")
    benchmarks = [
        ("MMLU", "Knowledge across 57 subjects"),
        ("HumanEval", "Code generation from docstrings"),
        ("GSM8K", "Grade school math word problems"),
        ("TruthfulQA", "Truthfulness and avoiding misconceptions"),
        ("HellaSwag", "Common-sense reasoning"),
    ]
    for name, desc in benchmarks:
        print(f"  {name:<15}: {desc}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_reference_metrics()
    demo_llm_judge()
    demo_benchmark_concepts()
