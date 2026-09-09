"""
ATTENTION MECHANISM
====================

1. WHAT IS ATTENTION?
---------------------
Attention is a mechanism that allows a model to focus on different parts of the
input when producing each part of the output. It computes a weighted combination
of all input positions, where the weights are learned based on relevance.

Analogy: When reading a sentence, your attention jumps to the most relevant words
for understanding the current word.

In AI Engineering:
- Core component of Transformer models (BERT, GPT, T5).
- Enables long-range dependencies and parallel computation.
- Used in vision transformers, speech, and multimodal models.

2. CORE CONCEPTS
----------------
A. Query (Q), Key (K), Value (V)
   - Query: what we are currently looking for.
   - Key: what each input position offers.
   - Value: the actual content to be aggregated.

B. Scaled Dot-Product Attention
   Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V

   Steps:
   1. Compute similarity scores: Q * K^T
   2. Scale by sqrt(d_k) for numerical stability.
   3. Apply softmax to get attention weights.
   4. Multiply weights by V to get output.

C. Self-Attention
   Q, K, and V all come from the same input sequence.
   Each token attends to all other tokens in the sequence.

D. Masked Self-Attention
   Used in decoders (like GPT). Prevents positions from attending to future tokens.

E. Multi-Head Attention
   Multiple attention layers run in parallel with different learned projections.
   Allows the model to capture different types of relationships.

3. CODE IMPLEMENTATION
----------------------
Manual implementation of scaled dot-product self-attention and masked attention.
"""

import math
from typing import List


# ---------------------------------------------------------------------------
# Matrix helpers
# ---------------------------------------------------------------------------
def matmul(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    """Multiply two matrices."""
    rows_a, cols_a = len(A), len(A[0])
    rows_b, cols_b = len(B), len(B[0])
    if cols_a != rows_b:
        raise ValueError("Incompatible dimensions")
    return [[sum(A[i][k] * B[k][j] for k in range(cols_a)) for j in range(cols_b)] for i in range(rows_a)]


def transpose(matrix: List[List[float]]) -> List[List[float]]:
    return [list(row) for row in zip(*matrix)]


def softmax_rows(matrix: List[List[float]]) -> List[List[float]]:
    """Apply softmax to each row of a matrix."""
    result = []
    for row in matrix:
        # Numerically stable softmax
        max_val = max(row)
        exp_values = [math.exp(x - max_val) for x in row]
        sum_exp = sum(exp_values)
        result.append([v / sum_exp for v in exp_values])
    return result


def scale(matrix: List[List[float]], factor: float) -> List[List[float]]:
    return [[x * factor for x in row] for row in matrix]


# ---------------------------------------------------------------------------
# Scaled dot-product attention
# ---------------------------------------------------------------------------
def scaled_dot_product_attention(
    Q: List[List[float]], K: List[List[float]], V: List[List[float]]
) -> List[List[float]]:
    """
    Compute scaled dot-product attention.
    Q, K, V shapes: (seq_len, d_k)
    """
    d_k = len(Q[0])
    scores = matmul(Q, transpose(K))
    scaled_scores = scale(scores, 1 / math.sqrt(d_k))
    weights = softmax_rows(scaled_scores)
    output = matmul(weights, V)
    return output


def demo_attention():
    """Simple attention example with 4 tokens and 3-dimensional embeddings."""
    # 4 tokens, each represented by a 3-dimensional vector
    X = [
        [1.0, 0.0, 0.0],  # "cat"
        [0.0, 1.0, 0.0],  # "sat"
        [0.0, 0.0, 1.0],  # "mat"
        [0.5, 0.0, 0.5],  # "it"
    ]

    # For simplicity, use X directly as Q, K, V (self-attention)
    output = scaled_dot_product_attention(X, X, X)

    print("Scaled Dot-Product Self-Attention")
    print("Input representations:")
    for i, vec in enumerate(X):
        print(f"  Token {i}: {vec}")

    print("\nOutput representations (weighted combination of values):")
    for i, vec in enumerate(output):
        print(f"  Token {i}: {[round(v, 3) for v in vec]}")


# ---------------------------------------------------------------------------
# Masked self-attention (for autoregressive decoding)
# ---------------------------------------------------------------------------
def apply_causal_mask(scores: List[List[float]]) -> List[List[float]]:
    """Set future positions to -inf so softmax gives 0 attention."""
    seq_len = len(scores)
    masked = []
    for i in range(seq_len):
        row = []
        for j in range(seq_len):
            if j > i:
                row.append(float("-inf"))
            else:
                row.append(scores[i][j])
        masked.append(row)
    return masked


def masked_self_attention(
    Q: List[List[float]], K: List[List[float]], V: List[List[float]]
) -> List[List[float]]:
    """Causal (look-ahead) masked self-attention."""
    d_k = len(Q[0])
    scores = matmul(Q, transpose(K))
    scaled_scores = scale(scores, 1 / math.sqrt(d_k))
    masked_scores = apply_causal_mask(scaled_scores)
    weights = softmax_rows(masked_scores)
    return matmul(weights, V)


def demo_masked_attention():
    """Show that each token can only attend to itself and previous tokens."""
    X = [
        [1.0, 0.0],
        [0.0, 1.0],
        [0.5, 0.5],
    ]

    output = masked_self_attention(X, X, X)

    print("\nCausal (Masked) Self-Attention")
    print("Each row i can only attend to positions 0..i")
    print("Output representations:")
    for i, vec in enumerate(output):
        print(f"  Token {i}: {[round(v, 3) for v in vec]}")


# ---------------------------------------------------------------------------
# Multi-head attention concept
# ---------------------------------------------------------------------------
def demo_multihead_concept():
    """
    Multi-head attention runs multiple attention mechanisms in parallel, each
    learning different aspects of relationships between tokens.
    """
    print("\nMulti-Head Attention Concept")
    print("  - Head 1 might learn syntactic relationships (subject → verb).")
    print("  - Head 2 might learn coreference (pronoun → noun).")
    print("  - Head 3 might learn semantic similarity.")
    print("  Outputs from all heads are concatenated and linearly projected.")


# ---------------------------------------------------------------------------
# Attention weights visualisation (text form)
# ---------------------------------------------------------------------------
def demo_attention_weights():
    """Show the attention weights matrix for a small example."""
    X = [
        [1.0, 0.0, 0.0],  # "The"
        [0.0, 1.0, 0.0],  # "cat"
        [0.0, 0.0, 1.0],  # "sat"
    ]

    d_k = len(X[0])
    scores = matmul(X, transpose(X))
    scaled_scores = scale(scores, 1 / math.sqrt(d_k))
    weights = softmax_rows(scaled_scores)

    print("\nAttention Weights Matrix")
    print("Row i = query token, Column j = key token")
    print(f"{'':8}", end="")
    for j in range(len(X)):
        print(f"{'Token ' + str(j):>10}", end="")
    print()
    for i, row in enumerate(weights):
        print(f"Token {i:<3}", end="")
        for w in row:
            print(f"{w:>10.4f}", end="")
        print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_attention()
    demo_masked_attention()
    demo_multihead_concept()
    demo_attention_weights()
