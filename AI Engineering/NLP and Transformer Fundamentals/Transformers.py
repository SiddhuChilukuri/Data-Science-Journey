"""
TRANSFORMERS
============

1. WHAT IS A TRANSFORMER?
-------------------------
A Transformer is a deep learning architecture introduced in the paper
"Attention Is All You Need" (2017). It relies entirely on attention mechanisms
to model relationships between tokens, abandoning recurrence and convolution.

Transformers are the foundation of modern NLP models like BERT, GPT, and T5.

In AI Engineering:
- Powers large language models (LLMs).
- Enables parallel training, making it scalable to massive datasets.
- Used across text, vision, audio, and multimodal applications.

2. CORE CONCEPTS
----------------
A. Encoder
   - Processes the entire input sequence at once.
   - Uses self-attention to create contextualised representations.
   - Suitable for understanding tasks (classification, NER, translation encoding).

B. Decoder
   - Generates output one token at a time (autoregressive).
   - Uses masked self-attention so each token only attends to previous tokens.
   - Suitable for generation tasks (text completion, translation decoding).

C. Encoder-Decoder Architecture
   - Encoder reads source, decoder generates target.
   - Used in machine translation (original Transformer), summarisation.

D. Key Components
   - Multi-head self-attention
   - Position-wise feed-forward networks
   - Residual connections
   - Layer normalisation
   - Positional encodings

E. Why Transformers Replaced RNNs
   - RNNs process tokens sequentially → slow and hard to parallelise.
   - Transformers process tokens in parallel → faster training.
   - Attention captures long-range dependencies better than LSTMs/GRUs.

3. CODE IMPLEMENTATION
----------------------
A simplified Transformer encoder block in pure Python.
"""

import math
import random
from typing import List


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------
def matmul(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    rows_a, cols_a = len(A), len(A[0])
    rows_b, cols_b = len(B), len(B[0])
    if cols_a != rows_b:
        raise ValueError("Incompatible dimensions")
    return [[sum(A[i][k] * B[k][j] for k in range(cols_a)) for j in range(cols_b)] for i in range(rows_a)]


def transpose(matrix: List[List[float]]) -> List[List[float]]:
    return [list(row) for row in zip(*matrix)]


def element_wise_add(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    return [[a + b for a, b in zip(row_a, row_b)] for row_a, row_b in zip(A, B)]


def element_wise_mul(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    return [[a * b for a, b in zip(row_a, row_b)] for row_a, row_b in zip(A, B)]


def softmax_rows(matrix: List[List[float]]) -> List[List[float]]:
    result = []
    for row in matrix:
        max_val = max(row)
        exp_values = [math.exp(x - max_val) for x in row]
        total = sum(exp_values)
        result.append([v / total for v in exp_values])
    return result


def layer_norm(X: List[List[float]], eps: float = 1e-6) -> List[List[float]]:
    """Apply layer normalisation to each row."""
    result = []
    for row in X:
        mean = sum(row) / len(row)
        var = sum((x - mean) ** 2 for x in row) / len(row)
        result.append([(x - mean) / math.sqrt(var + eps) for x in row])
    return result


# ---------------------------------------------------------------------------
# Simplified single-head self-attention
# ---------------------------------------------------------------------------
def self_attention(X: List[List[float]]) -> List[List[float]]:
    d_k = len(X[0])
    scores = matmul(X, transpose(X))
    scaled = [[x / math.sqrt(d_k) for x in row] for row in scores]
    weights = softmax_rows(scaled)
    return matmul(weights, X)


# ---------------------------------------------------------------------------
# Feed-forward network
# ---------------------------------------------------------------------------
def feed_forward(X: List[List[float]]) -> List[List[float]]:
    """Simple position-wise feed-forward: ReLU(XW + b)."""
    d_model = len(X[0])
    # Use fixed random weights for reproducible demo
    random.seed(42)
    W1 = [[random.uniform(-0.5, 0.5) for _ in range(d_model)] for _ in range(d_model)]
    b1 = [random.uniform(-0.1, 0.1) for _ in range(d_model)]

    # First linear layer
    hidden = matmul(X, W1)
    hidden = [[max(0, val + b1[j]) for j, val in enumerate(row)] for row in hidden]

    # Second linear layer
    W2 = [[random.uniform(-0.5, 0.5) for _ in range(d_model)] for _ in range(d_model)]
    b2 = [random.uniform(-0.1, 0.1) for _ in range(d_model)]
    output = matmul(hidden, W2)
    output = [[val + b2[j] for j, val in enumerate(row)] for row in output]
    return output


# ---------------------------------------------------------------------------
# Transformer encoder block
# ---------------------------------------------------------------------------
def transformer_encoder_block(X: List[List[float]]) -> List[List[float]]:
    """
    One simplified Transformer encoder block:
    1. Self-attention with residual connection
    2. Layer normalisation
    3. Feed-forward with residual connection
    4. Layer normalisation
    """
    # Sub-layer 1: multi-head self-attention (single-head in this demo)
    attn = self_attention(X)
    X = element_wise_add(X, attn)
    X = layer_norm(X)

    # Sub-layer 2: feed-forward network
    ff = feed_forward(X)
    X = element_wise_add(X, ff)
    X = layer_norm(X)

    return X


# ---------------------------------------------------------------------------
# Demo: Encoder block transforms representations
# ---------------------------------------------------------------------------
def demo_encoder_block():
    # 4 tokens, 4-dimensional embeddings
    X = [
        [1.0, 0.0, 0.0, 0.0],  # cat
        [0.0, 1.0, 0.0, 0.0],  # sat
        [0.0, 0.0, 1.0, 0.0],  # on
        [0.0, 0.0, 0.0, 1.0],  # mat
    ]

    print("Transformer Encoder Block Demo")
    print("Input representations:")
    for i, vec in enumerate(X):
        print(f"  Token {i}: {vec}")

    output = transformer_encoder_block(X)

    print("\nOutput representations after encoder block:")
    for i, vec in enumerate(output):
        print(f"  Token {i}: {[round(v, 3) for v in vec]}")


# ---------------------------------------------------------------------------
# Demo: Stack of encoder blocks
# ---------------------------------------------------------------------------
def demo_stacked_encoder():
    X = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]

    print("\nStacked Encoder Blocks")
    for layer in range(1, 4):
        X = transformer_encoder_block(X)
        norms = [math.sqrt(sum(v ** 2 for v in row)) for row in X]
        print(f"  After layer {layer}: average vector norm = {sum(norms) / len(norms):.4f}")


# ---------------------------------------------------------------------------
# Demo: Encoder vs Decoder vs Encoder-Decoder
# ---------------------------------------------------------------------------
def demo_architectures():
    print("\nTransformer Architecture Variants")
    print("  Encoder-only (e.g., BERT):")
    print("    - Full bidirectional self-attention")
    print("    - Good for understanding tasks")
    print("  Decoder-only (e.g., GPT):")
    print("    - Causal (masked) self-attention")
    print("    - Good for text generation")
    print("  Encoder-Decoder (e.g., original Transformer, T5):")
    print("    - Encoder processes input; decoder generates output")
    print("    - Good for translation, summarisation")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_encoder_block()
    demo_stacked_encoder()
    demo_architectures()
