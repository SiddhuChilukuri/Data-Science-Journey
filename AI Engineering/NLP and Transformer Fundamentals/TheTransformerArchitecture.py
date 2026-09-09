"""
THE TRANSFORMER ARCHITECTURE
============================

1. WHAT IS THE TRANSFORMER ARCHITECTURE?
----------------------------------------
The Transformer architecture, introduced by Vaswani et al. in "Attention Is All
You Need" (2017), is the foundation of modern deep learning for sequence modeling.
It replaces recurrence with self-attention, allowing parallel computation and
better capture of long-range dependencies.

A full Transformer has two main parts:
- Encoder: reads input and builds contextual representations.
- Decoder: generates output autoregressively using encoder context.

In AI Engineering:
- BERT uses only the encoder.
- GPT uses only the decoder.
- T5 and the original Transformer use both.

2. CORE CONCEPTS
----------------
A. Input Embeddings + Positional Encoding
   Tokens are embedded and combined with positional information.

B. Encoder Stack
   - Multi-head self-attention
   - Add & Norm (residual connection + layer normalisation)
   - Feed-forward network
   - Add & Norm
   - Repeated N times

C. Decoder Stack
   - Masked multi-head self-attention (causal)
   - Encoder-decoder cross-attention
   - Feed-forward network
   - Residual connections and layer normalisation

D. Output Layer
   - Linear projection to vocabulary size
   - Softmax to produce token probabilities

E. Why It Works
   - Direct connections between any two positions regardless of distance.
   - Highly parallelisable during training.
   - Scales well with data and compute.

3. CODE IMPLEMENTATION
----------------------
A simplified but complete Transformer-style encoder-decoder forward pass using
random weights. The goal is to show the flow, not to train a real model.
"""

import math
import random
from typing import List


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def matmul(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    rows_a, cols_a = len(A), len(A[0])
    rows_b, cols_b = len(B), len(B[0])
    if cols_a != rows_b:
        raise ValueError("Incompatible dimensions")
    return [[sum(A[i][k] * B[k][j] for k in range(cols_a)) for j in range(cols_b)] for i in range(rows_a)]


def transpose(matrix: List[List[float]]) -> List[List[float]]:
    return [list(row) for row in zip(*matrix)]


def softmax_rows(matrix: List[List[float]]) -> List[List[float]]:
    result = []
    for row in matrix:
        max_val = max(row)
        exp_values = [math.exp(x - max_val) for x in row]
        total = sum(exp_values)
        result.append([v / total for v in exp_values])
    return result


def add(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    return [[a + b for a, b in zip(row_a, row_b)] for row_a, row_b in zip(A, B)]


def layer_norm(X: List[List[float]], eps: float = 1e-6) -> List[List[float]]:
    result = []
    for row in X:
        mean = sum(row) / len(row)
        var = sum((x - mean) ** 2 for x in row) / len(row)
        result.append([(x - mean) / math.sqrt(var + eps) for x in row])
    return result


def relu_matrix(X: List[List[float]]) -> List[List[float]]:
    return [[max(0, x) for x in row] for row in X]


def positional_encoding(seq_len: int, d_model: int) -> List[List[float]]:
    """Sinusoidal positional encodings."""
    pe = []
    for pos in range(seq_len):
        row = []
        for i in range(d_model):
            angle = pos / (10000 ** (2 * i / d_model))
            row.append(math.sin(angle) if i % 2 == 0 else math.cos(angle))
        pe.append(row)
    return pe


# ---------------------------------------------------------------------------
# Simplified single-head attention
# ---------------------------------------------------------------------------
def self_attention(X: List[List[float]]) -> List[List[float]]:
    d_k = len(X[0])
    scores = matmul(X, transpose(X))
    scaled = [[x / math.sqrt(d_k) for x in row] for row in scores]
    weights = softmax_rows(scaled)
    return matmul(weights, X)


def masked_self_attention(X: List[List[float]]) -> List[List[float]]:
    """Causal self-attention for decoder."""
    d_k = len(X[0])
    scores = matmul(X, transpose(X))
    scaled = [[x / math.sqrt(d_k) for x in row] for row in scores]

    # Apply causal mask
    seq_len = len(X)
    masked = []
    for i in range(seq_len):
        row = []
        for j in range(seq_len):
            row.append(scaled[i][j] if j <= i else float("-inf"))
        masked.append(row)

    weights = softmax_rows(masked)
    return matmul(weights, X)


def cross_attention(Q: List[List[float]], K: List[List[float]], V: List[List[float]]) -> List[List[float]]:
    d_k = len(Q[0])
    scores = matmul(Q, transpose(K))
    scaled = [[x / math.sqrt(d_k) for x in row] for row in scores]
    weights = softmax_rows(scaled)
    return matmul(weights, V)


# ---------------------------------------------------------------------------
# Feed-forward network
# ---------------------------------------------------------------------------
def feed_forward(X: List[List[float]], d_ff: int) -> List[List[float]]:
    d_model = len(X[0])
    random.seed(42)
    W1 = [[random.uniform(-0.5, 0.5) for _ in range(d_ff)] for _ in range(d_model)]
    b1 = [random.uniform(-0.1, 0.1) for _ in range(d_ff)]
    W2 = [[random.uniform(-0.5, 0.5) for _ in range(d_model)] for _ in range(d_ff)]
    b2 = [random.uniform(-0.1, 0.1) for _ in range(d_model)]

    hidden = relu_matrix([[val + b1[j] for j, val in enumerate(row)] for row in matmul(X, W1)])
    output = [[val + b2[j] for j, val in enumerate(row)] for row in matmul(hidden, W2)]
    return output


# ---------------------------------------------------------------------------
# Encoder and decoder blocks
# ---------------------------------------------------------------------------
def encoder_block(X: List[List[float]], d_ff: int) -> List[List[float]]:
    attn = self_attention(X)
    X = layer_norm(add(X, attn))
    ff = feed_forward(X, d_ff)
    X = layer_norm(add(X, ff))
    return X


def decoder_block(dec_inp: List[List[float]], enc_out: List[List[float]], d_ff: int) -> List[List[float]]:
    self_attn = masked_self_attention(dec_inp)
    dec = layer_norm(add(dec_inp, self_attn))

    cross_attn = cross_attention(dec, enc_out, enc_out)
    dec = layer_norm(add(dec, cross_attn))

    ff = feed_forward(dec, d_ff)
    dec = layer_norm(add(dec, ff))
    return dec


# ---------------------------------------------------------------------------
# Full Transformer forward pass demo
# ---------------------------------------------------------------------------
def demo_transformer():
    """Show a complete encoder-decoder Transformer forward pass."""
    d_model = 8
    d_ff = 16
    src_len = 4
    tgt_len = 3
    vocab_size = 10

    random.seed(42)

    # Random source and target embeddings
    src_embed = [[random.uniform(-0.5, 0.5) for _ in range(d_model)] for _ in range(src_len)]
    tgt_embed = [[random.uniform(-0.5, 0.5) for _ in range(d_model)] for _ in range(tgt_len)]

    # Add positional encoding
    src_pe = positional_encoding(src_len, d_model)
    tgt_pe = positional_encoding(tgt_len, d_model)

    encoder_input = add(src_embed, src_pe)
    decoder_input = add(tgt_embed, tgt_pe)

    # Stack 2 encoder and 2 decoder blocks
    for _ in range(2):
        encoder_input = encoder_block(encoder_input, d_ff)
    for _ in range(2):
        decoder_input = decoder_block(decoder_input, encoder_input, d_ff)

    # Output projection to vocabulary
    W_out = [[random.uniform(-0.5, 0.5) for _ in range(vocab_size)] for _ in range(d_model)]
    logits = matmul(decoder_input, W_out)
    probs = softmax_rows(logits)

    print("Full Transformer Forward Pass Demo")
    print(f"  Source length: {src_len}, Target length: {tgt_len}")
    print(f"  d_model: {d_model}, d_ff: {d_ff}")
    print(f"  Vocabulary size: {vocab_size}")
    print("\nOutput probabilities for each target position:")
    for i, row in enumerate(probs):
        top_token = row.index(max(row))
        print(f"  Target position {i}: top predicted token ID = {top_token} (p={max(row):.4f})")


# ---------------------------------------------------------------------------
# Demo: Component summary
# ---------------------------------------------------------------------------
def demo_component_summary():
    print("\nTransformer Architecture Components")
    components = [
        ("Input Embedding", "Convert token IDs to dense vectors"),
        ("Positional Encoding", "Inject position information"),
        ("Multi-Head Attention", "Capture relationships between tokens"),
        ("Add & Norm", "Stabilise training with residuals and normalisation"),
        ("Feed-Forward", "Apply non-linear transformations per position"),
        ("Encoder-Decoder Attention", "Decoder focuses on relevant encoder outputs"),
        ("Output Projection", "Map to vocabulary logits"),
        ("Softmax", "Convert logits to probabilities"),
    ]
    for name, desc in components:
        print(f"  {name:<28} | {desc}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_transformer()
    demo_component_summary()
