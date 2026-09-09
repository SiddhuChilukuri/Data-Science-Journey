"""
GPT
===

1. WHAT IS GPT?
---------------
GPT (Generative Pre-trained Transformer) is a family of decoder-only Transformer
models designed for text generation. Unlike BERT, which uses bidirectional context,
GPT processes text left-to-right (autoregressive), predicting the next token at
each step.

GPT models are the foundation of ChatGPT and many other generative AI systems.

In AI Engineering:
- Text generation: stories, code, emails, summaries.
- Few-shot and zero-shot prompting.
- Chatbots, code assistants, content creation.

2. CORE CONCEPTS
----------------
A. Decoder-Only Architecture
   GPT uses only the Transformer decoder with masked self-attention.

B. Autoregressive Generation
   Predicts one token at a time, conditioned on all previous tokens.
   P(token_t | token_1, ..., token_{t-1})

C. Causal / Masked Self-Attention
   Each token can only attend to itself and previous tokens.
   This enforces the left-to-right generation order.

D. Pre-training
   Trained on large text corpora using the language modeling objective:
   predict the next word given all previous words.

E. Fine-Tuning and RLHF
   - Fine-tuned on task-specific data.
   - RLHF (Reinforcement Learning from Human Feedback) aligns model outputs
     with human preferences (used in ChatGPT).

F. Temperature and Sampling
   - Temperature controls randomness: lower = more deterministic, higher = more random.
   - Top-k and top-p (nucleus) sampling filter unlikely next tokens.

3. CODE IMPLEMENTATION
----------------------
A simplified GPT-style decoder that demonstrates autoregressive next-token prediction.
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


def add(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    return [[a + b for a, b in zip(row_a, row_b)] for row_a, row_b in zip(A, B)]


def softmax_rows(matrix: List[List[float]]) -> List[List[float]]:
    result = []
    for row in matrix:
        max_val = max(row)
        exp_values = [math.exp(x - max_val) for x in row]
        total = sum(exp_values)
        result.append([v / total for v in exp_values])
    return result


def layer_norm(X: List[List[float]], eps: float = 1e-6) -> List[List[float]]:
    return [[(x - sum(row) / len(row)) / math.sqrt(sum((v - sum(row) / len(row)) ** 2 for v in row) / len(row) + eps)
             for x in row] for row in X]


def positional_encoding(seq_len: int, d_model: int) -> List[List[float]]:
    pe = []
    for pos in range(seq_len):
        row = []
        for i in range(d_model):
            angle = pos / (10000 ** (2 * i / d_model))
            row.append(math.sin(angle) if i % 2 == 0 else math.cos(angle))
        pe.append(row)
    return pe


# ---------------------------------------------------------------------------
# GPT-style decoder block
# ---------------------------------------------------------------------------
def masked_self_attention(X: List[List[float]]) -> List[List[float]]:
    d_k = len(X[0])
    seq_len = len(X)
    scores = matmul(X, transpose(X))
    scaled = [[x / math.sqrt(d_k) for x in row] for row in scores]

    # Causal mask
    masked = []
    for i in range(seq_len):
        row = []
        for j in range(seq_len):
            row.append(scaled[i][j] if j <= i else float("-inf"))
        masked.append(row)

    weights = softmax_rows(masked)
    return matmul(weights, X)


def feed_forward(X: List[List[float]], d_ff: int) -> List[List[float]]:
    d_model = len(X[0])
    random.seed(42)
    W1 = [[random.uniform(-0.5, 0.5) for _ in range(d_ff)] for _ in range(d_model)]
    b1 = [random.uniform(-0.1, 0.1) for _ in range(d_ff)]
    W2 = [[random.uniform(-0.5, 0.5) for _ in range(d_model)] for _ in range(d_ff)]
    b2 = [random.uniform(-0.1, 0.1) for _ in range(d_model)]

    hidden = [[max(0, val + b1[j]) for j, val in enumerate(row)] for row in matmul(X, W1)]
    return [[val + b2[j] for j, val in enumerate(row)] for row in matmul(hidden, W2)]


def gpt_decoder_block(X: List[List[float]], d_ff: int) -> List[List[float]]:
    attn = masked_self_attention(X)
    X = layer_norm(add(X, attn))
    ff = feed_forward(X, d_ff)
    X = layer_norm(add(X, ff))
    return X


# ---------------------------------------------------------------------------
# Next-token prediction demo
# ---------------------------------------------------------------------------
def demo_autoregressive_generation():
    """
    Simulate GPT generating the next token given a prompt.
    """
    vocab = ["[PAD]", "the", "cat", "sat", "on", "mat", "is", "sleepy", ".", "and", "purred"]
    token_to_id = {token: i for i, token in enumerate(vocab)}

    d_model = 8
    d_ff = 16

    # Random embeddings for the demo
    random.seed(42)
    embeddings = [[random.uniform(-0.5, 0.5) for _ in range(d_model)] for _ in range(len(vocab))]

    prompt = ["the", "cat"]
    generated = prompt.copy()

    print("GPT Autoregressive Generation Demo")
    print(f"  Vocabulary: {vocab}")
    print(f"  Prompt: {' '.join(prompt)}")

    max_tokens = 5
    for step in range(max_tokens):
        # Prepare input
        seq_len = len(generated)
        pe = positional_encoding(seq_len, d_model)
        X = [add([embeddings[token_to_id[t]]], [pe[i]])[0] for i, t in enumerate(generated)]

        # Pass through decoder blocks
        for _ in range(2):
            X = gpt_decoder_block(X, d_ff)

        # Predict next token from last position
        W_out = [[random.uniform(-0.5, 0.5) for _ in range(len(vocab))] for _ in range(d_model)]
        logits = matmul([X[-1]], W_out)[0]

        # Apply temperature scaling
        temperature = 0.8
        scaled = [x / temperature for x in logits]
        max_val = max(scaled)
        exp_values = [math.exp(x - max_val) for x in scaled]
        total = sum(exp_values)
        probs = [v / total for v in exp_values]

        # Sample next token
        next_token_id = sample_from_probs(probs)
        next_token = vocab[next_token_id]

        print(f"  Step {step + 1}: generated '{next_token}' (p={probs[next_token_id]:.4f})")
        generated.append(next_token)

    print(f"\nFinal generated sequence: {' '.join(generated)}")


def sample_from_probs(probs: List[float]) -> int:
    """Sample an index according to a probability distribution."""
    r = random.random()
    cumulative = 0.0
    for i, p in enumerate(probs):
        cumulative += p
        if r <= cumulative:
            return i
    return len(probs) - 1


# ---------------------------------------------------------------------------
# Demo: Causal masking
# ---------------------------------------------------------------------------
def demo_causal_masking():
    print("\nCausal Masking in GPT")
    print("  Position 0 can attend to: [0]")
    print("  Position 1 can attend to: [0, 1]")
    print("  Position 2 can attend to: [0, 1, 2]")
    print("  This prevents the model from 'cheating' by looking at future tokens.")


# ---------------------------------------------------------------------------
# Demo: Temperature effect
# ---------------------------------------------------------------------------
def demo_temperature():
    logits = [2.0, 1.0, 0.1]
    print("\nTemperature Effect on Softmax")
    print(f"  Logits: {logits}")
    for temp in [0.5, 1.0, 2.0]:
        scaled = [x / temp for x in logits]
        max_val = max(scaled)
        exp_values = [math.exp(x - max_val) for x in scaled]
        total = sum(exp_values)
        probs = [v / total for v in exp_values]
        print(f"  Temperature {temp}: {[round(p, 3) for p in probs]}")
    print("  Lower temperature → sharper distribution, more deterministic.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    random.seed(42)
    demo_autoregressive_generation()
    demo_causal_masking()
    demo_temperature()
