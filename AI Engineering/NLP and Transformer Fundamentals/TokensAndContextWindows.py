"""
TOKENS AND CONTEXT WINDOWS
==========================

1. WHAT IS A CONTEXT WINDOW?
----------------------------
A context window is the maximum number of tokens a language model can consider at
once when making a prediction. If a sentence is longer than the model's context
window, it must be truncated or split.

Examples:
- GPT-2: 1024 tokens
- GPT-3.5: 4096 tokens
- GPT-4: up to 128K tokens
- BERT: 512 tokens

In AI Engineering:
- Context window determines how much history the model sees.
- Longer windows cost more compute and memory (quadratic in attention).
- Strategies like sliding windows, summarisation, and retrieval help handle
  documents longer than the window.

2. CORE CONCEPTS
----------------
A. Fixed-Length Input
   Models expect a fixed number of tokens. Shorter sequences are padded;
   longer sequences are truncated.

B. Truncation Strategies
   - Truncate from the beginning (keep most recent context).
   - Truncate from the end (keep introduction).
   - Truncate middle (keep beginning and end).

C. Sliding Window
   For very long documents, split into overlapping chunks and process each chunk
   within the context window.

D. Positional Encoding
   Since transformers process all tokens in parallel, positional encodings inject
   information about token position. Without it, "dog bites man" and
   "man bites dog" would look the same.

E. Impact on Cost
   Transformer computation scales roughly as O(n²) with sequence length for
   self-attention, so longer windows are more expensive.

3. CODE IMPLEMENTATION
----------------------
Manual implementation of context window handling and positional encoding.
"""

import math
from typing import List, Tuple


# ---------------------------------------------------------------------------
# A. Context window truncation
# ---------------------------------------------------------------------------
def truncate_tokens(tokens: List[str], max_length: int, strategy: str = "tail") -> List[str]:
    """
    Truncate a token list to fit within max_length.
    - "tail": keep the last max_length tokens.
    - "head": keep the first max_length tokens.
    - "middle": keep beginning and end, drop the middle.
    """
    if len(tokens) <= max_length:
        return tokens

    if strategy == "tail":
        return tokens[-max_length:]
    elif strategy == "head":
        return tokens[:max_length]
    elif strategy == "middle":
        half = max_length // 2
        return tokens[:half] + tokens[-(max_length - half):]
    else:
        raise ValueError(f"Unknown truncation strategy: {strategy}")


def demo_truncation():
    tokens = ["The", "quick", "brown", "fox", "jumps", "over", "the", "lazy", "dog", "and", "runs", "away"]
    max_len = 6

    print("Context Window Truncation")
    print(f"  Original ({len(tokens)} tokens): {tokens}")
    for strategy in ["head", "tail", "middle"]:
        truncated = truncate_tokens(tokens, max_len, strategy)
        print(f"  {strategy:>6}: {truncated}")


# ---------------------------------------------------------------------------
# B. Sliding window over long documents
# ---------------------------------------------------------------------------
def sliding_window(tokens: List[str], window_size: int, stride: int) -> List[List[str]]:
    """
    Create overlapping chunks of tokens using a sliding window.
    window_size: number of tokens per chunk
    stride: how many tokens to shift between chunks
    """
    chunks = []
    start = 0
    while start < len(tokens):
        chunk = tokens[start:start + window_size]
        chunks.append(chunk)
        if start + window_size >= len(tokens):
            break
        start += stride
    return chunks


def demo_sliding_window():
    tokens = [f"tok_{i}" for i in range(1, 13)]  # 12 tokens
    chunks = sliding_window(tokens, window_size=5, stride=2)

    print("\nSliding Window")
    print(f"  Tokens: {tokens}")
    print(f"  Window size: 5, Stride: 2")
    for i, chunk in enumerate(chunks, 1):
        print(f"  Chunk {i}: {chunk}")


# ---------------------------------------------------------------------------
# C. Positional encoding (sinusoidal)
# ---------------------------------------------------------------------------
def sinusoidal_positional_encoding(position: int, d_model: int) -> List[float]:
    """
    Compute sinusoidal positional encoding for a single position.
    Used in the original Transformer paper "Attention Is All You Need".
    """
    pe = []
    for i in range(d_model):
        angle = position / (10000 ** (2 * i / d_model))
        if i % 2 == 0:
            pe.append(math.sin(angle))
        else:
            pe.append(math.cos(angle))
    return pe


def demo_positional_encoding():
    d_model = 8
    seq_len = 4

    print("\nSinusoidal Positional Encoding")
    print(f"  d_model = {d_model}, sequence length = {seq_len}")
    for pos in range(seq_len):
        pe = sinusoidal_positional_encoding(pos, d_model)
        print(f"  Position {pos}: {[round(v, 3) for v in pe]}")


# ---------------------------------------------------------------------------
# D. Token count and cost estimation
# ---------------------------------------------------------------------------
def estimate_attention_cost(seq_len: int) -> int:
    """
    Rough estimate of self-attention operations: O(n^2 * d).
    Here we return n^2 as a proxy for relative cost.
    """
    return seq_len * seq_len


def demo_context_cost():
    lengths = [128, 512, 1024, 4096]

    print("\nContext Length vs Relative Attention Cost")
    print(f"{'Length':>8} | {'Cost Proxy (n^2)':>20}")
    print("-" * 35)
    for length in lengths:
        cost = estimate_attention_cost(length)
        print(f"{length:>8} | {cost:>20,}")


# ---------------------------------------------------------------------------
# E. Combine token embeddings with positional encodings
# ---------------------------------------------------------------------------
def add_positional_to_embeddings(
    embeddings: List[List[float]], d_model: int
) -> List[List[float]]:
    """Add positional encodings to token embeddings element-wise."""
    result = []
    for pos, emb in enumerate(embeddings):
        pe = sinusoidal_positional_encoding(pos, d_model)
        result.append([e + p for e, p in zip(emb, pe)])
    return result


def demo_embed_plus_position():
    d_model = 4
    # Simple random-ish embeddings for 3 tokens
    embeddings = [
        [0.1, 0.2, 0.3, 0.4],
        [0.5, 0.6, 0.7, 0.8],
        [0.9, 1.0, 1.1, 1.2],
    ]

    combined = add_positional_to_embeddings(embeddings, d_model)

    print("\nToken Embeddings + Positional Encoding")
    for i, (emb, comb) in enumerate(zip(embeddings, combined)):
        print(f"  Token {i}: embedding = {emb}")
        print(f"           combined    = {[round(c, 3) for c in comb]}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_truncation()
    demo_sliding_window()
    demo_positional_encoding()
    demo_context_cost()
    demo_embed_plus_position()
