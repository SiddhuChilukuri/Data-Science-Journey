"""
BERT
====

1. WHAT IS BERT?
----------------
BERT (Bidirectional Encoder Representations from Transformers), introduced by
Google in 2018, is a Transformer-based model designed to understand language.
Unlike GPT, which reads text left-to-right, BERT reads text in both directions
(bidirectional) using the encoder's self-attention.

In AI Engineering:
- Used for classification, named entity recognition (NER), question answering,
  and sentence similarity.
- Pre-trained on masked language modeling and next sentence prediction.
- Fine-tuned on downstream tasks with small labelled datasets.

2. CORE CONCEPTS
----------------
A. Encoder-Only Architecture
   BERT uses only the Transformer encoder stack (no decoder).

B. Bidirectional Context
   Each token can attend to every other token in the sentence, both left and right.
   Example: in "The cat sat on the ___ and looked around", BERT uses both sides
   to predict the missing word.

C. Pre-training Tasks
   - Masked Language Modeling (MLM): randomly mask some tokens and predict them.
   - Next Sentence Prediction (NSP): predict whether sentence B follows sentence A.

D. Special Tokens
   - [CLS]: Classification token; its final hidden state is used for classification.
   - [SEP]: Separator token between sentences.
   - [MASK]: Replaces tokens during pre-training.

E. Fine-Tuning
   Add a small task-specific layer on top of pre-trained BERT and train on labelled data.

3. CODE IMPLEMENTATION
----------------------
A simplified BERT-style encoder with masked language modeling demo in pure Python.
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


# ---------------------------------------------------------------------------
# BERT-style encoder block
# ---------------------------------------------------------------------------
def self_attention(X: List[List[float]]) -> List[List[float]]:
    d_k = len(X[0])
    scores = matmul(X, transpose(X))
    scaled = [[x / math.sqrt(d_k) for x in row] for row in scores]
    weights = softmax_rows(scaled)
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


def bert_encoder_block(X: List[List[float]], d_ff: int) -> List[List[float]]:
    attn = self_attention(X)
    X = layer_norm(add(X, attn))
    ff = feed_forward(X, d_ff)
    X = layer_norm(add(X, ff))
    return X


# ---------------------------------------------------------------------------
# Masked Language Modeling (MLM) demo
# ---------------------------------------------------------------------------
def positional_encoding(seq_len: int, d_model: int) -> List[List[float]]:
    pe = []
    for pos in range(seq_len):
        row = []
        for i in range(d_model):
            angle = pos / (10000 ** (2 * i / d_model))
            row.append(math.sin(angle) if i % 2 == 0 else math.cos(angle))
        pe.append(row)
    return pe


def demo_masked_language_modeling():
    """
    Simulate BERT pre-training: mask a token and predict it from context.
    """
    vocab = ["[PAD]", "[CLS]", "[SEP]", "[MASK]", "the", "cat", "sat", "on", "mat", "is", "sleepy"]
    token_to_id = {token: i for i, token in enumerate(vocab)}

    # Original sentence: [CLS] the cat sat on the mat [SEP]
    original = ["[CLS]", "the", "cat", "sat", "on", "the", "mat", "[SEP]"]
    masked = original.copy()
    mask_pos = 2  # mask "cat"
    masked[mask_pos] = "[MASK]"

    d_model = 8
    d_ff = 16
    seq_len = len(masked)

    # Random token embeddings
    random.seed(42)
    embeddings = [[random.uniform(-0.5, 0.5) for _ in range(d_model)] for _ in range(len(vocab))]

    # Build input: embedding + positional encoding
    X = [add([embeddings[token_to_id[t]]], [positional_encoding(seq_len, d_model)[i]])[0]
         for i, t in enumerate(masked)]

    # Pass through a few BERT blocks
    for _ in range(2):
        X = bert_encoder_block(X, d_ff)

    # Output projection to vocabulary
    W_out = [[random.uniform(-0.5, 0.5) for _ in range(len(vocab))] for _ in range(d_model)]
    logits = matmul(X, W_out)
    probs = softmax_rows(logits)

    print("BERT Masked Language Modeling Demo")
    print(f"  Original sentence: {' '.join(original)}")
    print(f"  Masked sentence:  {' '.join(masked)}")
    print(f"  Masked token position: {mask_pos}")

    masked_probs = probs[mask_pos]
    top_id = masked_probs.index(max(masked_probs))
    print(f"  Predicted token for [MASK]: '{vocab[top_id]}' (probability {max(masked_probs):.4f})")
    print(f"  True token: '{original[mask_pos]}'")


# ---------------------------------------------------------------------------
# Demo: Sentence pair classification concept
# ---------------------------------------------------------------------------
def demo_sentence_pair():
    """
    BERT formats sentence pairs as: [CLS] sentence A [SEP] sentence B [SEP]
    The [CLS] token output is used for classification.
    """
    sentence_a = "The cat sat on the mat"
    sentence_b = "It was comfortable"
    formatted = f"[CLS] {sentence_a} [SEP] {sentence_b} [SEP]"

    print("\nSentence Pair Input Format")
    print(f"  Sentence A: {sentence_a}")
    print(f"  Sentence B: {sentence_b}")
    print(f"  BERT input: {formatted}")
    print("  The final hidden state of [CLS] is fed into a classifier head.")


# ---------------------------------------------------------------------------
# Demo: Why bidirectional matters
# ---------------------------------------------------------------------------
def demo_bidirectional_benefit():
    print("\nWhy Bidirectional?")
    print("  Sentence: 'The cat sat on the ___ and looked around.'")
    print("  Left-only model sees: 'The cat sat on the'")
    print("  BERT sees both sides: 'The cat sat on the ___ and looked around'")
    print("  This helps BERT better understand context for understanding tasks.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_masked_language_modeling()
    demo_sentence_pair()
    demo_bidirectional_benefit()
