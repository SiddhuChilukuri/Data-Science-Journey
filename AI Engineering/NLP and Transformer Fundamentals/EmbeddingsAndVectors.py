"""
EMBEDDINGS AND VECTORS
======================

1. WHAT ARE EMBEDDINGS?
-----------------------
Embeddings are dense, low-dimensional vector representations of discrete objects
(like words, tokens, or items). They capture semantic meaning: similar words are
mapped to nearby points in vector space.

Examples:
- "king"  → [0.3, 0.8, -0.2, 0.1]
- "queen" → [0.3, 0.9, -0.1, 0.2]
- "apple" → [0.1, -0.4, 0.7, 0.5]

In AI Engineering:
- Embeddings convert categorical tokens into continuous vectors that models can process.
- Pre-trained embeddings (Word2Vec, GloVe, BERT, OpenAI) boost downstream tasks.
- Used in search, recommendation, clustering, and semantic similarity.

2. CORE CONCEPTS
----------------
A. One-Hot Encoding
   A simple way to represent words as vectors with a single 1 and rest 0s.
   Problem: huge vectors and no semantic relationship captured.

B. Dense Embeddings
   Learned vectors where each dimension captures some latent feature.
   Similar words have similar vectors.

C. Word2Vec (Concept)
   - Skip-gram: predict surrounding words from a target word.
   - CBOW: predict a target word from surrounding words.

D. Semantic Similarity
   Measured using cosine similarity or Euclidean distance between vectors.

E. Analogies
   Classic example: king - man + woman ≈ queen
   This shows embeddings capture relationships, not just meanings.

F. Contextual Embeddings (BERT, GPT)
   Word vectors change depending on context. "bank" in a river sentence vs.
   a finance sentence gets different embeddings.

3. CODE IMPLEMENTATION
----------------------
Manual one-hot, random dense embeddings, cosine similarity, and analogy demo.
"""

import math
import random
from typing import List, Dict


# ---------------------------------------------------------------------------
# A. One-hot encoding
# ---------------------------------------------------------------------------
def one_hot_encode(word: str, vocab: List[str]) -> List[int]:
    """Return one-hot vector for a word in a vocabulary."""
    vector = [0] * len(vocab)
    if word in vocab:
        vector[vocab.index(word)] = 1
    return vector


def demo_one_hot():
    vocab = ["king", "queen", "man", "woman", "apple", "orange"]
    word = "queen"
    vector = one_hot_encode(word, vocab)

    print("One-Hot Encoding")
    print(f"  Vocabulary: {vocab}")
    print(f"  Word: '{word}'")
    print(f"  One-hot vector: {vector}")
    print(f"  Vector size: {len(vector)} (= vocabulary size)")


# ---------------------------------------------------------------------------
# B. Dense random embeddings
# ---------------------------------------------------------------------------
def create_embeddings(vocab: List[str], dim: int, seed: int = 42) -> Dict[str, List[float]]:
    """Create random dense embeddings for each word in vocab."""
    random.seed(seed)
    return {word: [random.uniform(-1, 1) for _ in range(dim)] for word in vocab}


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def euclidean_distance(a: List[float], b: List[float]) -> float:
    """Compute Euclidean distance between two vectors."""
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def demo_dense_embeddings():
    vocab = ["king", "queen", "man", "woman", "apple", "orange", "fruit"]
    dim = 8
    embeddings = create_embeddings(vocab, dim)

    print("\nDense Embeddings")
    print(f"  Vocabulary: {vocab}")
    print(f"  Embedding dimension: {dim}")
    print(f"  'king' embedding: {[round(v, 3) for v in embeddings['king']]}")
    print(f"  'queen' embedding: {[round(v, 3) for v in embeddings['queen']]}")


# ---------------------------------------------------------------------------
# C. Similarity demo
# ---------------------------------------------------------------------------
def demo_similarity():
    """
    Manually craft embeddings so that similar words are closer.
    This demonstrates the intuition behind learned embeddings.
    """
    embeddings = {
        "king":   [0.8, 0.6, 0.1, 0.0],
        "queen":  [0.8, 0.7, 0.1, 0.1],
        "man":    [0.2, 0.6, 0.1, 0.0],
        "woman":  [0.2, 0.7, 0.1, 0.1],
        "apple":  [0.1, 0.1, 0.9, 0.0],
        "orange": [0.1, 0.1, 0.8, 0.2],
    }

    print("\nSemantic Similarity (Cosine)")
    pairs = [
        ("king", "queen"),
        ("king", "man"),
        ("king", "apple"),
        ("apple", "orange"),
        ("woman", "orange"),
    ]
    for w1, w2 in pairs:
        sim = cosine_similarity(embeddings[w1], embeddings[w2])
        dist = euclidean_distance(embeddings[w1], embeddings[w2])
        print(f"  {w1:8} vs {w2:8} | cosine = {sim:6.3f} | euclidean = {dist:.3f}")


# ---------------------------------------------------------------------------
# D. Analogy demo
# ---------------------------------------------------------------------------
def vector_subtract(a: List[float], b: List[float]) -> List[float]:
    return [x - y for x, y in zip(a, b)]


def vector_add(a: List[float], b: List[float]) -> List[float]:
    return [x + y for x, y in zip(a, b)]


def demo_analogy():
    """
    king - man + woman ≈ queen
    This is a famous property of well-trained word embeddings.
    """
    embeddings = {
        "king":   [0.8, 0.6, 0.1, 0.0],
        "queen":  [0.8, 0.7, 0.1, 0.1],
        "man":    [0.2, 0.6, 0.1, 0.0],
        "woman":  [0.2, 0.7, 0.1, 0.1],
    }

    result = vector_add(vector_subtract(embeddings["king"], embeddings["man"]), embeddings["woman"])

    print("\nAnalogy: king - man + woman ≈ ?")
    print(f"  Result vector: {[round(v, 3) for v in result]}")
    print(f"  Closest word by cosine similarity:")

    best_word = None
    best_sim = -1
    for word, vector in embeddings.items():
        sim = cosine_similarity(result, vector)
        print(f"    {word:6} | similarity = {sim:.3f}")
        if sim > best_sim:
            best_sim = sim
            best_word = word

    print(f"  Answer: {best_word} (similarity = {best_sim:.3f})")


# ---------------------------------------------------------------------------
# E. Embedding lookup table concept
# ---------------------------------------------------------------------------
def demo_embedding_lookup():
    """
    Show how token IDs map to embedding vectors.
    """
    vocab = ["[PAD]", "hello", "world", "tokens", "embeddings"]
    dim = 4
    random.seed(42)
    embedding_table = [[random.uniform(-0.5, 0.5) for _ in range(dim)] for _ in range(len(vocab))]

    token_ids = [1, 2, 4]  # hello, world, embeddings
    selected = [embedding_table[i] for i in token_ids]

    print("\nEmbedding Lookup Table")
    print(f"  Vocabulary: {vocab}")
    for token_id, vector in zip(token_ids, selected):
        print(f"  Token ID {token_id} ('{vocab[token_id]}') → {[round(v, 3) for v in vector]}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_one_hot()
    demo_dense_embeddings()
    demo_similarity()
    demo_analogy()
    demo_embedding_lookup()
