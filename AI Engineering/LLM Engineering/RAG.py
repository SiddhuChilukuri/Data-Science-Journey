"""
RAG (RETRIEVAL-AUGMENTED GENERATION)
====================================

1. WHAT IS RAG?
-----------------
Retrieval-Augmented Generation (RAG) combines an information retrieval system
with a generative language model. Instead of relying only on what the LLM was
pre-trained on, RAG retrieves relevant documents or chunks and injects them into
the prompt, grounding the model's answer in real data.

In AI Engineering:
- Reduces hallucinations by grounding answers in actual data.
- Keeps the model up to date without retraining.
- Used in chatbots over private documents, customer support, and knowledge bases.

2. CORE CONCEPTS
----------------
A. Document Corpus
   A collection of text documents that the system can search.

B. Chunking
   Split long documents into smaller passages so they fit in the context window
   and match specific queries.

C. Embeddings
   Convert chunks and queries into dense vectors that capture semantic meaning.

D. Vector Search / Retrieval
   Find the chunks whose embeddings are most similar to the query embedding.
   Similarity is usually measured with cosine similarity.

E. Prompt Augmentation
   Insert retrieved chunks into the prompt as context, then ask the LLM to answer.

F. RAG Pipeline
   Query → Embed → Retrieve top-k chunks → Build augmented prompt → Generate answer

3. CODE IMPLEMENTATION
----------------------
A minimal RAG system with a tiny document store and cosine similarity retrieval.
"""

import math
import random
from typing import List, Tuple, Dict


# ---------------------------------------------------------------------------
# Embeddings and similarity
# ---------------------------------------------------------------------------
def cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def random_embedding(text: str, dim: int = 8, seed_offset: int = 0) -> List[float]:
    """
    Create a deterministic pseudo-embedding for a string.
    In production this would call an embedding model like text-embedding-ada-002.
    """
    seed = sum(ord(c) for c in text) + seed_offset
    rng = random.Random(seed)
    return [rng.uniform(-1, 1) for _ in range(dim)]


# ---------------------------------------------------------------------------
# Simple vector store
# ---------------------------------------------------------------------------
class VectorStore:
    def __init__(self, dim: int = 8):
        self.dim = dim
        self.documents: List[Dict] = []

    def add_document(self, text: str, metadata: Dict = None):
        embedding = random_embedding(text, self.dim)
        self.documents.append({
            "text": text,
            "embedding": embedding,
            "metadata": metadata or {},
        })

    def search(self, query: str, top_k: int = 2) -> List[Tuple[float, str]]:
        query_embedding = random_embedding(query, self.dim)
        scored = []
        for doc in self.documents:
            sim = cosine_similarity(query_embedding, doc["embedding"])
            scored.append((sim, doc["text"]))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:top_k]


# ---------------------------------------------------------------------------
# Chunking utility
# ---------------------------------------------------------------------------
def chunk_text(text: str, chunk_size: int = 20, overlap: int = 5) -> List[str]:
    """Split text into overlapping chunks by words."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        chunk = " ".join(words[start:start + chunk_size])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


# ---------------------------------------------------------------------------
# RAG pipeline
# ---------------------------------------------------------------------------
def build_rag_prompt(query: str, retrieved_chunks: List[Tuple[float, str]]) -> str:
    prompt = "Use the following context to answer the question.\n\n"
    for i, (score, chunk) in enumerate(retrieved_chunks, 1):
        prompt += f"Context {i}:\n{chunk}\n\n"
    prompt += f"Question: {query}\nAnswer:"
    return prompt


def mock_llm_answer(prompt: str) -> str:
    """Simulate LLM answer. In production, call an LLM API."""
    # Simple heuristic demo: return first chunk's first few words
    lines = prompt.split("\n")
    for line in lines:
        if line.startswith("Context 1:"):
            return f"Based on the retrieved context: {line.replace('Context 1:', '').strip()[:60]}..."
    return "No relevant context found."


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
def demo_rag():
    corpus_text = (
        "The Eiffel Tower is a wrought-iron lattice tower in Paris, France. "
        "It was completed in 1889 and stands 330 metres tall. "
        "The tower was designed by Gustave Eiffel. "
        "It is one of the most recognisable landmarks in the world. "
        "Visitors can climb stairs or take elevators to observation decks. "
        "The Great Wall of China is a series of fortifications across northern China. "
        "It was built across several dynasties for defence purposes. "
        "The wall stretches over 21,000 kilometres. "
        "Today it is a major tourist attraction and UNESCO World Heritage site."
    )

    chunks = chunk_text(corpus_text, chunk_size=18, overlap=4)
    store = VectorStore(dim=16)
    for chunk in chunks:
        store.add_document(chunk)

    query = "Who designed the Eiffel Tower?"
    top_chunks = store.search(query, top_k=2)

    print("RAG Pipeline Demo")
    print(f"Query: {query}")
    print("\nRetrieved chunks:")
    for score, chunk in top_chunks:
        print(f"  [score {score:.4f}] {chunk[:80]}...")

    prompt = build_rag_prompt(query, top_chunks)
    print("\nAugmented prompt (excerpt):")
    print(prompt[:300] + "...")

    answer = mock_llm_answer(prompt)
    print(f"\nGenerated answer:\n  {answer}")


def demo_chunking():
    text = "The quick brown fox jumps over the lazy dog many times in the forest."
    chunks = chunk_text(text, chunk_size=6, overlap=2)

    print("\nText Chunking")
    print(f"Original: {text}")
    for i, chunk in enumerate(chunks, 1):
        print(f"  Chunk {i}: {chunk}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_rag()
    demo_chunking()
