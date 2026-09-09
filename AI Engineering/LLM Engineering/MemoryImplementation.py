"""
MEMORY IMPLEMENTATION
=====================

1. WHAT IS MEMORY IN LLM SYSTEMS?
---------------------------------
Memory allows an LLM application to retain and recall information across multiple
interactions. Since LLMs are stateless (each request is independent), memory
must be managed externally by the application.

In AI Engineering:
- Chatbots need conversation history.
- Agents need to remember past actions and observations.
- Long-term memory enables personalisation and knowledge accumulation.

2. CORE CONCEPTS
----------------
A. Short-Term Memory (Conversation Buffer)
   - Stores recent messages in the current conversation.
   - Injected into the prompt as context.
   - Limited by the model's context window.

B. Long-Term Memory
   - Persists information across sessions.
   - Implemented using databases, vector stores, or knowledge graphs.

C. Types of Memory
   - Buffer memory: raw list of messages.
   - Window memory: only keep last k messages.
   - Summary memory: summarise old conversation to save tokens.
   - Vector memory: retrieve relevant past messages via embeddings.
   - Entity memory: remember facts about entities mentioned.

D. Context Window Limits
   Memory must be trimmed, summarised, or retrieved selectively to fit within
the model's context window.

E. Use Cases
   - Personalised assistants.
   - Multi-turn customer support.
   - Long-running agent workflows.

3. CODE IMPLEMENTATION
----------------------
Implement buffer memory, window memory, summary memory, and vector retrieval memory.
"""

import math
import random
from typing import List, Dict, Tuple


# ---------------------------------------------------------------------------
# A. Buffer memory
# ---------------------------------------------------------------------------
class BufferMemory:
    def __init__(self):
        self.messages: List[Dict[str, str]] = []

    def add(self, role: str, content: str):
        self.messages.append({"role": role, "content": content})

    def get(self) -> List[Dict[str, str]]:
        return self.messages

    def clear(self):
        self.messages = []


# ---------------------------------------------------------------------------
# B. Window memory
# ---------------------------------------------------------------------------
class WindowMemory:
    def __init__(self, k: int = 3):
        self.k = k
        self.messages: List[Dict[str, str]] = []

    def add(self, role: str, content: str):
        self.messages.append({"role": role, "content": content})

    def get(self) -> List[Dict[str, str]]:
        return self.messages[-self.k:]


# ---------------------------------------------------------------------------
# C. Summary memory
# ---------------------------------------------------------------------------
class SummaryMemory:
    def __init__(self):
        self.summary = ""
        self.recent_messages: List[Dict[str, str]] = []

    def add(self, role: str, content: str):
        self.recent_messages.append({"role": role, "content": content})
        if len(self.recent_messages) >= 3:
            self._summarise()

    def _summarise(self):
        # Simple rule-based summarisation for demo
        texts = [f"{m['role']}: {m['content']}" for m in self.recent_messages]
        self.summary += f"Summary of turn: {'; '.join(texts)}. "
        self.recent_messages = []

    def get(self) -> List[Dict[str, str]]:
        result = [{"role": "system", "content": f"Previous conversation summary: {self.summary}"}]
        result.extend(self.recent_messages)
        return result


# ---------------------------------------------------------------------------
# D. Vector memory (retrieve relevant past messages)
# ---------------------------------------------------------------------------
def random_embedding(text: str, dim: int = 8) -> List[float]:
    seed = sum(ord(c) for c in text)
    rng = random.Random(seed)
    return [rng.uniform(-1, 1) for _ in range(dim)]


def cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class VectorMemory:
    def __init__(self, dim: int = 8, top_k: int = 2):
        self.dim = dim
        self.top_k = top_k
        self.memories: List[Tuple[str, List[float]]] = []

    def add(self, content: str):
        self.memories.append((content, random_embedding(content, self.dim)))

    def retrieve(self, query: str) -> List[str]:
        query_vec = random_embedding(query, self.dim)
        scored = [(cosine_similarity(query_vec, vec), content) for content, vec in self.memories]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [content for _, content in scored[:self.top_k]]


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------
def demo_buffer_memory():
    memory = BufferMemory()
    memory.add("user", "Hi, my name is Alice.")
    memory.add("assistant", "Hello Alice! How can I help you?")
    memory.add("user", "What's the weather like?")

    print("Buffer Memory")
    for msg in memory.get():
        print(f"  {msg['role']}: {msg['content']}")


def demo_window_memory():
    memory = WindowMemory(k=2)
    memory.add("user", "Hi, my name is Alice.")
    memory.add("assistant", "Hello Alice!")
    memory.add("user", "I like Python.")
    memory.add("assistant", "Great choice! Python is versatile.")
    memory.add("user", "Suggest a project.")

    print("\nWindow Memory (last 2 messages)")
    for msg in memory.get():
        print(f"  {msg['role']}: {msg['content']}")


def demo_summary_memory():
    memory = SummaryMemory()
    memory.add("user", "My name is Alice.")
    memory.add("assistant", "Nice to meet you, Alice.")
    memory.add("user", "I work as a data scientist.")
    memory.add("assistant", "That sounds interesting.")
    memory.add("user", "What tools should I learn?")

    print("\nSummary Memory")
    for msg in memory.get():
        print(f"  {msg['role']}: {msg['content']}")


def demo_vector_memory():
    memory = VectorMemory(dim=16, top_k=2)
    facts = [
        "Alice is a data scientist based in Berlin.",
        "Alice enjoys hiking on weekends.",
        "Alice's favourite programming language is Python.",
        "The company policy allows remote work on Fridays.",
    ]
    for fact in facts:
        memory.add(fact)

    query = "What does Alice do for a living?"
    retrieved = memory.retrieve(query)

    print("\nVector Memory Retrieval")
    print(f"  Query: {query}")
    print("  Retrieved facts:")
    for fact in retrieved:
        print(f"    - {fact}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_buffer_memory()
    demo_window_memory()
    demo_summary_memory()
    demo_vector_memory()
