"""
TOKENISATION
============

1. WHAT IS TOKENISATION?
-------------------------
Tokenisation is the process of breaking down text into smaller units called
tokens. These tokens are the basic building blocks that models process.

Examples:
- Word-level: "Hello world" → ["Hello", "world"]
- Character-level: "Hello" → ["H", "e", "l", "l", "o"]
- Subword-level: "unhappiness" → ["un", "happiness"] or ["un", "happy", "ness"]

In AI Engineering:
- The first step in any NLP pipeline.
- Choice of tokeniser affects vocabulary size, model size, and out-of-vocabulary handling.
- Subword tokenisation (BPE, WordPiece, SentencePiece) balances vocabulary size
  and coverage.

2. CORE CONCEPTS
----------------
A. Word Tokenisation
   - Splits on whitespace and punctuation.
   - Simple but large vocabulary and problems with unseen words.

B. Character Tokenisation
   - Very small vocabulary (letters + symbols).
   - Results in very long sequences and weak semantic units.

C. Subword Tokenisation
   - Compromise: common words stay whole; rare words split into meaningful pieces.
   - Example: "playing" → ["play", "ing"]

D. Byte Pair Encoding (BPE)
   - Starts with characters and iteratively merges the most frequent pairs.
   - Used by GPT-2 and RoBERTa.

E. WordPiece
   - Similar to BPE but merges based on likelihood improvement.
   - Used by BERT.

F. SentencePiece
   - Language-agnostic; works directly on raw text including spaces.
   - Used by T5, Llama.

3. CODE IMPLEMENTATION
----------------------
Manual implementations of word, character, whitespace, and basic BPE tokenisation.
"""

import re
from collections import Counter
from typing import List, Dict, Tuple


# ---------------------------------------------------------------------------
# A. Word tokenisation
# ---------------------------------------------------------------------------
def word_tokenise(text: str) -> List[str]:
    """Simple word tokenisation using regex to split on non-alphanumeric characters."""
    return re.findall(r"[a-zA-Z0-9']+", text)


def demo_word_tokenisation():
    text = "Hello, world! This is tokenisation example #1."
    tokens = word_tokenise(text)
    print("Word Tokenisation")
    print(f"  Input:  {text}")
    print(f"  Tokens: {tokens}")


# ---------------------------------------------------------------------------
# B. Character tokenisation
# ---------------------------------------------------------------------------
def character_tokenise(text: str) -> List[str]:
    """Split text into individual characters."""
    return list(text)


def demo_character_tokenisation():
    text = "Hello"
    tokens = character_tokenise(text)
    print("\nCharacter Tokenisation")
    print(f"  Input:  {text}")
    print(f"  Tokens: {tokens}")


# ---------------------------------------------------------------------------
# C. Whitespace tokenisation
# ---------------------------------------------------------------------------
def whitespace_tokenise(text: str) -> List[str]:
    """Split on whitespace; keeps punctuation attached."""
    return text.split()


def demo_whitespace_tokenisation():
    text = "Hello, world! How are you?"
    tokens = whitespace_tokenise(text)
    print("\nWhitespace Tokenisation")
    print(f"  Input:  {text}")
    print(f"  Tokens: {tokens}")


# ---------------------------------------------------------------------------
# D. Simple Byte Pair Encoding (BPE)
# ---------------------------------------------------------------------------
def get_initial_vocab(corpus: List[str]) -> Dict[str, int]:
    """Build initial character-level token frequencies."""
    token_counts = Counter()
    for word in corpus:
        # Add end-of-word symbol
        token_counts[" ".join(list(word)) + " </w>"] += 1
    return dict(token_counts)


def get_stats(vocab: Dict[str, int]) -> Dict[Tuple[str, str], int]:
    """Count frequency of adjacent symbol pairs."""
    pairs = Counter()
    for word, freq in vocab.items():
        symbols = word.split()
        for i in range(len(symbols) - 1):
            pairs[(symbols[i], symbols[i + 1])] += freq
    return dict(pairs)


def merge_vocab(pair: Tuple[str, str], vocab: Dict[str, int]) -> Dict[str, int]:
    """Merge all occurrences of the most frequent pair."""
    new_vocab = {}
    bigram = re.escape(" ".join(pair))
    pattern = re.compile(r"(?<!\S)" + bigram + r"(?!\S)")
    for word in vocab:
        new_word = pattern.sub("".join(pair), word)
        new_vocab[new_word] = vocab[word]
    return new_vocab


def bpe_learn(corpus: List[str], num_merges: int) -> List[Tuple[str, str]]:
    """Run BPE training and return the list of merge operations."""
    vocab = get_initial_vocab(corpus)
    merges = []
    for _ in range(num_merges):
        pairs = get_stats(vocab)
        if not pairs:
            break
        best = max(pairs, key=pairs.get)
        vocab = merge_vocab(best, vocab)
        merges.append(best)
    return merges


def bpe_tokenise(word: str, merges: List[Tuple[str, str]]) -> List[str]:
    """Apply learned BPE merges to a single word."""
    symbols = list(word) + ["</w>"]
    for pair in merges:
        i = 0
        while i < len(symbols) - 1:
            if symbols[i] == pair[0] and symbols[i + 1] == pair[1]:
                symbols = symbols[:i] + [symbols[i] + symbols[i + 1]] + symbols[i + 2:]
            else:
                i += 1
    # Remove end-of-word marker for display and drop empty fragments
    return [s.replace("</w>", "") for s in symbols if s.replace("</w>", "")]


def demo_bpe():
    corpus = ["low", "lowest", "lower", "new", "newer", "widest"]
    num_merges = 5
    merges = bpe_learn(corpus, num_merges)

    print("\nByte Pair Encoding (BPE)")
    print(f"  Corpus: {corpus}")
    print(f"  Learned merges: {merges}")

    test_words = ["lowest", "newer", "lowering"]
    for word in test_words:
        tokens = bpe_tokenise(word, merges)
        print(f"  '{word}' → {tokens}")


# ---------------------------------------------------------------------------
# E. Vocabulary size comparison
# ---------------------------------------------------------------------------
def demo_vocab_size():
    text = "The quick brown fox jumps over the lazy dog. The dog was not quick."
    words = word_tokenise(text.lower())
    chars = character_tokenise(text)

    print("\nVocabulary Size Comparison")
    print(f"  Text: '{text}'")
    print(f"  Unique words: {len(set(words))}")
    print(f"  Unique characters: {len(set(chars))}")
    print("  Subword methods aim for a balance between these two extremes.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_word_tokenisation()
    demo_character_tokenisation()
    demo_whitespace_tokenisation()
    demo_bpe()
    demo_vocab_size()
