"""
TOKENS
======

1. WHAT ARE TOKENS?
-------------------
Tokens are the discrete units of text that a model processes. After tokenisation,
each token is mapped to an integer ID using a vocabulary. Models do not see raw
text; they see sequences of token IDs.

Examples:
- "hello" → token 215
- "world" → token 982
- "[UNK]" → token 0   (unknown token)
- "[PAD]" → token 1   (padding)
- "[CLS]" → token 2   (classification start in BERT)
- "[SEP]" → token 3   (separator)

In AI Engineering:
- Token IDs are the actual input to embedding layers.
- Special tokens guide model behaviour (classification, separation, padding).
- Vocabulary size directly impacts model memory and computation.

2. CORE CONCEPTS
----------------
A. Vocabulary
   A mapping from tokens to unique integer IDs and back.

B. Special Tokens
   - [PAD]: makes all sequences in a batch the same length.
   - [UNK]: represents out-of-vocabulary words.
   - [CLS]: used by BERT for classification tasks.
   - [SEP]: separates sentence pairs in BERT.
   - [BOS]/[EOS]: beginning/end of sequence in GPT and translation models.

C. Token IDs
   Integer representations of tokens fed into the model.

D. Encoding and Decoding
   - Encoding: text → tokens → IDs.
   - Decoding: IDs → tokens → text.

E. Out-of-Vocabulary (OOV)
   When a token is not in the vocabulary, it is replaced with [UNK] or split into
   known subwords. Subword tokenisers drastically reduce OOV issues.

3. CODE IMPLEMENTATION
----------------------
Build a simple vocabulary, encode/decode text, and handle special tokens.
"""

from typing import List, Dict


# ---------------------------------------------------------------------------
# Simple tokenizer + vocabulary
# ---------------------------------------------------------------------------
def simple_tokenise(text: str) -> List[str]:
    """Basic whitespace tokenisation with punctuation splitting."""
    text = text.replace(".", " .").replace(",", " ,").replace("?", " ?").replace("!", " !")
    return text.lower().split()


class SimpleVocabulary:
    def __init__(self, texts: List[str], special_tokens: List[str] = None):
        self.special_tokens = special_tokens or ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}

        # Add special tokens first
        for token in self.special_tokens:
            self._add_token(token)

        # Add tokens from corpus
        for text in texts:
            for token in simple_tokenise(text):
                self._add_token(token)

    def _add_token(self, token: str):
        if token not in self.token_to_id:
            idx = len(self.token_to_id)
            self.token_to_id[token] = idx
            self.id_to_token[idx] = token

    def encode(self, text: str, add_cls: bool = False, add_sep: bool = False) -> List[int]:
        """Encode text into token IDs."""
        tokens = simple_tokenise(text)
        ids = []
        if add_cls:
            ids.append(self.token_to_id["[CLS]"])
        for token in tokens:
            ids.append(self.token_to_id.get(token, self.token_to_id["[UNK]"]))
        if add_sep:
            ids.append(self.token_to_id["[SEP]"])
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        """Decode token IDs back into text."""
        tokens = [self.id_to_token.get(i, "[UNK]") for i in ids]
        if skip_special:
            tokens = [t for t in tokens if t not in self.special_tokens]
        return " ".join(tokens)

    def __len__(self):
        return len(self.token_to_id)


# ---------------------------------------------------------------------------
# Demo: Build vocabulary
# ---------------------------------------------------------------------------
def demo_vocabulary():
    texts = [
        "Hello world.",
        "Tokens are the building blocks of NLP.",
        "Neural networks process token IDs.",
    ]

    vocab = SimpleVocabulary(texts)
    print(f"Vocabulary size: {len(vocab)}")
    print(f"Sample token-to-id mappings:")
    for token in ["hello", "world", "tokens", "neural", "networks"]:
        print(f"  '{token}' → {vocab.token_to_id.get(token, '[UNK]')}")


# ---------------------------------------------------------------------------
# Demo: Encoding and decoding
# ---------------------------------------------------------------------------
def demo_encode_decode():
    texts = [
        "Hello world.",
        "Tokens are the building blocks of NLP.",
    ]
    vocab = SimpleVocabulary(texts)

    text = "Hello world!"
    ids = vocab.encode(text)
    decoded = vocab.decode(ids)

    print(f"\nEncode/Decode")
    print(f"  Text:   {text}")
    print(f"  IDs:    {ids}")
    print(f"  Tokens: {[vocab.id_to_token[i] for i in ids]}")
    print(f"  Decoded: {decoded}")


# ---------------------------------------------------------------------------
# Demo: Special tokens
# ---------------------------------------------------------------------------
def demo_special_tokens():
    texts = ["Hello world.", "Neural networks are powerful."]
    vocab = SimpleVocabulary(texts)

    text = "Hello world"
    ids = vocab.encode(text, add_cls=True, add_sep=True)

    print(f"\nSpecial Tokens")
    print(f"  Text: {text}")
    print(f"  IDs:  {ids}")
    print(f"  Tokens: {[vocab.id_to_token[i] for i in ids]}")
    print(f"  With special tokens kept: '{vocab.decode(ids, skip_special=False)}'")


# ---------------------------------------------------------------------------
# Demo: OOV handling
# ---------------------------------------------------------------------------
def demo_oov():
    texts = ["Hello world."]
    vocab = SimpleVocabulary(texts)

    text = "Hello universe"
    ids = vocab.encode(text)
    tokens = [vocab.id_to_token[i] for i in ids]

    print(f"\nOut-of-Vocabulary (OOV) Handling")
    print(f"  Text:   {text}")
    print(f"  Tokens: {tokens}")
    print(f"  Note: 'universe' is unknown, so it maps to [UNK]")


# ---------------------------------------------------------------------------
# Demo: Batching and padding
# ---------------------------------------------------------------------------
def pad_sequences(sequences: List[List[int]], pad_id: int) -> List[List[int]]:
    """Pad a list of token ID sequences to the same length."""
    max_len = max(len(seq) for seq in sequences)
    return [seq + [pad_id] * (max_len - len(seq)) for seq in sequences]


def demo_padding():
    texts = [
        "Hello world.",
        "Tokens are the building blocks of NLP.",
        "Yes.",
    ]
    vocab = SimpleVocabulary(texts)

    encoded = [vocab.encode(text, add_cls=True, add_sep=True) for text in texts]
    padded = pad_sequences(encoded, vocab.token_to_id["[PAD]"])

    print(f"\nPadding for Batching")
    for original, ids, pad in zip(texts, encoded, padded):
        print(f"  '{original}'")
        print(f"    Original IDs: {ids}")
        print(f"    Padded IDs:   {pad}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_vocabulary()
    demo_encode_decode()
    demo_special_tokens()
    demo_oov()
    demo_padding()
