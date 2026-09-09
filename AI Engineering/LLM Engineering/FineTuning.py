"""
FINE-TUNING
============

1. WHAT IS FINE-TUNING?
-------------------------
Fine-tuning is the process of taking a pre-trained model and continuing training
on a smaller, task-specific dataset. It adapts the model to a particular domain,
style, or output format while leveraging general knowledge learned during
pre-training.

In AI Engineering:
- Adapts base models to specific tasks (classification, summarisation, chat, code).
- Can improve accuracy and reliability on domain data.
- Techniques like LoRA make fine-tuning feasible on consumer hardware.

2. CORE CONCEPTS
----------------
A. Pre-training
   Train a large model on vast, general data to learn language, facts, and patterns.

B. Fine-tuning
   Continue training on labelled examples for a specific task.
   Example: pre-trained BERT → fine-tuned sentiment classifier.

C. Transfer Learning
   Reuse representations learned during pre-training for a new task.

D. Supervised Fine-Tuning (SFT)
   Train on input-output pairs, e.g., prompt → expected response.
   Common for instruction-tuned models like ChatGPT and Alpaca.

E. Parameter-Efficient Fine-Tuning (PEFT)
   Only update a small subset of parameters to save compute and memory.
   - LoRA (Low-Rank Adaptation): injects trainable low-rank matrices.
   - Prompt tuning: optimise soft prompt embeddings.
   - Prefix tuning: add trainable vectors to each layer.

F. Catastrophic Forgetting
   Fine-tuning too aggressively can make the model forget general knowledge.
   Mitigations: small learning rates, replay data, LoRA.

G. Instruction Tuning
   Fine-tune on diverse instruction-following examples so the model responds to
   natural-language commands.

3. CODE IMPLEMENTATION
----------------------
Demonstrate fine-tuning concepts with a tiny linear model and LoRA-style updates.
"""

import math
import random
from typing import List, Tuple


# ---------------------------------------------------------------------------
# A. Simple pre-trained model (linear regression as stand-in)
# ---------------------------------------------------------------------------
class TinyModel:
    def __init__(self, dim: int):
        random.seed(42)
        self.weights = [random.uniform(-0.5, 0.5) for _ in range(dim)]
        self.bias = random.uniform(-0.5, 0.5)

    def predict(self, x: List[float]) -> float:
        return sum(w * xi for w, xi in zip(self.weights, x)) + self.bias

    def mean_squared_error(self, data: List[Tuple[List[float], float]]) -> float:
        return sum((self.predict(x) - y) ** 2 for x, y in data) / len(data)


# ---------------------------------------------------------------------------
# B. Full fine-tuning
# ---------------------------------------------------------------------------
def full_fine_tune(model: TinyModel, data: List[Tuple[List[float], float]], lr: float, epochs: int):
    """Update all parameters (weights and bias)."""
    for _ in range(epochs):
        for x, y in data:
            pred = model.predict(x)
            error = pred - y
            for i in range(len(model.weights)):
                model.weights[i] -= lr * error * x[i]
            model.bias -= lr * error


# ---------------------------------------------------------------------------
# C. LoRA-style fine-tuning
# ---------------------------------------------------------------------------
class LoRAAdapter:
    """
    Low-Rank Adaptation: instead of updating the full weight vector w,
    we add a low-rank update B * A where A and B are small matrices.
    For this 1D demo we use scalar low-rank decomposition:
        new_weight[i] = base_weight[i] + b[i] * a[i]
    Only a and b are trained; base weights stay frozen.
    """
    def __init__(self, base_weights: List[float], rank: int = 1):
        self.base_weights = base_weights[:]
        self.rank = rank
        random.seed(123)
        self.a = [random.uniform(-0.1, 0.1) for _ in base_weights]
        self.b = [random.uniform(-0.1, 0.1) for _ in base_weights]

    def effective_weights(self) -> List[float]:
        return [w + self.a[i] * self.b[i] for i, w in enumerate(self.base_weights)]


def lora_fine_tune(adapter: LoRAAdapter, bias: float, data: List[Tuple[List[float], float]], lr: float, epochs: int):
    """Train only LoRA parameters a and b, keeping base weights and bias frozen."""
    for _ in range(epochs):
        for x, y in data:
            weights = adapter.effective_weights()
            pred = sum(w * xi for w, xi in zip(weights, x)) + bias
            error = pred - y
            for i in range(len(adapter.a)):
                # Gradients w.r.t a[i] and b[i]
                grad_a = error * adapter.b[i] * x[i]
                grad_b = error * adapter.a[i] * x[i]
                adapter.a[i] -= lr * grad_a
                adapter.b[i] -= lr * grad_b


# ---------------------------------------------------------------------------
# Demo: Full fine-tuning
# ---------------------------------------------------------------------------
def demo_full_finetuning():
    dim = 4
    model = TinyModel(dim)

    # Task-specific data
    data = [
        ([1.0, 0.0, 0.0, 0.0], 5.0),
        ([0.0, 1.0, 0.0, 0.0], 3.0),
        ([0.0, 0.0, 1.0, 0.0], -2.0),
        ([0.0, 0.0, 0.0, 1.0], 1.0),
    ]

    print("Full Fine-Tuning Demo")
    print(f"  Loss before fine-tuning: {model.mean_squared_error(data):.4f}")
    full_fine_tune(model, data, lr=0.05, epochs=200)
    print(f"  Loss after full fine-tuning: {model.mean_squared_error(data):.4f}")
    print(f"  Updated weights: {[round(w, 3) for w in model.weights]}")
    print(f"  Updated bias: {model.bias:.3f}")


# ---------------------------------------------------------------------------
# Demo: LoRA fine-tuning
# ---------------------------------------------------------------------------
def demo_lora():
    dim = 4
    base_model = TinyModel(dim)
    original_weights = base_model.weights[:]
    adapter = LoRAAdapter(base_model.weights, rank=1)

    data = [
        ([1.0, 0.0, 0.0, 0.0], 5.0),
        ([0.0, 1.0, 0.0, 0.0], 3.0),
        ([0.0, 0.0, 1.0, 0.0], -2.0),
        ([0.0, 0.0, 0.0, 1.0], 1.0),
    ]

    # Use effective weights for loss before training
    class LoRAModel:
        def __init__(self, adapter, bias):
            self.adapter = adapter
            self.bias = bias
        def predict(self, x):
            weights = self.adapter.effective_weights()
            return sum(w * xi for w, xi in zip(weights, x)) + self.bias
        def mse(self, data):
            return sum((self.predict(x) - y) ** 2 for x, y in data) / len(data)

    lora_model = LoRAModel(adapter, base_model.bias)

    print("\nLoRA Fine-Tuning Demo")
    print(f"  Loss before LoRA: {lora_model.mse(data):.4f}")
    lora_fine_tune(adapter, base_model.bias, data, lr=0.05, epochs=300)
    print(f"  Loss after LoRA: {lora_model.mse(data):.4f}")
    print(f"  Base weights unchanged: {[round(w, 3) for w in base_model.weights]}")
    print(f"  Original weights match base: {base_model.weights == original_weights}")
    print(f"  Effective weights after LoRA: {[round(w, 3) for w in adapter.effective_weights()]}")
    print(f"  Only {len(adapter.a) + len(adapter.b)} LoRA parameters trained instead of {dim + 1} full parameters.")


# ---------------------------------------------------------------------------
# Demo: Instruction tuning concept
# ---------------------------------------------------------------------------
def demo_instruction_tuning():
    print("\nInstruction Tuning Concept")
    examples = [
        ("Instruction: Summarise the following text.\nInput: The cat sat on the mat.\nOutput: A cat sat on a mat."),
        ("Instruction: Translate to French.\nInput: Hello\nOutput: Bonjour"),
        ("Instruction: Classify sentiment.\nInput: I love this!\nOutput: positive"),
    ]
    print("  Training examples format:")
    for ex in examples:
        print(f"    {ex[:60]}...")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_full_finetuning()
    demo_lora()
    demo_instruction_tuning()
