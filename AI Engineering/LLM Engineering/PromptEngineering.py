"""
PROMPT ENGINEERING
================

1. WHAT IS PROMPT ENGINEERING?
------------------------------
Prompt engineering is the practice of designing and refining prompts to get better,
more reliable outputs from LLMs. It involves choosing the right instructions,
examples, formats, and constraints.

Good prompt engineering can dramatically improve model performance without any
fine-tuning.

In AI Engineering:
- Used to align LLM outputs with business requirements.
- Reduces hallucinations and improves consistency.
- Key skill for building production AI applications.

2. CORE TECHNIQUES
------------------
A. Zero-Shot Prompting
   Give the model a task without examples.
   Example: "Classify this review as positive or negative: 'Great product!'"

B. Few-Shot Prompting
   Provide a few input-output examples before the actual task.
   Helps the model understand the desired pattern.

C. Chain-of-Thought (CoT)
   Ask the model to explain its reasoning step by step.
   Especially useful for math, logic, and multi-step tasks.

D. Role Prompting
   Assign a specific role to the model.
   Example: "You are an expert Python developer."

E. Output Formatting
   Request specific output formats: JSON, Markdown tables, bullet lists, code blocks.

F. Constraints and Guardrails
   Add constraints: "Answer in one sentence", "Only use information from the context".

G. Retrieval-Augmented Generation (RAG)
   Inject retrieved context into the prompt to ground answers.

3. CODE IMPLEMENTATION
----------------------
Demonstrate each technique with prompt builders and a mock LLM.
"""

from typing import List, Dict, Optional


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------
class Prompt:
    def __init__(self, system: Optional[str] = None):
        self.messages: List[Dict[str, str]] = []
        if system:
            self.messages.append({"role": "system", "content": system})

    def add_user(self, content: str) -> "Prompt":
        self.messages.append({"role": "user", "content": content})
        return self

    def to_openai_format(self) -> List[Dict[str, str]]:
        return self.messages

    def to_raw_string(self) -> str:
        parts = []
        for msg in self.messages:
            if msg["role"] == "system":
                parts.append(f"System: {msg['content']}")
            elif msg["role"] == "user":
                parts.append(f"User: {msg['content']}")
            else:
                parts.append(f"Assistant: {msg['content']}")
        return "\n\n".join(parts)


def mock_llm_call(prompt: Prompt) -> str:
    """Simulate an LLM for demonstration."""
    last_user = ""
    for msg in reversed(prompt.messages):
        if msg["role"] == "user":
            last_user = msg["content"]
            break

    if "classify" in last_user.lower():
        return "positive"
    if "steps" in last_user.lower() or "step by step" in last_user.lower():
        return "Step 1: Identify variables. Step 2: Apply formula. Step 3: Compute result = 4."
    if "json" in last_user.lower():
        return '{"name": "Alice", "age": 30}'
    return "Understood."


# ---------------------------------------------------------------------------
# A. Zero-shot prompting
# ---------------------------------------------------------------------------
def demo_zero_shot():
    prompt = Prompt().add_user("Classify this review as positive or negative: 'The movie was fantastic!'")
    print("Zero-Shot Prompting")
    print(prompt.to_raw_string())
    print(f"  Mock response: {mock_llm_call(prompt)}")


# ---------------------------------------------------------------------------
# B. Few-shot prompting
# ---------------------------------------------------------------------------
def demo_few_shot():
    examples = """Classify the sentiment:
Review: 'I love this phone.' → positive
Review: 'The service was terrible.' → negative
Review: 'Best experience ever.' → positive
Review: 'It broke after one day.' →"""
    prompt = Prompt().add_user(examples)
    print("\nFew-Shot Prompting")
    print(prompt.to_raw_string())
    print(f"  Mock response: {mock_llm_call(prompt)}")


# ---------------------------------------------------------------------------
# C. Chain-of-thought
# ---------------------------------------------------------------------------
def demo_chain_of_thought():
    question = "A train travels 60 km in 30 minutes. How far will it travel in 2 hours? Explain your reasoning step by step."
    prompt = Prompt().add_user(question)
    print("\nChain-of-Thought Prompting")
    print(prompt.to_raw_string())
    print(f"  Mock response: {mock_llm_call(prompt)}")


# ---------------------------------------------------------------------------
# D. Role prompting
# ---------------------------------------------------------------------------
def demo_role_prompting():
    prompt = Prompt(system="You are an expert cybersecurity analyst.").add_user(
        "Explain what a SQL injection attack is."
    )
    print("\nRole Prompting")
    print(prompt.to_raw_string())
    print(f"  Mock response: {mock_llm_call(prompt)}")


# ---------------------------------------------------------------------------
# E. Output formatting
# ---------------------------------------------------------------------------
def demo_output_formatting():
    prompt = Prompt().add_user(
        "Extract the name and age from: 'Alice is 30 years old.' Return JSON."
    )
    print("\nOutput Formatting")
    print(prompt.to_raw_string())
    print(f"  Mock response: {mock_llm_call(prompt)}")


# ---------------------------------------------------------------------------
# F. Constraints
# ---------------------------------------------------------------------------
def demo_constraints():
    prompt = Prompt().add_user(
        "Summarise the benefits of exercise in exactly one sentence."
    )
    print("\nConstraints / Guardrails")
    print(prompt.to_raw_string())
    print(f"  Mock response: Regular exercise improves physical and mental health.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_zero_shot()
    demo_few_shot()
    demo_chain_of_thought()
    demo_role_prompting()
    demo_output_formatting()
    demo_constraints()
