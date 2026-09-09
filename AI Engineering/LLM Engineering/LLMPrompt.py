"""
LLM PROMPT
==========

1. WHAT IS AN LLM PROMPT?
--------------------------
A prompt is the input text given to a Large Language Model (LLM) to elicit a
desired response. It can be as simple as a question or as structured as a
system instruction plus conversation history.

Prompts are the primary interface for interacting with models like GPT-4, Claude,
Gemini, and open-source LLMs.

In AI Engineering:
- Prompt design directly affects output quality, cost, and latency.
- Structured prompts are used for chatbots, agents, RAG, and function calling.
- Prompt templates are stored, versioned, and evaluated in production systems.

2. CORE CONCEPTS
----------------
A. Prompt Components
   - System message: sets the model's role, tone, and constraints.
   - User message: the actual request or question.
   - Assistant message: previous model responses (conversation history).

B. Roles
   Different formats are used by different APIs:
   - OpenAI chat format: system / user / assistant
   - Anthropic format: system prompt + messages
   - Raw completion: a single text string

C. Prompt Context
   - The model can only see what is included in the prompt.
   - Longer prompts cost more and use more context window.
   - Relevant context must be retrieved and injected (RAG).

D. Temperature and Other Parameters
   - Temperature: controls randomness (0 = deterministic, 1+ = more creative).
   - max_tokens: limits response length.
   - top_p, top_k, frequency_penalty, presence_penalty: control sampling.

E. Prompt Engineering vs Prompting
   - Prompt engineering: designing prompts to get better outputs.
   - Prompting: the act of sending a prompt to the model.

3. CODE IMPLEMENTATION
----------------------
Build prompt objects, render them into API-compatible strings, and simulate model calls.
"""

from typing import List, Dict, Optional


# ---------------------------------------------------------------------------
# Prompt message structure
# ---------------------------------------------------------------------------
class Prompt:
    def __init__(self, system: Optional[str] = None):
        self.messages: List[Dict[str, str]] = []
        if system:
            self.messages.append({"role": "system", "content": system})

    def add_user(self, content: str) -> "Prompt":
        self.messages.append({"role": "user", "content": content})
        return self

    def add_assistant(self, content: str) -> "Prompt":
        self.messages.append({"role": "assistant", "content": content})
        return self

    def to_openai_format(self) -> List[Dict[str, str]]:
        return self.messages

    def to_raw_string(self) -> str:
        """Render prompt as a single text block."""
        parts = []
        for msg in self.messages:
            if msg["role"] == "system":
                parts.append(f"System: {msg['content']}")
            elif msg["role"] == "user":
                parts.append(f"User: {msg['content']}")
            else:
                parts.append(f"Assistant: {msg['content']}")
        return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Mock LLM call
# ---------------------------------------------------------------------------
def mock_llm_call(prompt: Prompt, temperature: float = 0.7) -> str:
    """
    Simulate an LLM response for demonstration purposes.
    In production, this would call the OpenAI/Anthropic/local API.
    """
    last_user = ""
    for msg in reversed(prompt.messages):
        if msg["role"] == "user":
            last_user = msg["content"]
            break

    if "summarise" in last_user.lower():
        return "This is a concise summary of the provided text."
    if "translate" in last_user.lower():
        return "Ceci est une traduction."
    if "code" in last_user.lower():
        return "```python\nprint('Hello, world!')\n```"
    return f"Response to: '{last_user}'"


# ---------------------------------------------------------------------------
# Demo: Basic prompt
# ---------------------------------------------------------------------------
def demo_basic_prompt():
    prompt = Prompt(system="You are a helpful AI assistant.")
    prompt.add_user("What are the benefits of prompt engineering?")

    print("Basic LLM Prompt")
    print("OpenAI format:")
    print(f"  {prompt.to_openai_format()}")
    print("\nRaw string format:")
    print(prompt.to_raw_string())
    print(f"\nMock LLM response:\n  {mock_llm_call(prompt)}")


# ---------------------------------------------------------------------------
# Demo: Conversation history
# ---------------------------------------------------------------------------
def demo_conversation_history():
    prompt = Prompt(system="You are a helpful coding assistant.")
    prompt.add_user("Write a Python function to reverse a string.")
    prompt.add_assistant("```python\ndef reverse(s):\n    return s[::-1]\n```")
    prompt.add_user("Now make it handle unicode safely.")

    print("\nConversation History Prompt")
    print(prompt.to_raw_string())
    print(f"\nMock LLM response:\n  {mock_llm_call(prompt)}")


# ---------------------------------------------------------------------------
# Demo: Parameters effect
# ---------------------------------------------------------------------------
def demo_parameters():
    print("\nLLM Generation Parameters")
    params = {
        "temperature": "0.0 = deterministic, 1.0 = creative",
        "max_tokens": "maximum output length",
        "top_p": "nucleus sampling cutoff",
        "frequency_penalty": "discourage repetition",
        "presence_penalty": "encourage new topics",
    }
    for name, desc in params.items():
        print(f"  {name:<20}: {desc}")


# ---------------------------------------------------------------------------
# Demo: Prompt template with variables
# ---------------------------------------------------------------------------
def render_template(template: str, **kwargs) -> str:
    """Simple prompt template rendering."""
    return template.format(**kwargs)


def demo_prompt_template():
    template = """You are an expert in {domain}. Explain {topic} to a {audience}."""
    prompt_text = render_template(
        template, domain="machine learning", topic="neural networks", audience="beginner"
    )

    print("\nPrompt Template")
    print(f"  Template: {template}")
    print(f"  Rendered: {prompt_text}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_basic_prompt()
    demo_conversation_history()
    demo_parameters()
    demo_prompt_template()
