"""
PYDANTIC
========

1. WHAT IS PYDANTIC?
--------------------
Pydantic is a Python library for data validation using Python type hints. It
guarantees that data conforms to expected shapes and types, making it essential
for APIs, configuration, and LLM output parsing.

In AI Engineering:
- Define request/response schemas for ML APIs (FastAPI uses Pydantic).
- Validate prompts, tool arguments, and configuration.
- Parse and constrain LLM-generated structured outputs.

2. CORE CONCEPTS
----------------
A. BaseModel
   Define data models as classes with typed fields.

B. Validation
   Pydantic automatically validates types, ranges, regex patterns, and custom rules.

C. Parsing
   Convert raw dictionaries/JSON into typed objects.

D. Serialization
   Convert models back to dictionaries or JSON.

E. Config and Constraints
   - Field: set defaults, descriptions, examples, aliases.
   - Config: extra fields, case sensitivity, frozen models.

F. LLM Output Parsing
   Pydantic is widely used to enforce JSON schemas from LLM outputs.

3. CODE IMPLEMENTATION
----------------------
Demonstrate Pydantic concepts. If Pydantic is not installed, a pure-Python
fallback shows equivalent validation logic.
"""

import json
import re
from typing import List, Optional


# ---------------------------------------------------------------------------
# Try to import Pydantic; fallback to simple manual validation if unavailable
# ---------------------------------------------------------------------------
try:
    from pydantic import BaseModel, Field, ValidationError
    PYDANTIC_AVAILABLE = True
except ImportError:
    PYDANTIC_AVAILABLE = False


# ---------------------------------------------------------------------------
# Pydantic version
# ---------------------------------------------------------------------------
if PYDANTIC_AVAILABLE:
    class ChatMessage(BaseModel):
        role: str = Field(..., pattern=r"^(system|user|assistant)$")
        content: str = Field(..., min_length=1, max_length=1000)

    class ChatCompletionRequest(BaseModel):
        model: str
        messages: List[ChatMessage]
        temperature: float = Field(0.7, ge=0.0, le=2.0)
        max_tokens: Optional[int] = Field(None, ge=1)

    class LLMFunctionCall(BaseModel):
        name: str
        arguments: dict

    def demo_pydantic_validation():
        print("Pydantic Validation Demo")

        valid_request = {
            "model": "gpt-4",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Hello!"},
            ],
            "temperature": 0.5,
        }

        request = ChatCompletionRequest(**valid_request)
        print(f"  Valid request parsed: model={request.model}, messages={len(request.messages)}")

        # Invalid request
        invalid_request = {
            "model": "gpt-4",
            "messages": [
                {"role": "invalid_role", "content": "Hello!"},
            ],
        }
        try:
            ChatCompletionRequest(**invalid_request)
        except ValidationError as e:
            print(f"  Invalid request caught:\n{e}")

        # Function call parsing
        raw_output = '{"name": "get_weather", "arguments": {"city": "London"}}'
        parsed = LLMFunctionCall.model_validate_json(raw_output)
        print(f"  Parsed function call: {parsed.name}({parsed.arguments})")

else:
    # Pure-Python fallback
    class ChatMessage:
        def __init__(self, role: str, content: str):
            if role not in ("system", "user", "assistant"):
                raise ValueError(f"Invalid role: {role}")
            if not content or len(content) > 1000:
                raise ValueError("Content must be 1-1000 characters")
            self.role = role
            self.content = content

    class ChatCompletionRequest:
        def __init__(self, model: str, messages: List[dict], temperature: float = 0.7, max_tokens=None):
            if not isinstance(model, str):
                raise ValueError("model must be a string")
            if not (0.0 <= temperature <= 2.0):
                raise ValueError("temperature must be between 0 and 2")
            if max_tokens is not None and max_tokens < 1:
                raise ValueError("max_tokens must be >= 1")
            self.model = model
            self.messages = [ChatMessage(**m) for m in messages]
            self.temperature = temperature
            self.max_tokens = max_tokens

    class LLMFunctionCall:
        def __init__(self, name: str, arguments: dict):
            self.name = name
            self.arguments = arguments

        @classmethod
        def model_validate_json(cls, raw: str):
            data = json.loads(raw)
            return cls(**data)

    def demo_pydantic_validation():
        print("Pydantic is not installed. Showing equivalent manual validation.")

        valid_request = {
            "model": "gpt-4",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Hello!"},
            ],
            "temperature": 0.5,
        }
        request = ChatCompletionRequest(**valid_request)
        print(f"  Valid request parsed: model={request.model}, messages={len(request.messages)}")

        invalid_request = {
            "model": "gpt-4",
            "messages": [
                {"role": "invalid_role", "content": "Hello!"},
            ],
        }
        try:
            ChatCompletionRequest(**invalid_request)
        except ValueError as e:
            print(f"  Invalid request caught: {e}")

        raw_output = '{"name": "get_weather", "arguments": {"city": "London"}}'
        parsed = LLMFunctionCall.model_validate_json(raw_output)
        print(f"  Parsed function call: {parsed.name}({parsed.arguments})")


# ---------------------------------------------------------------------------
# Demo: Schema generation concept
# ---------------------------------------------------------------------------
def demo_schema_concept():
    print("\nWhy Pydantic for AI Engineering")
    use_cases = [
        "Validate API request/response payloads",
        "Enforce JSON schemas from LLM outputs",
        "Define tool function signatures for function calling",
        "Manage configuration with type safety",
        "Generate OpenAPI specs automatically in FastAPI",
    ]
    for uc in use_cases:
        print(f"  - {uc}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_pydantic_validation()
    demo_schema_concept()
