"""
BIFROST
========

1. WHAT IS BIFROST?
--------------------
In AI Engineering, "Bifrost" is often used as a conceptual name for a bridge,
gateway, or abstraction layer that connects different components of an AI system.
The name comes from Norse mythology, where the Bifrost is a burning rainbow bridge
that links worlds.

In modern usage, Bifrost can refer to:
- A model gateway that routes requests to the right model or provider.
- An abstraction layer over multiple LLM APIs (OpenAI, Anthropic, local models).
- A data or feature bridge between ML pipelines and applications.
- Internal platform components named Bifrost at various companies.

This file focuses on the gateway/abstraction concept because it is the most
useful pattern for AI engineering.

2. CORE CONCEPTS
----------------
A. Model Gateway
   A single entry point for all LLM calls. Handles routing, retries, fallbacks,
   rate limiting, and logging.

B. Provider Abstraction
   Switch between OpenAI, Anthropic, Azure, Google, or local models without
   changing application code.

C. Routing
   - Simple: always call the default model.
   - Intelligent: choose model based on task complexity, cost, latency, or user tier.

D. Fallbacks
   If the primary provider fails, automatically try a secondary provider.

E. Observability
   Log requests, responses, latency, and costs.

F. Load Balancing
   Distribute traffic across multiple model endpoints.

3. CODE IMPLEMENTATION
----------------------
A minimal LLM gateway abstraction with provider switching and fallback logic.
"""

import random
import time
from typing import Dict, Any, List, Callable, Optional


# ---------------------------------------------------------------------------
# Provider interface and implementations
# ---------------------------------------------------------------------------
class LLMProvider:
    def __init__(self, name: str, latency: float = 0.1, failure_rate: float = 0.0):
        self.name = name
        self.latency = latency
        self.failure_rate = failure_rate

    def generate(self, prompt: str, **kwargs) -> Dict[str, Any]:
        # Simulate latency
        time.sleep(self.latency)
        # Simulate failures
        if random.random() < self.failure_rate:
            raise RuntimeError(f"{self.name} provider failed")
        return {
            "provider": self.name,
            "response": f"[{self.name}] Response to: '{prompt[:40]}...'",
            "latency": self.latency,
            "cost": kwargs.get("max_tokens", 100) * 0.0001,
        }


# ---------------------------------------------------------------------------
# Bifrost Gateway
# ---------------------------------------------------------------------------
class BifrostGateway:
    def __init__(self):
        self.providers: Dict[str, LLMProvider] = {}
        self.default_provider: Optional[str] = None
        self.request_log: List[Dict[str, Any]] = []

    def register_provider(self, provider: LLMProvider, is_default: bool = False):
        self.providers[provider.name] = provider
        if is_default or self.default_provider is None:
            self.default_provider = provider.name

    def route(self, prompt: str, preferred_provider: str = None, fallback: bool = True, **kwargs) -> Dict[str, Any]:
        """Route a request to a provider with optional fallback."""
        provider_name = preferred_provider or self.default_provider

        try:
            result = self._call_provider(provider_name, prompt, **kwargs)
            self.request_log.append({"provider": provider_name, "status": "success", "prompt": prompt[:50]})
            return result
        except Exception as e:
            self.request_log.append({"provider": provider_name, "status": "failed", "error": str(e), "prompt": prompt[:50]})
            if fallback and len(self.providers) > 1:
                fallback_name = self._pick_fallback(provider_name)
                print(f"  Bifrost: {provider_name} failed; falling back to {fallback_name}")
                return self._call_provider(fallback_name, prompt, **kwargs)
            raise

    def _call_provider(self, name: str, prompt: str, **kwargs) -> Dict[str, Any]:
        if name not in self.providers:
            raise ValueError(f"Provider '{name}' not registered")
        return self.providers[name].generate(prompt, **kwargs)

    def _pick_fallback(self, exclude: str) -> str:
        choices = [p for p in self.providers if p != exclude]
        return random.choice(choices)

    def smart_route(self, prompt: str, **kwargs) -> Dict[str, Any]:
        """
        Choose provider based on simple heuristics.
        Long or complex prompts → more capable provider.
        Short prompts → faster/cheaper provider.
        """
        complexity = len(prompt)
        if complexity > 50:
            preferred = "openai"
        else:
            preferred = "local"
        return self.route(prompt, preferred_provider=preferred, **kwargs)

    def get_logs(self) -> List[Dict[str, Any]]:
        return self.request_log


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------
def create_gateway() -> BifrostGateway:
    gateway = BifrostGateway()
    gateway.register_provider(LLMProvider("openai", latency=0.2, failure_rate=0.1), is_default=True)
    gateway.register_provider(LLMProvider("anthropic", latency=0.25, failure_rate=0.2))
    gateway.register_provider(LLMProvider("local", latency=0.05, failure_rate=0.05))
    return gateway


def demo_basic_routing():
    print("Bifrost Gateway: Basic Routing")
    gateway = create_gateway()
    result = gateway.route("Summarise this article.", preferred_provider="anthropic")
    print(f"  Result: {result}")


def demo_fallback():
    print("\nBifrost Gateway: Fallback Mechanism")
    gateway = create_gateway()
    # Force failure on default
    gateway.providers["openai"].failure_rate = 1.0
    result = gateway.route("What is machine learning?", preferred_provider="openai", fallback=True, max_tokens=50)
    print(f"  Result: {result}")


def demo_smart_routing():
    print("\nBifrost Gateway: Smart Routing")
    gateway = create_gateway()
    short_prompt = "Hi"
    long_prompt = "Explain the transformer architecture in detail, including self-attention, positional encoding, and feed-forward layers."

    print(f"  Short prompt ({len(short_prompt)} chars) routes to local/fast provider:")
    result = gateway.smart_route(short_prompt, max_tokens=50)
    print(f"    Used provider: {result['provider']}")

    print(f"  Long prompt ({len(long_prompt)} chars) routes to capable provider:")
    result = gateway.smart_route(long_prompt, max_tokens=500)
    print(f"    Used provider: {result['provider']}")


def demo_observability():
    print("\nBifrost Gateway: Observability Logs")
    gateway = create_gateway()
    gateway.route("Translate hello to French.", preferred_provider="local")
    gateway.route("Write a poem.", preferred_provider="openai")
    gateway.route("Debug this code.", preferred_provider="anthropic")

    print("  Request log:")
    for log in gateway.get_logs():
        print(f"    {log}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    random.seed(42)
    demo_basic_routing()
    demo_fallback()
    demo_smart_routing()
    demo_observability()
