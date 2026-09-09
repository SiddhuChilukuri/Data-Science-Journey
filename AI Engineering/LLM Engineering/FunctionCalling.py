"""
FUNCTION CALLING, TOOL USE, AND WRAPPERS
=========================================

1. WHAT IS FUNCTION CALLING / TOOL USE?
---------------------------------------
Function calling allows an LLM to invoke external functions or APIs during
conversation. Instead of generating free text, the model outputs a structured
call request (usually JSON), which the application executes and feeds back.

This turns an LLM from a text generator into an agent that can interact with the
world: query databases, call calculators, fetch weather, control devices, etc.

In AI Engineering:
- Enables agents, RAG, calculators, code execution, API integrations.
- Function definitions are provided as schemas in the prompt.
- The application decides whether to execute the function and how to handle results.

2. CORE CONCEPTS
----------------
A. Tool / Function Schema
   A JSON or Python description of:
   - function name
   - description (when to use it)
   - parameters and their types

B. Decorators
   Python decorators can register ordinary functions as tools automatically.

C. Wrappers
   A wrapper function adapts a tool's signature to the LLM calling convention,
handles errors, retries, and logging.

D. Function Call Flow
   1. User asks a question.
   2. LLM decides a tool is needed and emits a call.
   3. Application parses the call, executes it, and returns the result.
   4. LLM uses the result to produce the final answer.

E. MCP (Model Context Protocol)
   A standard for exposing tools and context to LLMs; covered separately in MCP.py.

3. CODE IMPLEMENTATION
----------------------
Decorator-based tool registry, JSON schema generation, and a simulated LLM loop.
"""

import json
import inspect
from typing import Dict, Any, Callable, List


# ---------------------------------------------------------------------------
# Tool registry with decorator
# ---------------------------------------------------------------------------
class ToolRegistry:
    def __init__(self):
        self.tools: Dict[str, Callable] = {}
        self.schemas: List[Dict[str, Any]] = []

    def register(self, func: Callable) -> Callable:
        """Decorator that registers a function as a tool."""
        self.tools[func.__name__] = func
        self.schemas.append(self._build_schema(func))
        return func

    def _build_schema(self, func: Callable) -> Dict[str, Any]:
        """Build an OpenAI-style function schema from a Python function."""
        sig = inspect.signature(func)
        params = {
            "type": "object",
            "properties": {},
            "required": [],
        }
        for name, param in sig.parameters.items():
            param_type = "string" if param.annotation == inspect.Parameter.empty else self._map_type(param.annotation)
            params["properties"][name] = {"type": param_type, "description": f"Parameter {name}"}
            if param.default == inspect.Parameter.empty:
                params["required"].append(name)

        return {
            "type": "function",
            "function": {
                "name": func.__name__,
                "description": (func.__doc__ or "").strip(),
                "parameters": params,
            },
        }

    def _map_type(self, t: Any) -> str:
        mapping = {int: "integer", float: "number", str: "string", bool: "boolean", list: "array", dict: "object"}
        return mapping.get(t, "string")

    def execute(self, name: str, arguments: Dict[str, Any]) -> Any:
        """Execute a registered tool with given arguments."""
        if name not in self.tools:
            raise ValueError(f"Tool '{name}' not found")
        return self.tools[name](**arguments)


# ---------------------------------------------------------------------------
# Create registry and define tools
# ---------------------------------------------------------------------------
registry = ToolRegistry()


@registry.register
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    # Mock weather API
    weather_db = {"london": "rainy, 12°C", "dubai": "sunny, 35°C", "tokyo": "cloudy, 20°C"}
    return weather_db.get(city.lower(), f"No weather data for {city}")


@registry.register
def calculate(expression: str) -> float:
    """Evaluate a simple mathematical expression safely."""
    allowed_names = {"abs": abs, "max": max, "min": min, "round": round}
    try:
        return float(eval(expression, {"__builtins__": {}}, allowed_names))
    except Exception as e:
        return f"Error: {e}"


@registry.register
def search_wikipedia(query: str) -> str:
    """Search Wikipedia for a short summary."""
    # Mock search
    facts = {
        "python": "Python is a high-level programming language.",
        "transformer": "A transformer is a deep learning architecture based on attention.",
    }
    return facts.get(query.lower(), f"No results for {query}")


# ---------------------------------------------------------------------------
# Wrapper that logs and retries
# ---------------------------------------------------------------------------
def safe_tool_execute(registry: ToolRegistry, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Wrapper around tool execution with logging and error handling."""
    print(f"    [Wrapper] Executing tool '{name}' with args {arguments}")
    try:
        result = registry.execute(name, arguments)
        return {"status": "success", "result": result}
    except Exception as e:
        return {"status": "error", "error": str(e)}


# ---------------------------------------------------------------------------
# Simulated LLM function-calling loop
# ---------------------------------------------------------------------------
def mock_llm_with_tools(user_query: str, tools: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    A mock LLM that decides which tool to call based on keywords.
    In production, this is an API call to an LLM that supports function calling.
    """
    query_lower = user_query.lower()

    if "weather" in query_lower:
        city = "london" if "london" in query_lower else "dubai"
        return {"tool": "get_weather", "arguments": {"city": city}}
    if any(op in query_lower for op in ["+", "-", "*", "/", "calculate", "sum", "multiply"]):
        # Extract expression heuristically
        expression = query_lower.replace("calculate", "").replace("what is", "").strip()
        return {"tool": "calculate", "arguments": {"expression": expression}}
    if "wikipedia" in query_lower or "tell me about" in query_lower:
        query = "python" if "python" in query_lower else "transformer"
        return {"tool": "search_wikipedia", "arguments": {"query": query}}

    return {"response": "I don't need a tool for that. Here's a direct answer."}


def run_agent(user_query: str):
    """Run one turn of a function-calling agent."""
    print(f"User: {user_query}")
    llm_output = mock_llm_with_tools(user_query, registry.schemas)

    if "tool" in llm_output:
        print(f"  LLM decided to call tool: {llm_output['tool']}")
        result = safe_tool_execute(registry, llm_output["tool"], llm_output["arguments"])
        print(f"  Tool result: {result}")
        print(f"  Final answer would be generated by LLM using: {result['result']}")
    else:
        print(f"  LLM response: {llm_output['response']}")


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------
def demo_tool_schemas():
    print("Registered Tool Schemas (OpenAI-style):")
    print(json.dumps(registry.schemas, indent=2))


def demo_function_calling():
    print("\nFunction Calling Examples")
    run_agent("What's the weather in London?")
    run_agent("Calculate 12 * 8 + 5")
    run_agent("Tell me about Python from Wikipedia.")
    run_agent("Explain quantum computing.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_tool_schemas()
    demo_function_calling()
