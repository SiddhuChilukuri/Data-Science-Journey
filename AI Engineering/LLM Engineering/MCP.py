"""
MCP (MODEL CONTEXT PROTOCOL)
============================

1. WHAT IS MCP?
---------------
The Model Context Protocol (MCP) is a standard designed to let AI systems exchange
context, tools, and data in a consistent way. It defines how models, tools, and
data sources can communicate so that developers can plug components together
interoperably.

Think of MCP as a "USB-C for AI applications": a common interface between LLMs
and the resources they need to access.

In AI Engineering:
- Simplifies connecting LLMs to databases, files, APIs, and other tools.
- Reduces vendor lock-in by standardising the tool/context interface.
- Enables reusable, composable AI components.

2. CORE CONCEPTS
----------------
A. Context
   Information the model needs to answer accurately: conversation history,
   retrieved documents, user preferences, environment state.

B. Tools
   Functions or services the model can invoke, exposed through a standard schema.

C. Resources
   Data sources such as files, databases, vector stores, and APIs.

D. Server / Client Model
   - MCP server exposes tools, resources, and context.
   - MCP client (the application) connects to one or more servers and provides
     them to the LLM.

E. Benefits
   - One protocol for many integrations.
   - Easier to swap models or backends.
   - Better observability and security boundaries.

3. CODE IMPLEMENTATION
----------------------
A minimal MCP-like server-client interaction in Python.
"""

import json
from typing import Dict, List, Any, Callable


# ---------------------------------------------------------------------------
# MCP Server
# ---------------------------------------------------------------------------
class MCPServer:
    """
    A minimal MCP server that exposes tools and resources.
    In a real implementation this might run as a separate process or service.
    """
    def __init__(self, name: str):
        self.name = name
        self.tools: Dict[str, Dict[str, Any]] = {}
        self.resources: Dict[str, Callable[[], Any]] = {}

    def register_tool(self, name: str, description: str, handler: Callable, parameters: Dict[str, Any]):
        self.tools[name] = {
            "description": description,
            "parameters": parameters,
            "handler": handler,
        }

    def register_resource(self, name: str, handler: Callable[[], Any]):
        self.resources[name] = handler

    def list_tools(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": name,
                "description": tool["description"],
                "parameters": tool["parameters"],
            }
            for name, tool in self.tools.items()
        ]

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Any:
        if name not in self.tools:
            raise ValueError(f"Tool '{name}' not found on server '{self.name}'")
        return self.tools[name]["handler"](**arguments)

    def read_resource(self, name: str) -> Any:
        if name not in self.resources:
            raise ValueError(f"Resource '{name}' not found on server '{self.name}'")
        return self.resources[name]()


# ---------------------------------------------------------------------------
# MCP Client
# ---------------------------------------------------------------------------
class MCPClient:
    """Connects to MCP servers and routes tool calls."""
    def __init__(self):
        self.servers: Dict[str, MCPServer] = {}

    def connect(self, server: MCPServer):
        self.servers[server.name] = server

    def get_all_tools(self) -> List[Dict[str, Any]]:
        tools = []
        for server in self.servers.values():
            for tool in server.list_tools():
                tool["server"] = server.name
                tools.append(tool)
        return tools

    def invoke(self, server_name: str, tool_name: str, arguments: Dict[str, Any]) -> Any:
        if server_name not in self.servers:
            raise ValueError(f"Server '{server_name}' not connected")
        return self.servers[server_name].call_tool(tool_name, arguments)

    def get_resource(self, server_name: str, resource_name: str) -> Any:
        if server_name not in self.servers:
            raise ValueError(f"Server '{server_name}' not connected")
        return self.servers[server_name].read_resource(resource_name)


# ---------------------------------------------------------------------------
# Demo servers
# ---------------------------------------------------------------------------
def create_weather_server() -> MCPServer:
    server = MCPServer("weather")
    server.register_tool(
        name="get_forecast",
        description="Get the weather forecast for a city.",
        handler=lambda city: f"Sunny, 25°C in {city}.",
        parameters={"city": {"type": "string", "description": "City name"}},
    )
    server.register_resource(
        name="supported_cities",
        handler=lambda: ["London", "Dubai", "Tokyo", "New York"],
    )
    return server


def create_calculator_server() -> MCPServer:
    server = MCPServer("calculator")
    server.register_tool(
        name="add",
        description="Add two numbers.",
        handler=lambda a, b: a + b,
        parameters={
            "a": {"type": "number", "description": "First number"},
            "b": {"type": "number", "description": "Second number"},
        },
    )
    return server


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------
def demo_mcp_basic():
    client = MCPClient()
    client.connect(create_weather_server())
    client.connect(create_calculator_server())

    print("MCP Connected Servers")
    print(f"  Available tools: {json.dumps(client.get_all_tools(), indent=4)}")

    print("\nInvoking tools through MCP client:")
    weather_result = client.invoke("weather", "get_forecast", {"city": "Tokyo"})
    print(f"  weather.get_forecast → {weather_result}")

    calc_result = client.invoke("calculator", "add", {"a": 10, "b": 32})
    print(f"  calculator.add → {calc_result}")

    cities = client.get_resource("weather", "supported_cities")
    print(f"  weather.supported_cities → {cities}")


def demo_mcp_concept():
    print("\nMCP Conceptual Benefits")
    benefits = [
        "Standard way to expose tools, resources, and context",
        "Easily swap LLM backends without rewriting integrations",
        "Composable: one client can connect to multiple servers",
        "Security: servers can run in isolated environments",
        "Observability: clear boundaries between model and tools",
    ]
    for b in benefits:
        print(f"  - {b}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_mcp_basic()
    demo_mcp_concept()
