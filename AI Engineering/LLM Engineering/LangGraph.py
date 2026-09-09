"""
LANGGRAPH
=========

1. WHAT IS LANGGRAPH?
--------------------
LangGraph is a library for building stateful, multi-agent applications with LLMs
using graph-based workflows. It extends the idea of LangChain by representing
agent loops, tool calls, and decision points as nodes and edges in a graph.

In LangGraph, an application is a directed graph where:
- Nodes are functions (LLM calls, tool executions, decision logic).
- Edges define transitions between nodes.
- State is passed from node to node and can be updated at each step.

In AI Engineering:
- Useful for complex agents that need cycles (not just linear chains).
- Supports human-in-the-loop, persistence, and conditional routing.
- Good for multi-step reasoning, coding agents, and workflow automation.

2. CORE CONCEPTS
----------------
A. State
   A shared data structure that all nodes can read and update.
   Usually contains messages, intermediate results, and flags.

B. Nodes
   Functions that receive the current state, do work, and return updates.

C. Edges
   Define which node runs next. Can be unconditional or conditional.

D. Conditional Edges
   Route to different nodes based on state, e.g., "if tool needed → tool node,
   else → end".

E. Cycles
   LangGraph allows cycles, so an agent can loop between reasoning and acting
   until a stop condition is met.

F. Persistence
   State can be saved after each step, enabling resumption and human review.

3. CODE IMPLEMENTATION
----------------------
A minimal graph-based agent in pure Python that mimics LangGraph's structure.
"""

from typing import Dict, Any, Callable, List


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
class AgentState:
    def __init__(self, query: str):
        self.query = query
        self.messages: List[str] = []
        self.tool_calls: List[Dict[str, Any]] = []
        self.final_answer: str = ""
        self.done = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "messages": self.messages,
            "tool_calls": self.tool_calls,
            "final_answer": self.final_answer,
            "done": self.done,
        }


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
def llm_node(state: AgentState) -> AgentState:
    """Simulate an LLM deciding what to do next."""
    query = state.query

    # Simple rule-based decision for the demo
    if "weather" in query.lower():
        state.messages.append("LLM: I need to check the weather.")
        state.tool_calls.append({"tool": "weather", "args": {"city": "London"}})
    elif "calculate" in query.lower():
        state.messages.append("LLM: I need to calculate.")
        state.tool_calls.append({"tool": "calculator", "args": {"expression": "10 + 5"}})
    else:
        state.messages.append("LLM: I can answer directly.")
        state.final_answer = "This is a direct answer to your question."
        state.done = True

    return state


def tool_node(state: AgentState) -> AgentState:
    """Execute tool calls stored in state."""
    tools = {
        "weather": lambda args: f"Weather in {args['city']}: sunny, 22°C.",
        "calculator": lambda args: f"Result: {eval(args['expression'])}",
    }

    results = []
    for call in state.tool_calls:
        tool = tools.get(call["tool"], lambda args: "Unknown tool")
        results.append(tool(call["args"]))

    state.messages.append(f"Tool results: {results}")
    state.final_answer = f"Based on tools: {', '.join(results)}"
    state.done = True
    state.tool_calls = []
    return state


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
class SimpleGraph:
    def __init__(self):
        self.nodes: Dict[str, Callable[[AgentState], AgentState]] = {}
        self.edges: Dict[str, str] = {}
        self.conditional_edges: Dict[str, Callable[[AgentState], str]] = {}

    def add_node(self, name: str, func: Callable[[AgentState], AgentState]):
        self.nodes[name] = func

    def add_edge(self, from_node: str, to_node: str):
        self.edges[from_node] = to_node

    def add_conditional_edge(self, from_node: str, router: Callable[[AgentState], str]):
        self.conditional_edges[from_node] = router

    def run(self, state: AgentState, start_node: str) -> AgentState:
        current = start_node
        visited = 0
        max_steps = 10

        while current != "__end__" and visited < max_steps:
            print(f"  → Running node: {current}")
            state = self.nodes[current](state)

            if state.done:
                current = "__end__"
            elif current in self.conditional_edges:
                current = self.conditional_edges[current](state)
            elif current in self.edges:
                current = self.edges[current]
            else:
                break
            visited += 1

        return state


# ---------------------------------------------------------------------------
# Conditional routing
# ---------------------------------------------------------------------------
def router(state: AgentState) -> str:
    """Route to tool execution if there are pending tool calls."""
    if state.tool_calls:
        return "tools"
    return "__end__"


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------
def build_agent_graph() -> SimpleGraph:
    graph = SimpleGraph()
    graph.add_node("llm", llm_node)
    graph.add_node("tools", tool_node)
    graph.add_edge("tools", "llm")
    graph.add_conditional_edge("llm", router)
    return graph


def demo_langgraph_weather():
    print("LangGraph-Style Agent: Weather Query")
    graph = build_agent_graph()
    state = AgentState("What's the weather in London?")
    final_state = graph.run(state, "llm")

    print("\nFinal state:")
    print(f"  Messages: {final_state.messages}")
    print(f"  Answer: {final_state.final_answer}")
    print(f"  Done: {final_state.done}")


def demo_langgraph_direct():
    print("\nLangGraph-Style Agent: Direct Answer Query")
    graph = build_agent_graph()
    state = AgentState("Tell me a fun fact about space.")
    final_state = graph.run(state, "llm")

    print("\nFinal state:")
    print(f"  Messages: {final_state.messages}")
    print(f"  Answer: {final_state.final_answer}")
    print(f"  Done: {final_state.done}")


def demo_graph_concepts():
    print("\nLangGraph Core Concepts")
    concepts = [
        ("State", "Shared data passed between nodes"),
        ("Node", "A function that processes state"),
        ("Edge", "Transition to the next node"),
        ("Conditional Edge", "Dynamic routing based on state"),
        ("Cycle", "Ability to loop back and reason/act repeatedly"),
        ("Persistence", "Save state between steps for resumption/review"),
    ]
    for name, desc in concepts:
        print(f"  {name:<20}: {desc}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_langgraph_weather()
    demo_langgraph_direct()
    demo_graph_concepts()
