"""
AGENTIC LOOPS
=============

1. WHAT IS AN AGENTIC LOOP?
----------------------------
An agentic loop is a cyclical workflow where an LLM thinks, acts, observes the
result, and repeats until a task is complete. Instead of producing a single answer,
the agent can use tools, reason, plan, and self-correct over multiple steps.

The most famous pattern is ReAct (Reason + Act):
Thought → Action → Observation → ... → Final Answer.

In AI Engineering:
- Powers autonomous assistants, coding agents, research agents, and multi-step workflows.
- Combines LLMs with tools (search, code execution, APIs) and memory.
- Enables complex tasks that cannot be solved in a single prompt.

2. CORE CONCEPTS
----------------
A. ReAct Pattern
   1. Thought: the model reasons about what to do.
   2. Action: the model chooses a tool/action.
   3. Observation: the tool returns a result.
   4. Repeat until done.
   5. Final Answer: the model synthesises the result.

B. Tools
   Functions the agent can invoke: calculator, search, database query, file reader.

C. Stop Conditions
   - Max iterations reached.
   - Final answer produced.
   - Tool returns no new useful information.

D. Planning
   Some agents first create a plan, then execute it step by step.

E. Reflection
   The agent evaluates its own output and may revise it.

F. Multi-Agent Systems
   Multiple specialised agents collaborate (e.g., planner, coder, reviewer).

3. CODE IMPLEMENTATION
----------------------
A minimal ReAct-style agent loop that can calculate and search facts.
"""

from typing import Dict, List, Any, Callable


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------
class ToolRegistry:
    def __init__(self):
        self.tools: Dict[str, Callable] = {}

    def register(self, name: str, func: Callable):
        self.tools[name] = func

    def call(self, name: str, args: Dict[str, Any]) -> Any:
        if name not in self.tools:
            return f"Error: tool '{name}' not found"
        try:
            return self.tools[name](**args)
        except Exception as e:
            return f"Error: {e}"


# ---------------------------------------------------------------------------
# Mock tools
# ---------------------------------------------------------------------------
def create_tools() -> ToolRegistry:
    registry = ToolRegistry()

    registry.register("calculator", lambda expression: eval(expression, {"__builtins__": {}}, {}))
    registry.register("search", lambda query: {
        "population of france": "France has a population of about 68 million.",
        "capital of japan": "The capital of Japan is Tokyo.",
        "speed of light": "The speed of light is approximately 299,792,458 m/s.",
    }.get(query.lower(), "No results found."))
    registry.register("weather", lambda city: f"The weather in {city} is sunny and 22°C.")

    return registry


# ---------------------------------------------------------------------------
# ReAct agent
# ---------------------------------------------------------------------------
class ReActAgent:
    def __init__(self, tools: ToolRegistry, max_iterations: int = 5):
        self.tools = tools
        self.max_iterations = max_iterations
        self.history: List[Dict[str, Any]] = []

    def run(self, task: str) -> str:
        print(f"Task: {task}\n")

        # For this demo, the agent uses simple keyword-based logic.
        # In production, this would be driven by an LLM.
        current_task = task.lower()

        for step in range(self.max_iterations):
            # If the last tool call succeeded, we can answer now
            if self.history and not str(self.history[-1]["observation"]).startswith("Error"):
                thought = "I have the information I need. I can now provide the final answer."
                print(f"Step {step + 1} - Thought: {thought}")
                self.history.append({"step": step + 1, "thought": thought})
                return self._final_answer(current_task)

            thought = self._think(current_task)
            print(f"Step {step + 1} - Thought: {thought}")

            action_name, action_args = self._choose_action(current_task)
            print(f"Step {step + 1} - Action: {action_name}({action_args})")

            observation = self.tools.call(action_name, action_args)
            print(f"Step {step + 1} - Observation: {observation}")

            self.history.append({
                "step": step + 1,
                "thought": thought,
                "action": action_name,
                "observation": observation,
            })

            # Update task with observation for the next reasoning step
            current_task += f"\nObservation: {observation}"

        return self._final_answer(current_task)

    def _think(self, task: str) -> str:
        # Simple rule-based reasoning for demo
        if "population" in task and "france" in task:
            return "I need to search for the population of France."
        if "calculate" in task or any(op in task for op in ["+", "-", "*", "/"]):
            return "I should use the calculator."
        if "weather" in task:
            return "I should check the weather."
        if "tokyo" in task.lower() or "capital" in task.lower():
            return "I can now provide the final answer."
        return "I will use the search tool to find relevant information."

    def _choose_action(self, task: str) -> (str, Dict[str, Any]):
        task_lower = task.lower()
        if "calculate" in task_lower:
            expr = task_lower.split("calculate")[-1].strip().rstrip("?").strip()
            return "calculator", {"expression": expr}
        if "weather" in task_lower:
            city = "London"
            for word in ["paris", "london", "tokyo", "new york"]:
                if word in task_lower:
                    city = word.title()
                    break
            return "weather", {"city": city}
        if "population" in task_lower:
            return "search", {"query": "population of france"}
        return "search", {"query": task_lower.split("\n")[0][:50]}

    def _final_answer(self, task: str) -> str:
        # Use the last successful observation if available
        for entry in reversed(self.history):
            if "observation" in entry and not str(entry["observation"]).startswith("Error"):
                return f"Final Answer: {entry['observation']}"
        return "Final Answer: I could not determine an answer."


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------
def demo_react_agent():
    tools = create_tools()
    agent = ReActAgent(tools, max_iterations=5)

    print("=" * 50)
    print("ReAct Agent Demo 1")
    print("=" * 50)
    answer = agent.run("What is the population of France?")
    print(f"\n{answer}\n")

    print("=" * 50)
    print("ReAct Agent Demo 2")
    print("=" * 50)
    agent2 = ReActAgent(tools, max_iterations=5)
    answer = agent2.run("Calculate 15 * 8 + 23")
    print(f"\n{answer}\n")


def demo_reflection_concept():
    print("=" * 50)
    print("Reflection Concept")
    print("=" * 50)
    print("  1. Agent generates an initial answer.")
    print("  2. Agent evaluates the answer for correctness/quality.")
    print("  3. If issues found, agent revises its reasoning.")
    print("  4. Loop continues until answer passes self-check or max iterations.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_react_agent()
    demo_reflection_concept()
