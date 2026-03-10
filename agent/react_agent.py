"""ReAct (Reasoning + Acting) Agent implementation using the OpenAI Chat Completions API.

The agent follows the ReAct pattern:
  1. REASON  – The model thinks about the problem and decides what to do next.
  2. ACT     – The model calls one or more tools (function calling).
  3. OBSERVE – Tool results are fed back into the conversation as "tool" messages.
  4. REPEAT  – Steps 1-3 repeat until the model produces a final answer.

OpenAI finish_reason mapping:
  - "tool_calls"  → ACT phase  (execute tools, continue loop)
  - "stop"        → final answer (loop exits)
"""

import json
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI
from openai.types.chat import ChatCompletionMessage
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from agent.tools.tool_definitions import TOOL_DEFINITIONS, TOOL_REGISTRY

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a helpful AI assistant that answers questions accurately using available tools.

You follow the ReAct (Reasoning + Acting) pattern:
1. **Think** – Reason step-by-step about the question and what information you need.
2. **Act** – Call one or more tools to gather information or perform calculations.
3. **Observe** – Analyse the tool results.
4. **Repeat** – Continue reasoning and acting until you have enough information.
5. **Answer** – Provide a clear, well-structured final answer.

## Available tools
| Tool | When to use |
|---|---|
| `search_wikipedia` | Encyclopedic facts, biographies, history, science concepts |
| `web_search` | Recent news, current events, things Wikipedia may not cover |
| `calculate` | Any mathematical computation |
| `get_weather` | Current weather for a city or location |

## Guidelines
- Always prefer verifying facts with tools rather than relying on memory alone.
- For multi-part questions, break them down and use tools for each part.
- When using `calculate`, write the expression the tool can evaluate directly (e.g. `sqrt(144)`, `2**10`).
- Cite sources (URLs) when you use web search or Wikipedia results.
- Be concise but complete in your final answer.
"""


# ---------------------------------------------------------------------------
# Data classes for structured logging
# ---------------------------------------------------------------------------

@dataclass
class ToolCall:
    """Represents a single tool invocation and its result."""
    name: str
    inputs: dict[str, Any]
    result: str
    tool_call_id: str


@dataclass
class AgentStep:
    """Represents one iteration of the ReAct loop."""
    iteration: int
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    final_answer: str = ""


# ---------------------------------------------------------------------------
# ReAct Agent
# ---------------------------------------------------------------------------

class ReActAgent:
    """A ReAct agent powered by an OpenAI model with four built-in tools.

    Implements a manual agentic loop over the OpenAI Chat Completions API.
    Each iteration:
      1. Sends the current conversation history to the model.
      2. If finish_reason == "tool_calls", executes the requested functions
         and appends results as "tool" role messages.
      3. If finish_reason == "stop", returns the final text answer.

    Args:
        model: OpenAI model to use. Defaults to "gpt-4o".
        max_iterations: Hard limit on loop iterations. Defaults to 10.
        verbose: If True, print rich-formatted progress to stdout.
    """

    def __init__(
        self,
        model: str = "gpt-4o",
        max_iterations: int = 10,
        verbose: bool = True,
    ) -> None:
        self.client = OpenAI()
        self.model = model
        self.max_iterations = max_iterations
        self.verbose = verbose
        self.console = Console()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, query: str) -> str:
        """Run the ReAct agent on a user query and return the final answer.

        Args:
            query: The natural-language question or task for the agent.

        Returns:
            The agent's final answer as a string.
        """
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ]

        if self.verbose:
            self.console.print(
                Panel(
                    Text(query, style="bold white"),
                    title="[cyan]User Query[/cyan]",
                    border_style="cyan",
                )
            )

        for iteration in range(1, self.max_iterations + 1):
            step = AgentStep(iteration=iteration)

            # ── Call the API ──────────────────────────────────────────────
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=TOOL_DEFINITIONS,
                tool_choice="auto",
            )

            choice = response.choices[0]
            message: ChatCompletionMessage = choice.message
            finish_reason: str = choice.finish_reason

            # Capture any text reasoning from the assistant
            if message.content:
                step.reasoning = message.content

            # ── Append assistant turn to history ──────────────────────────
            # OpenAI requires the raw message object (as a dict) to be
            # re-sent, including any tool_calls field.
            messages.append(message.model_dump(exclude_unset=True))

            # ── Final answer ──────────────────────────────────────────────
            if finish_reason == "stop":
                step.final_answer = message.content or ""
                if self.verbose:
                    self._print_step(step, is_final=True)
                return step.final_answer

            # ── Tool execution ────────────────────────────────────────────
            if finish_reason == "tool_calls" and message.tool_calls:
                if self.verbose and step.reasoning:
                    self._print_step(step, is_final=False)

                for tc in message.tool_calls:
                    fn_name = tc.function.name
                    fn_args = json.loads(tc.function.arguments)

                    result = self._execute_tool(fn_name, fn_args)
                    tool_call = ToolCall(
                        name=fn_name,
                        inputs=fn_args,
                        result=result,
                        tool_call_id=tc.id,
                    )
                    step.tool_calls.append(tool_call)

                    if self.verbose:
                        self._print_tool_call(tool_call)

                    # Add tool result — must reference the tool_call_id
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    })

                if not (self.verbose and step.reasoning):
                    # Print step header even without reasoning text
                    if self.verbose:
                        self._print_step(step, is_final=False)

                continue

            # Unexpected finish reason
            warning = f"Unexpected finish_reason: {finish_reason}"
            if self.verbose:
                self.console.print(f"[yellow]{warning}[/yellow]")
            return message.content or warning

        # Max iterations reached
        warning = (
            f"⚠️  Maximum iterations ({self.max_iterations}) reached "
            "without a final answer."
        )
        if self.verbose:
            self.console.print(f"[bold red]{warning}[/bold red]")
        return warning

    # ------------------------------------------------------------------
    # Tool execution
    # ------------------------------------------------------------------

    def _execute_tool(self, name: str, inputs: dict[str, Any]) -> str:
        """Look up and call the tool function by name."""
        if name not in TOOL_REGISTRY:
            return f"Error: Tool '{name}' is not registered."
        try:
            return TOOL_REGISTRY[name](**inputs)
        except TypeError as e:
            return f"Error: Invalid arguments for tool '{name}': {e}"
        except Exception as e:
            return f"Error executing tool '{name}': {e}"

    # ------------------------------------------------------------------
    # Rich console output helpers
    # ------------------------------------------------------------------

    def _print_step(self, step: AgentStep, *, is_final: bool) -> None:
        title = (
            "[bold green]✓ Final Answer[/bold green]"
            if is_final
            else f"[bold yellow]⟳ Iteration {step.iteration}[/bold yellow]"
        )

        if is_final and step.final_answer:
            self.console.print(
                Panel(
                    Markdown(step.final_answer),
                    title=title,
                    border_style="green",
                )
            )
        elif step.reasoning:
            self.console.print(
                Panel(step.reasoning, title=title, border_style="yellow")
            )

    def _print_tool_call(self, tc: ToolCall) -> None:
        inputs_str = json.dumps(tc.inputs, ensure_ascii=False, indent=2)
        result_preview = tc.result[:500] + ("…" if len(tc.result) > 500 else "")
        self.console.print(
            Panel(
                f"[bold]Tool:[/bold]  {tc.name}\n"
                f"[bold]Input:[/bold]\n{inputs_str}\n\n"
                f"[bold]Result:[/bold]\n{result_preview}",
                title="[magenta]🔧 Tool Call[/magenta]",
                border_style="magenta",
            )
        )
