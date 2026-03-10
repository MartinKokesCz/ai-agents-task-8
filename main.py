"""Entry point for the ReAct Agent demo.

Run interactively:
    python main.py

Run with a single query:
    python main.py "What is the weather in Prague and what is sqrt(144)?"

Run the built-in demo:
    python main.py --demo
"""

import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# Load ANTHROPIC_API_KEY from .env if present
load_dotenv()

from agent.react_agent import ReActAgent  # noqa: E402 (after dotenv)

console = Console()

# ---------------------------------------------------------------------------
# Demo queries that showcase each tool
# ---------------------------------------------------------------------------

DEMO_QUERIES: list[tuple[str, str]] = [
    (
        "Wikipedia",
        "Who was Nikola Tesla and what were his most important inventions?",
    ),
    (
        "Calculator",
        "What is the result of 2 to the power of 16, and what is the sine of 30 degrees?",
    ),
    (
        "Weather",
        "What is the current weather in Brno, Czech Republic?",
    ),
    (
        "Multi-tool",
        "Find information about the Eiffel Tower, get the current weather in Paris, "
        "and calculate how many days there are in 137 years.",
    ),
]

BANNER = """
╔══════════════════════════════════════════════════════════════╗
║              ReAct Agent — Powered by GPT-4o (OpenAI)        ║
╠══════════════════════════════════════════════════════════════╣
║  Pattern:  ReAct (Reasoning + Acting)                        ║
║  LLM:      gpt-4o (OpenAI)                                   ║
║  Tools:    Wikipedia · Web Search · Calculator · Weather     ║
╚══════════════════════════════════════════════════════════════╝
"""


def print_banner() -> None:
    console.print(BANNER, style="bold cyan")


def print_help() -> None:
    table = Table(title="Available Commands", border_style="blue")
    table.add_column("Command", style="bold")
    table.add_column("Description")
    table.add_row("demo", "Run all demo queries to showcase each tool")
    table.add_row("demo <n>", "Run demo query number n (1-4)")
    table.add_row("help", "Show this help message")
    table.add_row("quit / exit", "Exit the program")
    table.add_row("<any text>", "Ask the agent a question")
    console.print(table)
    console.print()

    tool_table = Table(title="Available Tools", border_style="magenta")
    tool_table.add_column("Tool", style="bold magenta")
    tool_table.add_column("Description")
    tool_table.add_column("Example input")
    tool_table.add_row(
        "search_wikipedia",
        "Search Wikipedia for encyclopedic facts",
        "query='Albert Einstein'",
    )
    tool_table.add_row(
        "web_search",
        "Search the web via DuckDuckGo (no API key needed)",
        "query='Python 3.13 new features'",
    )
    tool_table.add_row(
        "calculate",
        "Evaluate math expressions safely (AST-based)",
        "expression='factorial(10)'",
    )
    tool_table.add_row(
        "get_weather",
        "Real-time weather via Open-Meteo (no API key needed)",
        "location='Prague'",
    )
    console.print(tool_table)


def run_demo(agent: ReActAgent, index: int | None = None) -> None:
    queries = DEMO_QUERIES if index is None else [DEMO_QUERIES[index]]
    for label, query in queries:
        console.print(
            Panel(
                f"[bold]{label}[/bold] demo query",
                border_style="blue",
            )
        )
        agent.run(query)
        console.print()


def interactive_mode(agent: ReActAgent) -> None:
    """Start the interactive REPL."""
    print_help()
    console.print("[dim]Type your question and press Enter. Type 'quit' to exit.[/dim]\n")

    while True:
        try:
            user_input = console.input("[bold cyan]You >[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[bold]Goodbye![/bold]")
            break

        if not user_input:
            continue

        cmd = user_input.lower()

        if cmd in ("quit", "exit", "q"):
            console.print("[bold]Goodbye![/bold]")
            break
        elif cmd == "help":
            print_help()
        elif cmd == "demo":
            run_demo(agent)
        elif cmd.startswith("demo "):
            try:
                n = int(cmd.split()[1]) - 1
                if 0 <= n < len(DEMO_QUERIES):
                    run_demo(agent, n)
                else:
                    console.print(f"[red]Demo index must be 1-{len(DEMO_QUERIES)}.[/red]")
            except (ValueError, IndexError):
                console.print("[red]Usage: demo <number>[/red]")
        else:
            agent.run(user_input)
            console.print()


def main() -> None:
    print_banner()

    agent = ReActAgent(
        model="gpt-4o",
        max_iterations=10,
        verbose=True,
    )

    args = sys.argv[1:]

    if not args:
        interactive_mode(agent)
    elif args[0] == "--demo":
        run_demo(agent)
    else:
        query = " ".join(args)
        agent.run(query)


if __name__ == "__main__":
    main()
