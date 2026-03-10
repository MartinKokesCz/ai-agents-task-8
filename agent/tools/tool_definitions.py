"""OpenAI function-calling tool definitions and tool registry for the ReAct agent."""
from typing import Any, Callable

from agent.tools.calculator_tool import calculate
from agent.tools.search_tool import web_search
from agent.tools.weather_tool import get_weather
from agent.tools.wikipedia_tool import search_wikipedia

# ---------------------------------------------------------------------------
# Tool schemas — OpenAI function-calling format
# Each entry is {"type": "function", "function": {"name", "description", "parameters"}}
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_wikipedia",
            "description": (
                "Search Wikipedia for factual, encyclopedic information about a person, "
                "place, concept, historical event, or scientific topic. "
                "Returns a concise summary and the article URL. "
                "Prefer this tool for well-established facts rather than recent news."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The Wikipedia topic to search for (e.g. 'Albert Einstein', 'Python programming language').",
                    },
                    "sentences": {
                        "type": "integer",
                        "description": "Number of sentences to include in the summary. Defaults to 5.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web using DuckDuckGo for current information, recent news, "
                "or topics that Wikipedia might not cover. Returns titles, URLs, and snippets. "
                "Use this when information may be too recent for Wikipedia."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query (e.g. 'latest Python release 2025', 'Czech Republic GDP 2024').",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results to return (1–10). Defaults to 5.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "Evaluate a mathematical expression safely. "
                "Supports arithmetic (+, -, *, /, //, %, **), parentheses, and math functions: "
                "sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, sqrt, log, log2, log10, "
                "exp, abs, ceil, floor, round, factorial, gcd. "
                "Constants available: pi, e, tau. "
                "Example inputs: '2**32', 'sqrt(144) + log10(1000)', 'factorial(10)', 'sin(pi/6)'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The mathematical expression to evaluate (a single expression, not a multi-line program).",
                    },
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": (
                "Get real-time current weather conditions for any city or location worldwide. "
                "Returns temperature, humidity, wind speed, weather condition, and more. "
                "Uses the free Open-Meteo API — no API key required."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city or location name (e.g. 'Prague', 'New York', 'Tokyo', 'Brno').",
                    },
                },
                "required": ["location"],
            },
        },
    },
]

# ---------------------------------------------------------------------------
# Tool registry: name → callable
# ---------------------------------------------------------------------------

TOOL_REGISTRY: dict[str, Callable[..., Any]] = {
    "search_wikipedia": search_wikipedia,
    "web_search": web_search,
    "calculate": calculate,
    "get_weather": get_weather,
}
