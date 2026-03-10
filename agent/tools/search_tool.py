"""Web search tool using DuckDuckGo (no API key required)."""
from duckduckgo_search import DDGS


def web_search(query: str, max_results: int = 5) -> str:
    """Search the web using DuckDuckGo and return the top results.

    Args:
        query: The search query string.
        max_results: Maximum number of search results to return (default: 5).

    Returns:
        A formatted string with titles, URLs, and snippets of top results.
    """
    try:
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append(
                    f"**{r['title']}**\n"
                    f"URL: {r['href']}\n"
                    f"{r['body']}"
                )

        if not results:
            return f"No web results found for '{query}'."

        header = f"Web search results for: '{query}'\n{'─' * 50}\n\n"
        return header + "\n\n---\n\n".join(results)

    except Exception as e:
        return f"Error performing web search for '{query}': {e}"
