"""Wikipedia search tool using the wikipedia-api library."""
import wikipediaapi


def search_wikipedia(query: str, sentences: int = 5) -> str:
    """Search Wikipedia and return a summary of the most relevant article.

    Args:
        query: The topic or question to search for on Wikipedia.
        sentences: Number of sentences to include in the summary (default: 5).

    Returns:
        A formatted string with the article title, summary, and URL.
    """
    wiki = wikipediaapi.Wikipedia(
        language="en",
        user_agent="ReActAgent/1.0 (educational project)",
    )

    # Try the query directly
    page = wiki.page(query)

    if page.exists():
        summary = _truncate_to_sentences(page.summary, sentences)
        return f"**{page.title}**\n\n{summary}\n\nSource: {page.fullurl}"

    # If direct lookup fails, try a search via the search API
    try:
        import requests

        search_url = "https://en.wikipedia.org/w/api.php"
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": 3,
            "format": "json",
        }
        response = requests.get(search_url, params=params, timeout=10)
        data = response.json()
        results = data.get("query", {}).get("search", [])

        if not results:
            return f"No Wikipedia article found for '{query}'."

        # Use the top search result
        top_title = results[0]["title"]
        page = wiki.page(top_title)
        if page.exists():
            summary = _truncate_to_sentences(page.summary, sentences)
            return f"**{page.title}**\n\n{summary}\n\nSource: {page.fullurl}"

        return f"No Wikipedia article found for '{query}'."
    except Exception as e:
        return f"Error searching Wikipedia: {e}"


def _truncate_to_sentences(text: str, n: int) -> str:
    """Return the first n sentences of text."""
    if not text:
        return ""
    parts = text.split(". ")
    return ". ".join(parts[:n]) + ("." if len(parts) > n else "")
