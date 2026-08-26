from promptpipe.tools.base import tool


def web_search(query: str) -> str:
    """Return canned search results for a query.

    This is a stub standing in for a real search API. It exists so agents can
    be exercised end-to-end (and tests kept free of network calls) until a
    real search backend is wired in.
    """
    return (
        f"[stub search results for: {query}] "
        "1. Example result about "
        f"{query} — this placeholder always returns the same shape of output."
    )


web_search_tool = tool(
    name="web_search",
    description=(
        "Look up factual information on the web. Input should be a plain-text "
        "search query."
    ),
)(web_search)
