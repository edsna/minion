"""Web search tools using DuckDuckGo."""

import asyncio
from typing import Any

from langchain_core.tools import tool

from minion.utils.logger import get_logger

logger = get_logger(__name__)


class WebSearchTool:
    """Tool for performing web searches."""

    def __init__(self):
        self._search_client = None

    async def search(
        self,
        query: str,
        max_results: int = 5,
        region: str = "wt-wt",  # Worldwide
    ) -> list[dict[str, str]]:
        """
        Perform a web search.

        Args:
            query: Search query
            max_results: Maximum number of results to return
            region: Region code for search results

        Returns:
            List of search results with title, url, and snippet
        """
        from duckduckgo_search import DDGS

        logger.info("Performing web search", query=query, max_results=max_results)

        try:
            loop = asyncio.get_running_loop()

            def do_search():
                with DDGS() as ddgs:
                    results = list(
                        ddgs.text(
                            query,
                            region=region,
                            max_results=max_results,
                        )
                    )
                return results

            results = await loop.run_in_executor(None, do_search)

            formatted_results = []
            for result in results:
                formatted_results.append(
                    {
                        "title": result.get("title", ""),
                        "url": result.get("href", result.get("link", "")),
                        "snippet": result.get("body", result.get("snippet", "")),
                    }
                )

            logger.info("Search complete", result_count=len(formatted_results))
            return formatted_results

        except Exception as e:
            logger.error("Web search failed", error=str(e))
            return []

    async def search_news(
        self,
        query: str,
        max_results: int = 5,
        timelimit: str | None = None,
    ) -> list[dict[str, str]]:
        """
        Search for news articles.

        Args:
            query: Search query
            max_results: Maximum number of results
            timelimit: Time limit (d: day, w: week, m: month)

        Returns:
            List of news results
        """
        from duckduckgo_search import DDGS

        logger.info("Searching news", query=query)

        try:
            loop = asyncio.get_running_loop()

            def do_search():
                with DDGS() as ddgs:
                    results = list(
                        ddgs.news(
                            query,
                            max_results=max_results,
                            timelimit=timelimit,
                        )
                    )
                return results

            results = await loop.run_in_executor(None, do_search)

            formatted_results = []
            for result in results:
                formatted_results.append(
                    {
                        "title": result.get("title", ""),
                        "url": result.get("url", ""),
                        "snippet": result.get("body", ""),
                        "source": result.get("source", ""),
                        "date": result.get("date", ""),
                    }
                )

            return formatted_results

        except Exception as e:
            logger.error("News search failed", error=str(e))
            return []

    async def get_instant_answer(self, query: str) -> dict[str, Any]:
        """
        Get an instant answer for a query.

        Args:
            query: Search query

        Returns:
            Instant answer data if available
        """
        from duckduckgo_search import DDGS

        logger.info("Getting instant answer", query=query)

        try:
            loop = asyncio.get_running_loop()

            def do_search():
                with DDGS() as ddgs:
                    results = ddgs.answers(query)
                return list(results)

            results = await loop.run_in_executor(None, do_search)

            if results:
                return {
                    "answer": results[0].get("text", ""),
                    "source": results[0].get("url", ""),
                }

            return {}

        except Exception as e:
            logger.error("Instant answer failed", error=str(e))
            return {}


# Global instance
_web_search_tool = WebSearchTool()


@tool
async def web_search_tool(query: str, max_results: int = 5) -> str:
    """
    Search the web for information.

    Use this tool to find current information, facts, news, or any
    information that might not be in your training data.

    Args:
        query: The search query to look up
        max_results: Maximum number of results to return (default: 5)

    Returns:
        Formatted search results with titles, URLs, and snippets.
    """
    results = await _web_search_tool.search(query, max_results=max_results)

    if not results:
        return f"No results found for: {query}"

    output = f"Search results for '{query}':\n\n"
    for i, result in enumerate(results, 1):
        output += f"{i}. **{result['title']}**\n"
        output += f"   URL: {result['url']}\n"
        output += f"   {result['snippet']}\n\n"

    return output


@tool
async def search_news_tool(
    query: str,
    max_results: int = 5,
    time_period: str = "week",
) -> str:
    """
    Search for recent news articles.

    Use this tool to find current news and recent events.

    Args:
        query: The news topic to search for
        max_results: Maximum number of results (default: 5)
        time_period: Time period - 'day', 'week', or 'month' (default: 'week')

    Returns:
        Formatted news results with titles, sources, and dates.
    """
    timelimit_map = {"day": "d", "week": "w", "month": "m"}
    timelimit = timelimit_map.get(time_period, "w")

    results = await _web_search_tool.search_news(
        query,
        max_results=max_results,
        timelimit=timelimit,
    )

    if not results:
        return f"No news found for: {query}"

    output = f"News results for '{query}':\n\n"
    for i, result in enumerate(results, 1):
        output += f"{i}. **{result['title']}**\n"
        output += f"   Source: {result.get('source', 'Unknown')}\n"
        output += f"   Date: {result.get('date', 'Unknown')}\n"
        output += f"   {result['snippet']}\n\n"

    return output


@tool
async def quick_answer_tool(query: str) -> str:
    """
    Get a quick factual answer to a question.

    Use this for simple factual queries that might have direct answers,
    like definitions, calculations, or facts.

    Args:
        query: The question to answer

    Returns:
        Direct answer if available, or a message indicating no answer was found.
    """
    result = await _web_search_tool.get_instant_answer(query)

    if result and result.get("answer"):
        answer = result["answer"]
        source = result.get("source", "")
        return f"{answer}\n\nSource: {source}" if source else answer

    return f"No instant answer available for: {query}. Try using the web search tool for more detailed results."
