"""Research agent for web search and information gathering."""

from typing import Any

from langchain_core.messages import SystemMessage
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent

from minion.utils.logger import get_logger
from minion.utils.config import Settings
from minion.tools.web_search import web_search_tool, search_news_tool, quick_answer_tool

logger = get_logger(__name__)


def create_research_agent(settings: Settings):
    """
    Create a specialized research agent for web search tasks.

    Args:
        settings: Application settings

    Returns:
        A ReAct agent for research tasks
    """
    # Initialize LLM
    llm = ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_host,
        temperature=settings.llm_temperature,
    )

    # Research-specific tools
    tools = [
        web_search_tool,
        search_news_tool,
        quick_answer_tool,
    ]

    # System prompt for research agent
    system_prompt = """You are a research assistant specializing in finding information.

Your job is to:
1. Search the web for accurate, up-to-date information
2. Find relevant news articles when asked
3. Provide quick factual answers when possible

When searching:
- Use specific, targeted search queries
- Cross-reference information when possible
- Cite your sources
- Summarize findings clearly and concisely

Keep responses brief and suitable for voice output."""

    # Create the agent
    agent = create_react_agent(
        llm,
        tools,
        state_modifier=SystemMessage(content=system_prompt),
    )

    logger.info("Research agent created")

    return agent


class ResearchAgent:
    """Wrapper class for the research agent."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._agent = None

    async def initialize(self) -> None:
        """Initialize the agent."""
        self._agent = create_research_agent(self.settings)
        logger.info("Research agent initialized")

    async def research(self, query: str) -> str:
        """
        Perform research on a topic.

        Args:
            query: Research query

        Returns:
            Research results
        """
        if not self._agent:
            raise RuntimeError("Agent not initialized")

        from langchain_core.messages import HumanMessage

        result = self._agent.invoke({
            "messages": [HumanMessage(content=query)],
        })

        # Extract the final response
        messages = result.get("messages", [])
        if messages:
            return messages[-1].content

        return "No research results found."
