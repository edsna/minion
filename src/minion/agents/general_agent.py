"""General purpose conversational agent."""

from typing import Any

from langchain_core.messages import SystemMessage
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent

from minion.utils.logger import get_logger
from minion.utils.config import Settings
from minion.tools.system_tools import (
    get_time_tool,
    get_weather_tool,
    set_reminder_tool,
    get_reminders_tool,
    calculate_tool,
    convert_units_tool,
)

logger = get_logger(__name__)


def create_general_agent(settings: Settings):
    """
    Create a general purpose conversational agent.

    Args:
        settings: Application settings

    Returns:
        A ReAct agent for general conversation
    """
    # Initialize LLM
    llm = ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_host,
        temperature=settings.llm_temperature,
    )

    # General purpose tools
    tools = [
        get_time_tool,
        get_weather_tool,
        set_reminder_tool,
        get_reminders_tool,
        calculate_tool,
        convert_units_tool,
    ]

    # System prompt for general agent
    system_prompt = """You are Minion, a friendly and helpful voice assistant.

You can help with:
- Getting the current time and date
- Checking the weather
- Setting reminders
- Performing calculations
- Converting units
- General conversation and questions

Be friendly, conversational, and helpful. Keep responses concise since they will be spoken aloud.

For questions you can't answer with your tools, provide your best knowledge-based response.
If you're not sure about something, say so honestly."""

    # Create the agent
    agent = create_react_agent(
        llm,
        tools,
        state_modifier=SystemMessage(content=system_prompt),
    )

    logger.info("General agent created")

    return agent


class GeneralAgent:
    """Wrapper class for the general conversational agent."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._agent = None

    async def initialize(self) -> None:
        """Initialize the agent."""
        self._agent = create_general_agent(self.settings)
        logger.info("General agent initialized")

    async def chat(self, message: str) -> str:
        """
        Process a general conversation message.

        Args:
            message: User's message

        Returns:
            Agent's response
        """
        if not self._agent:
            raise RuntimeError("Agent not initialized")

        from langchain_core.messages import HumanMessage

        result = self._agent.invoke({
            "messages": [HumanMessage(content=message)],
        })

        # Extract the final response
        messages = result.get("messages", [])
        if messages:
            return messages[-1].content

        return "I'm not sure how to respond to that."
