"""Main orchestrator using LangGraph for multi-agent coordination."""

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from minion.utils.logger import get_logger
from minion.utils.config import Settings
from minion.tools.web_search import web_search_tool, search_news_tool, quick_answer_tool
from minion.tools.network_control import discover_devices_tool, control_device_tool
from minion.tools.system_tools import (
    get_time_tool,
    get_weather_tool,
    set_reminder_tool,
    get_reminders_tool,
    calculate_tool,
    convert_units_tool,
)

logger = get_logger(__name__)


class AgentState(TypedDict):
    """State shared between all agents in the graph."""

    messages: Annotated[list[BaseMessage], add_messages]
    current_agent: str
    context: dict[str, Any]
    final_response: str | None


def create_orchestrator_graph(settings: Settings) -> StateGraph:
    """
    Create the main orchestrator graph that routes between specialized agents.

    Args:
        settings: Application settings

    Returns:
        Compiled LangGraph StateGraph
    """
    # Initialize the LLM
    llm = ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_host,
        temperature=settings.llm_temperature,
    )

    # Define all available tools
    all_tools = [
        # Web search tools
        web_search_tool,
        search_news_tool,
        quick_answer_tool,
        # Network tools
        discover_devices_tool,
        control_device_tool,
        # System tools
        get_time_tool,
        get_weather_tool,
        set_reminder_tool,
        get_reminders_tool,
        calculate_tool,
        convert_units_tool,
    ]

    # Create tool node
    tool_node = ToolNode(all_tools)

    # Bind tools to LLM
    llm_with_tools = llm.bind_tools(all_tools)

    # System prompt for the assistant
    system_prompt = """You are Minion, a helpful voice assistant powered by open-source AI.

You can help users with:
- Searching the web for information
- Finding and reading news
- Discovering and controlling network devices (TVs, speakers, etc.)
- Getting the current time and weather
- Setting reminders
- Performing calculations and unit conversions

When users ask you to do something:
1. Understand what they need
2. Use the appropriate tools to help them
3. Provide clear, concise responses suitable for voice output

Be conversational but efficient. Your responses will be spoken aloud, so keep them natural and not too long.

If you need to control a device:
1. First discover devices on the network if you haven't already
2. Identify the correct device based on the user's description
3. Perform the requested action

Always be helpful and friendly!"""

    def router_node(state: AgentState) -> AgentState:
        """Route to the appropriate agent based on the query."""
        messages = state["messages"]

        # Classify the intent of the last user message
        last_message = messages[-1] if messages else None
        if not last_message or not isinstance(last_message, HumanMessage):
            return state

        content = last_message.content.lower()

        # Simple rule-based routing
        if any(word in content for word in ["tv", "speaker", "device", "turn on", "turn off", "volume", "network"]):
            state["current_agent"] = "network"
        elif any(word in content for word in ["search", "find", "look up", "what is", "who is", "news"]):
            state["current_agent"] = "research"
        elif any(word in content for word in ["weather", "time", "date", "remind", "timer", "calculate", "convert"]):
            state["current_agent"] = "utility"
        else:
            state["current_agent"] = "general"

        logger.debug("Routed to agent", agent=state["current_agent"])
        return state

    def agent_node(state: AgentState) -> AgentState:
        """Process the query using the LLM with tools."""
        messages = [SystemMessage(content=system_prompt)] + state["messages"]

        # Invoke LLM
        response = llm_with_tools.invoke(messages)

        return {
            **state,
            "messages": [response],
        }

    def should_continue(state: AgentState) -> Literal["tools", "end"]:
        """Determine if we should continue to tools or end."""
        messages = state["messages"]
        last_message = messages[-1]

        # If the LLM made tool calls, continue to tools
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            return "tools"

        return "end"

    def format_response(state: AgentState) -> AgentState:
        """Format the final response for speech output."""
        messages = state["messages"]
        last_message = messages[-1]

        if isinstance(last_message, AIMessage):
            state["final_response"] = last_message.content
        else:
            state["final_response"] = "I'm sorry, I couldn't process that request."

        return state

    # Build the graph
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("router", router_node)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tool_node)
    workflow.add_node("format", format_response)

    # Set entry point
    workflow.set_entry_point("router")

    # Add edges
    workflow.add_edge("router", "agent")
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            "end": "format",
        },
    )
    workflow.add_edge("tools", "agent")
    workflow.add_edge("format", END)

    # Compile the graph
    graph = workflow.compile()

    logger.info("Orchestrator graph compiled")

    return graph


class AssistantOrchestrator:
    """High-level orchestrator for the voice assistant."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._graph = None
        self._context: dict[str, Any] = {}

    async def initialize(self) -> None:
        """Initialize the orchestrator."""
        logger.info("Initializing assistant orchestrator")
        self._graph = create_orchestrator_graph(self.settings)
        logger.info("Assistant orchestrator ready")

    async def process(self, user_input: str) -> str:
        """
        Process user input and return a response.

        Args:
            user_input: The user's query or command

        Returns:
            The assistant's response
        """
        if not self._graph:
            raise RuntimeError("Orchestrator not initialized")

        logger.info("Processing user input", input=user_input[:100])

        # Create initial state
        initial_state: AgentState = {
            "messages": [HumanMessage(content=user_input)],
            "current_agent": "",
            "context": self._context,
            "final_response": None,
        }

        # Run the graph
        try:
            result = await self._run_graph(initial_state)
            response = result.get("final_response", "I'm sorry, something went wrong.")
            logger.info("Generated response", response=response[:100])
            return response

        except Exception as e:
            logger.error("Error processing request", error=str(e))
            return f"I encountered an error: {str(e)}"

    async def _run_graph(self, state: AgentState) -> AgentState:
        """Run the graph asynchronously."""
        import asyncio

        loop = asyncio.get_running_loop()

        # Run the synchronous graph in executor
        result = await loop.run_in_executor(
            None,
            lambda: self._graph.invoke(state),
        )

        return result

    def update_context(self, key: str, value: Any) -> None:
        """Update the conversation context."""
        self._context[key] = value

    def clear_context(self) -> None:
        """Clear the conversation context."""
        self._context.clear()
