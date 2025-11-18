"""Network agent for device discovery and control."""

from typing import Any

from langchain_core.messages import SystemMessage
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent

from minion.utils.logger import get_logger
from minion.utils.config import Settings
from minion.tools.network_control import discover_devices_tool, control_device_tool

logger = get_logger(__name__)


def create_network_agent(settings: Settings):
    """
    Create a specialized network agent for device control tasks.

    Args:
        settings: Application settings

    Returns:
        A ReAct agent for network device control
    """
    # Initialize LLM
    llm = ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_host,
        temperature=0.3,  # Lower temperature for more deterministic control
    )

    # Network-specific tools
    tools = [
        discover_devices_tool,
        control_device_tool,
    ]

    # System prompt for network agent
    system_prompt = """You are a network device control specialist.

Your job is to:
1. Discover devices on the local network (TVs, speakers, smart devices)
2. Identify the correct device based on user descriptions
3. Control devices (power on/off, volume, etc.)

When controlling devices:
1. If you don't know what devices are available, discover them first
2. Match user descriptions to discovered devices (e.g., "the TV" -> the device with TV in its name)
3. Perform the requested action
4. Confirm the action was successful

Available actions:
- power_on: Turn on the device
- power_off: Turn off the device
- pause: Pause playback
- volume_up: Increase volume
- volume_down: Decrease volume
- mute: Mute audio
- unmute: Unmute audio

Be precise with device selection and clear about what actions you take."""

    # Create the agent
    agent = create_react_agent(
        llm,
        tools,
        state_modifier=SystemMessage(content=system_prompt),
    )

    logger.info("Network agent created")

    return agent


class NetworkAgent:
    """Wrapper class for the network agent."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._agent = None
        self._discovered_devices: dict[str, Any] = {}

    async def initialize(self) -> None:
        """Initialize the agent."""
        self._agent = create_network_agent(self.settings)
        logger.info("Network agent initialized")

    async def control(self, command: str) -> str:
        """
        Process a network device control command.

        Args:
            command: User's control command

        Returns:
            Result of the control action
        """
        if not self._agent:
            raise RuntimeError("Agent not initialized")

        from langchain_core.messages import HumanMessage

        result = self._agent.invoke({
            "messages": [HumanMessage(content=command)],
        })

        # Extract the final response
        messages = result.get("messages", [])
        if messages:
            return messages[-1].content

        return "Unable to process network command."

    async def discover(self) -> str:
        """
        Discover devices on the network.

        Returns:
            List of discovered devices
        """
        return await self.control("Discover all devices on the network")

    async def list_devices(self) -> list[dict[str, Any]]:
        """
        Get the list of discovered devices.

        Returns:
            List of device information dictionaries
        """
        from minion.tools.network_control import _network_tool

        return [d.model_dump() for d in _network_tool.get_discovered_devices()]
