"""Integration tests for the Minion assistant."""

import pytest
from unittest.mock import patch, MagicMock, AsyncMock

from minion.main import MinionAssistant


class TestMinionAssistant:
    """Integration tests for the main assistant."""

    @pytest.mark.asyncio
    async def test_text_processing(self, settings):
        """Test text-based processing without audio."""
        assistant = MinionAssistant()
        assistant.settings = settings

        # Mock all components
        with patch.object(assistant.audio_manager, "initialize", new_callable=AsyncMock):
            with patch.object(assistant.orchestrator, "initialize", new_callable=AsyncMock):
                with patch.object(
                    assistant.orchestrator,
                    "process",
                    new_callable=AsyncMock,
                    return_value="Test response",
                ):
                    await assistant.initialize()

                    response = await assistant.process_text("What time is it?")
                    assert response == "Test response"

    @pytest.mark.asyncio
    async def test_exit_commands(self, settings):
        """Test that exit commands stop the assistant."""
        assistant = MinionAssistant()
        assistant.settings = settings
        assistant._is_running = True

        # Mock components
        mock_speak = AsyncMock()
        assistant.audio_manager.speak = mock_speak

        # Test various exit commands
        for cmd in ["goodbye", "bye", "exit", "quit", "stop"]:
            assistant._is_running = True
            assistant.audio_manager.listen_and_transcribe = AsyncMock(return_value=cmd)

            await assistant._handle_interaction()

            assert assistant._is_running is False
            mock_speak.assert_called()


class TestNetworkIntegration:
    """Integration tests for network device control."""

    @pytest.mark.asyncio
    async def test_device_discovery_and_control(self, settings):
        """Test discovering and controlling a device."""
        from minion.tools.network_control import NetworkDeviceTool, DeviceInfo

        tool = NetworkDeviceTool()

        # Mock a discovered device
        mock_device = DeviceInfo(
            name="Living Room TV",
            ip_address="192.168.1.100",
            device_type="MediaRenderer",
            manufacturer="Samsung",
            services=["AVTransport", "RenderingControl"],
            controllable=True,
        )
        tool._discovered_devices["192.168.1.100"] = mock_device

        # Test control
        with patch.object(tool, "_control_upnp", new_callable=AsyncMock) as mock_control:
            mock_control.return_value = {"success": True, "action": "power_off"}

            result = await tool.control_device("192.168.1.100", "power_off")

            assert result["success"] is True
            mock_control.assert_called_once()


class TestWebSearchIntegration:
    """Integration tests for web search."""

    @pytest.mark.asyncio
    async def test_web_search(self):
        """Test web search functionality."""
        from minion.tools.web_search import WebSearchTool

        tool = WebSearchTool()

        # Mock DuckDuckGo
        mock_results = [
            {
                "title": "Test Result",
                "href": "https://example.com",
                "body": "This is a test result.",
            }
        ]

        with patch("duckduckgo_search.DDGS") as mock_ddgs:
            mock_instance = MagicMock()
            mock_instance.__enter__ = MagicMock(return_value=mock_instance)
            mock_instance.__exit__ = MagicMock(return_value=False)
            mock_instance.text.return_value = mock_results
            mock_ddgs.return_value = mock_instance

            results = await tool.search("test query")

            assert len(results) == 1
            assert results[0]["title"] == "Test Result"
