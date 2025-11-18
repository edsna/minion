"""Tests for agent modules."""

import pytest
from unittest.mock import patch, MagicMock, AsyncMock

from langchain_core.messages import AIMessage, HumanMessage

from minion.agents.orchestrator import AssistantOrchestrator, AgentState


class TestAssistantOrchestrator:
    """Tests for the main orchestrator."""

    @pytest.mark.asyncio
    async def test_initialization(self, settings):
        """Test orchestrator initialization."""
        with patch("minion.agents.orchestrator.ChatOllama"):
            orchestrator = AssistantOrchestrator(settings)
            await orchestrator.initialize()

            assert orchestrator._graph is not None

    @pytest.mark.asyncio
    async def test_process_without_init(self, settings):
        """Test that processing without init raises error."""
        orchestrator = AssistantOrchestrator(settings)

        with pytest.raises(RuntimeError):
            await orchestrator.process("test")

    def test_update_context(self, settings):
        """Test context updates."""
        orchestrator = AssistantOrchestrator(settings)

        orchestrator.update_context("key", "value")
        assert orchestrator._context["key"] == "value"

    def test_clear_context(self, settings):
        """Test context clearing."""
        orchestrator = AssistantOrchestrator(settings)

        orchestrator.update_context("key", "value")
        orchestrator.clear_context()

        assert len(orchestrator._context) == 0


class TestAgentState:
    """Tests for agent state management."""

    def test_state_creation(self):
        """Test creating an agent state."""
        state: AgentState = {
            "messages": [HumanMessage(content="test")],
            "current_agent": "general",
            "context": {},
            "final_response": None,
        }

        assert len(state["messages"]) == 1
        assert state["current_agent"] == "general"

    def test_state_with_response(self):
        """Test state with final response."""
        state: AgentState = {
            "messages": [
                HumanMessage(content="test"),
                AIMessage(content="response"),
            ],
            "current_agent": "general",
            "context": {"key": "value"},
            "final_response": "Final answer",
        }

        assert state["final_response"] == "Final answer"
        assert state["context"]["key"] == "value"
