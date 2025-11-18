"""Tests for tool modules."""

import pytest
from unittest.mock import patch, MagicMock, AsyncMock

from minion.tools.system_tools import (
    SystemTools,
    get_time_tool,
    calculate_tool,
    convert_units_tool,
)


class TestSystemTools:
    """Tests for system utility tools."""

    def test_get_current_time(self):
        """Test getting current time."""
        tools = SystemTools()
        result = tools.get_current_time("UTC")

        assert "time" in result
        assert "date" in result
        assert "day" in result
        assert result["timezone"] == "UTC"

    def test_get_current_time_different_timezone(self):
        """Test getting time in different timezone."""
        tools = SystemTools()
        result = tools.get_current_time("US/Eastern")

        assert result["timezone"] == "US/Eastern"

    def test_add_reminder(self):
        """Test adding a reminder."""
        tools = SystemTools()
        reminder = tools.add_reminder("Test reminder", delay_minutes=10)

        assert reminder["message"] == "Test reminder"
        assert reminder["completed"] is False
        assert "remind_at" in reminder

    def test_get_reminders(self):
        """Test getting active reminders."""
        tools = SystemTools()
        tools.add_reminder("Reminder 1")
        tools.add_reminder("Reminder 2")

        reminders = tools.get_reminders()
        assert len(reminders) == 2

    def test_complete_reminder(self):
        """Test completing a reminder."""
        tools = SystemTools()
        reminder = tools.add_reminder("Test")

        result = tools.complete_reminder(reminder["id"])
        assert result is True

        reminders = tools.get_reminders()
        assert len(reminders) == 0


def test_calculate_tool_basic():
    """Test basic calculations."""
    result = calculate_tool.invoke({"expression": "2 + 2"})
    assert "4" in result


def test_calculate_tool_complex():
    """Test complex calculations."""
    result = calculate_tool.invoke({"expression": "sqrt(16) + pow(2, 3)"})
    assert "12" in result


def test_calculate_tool_forbidden():
    """Test that forbidden expressions are rejected."""
    result = calculate_tool.invoke({"expression": "import os"})
    assert "Invalid" in result or "forbidden" in result.lower()


def test_convert_units_temperature():
    """Test temperature conversion."""
    result = convert_units_tool.invoke({
        "value": 100,
        "from_unit": "celsius",
        "to_unit": "fahrenheit",
    })
    assert "212" in result


def test_convert_units_length():
    """Test length conversion."""
    result = convert_units_tool.invoke({
        "value": 1,
        "from_unit": "km",
        "to_unit": "miles",
    })
    assert "0.6" in result


def test_convert_units_unknown():
    """Test unknown unit conversion."""
    result = convert_units_tool.invoke({
        "value": 1,
        "from_unit": "unknown",
        "to_unit": "also_unknown",
    })
    assert "Unknown" in result
