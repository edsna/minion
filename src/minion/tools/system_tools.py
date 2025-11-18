"""System utility tools for the assistant."""

import asyncio
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from langchain_core.tools import tool

from minion.utils.logger import get_logger

logger = get_logger(__name__)


class SystemTools:
    """Collection of system utility tools."""

    def __init__(self):
        self._reminders: list[dict[str, Any]] = []
        self._timers: list[dict[str, Any]] = []

    def get_current_time(self, timezone: str = "UTC") -> dict[str, str]:
        """Get the current time in specified timezone."""
        try:
            tz = ZoneInfo(timezone)
            now = datetime.now(tz)
            return {
                "time": now.strftime("%H:%M:%S"),
                "date": now.strftime("%Y-%m-%d"),
                "day": now.strftime("%A"),
                "timezone": timezone,
                "iso": now.isoformat(),
            }
        except Exception as e:
            logger.error("Error getting time", error=str(e))
            return {"error": str(e)}

    def add_reminder(
        self,
        message: str,
        remind_at: datetime | None = None,
        delay_minutes: int | None = None,
    ) -> dict[str, Any]:
        """Add a reminder."""
        now = datetime.now()

        if remind_at:
            target_time = remind_at
        elif delay_minutes:
            target_time = now + timedelta(minutes=delay_minutes)
        else:
            target_time = now + timedelta(minutes=5)

        reminder = {
            "id": len(self._reminders) + 1,
            "message": message,
            "created_at": now.isoformat(),
            "remind_at": target_time.isoformat(),
            "completed": False,
        }
        self._reminders.append(reminder)

        logger.info("Reminder added", reminder_id=reminder["id"])
        return reminder

    def get_reminders(self) -> list[dict[str, Any]]:
        """Get all active reminders."""
        return [r for r in self._reminders if not r["completed"]]

    def complete_reminder(self, reminder_id: int) -> bool:
        """Mark a reminder as completed."""
        for reminder in self._reminders:
            if reminder["id"] == reminder_id:
                reminder["completed"] = True
                return True
        return False


# Global instance
_system_tools = SystemTools()


@tool
def get_time_tool(timezone: str = "UTC") -> str:
    """
    Get the current time and date.

    Args:
        timezone: Timezone name (e.g., 'UTC', 'US/Eastern', 'Europe/London')

    Returns:
        Current time, date, and day of the week.
    """
    result = _system_tools.get_current_time(timezone)

    if "error" in result:
        return f"Error getting time: {result['error']}"

    return (
        f"Current time in {result['timezone']}:\n"
        f"Time: {result['time']}\n"
        f"Date: {result['date']}\n"
        f"Day: {result['day']}"
    )


@tool
async def get_weather_tool(location: str) -> str:
    """
    Get current weather for a location.

    Note: This uses web search to find weather information.

    Args:
        location: City name or location (e.g., 'New York', 'London, UK')

    Returns:
        Current weather information for the location.
    """
    from minion.tools.web_search import _web_search_tool

    # Search for weather
    query = f"weather in {location}"
    results = await _web_search_tool.search(query, max_results=3)

    if not results:
        return f"Could not find weather information for {location}"

    # Format weather info from search results
    output = f"Weather information for {location}:\n\n"
    for result in results:
        if "weather" in result["title"].lower() or "weather" in result["snippet"].lower():
            output += f"{result['snippet']}\n\n"
            output += f"Source: {result['url']}\n"
            break
    else:
        output += results[0]["snippet"]

    return output


@tool
def set_reminder_tool(message: str, minutes: int = 5) -> str:
    """
    Set a reminder for later.

    Args:
        message: The reminder message
        minutes: Number of minutes from now (default: 5)

    Returns:
        Confirmation of the reminder being set.
    """
    reminder = _system_tools.add_reminder(message, delay_minutes=minutes)

    return (
        f"Reminder set!\n"
        f"Message: {reminder['message']}\n"
        f"Will remind at: {reminder['remind_at']}"
    )


@tool
def get_reminders_tool() -> str:
    """
    Get all active reminders.

    Returns:
        List of pending reminders.
    """
    reminders = _system_tools.get_reminders()

    if not reminders:
        return "No active reminders."

    output = "Active reminders:\n\n"
    for r in reminders:
        output += f"- [{r['id']}] {r['message']}\n"
        output += f"  Remind at: {r['remind_at']}\n\n"

    return output


@tool
def calculate_tool(expression: str) -> str:
    """
    Perform a mathematical calculation.

    Args:
        expression: Mathematical expression to evaluate
                   (e.g., '2 + 2', '100 * 0.15', 'sqrt(16)')

    Returns:
        Result of the calculation.
    """
    import math

    # Safe evaluation context
    safe_dict = {
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "sum": sum,
        "pow": pow,
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "log": math.log,
        "log10": math.log10,
        "exp": math.exp,
        "pi": math.pi,
        "e": math.e,
    }

    try:
        # Basic safety check
        forbidden = ["import", "exec", "eval", "open", "__", "os", "sys"]
        if any(f in expression.lower() for f in forbidden):
            return "Invalid expression: contains forbidden terms"

        result = eval(expression, {"__builtins__": {}}, safe_dict)
        return f"{expression} = {result}"

    except Exception as e:
        return f"Error calculating '{expression}': {str(e)}"


@tool
def convert_units_tool(value: float, from_unit: str, to_unit: str) -> str:
    """
    Convert between common units.

    Args:
        value: The numeric value to convert
        from_unit: Source unit (e.g., 'km', 'miles', 'celsius', 'fahrenheit')
        to_unit: Target unit

    Returns:
        Converted value with units.
    """
    # Conversion factors
    conversions = {
        # Length
        ("km", "miles"): lambda x: x * 0.621371,
        ("miles", "km"): lambda x: x * 1.60934,
        ("m", "ft"): lambda x: x * 3.28084,
        ("ft", "m"): lambda x: x * 0.3048,
        ("cm", "inches"): lambda x: x * 0.393701,
        ("inches", "cm"): lambda x: x * 2.54,
        # Temperature
        ("celsius", "fahrenheit"): lambda x: x * 9 / 5 + 32,
        ("fahrenheit", "celsius"): lambda x: (x - 32) * 5 / 9,
        ("celsius", "kelvin"): lambda x: x + 273.15,
        ("kelvin", "celsius"): lambda x: x - 273.15,
        # Weight
        ("kg", "lbs"): lambda x: x * 2.20462,
        ("lbs", "kg"): lambda x: x * 0.453592,
        ("g", "oz"): lambda x: x * 0.035274,
        ("oz", "g"): lambda x: x * 28.3495,
        # Volume
        ("liters", "gallons"): lambda x: x * 0.264172,
        ("gallons", "liters"): lambda x: x * 3.78541,
    }

    key = (from_unit.lower(), to_unit.lower())
    if key in conversions:
        result = conversions[key](value)
        return f"{value} {from_unit} = {result:.4f} {to_unit}"

    return f"Unknown conversion: {from_unit} to {to_unit}"
