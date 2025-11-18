"""Pytest configuration and fixtures."""

import pytest
import asyncio
from unittest.mock import MagicMock, AsyncMock

from minion.utils.config import Settings


@pytest.fixture
def settings():
    """Create test settings."""
    return Settings(
        debug=True,
        log_level="DEBUG",
        ollama_host="http://localhost:11434",
        ollama_model="llama3.2",
        stt_model="tiny",  # Use tiny model for faster tests
        use_faster_whisper=False,
        tts_engine="pyttsx3",
    )


@pytest.fixture
def event_loop():
    """Create event loop for async tests."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def mock_audio_stream():
    """Mock audio stream for testing."""
    import numpy as np

    # Generate 1 second of silence
    sample_rate = 16000
    duration = 1.0
    samples = int(sample_rate * duration)
    audio_data = np.zeros(samples, dtype=np.float32)

    return audio_data


@pytest.fixture
def mock_speech_audio():
    """Mock audio with simulated speech."""
    import numpy as np

    sample_rate = 16000
    duration = 2.0
    samples = int(sample_rate * duration)

    # Generate some noise to simulate speech
    t = np.linspace(0, duration, samples)
    audio_data = 0.3 * np.sin(2 * np.pi * 440 * t)  # 440 Hz tone
    audio_data = audio_data.astype(np.float32)

    return audio_data


@pytest.fixture
def mock_ollama_response():
    """Mock Ollama LLM response."""
    return MagicMock(
        content="This is a test response from the assistant.",
        tool_calls=[],
    )
