"""Tests for configuration module."""

import pytest
from pathlib import Path

from minion.utils.config import Settings, get_settings


def test_default_settings():
    """Test default settings are created correctly."""
    settings = Settings()

    assert settings.app_name == "Minion Assistant"
    assert settings.debug is False
    assert settings.audio_sample_rate == 16000
    assert settings.stt_model == "base"
    assert settings.ollama_model == "llama3.2"


def test_custom_settings():
    """Test custom settings override defaults."""
    settings = Settings(
        debug=True,
        log_level="DEBUG",
        ollama_model="mistral",
    )

    assert settings.debug is True
    assert settings.log_level == "DEBUG"
    assert settings.ollama_model == "mistral"


def test_data_directories_created(tmp_path):
    """Test that data directories are created."""
    settings = Settings(
        data_dir=tmp_path / "minion",
        cache_dir=tmp_path / "minion" / "cache",
        models_dir=tmp_path / "minion" / "models",
    )

    assert settings.data_dir.exists()
    assert settings.cache_dir.exists()
    assert settings.models_dir.exists()


def test_wake_words_list():
    """Test wake words are properly handled as a list."""
    settings = Settings()

    assert isinstance(settings.wake_words, list)
    assert "hey minion" in settings.wake_words


def test_get_settings_caching():
    """Test that get_settings returns cached instance."""
    settings1 = get_settings()
    settings2 = get_settings()

    assert settings1 is settings2
