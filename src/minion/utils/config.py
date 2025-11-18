"""Configuration management for the Minion assistant."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application settings
    app_name: str = "Minion Assistant"
    debug: bool = False
    log_level: str = "INFO"

    # Wake word settings
    wake_words: list[str] = Field(default=["hey minion", "hey bunny"])
    wake_word_sensitivity: float = 0.5
    wake_word_model: str = "alexa"  # Options: alexa, hey_jarvis, etc.

    # Audio settings
    audio_sample_rate: int = 16000
    audio_channels: int = 1
    audio_chunk_size: int = 1024
    vad_aggressiveness: int = 3  # 0-3, higher = more aggressive
    silence_timeout: float = 2.0  # seconds of silence to stop recording
    max_recording_duration: float = 30.0  # max seconds to record

    # Speech-to-text settings
    stt_model: str = "base"  # tiny, base, small, medium, large
    stt_language: str = "en"
    stt_device: str = "cpu"  # cpu or cuda
    use_faster_whisper: bool = True

    # Text-to-speech settings
    tts_engine: Literal["pyttsx3", "edge-tts"] = "edge-tts"
    tts_voice: str = "en-US-GuyNeural"  # Edge TTS voice
    tts_rate: int = 150  # pyttsx3 rate

    # LLM settings
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    llm_temperature: float = 0.7
    llm_max_tokens: int = 2048

    # Network device settings
    network_scan_timeout: float = 5.0
    upnp_timeout: float = 3.0
    mqtt_broker: str = "localhost"
    mqtt_port: int = 1883

    # Data directories
    data_dir: Path = Field(default=Path.home() / ".minion")
    cache_dir: Path = Field(default=Path.home() / ".minion" / "cache")
    models_dir: Path = Field(default=Path.home() / ".minion" / "models")

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Ensure directories exist
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
