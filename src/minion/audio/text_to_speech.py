"""Text-to-speech module with multiple engine support."""

import asyncio
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from minion.utils.logger import LoggerMixin
from minion.utils.config import Settings


class TextToSpeech(LoggerMixin):
    """Converts text to speech using various TTS engines."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._engine = None
        self._engine_type = settings.tts_engine

    async def initialize(self) -> None:
        """Initialize the TTS engine."""
        self.logger.info("Initializing TTS", engine=self._engine_type)

        if self._engine_type == "pyttsx3":
            await self._init_pyttsx3()
        elif self._engine_type == "edge-tts":
            # Edge TTS doesn't need initialization
            pass
        else:
            raise ValueError(f"Unknown TTS engine: {self._engine_type}")

        self.logger.info("TTS initialized")

    async def _init_pyttsx3(self) -> None:
        """Initialize pyttsx3 engine."""
        import pyttsx3

        loop = asyncio.get_running_loop()
        self._engine = await loop.run_in_executor(None, pyttsx3.init)

        # Configure voice
        await loop.run_in_executor(
            None,
            lambda: self._engine.setProperty("rate", self.settings.tts_rate),
        )

    async def speak(self, text: str) -> None:
        """
        Speak the given text.

        Args:
            text: Text to speak
        """
        if not text:
            return

        self.logger.debug("Speaking", text=text[:100])

        if self._engine_type == "edge-tts":
            await self._speak_edge_tts(text)
        elif self._engine_type == "pyttsx3":
            await self._speak_pyttsx3(text)

    async def _speak_edge_tts(self, text: str) -> None:
        """Speak using Edge TTS."""
        import edge_tts
        import sounddevice as sd
        import soundfile as sf

        # Create temporary file for audio
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            temp_path = Path(f.name)

        try:
            # Generate speech
            communicate = edge_tts.Communicate(text, self.settings.tts_voice)
            await communicate.save(str(temp_path))

            # Play audio
            data, sample_rate = sf.read(str(temp_path))
            sd.play(data, sample_rate)
            sd.wait()

        finally:
            # Clean up temp file
            if temp_path.exists():
                temp_path.unlink()

    async def _speak_pyttsx3(self, text: str) -> None:
        """Speak using pyttsx3."""
        if self._engine is None:
            raise RuntimeError("TTS engine not initialized")

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            None,
            lambda: self._engine.say(text) or self._engine.runAndWait(),
        )

    async def save_to_file(self, text: str, output_path: Path) -> None:
        """
        Save speech to an audio file.

        Args:
            text: Text to convert to speech
            output_path: Path to save the audio file
        """
        if self._engine_type == "edge-tts":
            import edge_tts

            communicate = edge_tts.Communicate(text, self.settings.tts_voice)
            await communicate.save(str(output_path))

        elif self._engine_type == "pyttsx3":
            if self._engine is None:
                raise RuntimeError("TTS engine not initialized")

            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                None,
                lambda: self._engine.save_to_file(text, str(output_path)),
            )
            await loop.run_in_executor(None, self._engine.runAndWait)

    async def list_voices(self) -> list[dict[str, str]]:
        """
        List available voices.

        Returns:
            List of voice information dictionaries
        """
        if self._engine_type == "edge-tts":
            import edge_tts

            voices = await edge_tts.list_voices()
            return [
                {
                    "id": v["ShortName"],
                    "name": v["FriendlyName"],
                    "language": v["Locale"],
                    "gender": v["Gender"],
                }
                for v in voices
            ]

        elif self._engine_type == "pyttsx3":
            if self._engine is None:
                return []

            voices = self._engine.getProperty("voices")
            return [
                {
                    "id": v.id,
                    "name": v.name,
                    "language": getattr(v, "languages", ["unknown"])[0]
                    if hasattr(v, "languages")
                    else "unknown",
                }
                for v in voices
            ]

        return []

    async def cleanup(self) -> None:
        """Clean up resources."""
        if self._engine_type == "pyttsx3" and self._engine is not None:
            self._engine.stop()
        self._engine = None
        self.logger.info("TTS cleaned up")
