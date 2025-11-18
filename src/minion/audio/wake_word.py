"""Wake word detection module using OpenWakeWord."""

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from minion.utils.logger import LoggerMixin
from minion.utils.config import Settings


class WakeWordDetector(LoggerMixin):
    """Detects wake words in audio streams using OpenWakeWord."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._model = None
        self._is_running = False
        self._callbacks: list[Callable[[], None]] = []

    async def initialize(self) -> None:
        """Initialize the wake word detection model."""
        try:
            from openwakeword import Model
            from openwakeword.utils import download_models

            # Download models if not present
            model_path = self.settings.models_dir / "openwakeword"
            model_path.mkdir(parents=True, exist_ok=True)

            self.logger.info("Initializing wake word detector")

            # Download default models
            download_models()

            # Initialize model with default wake words
            self._model = Model(
                wakeword_models=[
                    "alexa",
                    "hey_jarvis",
                ],
                inference_framework="onnx",
            )

            self.logger.info("Wake word detector initialized", models=["alexa", "hey_jarvis"])

        except ImportError as e:
            self.logger.warning(
                "OpenWakeWord not available, using simple energy-based detection",
                error=str(e),
            )
            self._model = None

    def add_callback(self, callback: Callable[[], None]) -> None:
        """Add a callback to be called when wake word is detected."""
        self._callbacks.append(callback)

    def remove_callback(self, callback: Callable[[], None]) -> None:
        """Remove a previously added callback."""
        if callback in self._callbacks:
            self._callbacks.remove(callback)

    async def process_audio(self, audio_data: np.ndarray) -> dict[str, float]:
        """
        Process audio data and return wake word detection scores.

        Args:
            audio_data: Audio samples as numpy array (int16 or float32)

        Returns:
            Dictionary of wake word names to confidence scores
        """
        if self._model is None:
            # Fallback to energy-based detection
            return await self._energy_based_detection(audio_data)

        # Convert to correct format if needed
        if audio_data.dtype == np.float32:
            audio_data = (audio_data * 32767).astype(np.int16)

        # Run prediction
        prediction = self._model.predict(audio_data)

        # Check for wake word detection
        results = {}
        for wake_word, score in prediction.items():
            results[wake_word] = float(score)

            if score > self.settings.wake_word_sensitivity:
                self.logger.info("Wake word detected", word=wake_word, score=score)
                await self._trigger_callbacks()

        return results

    async def _energy_based_detection(self, audio_data: np.ndarray) -> dict[str, float]:
        """
        Simple energy-based detection fallback.

        This is a basic implementation that detects sudden increases in audio energy.
        """
        if audio_data.dtype == np.int16:
            audio_data = audio_data.astype(np.float32) / 32767.0

        # Calculate RMS energy
        energy = np.sqrt(np.mean(audio_data**2))

        # Threshold-based detection (very basic)
        threshold = 0.1
        if energy > threshold:
            return {"energy_trigger": float(energy)}

        return {"energy_trigger": 0.0}

    async def _trigger_callbacks(self) -> None:
        """Trigger all registered callbacks."""
        for callback in self._callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback()
                else:
                    callback()
            except Exception as e:
                self.logger.error("Callback error", error=str(e))

    def reset(self) -> None:
        """Reset the detector state."""
        if self._model is not None:
            self._model.reset()

    async def cleanup(self) -> None:
        """Clean up resources."""
        self._is_running = False
        self._callbacks.clear()
        self.logger.info("Wake word detector cleaned up")
