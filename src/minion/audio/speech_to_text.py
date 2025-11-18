"""Speech-to-text module using Whisper."""

import asyncio
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from minion.utils.logger import LoggerMixin
from minion.utils.config import Settings


class SpeechToText(LoggerMixin):
    """Converts speech to text using Whisper models."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._model = None
        self._use_faster_whisper = settings.use_faster_whisper

    async def initialize(self) -> None:
        """Initialize the speech-to-text model."""
        self.logger.info(
            "Initializing STT",
            model=self.settings.stt_model,
            device=self.settings.stt_device,
            faster_whisper=self._use_faster_whisper,
        )

        if self._use_faster_whisper:
            await self._init_faster_whisper()
        else:
            await self._init_whisper()

        self.logger.info("STT initialized")

    async def _init_faster_whisper(self) -> None:
        """Initialize faster-whisper model."""
        try:
            from faster_whisper import WhisperModel

            # Run in executor to avoid blocking
            loop = asyncio.get_running_loop()
            self._model = await loop.run_in_executor(
                None,
                lambda: WhisperModel(
                    self.settings.stt_model,
                    device=self.settings.stt_device,
                    compute_type="int8" if self.settings.stt_device == "cpu" else "float16",
                ),
            )
        except ImportError:
            self.logger.warning("faster-whisper not available, falling back to whisper")
            self._use_faster_whisper = False
            await self._init_whisper()

    async def _init_whisper(self) -> None:
        """Initialize OpenAI whisper model."""
        import whisper

        loop = asyncio.get_running_loop()
        self._model = await loop.run_in_executor(
            None,
            lambda: whisper.load_model(
                self.settings.stt_model,
                device=self.settings.stt_device,
            ),
        )

    async def transcribe(
        self,
        audio_data: np.ndarray,
        language: str | None = None,
    ) -> dict[str, Any]:
        """
        Transcribe audio data to text.

        Args:
            audio_data: Audio samples as numpy array
            language: Language code (e.g., 'en', 'es') or None for auto-detect

        Returns:
            Dictionary with 'text', 'language', and 'segments'
        """
        if self._model is None:
            raise RuntimeError("STT model not initialized")

        # Ensure correct audio format (float32, 16kHz)
        if audio_data.dtype == np.int16:
            audio_data = audio_data.astype(np.float32) / 32767.0

        language = language or self.settings.stt_language

        loop = asyncio.get_running_loop()

        if self._use_faster_whisper:
            result = await loop.run_in_executor(
                None,
                lambda: self._transcribe_faster_whisper(audio_data, language),
            )
        else:
            result = await loop.run_in_executor(
                None,
                lambda: self._transcribe_whisper(audio_data, language),
            )

        self.logger.debug("Transcription complete", text=result.get("text", "")[:100])
        return result

    def _transcribe_faster_whisper(
        self,
        audio_data: np.ndarray,
        language: str,
    ) -> dict[str, Any]:
        """Transcribe using faster-whisper."""
        segments, info = self._model.transcribe(
            audio_data,
            language=language if language != "auto" else None,
            beam_size=5,
            vad_filter=True,
        )

        segments_list = list(segments)
        text = " ".join(segment.text.strip() for segment in segments_list)

        return {
            "text": text,
            "language": info.language,
            "language_probability": info.language_probability,
            "segments": [
                {
                    "start": s.start,
                    "end": s.end,
                    "text": s.text,
                }
                for s in segments_list
            ],
        }

    def _transcribe_whisper(
        self,
        audio_data: np.ndarray,
        language: str,
    ) -> dict[str, Any]:
        """Transcribe using OpenAI whisper."""
        result = self._model.transcribe(
            audio_data,
            language=language if language != "auto" else None,
            fp16=self.settings.stt_device != "cpu",
        )

        return {
            "text": result["text"].strip(),
            "language": result.get("language", language),
            "segments": [
                {
                    "start": s["start"],
                    "end": s["end"],
                    "text": s["text"],
                }
                for s in result.get("segments", [])
            ],
        }

    async def transcribe_file(self, audio_path: Path) -> dict[str, Any]:
        """
        Transcribe an audio file to text.

        Args:
            audio_path: Path to audio file

        Returns:
            Dictionary with transcription results
        """
        import soundfile as sf

        # Load audio file
        audio_data, sample_rate = sf.read(str(audio_path))

        # Resample if needed
        if sample_rate != 16000:
            from scipy import signal

            # Calculate resampling ratio
            num_samples = int(len(audio_data) * 16000 / sample_rate)
            audio_data = signal.resample(audio_data, num_samples)

        return await self.transcribe(audio_data)

    async def cleanup(self) -> None:
        """Clean up resources."""
        self._model = None
        self.logger.info("STT cleaned up")
