"""Tests for audio modules."""

import pytest
import numpy as np
from unittest.mock import patch, MagicMock, AsyncMock

from minion.audio.wake_word import WakeWordDetector
from minion.audio.speech_to_text import SpeechToText
from minion.audio.text_to_speech import TextToSpeech


class TestWakeWordDetector:
    """Tests for wake word detection."""

    @pytest.mark.asyncio
    async def test_initialization(self, settings):
        """Test wake word detector initialization."""
        detector = WakeWordDetector(settings)

        # Mock the openwakeword import
        with patch.dict("sys.modules", {"openwakeword": MagicMock()}):
            with patch("openwakeword.Model"):
                with patch("openwakeword.utils.download_models"):
                    await detector.initialize()

    @pytest.mark.asyncio
    async def test_callback_registration(self, settings):
        """Test callback registration."""
        detector = WakeWordDetector(settings)

        callback = MagicMock()
        detector.add_callback(callback)

        assert callback in detector._callbacks

        detector.remove_callback(callback)
        assert callback not in detector._callbacks

    @pytest.mark.asyncio
    async def test_energy_based_detection(self, settings, mock_audio_stream):
        """Test energy-based detection fallback."""
        detector = WakeWordDetector(settings)

        # Test with silent audio
        result = await detector._energy_based_detection(mock_audio_stream)
        assert "energy_trigger" in result

    @pytest.mark.asyncio
    async def test_cleanup(self, settings):
        """Test cleanup."""
        detector = WakeWordDetector(settings)
        callback = MagicMock()
        detector.add_callback(callback)

        await detector.cleanup()
        assert len(detector._callbacks) == 0


class TestSpeechToText:
    """Tests for speech-to-text."""

    @pytest.mark.asyncio
    async def test_transcribe_empty_audio(self, settings):
        """Test transcription with empty audio."""
        stt = SpeechToText(settings)

        # Mock whisper
        mock_model = MagicMock()
        mock_model.transcribe.return_value = {
            "text": "",
            "language": "en",
            "segments": [],
        }

        with patch("whisper.load_model", return_value=mock_model):
            await stt.initialize()

        empty_audio = np.array([], dtype=np.float32)

        # Should handle empty audio gracefully
        with pytest.raises(Exception):
            await stt.transcribe(empty_audio)

    @pytest.mark.asyncio
    async def test_cleanup(self, settings):
        """Test cleanup."""
        stt = SpeechToText(settings)
        stt._model = MagicMock()

        await stt.cleanup()
        assert stt._model is None


class TestTextToSpeech:
    """Tests for text-to-speech."""

    @pytest.mark.asyncio
    async def test_initialization_pyttsx3(self, settings):
        """Test pyttsx3 TTS initialization."""
        settings.tts_engine = "pyttsx3"
        tts = TextToSpeech(settings)

        mock_engine = MagicMock()
        with patch("pyttsx3.init", return_value=mock_engine):
            await tts.initialize()

        assert tts._engine is mock_engine

    @pytest.mark.asyncio
    async def test_speak_empty_text(self, settings):
        """Test speaking empty text does nothing."""
        settings.tts_engine = "pyttsx3"
        tts = TextToSpeech(settings)

        # Should not raise
        await tts.speak("")

    @pytest.mark.asyncio
    async def test_cleanup(self, settings):
        """Test cleanup."""
        settings.tts_engine = "pyttsx3"
        tts = TextToSpeech(settings)

        mock_engine = MagicMock()
        tts._engine = mock_engine

        await tts.cleanup()
        mock_engine.stop.assert_called_once()
        assert tts._engine is None
