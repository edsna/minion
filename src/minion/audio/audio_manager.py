"""Audio manager that coordinates wake word detection, recording, and playback."""

import asyncio
from collections.abc import AsyncGenerator
from typing import Any

import numpy as np
import sounddevice as sd

from minion.utils.logger import LoggerMixin
from minion.utils.config import Settings
from minion.audio.wake_word import WakeWordDetector
from minion.audio.speech_to_text import SpeechToText
from minion.audio.text_to_speech import TextToSpeech


class AudioManager(LoggerMixin):
    """Manages all audio input/output for the assistant."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.wake_word_detector = WakeWordDetector(settings)
        self.stt = SpeechToText(settings)
        self.tts = TextToSpeech(settings)

        self._is_running = False
        self._is_listening = False
        self._audio_queue: asyncio.Queue[np.ndarray] = asyncio.Queue()
        self._stream = None

    async def initialize(self) -> None:
        """Initialize all audio components."""
        self.logger.info("Initializing audio manager")

        await asyncio.gather(
            self.wake_word_detector.initialize(),
            self.stt.initialize(),
            self.tts.initialize(),
        )

        self.logger.info("Audio manager initialized")

    async def start(self) -> None:
        """Start the audio input stream."""
        if self._is_running:
            return

        self._is_running = True

        def audio_callback(indata, frames, time, status):
            if status:
                self.logger.warning("Audio callback status", status=str(status))

            # Copy audio data to queue
            audio_data = indata.copy().flatten()
            try:
                self._audio_queue.put_nowait(audio_data)
            except asyncio.QueueFull:
                pass  # Drop frames if queue is full

        # Start audio input stream
        self._stream = sd.InputStream(
            samplerate=self.settings.audio_sample_rate,
            channels=self.settings.audio_channels,
            dtype=np.float32,
            blocksize=self.settings.audio_chunk_size,
            callback=audio_callback,
        )
        self._stream.start()

        self.logger.info("Audio stream started")

    async def stop(self) -> None:
        """Stop the audio input stream."""
        self._is_running = False

        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

        self.logger.info("Audio stream stopped")

    async def listen_for_wake_word(self) -> bool:
        """
        Listen for wake word activation.

        Returns:
            True if wake word detected, False if stopped
        """
        self.logger.debug("Listening for wake word")

        while self._is_running:
            try:
                audio_data = await asyncio.wait_for(
                    self._audio_queue.get(),
                    timeout=0.1,
                )

                # Process through wake word detector
                scores = await self.wake_word_detector.process_audio(audio_data)

                # Check for detection
                for word, score in scores.items():
                    if score > self.settings.wake_word_sensitivity:
                        self.logger.info("Wake word activated", word=word)
                        self.wake_word_detector.reset()
                        return True

            except asyncio.TimeoutError:
                continue
            except Exception as e:
                self.logger.error("Error in wake word detection", error=str(e))

        return False

    async def record_speech(self) -> np.ndarray:
        """
        Record speech after wake word detection.

        Uses VAD (Voice Activity Detection) to determine when speech ends.

        Returns:
            Recorded audio as numpy array
        """
        import webrtcvad

        self.logger.info("Recording speech")

        vad = webrtcvad.Vad(self.settings.vad_aggressiveness)
        audio_buffer = []
        silence_frames = 0
        max_silence_frames = int(
            self.settings.silence_timeout
            * self.settings.audio_sample_rate
            / self.settings.audio_chunk_size
        )
        max_frames = int(
            self.settings.max_recording_duration
            * self.settings.audio_sample_rate
            / self.settings.audio_chunk_size
        )

        frame_count = 0
        speech_started = False

        while self._is_running and frame_count < max_frames:
            try:
                audio_data = await asyncio.wait_for(
                    self._audio_queue.get(),
                    timeout=0.1,
                )

                # Convert to int16 for VAD
                audio_int16 = (audio_data * 32767).astype(np.int16)

                # Check if frame contains speech
                # VAD requires specific frame sizes: 10, 20, or 30 ms
                frame_duration_ms = 30
                frame_size = int(self.settings.audio_sample_rate * frame_duration_ms / 1000)

                is_speech = False
                for i in range(0, len(audio_int16) - frame_size + 1, frame_size):
                    frame = audio_int16[i : i + frame_size].tobytes()
                    try:
                        if vad.is_speech(frame, self.settings.audio_sample_rate):
                            is_speech = True
                            break
                    except Exception:
                        # VAD can fail on some frames
                        pass

                if is_speech:
                    speech_started = True
                    silence_frames = 0
                    audio_buffer.append(audio_data)
                elif speech_started:
                    silence_frames += 1
                    audio_buffer.append(audio_data)

                    if silence_frames >= max_silence_frames:
                        self.logger.debug("Speech ended (silence detected)")
                        break

                frame_count += 1

            except asyncio.TimeoutError:
                continue
            except Exception as e:
                self.logger.error("Error recording speech", error=str(e))
                break

        if not audio_buffer:
            return np.array([], dtype=np.float32)

        recorded_audio = np.concatenate(audio_buffer)
        duration = len(recorded_audio) / self.settings.audio_sample_rate
        self.logger.info("Speech recorded", duration=f"{duration:.2f}s")

        return recorded_audio

    async def transcribe(self, audio_data: np.ndarray) -> str:
        """
        Transcribe recorded audio to text.

        Args:
            audio_data: Audio data as numpy array

        Returns:
            Transcribed text
        """
        if len(audio_data) == 0:
            return ""

        result = await self.stt.transcribe(audio_data)
        return result.get("text", "")

    async def speak(self, text: str) -> None:
        """
        Speak the given text.

        Args:
            text: Text to speak
        """
        await self.tts.speak(text)

    async def listen_and_transcribe(self) -> str:
        """
        Record speech and transcribe it.

        Returns:
            Transcribed text
        """
        audio_data = await self.record_speech()
        return await self.transcribe(audio_data)

    async def cleanup(self) -> None:
        """Clean up all audio resources."""
        await self.stop()

        await asyncio.gather(
            self.wake_word_detector.cleanup(),
            self.stt.cleanup(),
            self.tts.cleanup(),
        )

        self.logger.info("Audio manager cleaned up")
