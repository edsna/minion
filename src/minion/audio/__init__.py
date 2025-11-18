"""Audio processing modules for the Minion assistant."""

from minion.audio.wake_word import WakeWordDetector
from minion.audio.speech_to_text import SpeechToText
from minion.audio.text_to_speech import TextToSpeech
from minion.audio.audio_manager import AudioManager

__all__ = [
    "WakeWordDetector",
    "SpeechToText",
    "TextToSpeech",
    "AudioManager",
]
