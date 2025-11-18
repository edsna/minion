"""Main entry point for the Minion voice assistant."""

import asyncio
import signal
import sys
from typing import Any

from minion.utils.logger import setup_logger, get_logger
from minion.utils.config import get_settings
from minion.audio import AudioManager
from minion.agents.orchestrator import AssistantOrchestrator


class MinionAssistant:
    """Main voice assistant application."""

    def __init__(self):
        self.settings = get_settings()
        self.audio_manager = AudioManager(self.settings)
        self.orchestrator = AssistantOrchestrator(self.settings)
        self._is_running = False
        self._logger = get_logger(__name__)

    async def initialize(self) -> None:
        """Initialize all components."""
        self._logger.info("Initializing Minion Assistant")

        # Initialize components
        await asyncio.gather(
            self.audio_manager.initialize(),
            self.orchestrator.initialize(),
        )

        self._logger.info("Minion Assistant initialized")

    async def start(self) -> None:
        """Start the assistant and enter the main loop."""
        if self._is_running:
            return

        self._is_running = True

        # Start audio stream
        await self.audio_manager.start()

        # Play startup sound/message
        await self.audio_manager.speak("Minion assistant is ready. Say hey minion to wake me up.")

        self._logger.info("Minion Assistant started - listening for wake word")

        # Main loop
        while self._is_running:
            try:
                # Wait for wake word
                detected = await self.audio_manager.listen_for_wake_word()

                if not detected:
                    continue

                # Wake word detected - start interaction
                await self._handle_interaction()

            except asyncio.CancelledError:
                break
            except Exception as e:
                self._logger.error("Error in main loop", error=str(e))
                await asyncio.sleep(1)

    async def _handle_interaction(self) -> None:
        """Handle a single interaction cycle."""
        # Play acknowledgment
        await self.audio_manager.speak("Yes?")

        # Record user speech
        self._logger.info("Recording user speech")
        user_text = await self.audio_manager.listen_and_transcribe()

        if not user_text.strip():
            await self.audio_manager.speak("I didn't catch that. Please try again.")
            return

        self._logger.info("User said", text=user_text)

        # Check for exit commands
        if any(cmd in user_text.lower() for cmd in ["goodbye", "bye", "exit", "quit", "stop"]):
            await self.audio_manager.speak("Goodbye!")
            self._is_running = False
            return

        # Process through orchestrator
        try:
            response = await self.orchestrator.process(user_text)

            # Speak response
            await self.audio_manager.speak(response)

        except Exception as e:
            self._logger.error("Error processing request", error=str(e))
            await self.audio_manager.speak(
                "I encountered an error processing your request. Please try again."
            )

    async def stop(self) -> None:
        """Stop the assistant."""
        self._is_running = False
        await self.audio_manager.cleanup()
        self._logger.info("Minion Assistant stopped")

    async def process_text(self, text: str) -> str:
        """
        Process text input directly (for testing).

        Args:
            text: Input text

        Returns:
            Response text
        """
        return await self.orchestrator.process(text)


async def async_main():
    """Async main entry point."""
    settings = get_settings()
    setup_logger(settings.log_level, settings.debug)

    logger = get_logger(__name__)

    assistant = MinionAssistant()

    # Setup signal handlers (Unix only)
    if sys.platform != "win32":
        loop = asyncio.get_running_loop()

        def signal_handler():
            logger.info("Shutdown signal received")
            asyncio.create_task(assistant.stop())

        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, signal_handler)

    try:
        await assistant.initialize()
        await assistant.start()
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received")
    except Exception as e:
        logger.error("Fatal error", error=str(e))
        sys.exit(1)
    finally:
        await assistant.stop()


def main():
    """Main entry point."""
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
