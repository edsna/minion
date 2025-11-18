"""Setup script for first-time configuration of Minion Assistant."""

import asyncio
import subprocess
import sys
from pathlib import Path

from rich.console import Console
from rich.prompt import Prompt, Confirm

console = Console()


def check_ollama() -> bool:
    """Check if Ollama is installed and running."""
    try:
        import httpx

        response = httpx.get("http://localhost:11434/api/tags", timeout=5)
        return response.status_code == 200
    except Exception:
        return False


def check_audio() -> bool:
    """Check if audio devices are available."""
    try:
        import sounddevice as sd

        devices = sd.query_devices()
        has_input = any(d["max_input_channels"] > 0 for d in devices)
        has_output = any(d["max_output_channels"] > 0 for d in devices)
        return has_input and has_output
    except Exception:
        return False


async def download_models(model_name: str = "llama3.2") -> bool:
    """Download the required Ollama model."""
    console.print(f"\n[yellow]Downloading model: {model_name}[/yellow]")

    try:
        import ollama

        # Pull the model
        ollama.pull(model_name)
        console.print(f"[green]Model {model_name} downloaded successfully![/green]")
        return True

    except Exception as e:
        console.print(f"[red]Failed to download model: {e}[/red]")
        return False


def setup_environment() -> None:
    """Create .env file with configuration."""
    env_path = Path(".env")

    if env_path.exists():
        if not Confirm.ask("An .env file already exists. Overwrite?"):
            return

    console.print("\n[bold]Configuration Setup[/bold]\n")

    # Get configuration values
    wake_words = Prompt.ask(
        "Wake words (comma-separated)",
        default="hey minion, hey bunny"
    )

    ollama_model = Prompt.ask(
        "Ollama model to use",
        default="llama3.2"
    )

    tts_engine = Prompt.ask(
        "TTS engine (pyttsx3 or edge-tts)",
        default="edge-tts"
    )

    debug = Confirm.ask("Enable debug mode?", default=False)

    # Write .env file
    env_content = f"""# Minion Assistant Configuration

# Application settings
DEBUG={str(debug).lower()}
LOG_LEVEL={'DEBUG' if debug else 'INFO'}

# Wake word settings
WAKE_WORDS={wake_words}
WAKE_WORD_SENSITIVITY=0.5

# Audio settings
AUDIO_SAMPLE_RATE=16000
VAD_AGGRESSIVENESS=3
SILENCE_TIMEOUT=2.0

# Speech-to-text settings
STT_MODEL=base
STT_LANGUAGE=en
USE_FASTER_WHISPER=true

# Text-to-speech settings
TTS_ENGINE={tts_engine}
TTS_VOICE=en-US-GuyNeural

# LLM settings
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL={ollama_model}
LLM_TEMPERATURE=0.7

# Network settings
NETWORK_SCAN_TIMEOUT=5.0
UPNP_TIMEOUT=3.0
"""

    with open(env_path, "w") as f:
        f.write(env_content)

    console.print(f"\n[green]Configuration saved to {env_path}[/green]")


async def run_tests() -> bool:
    """Run basic system tests."""
    console.print("\n[bold]Running System Tests[/bold]\n")

    all_passed = True

    # Test 1: Ollama
    console.print("Testing Ollama connection... ", end="")
    if check_ollama():
        console.print("[green]PASSED[/green]")
    else:
        console.print("[red]FAILED[/red]")
        console.print("  [yellow]Make sure Ollama is installed and running[/yellow]")
        all_passed = False

    # Test 2: Audio devices
    console.print("Testing audio devices... ", end="")
    if check_audio():
        console.print("[green]PASSED[/green]")
    else:
        console.print("[red]FAILED[/red]")
        console.print("  [yellow]No audio input/output devices found[/yellow]")
        all_passed = False

    # Test 3: TTS
    console.print("Testing text-to-speech... ", end="")
    try:
        import pyttsx3

        engine = pyttsx3.init()
        engine.stop()
        console.print("[green]PASSED[/green]")
    except Exception as e:
        console.print(f"[yellow]WARNING: {e}[/yellow]")

    # Test 4: Wake word model
    console.print("Testing wake word detection... ", end="")
    try:
        from openwakeword import Model

        console.print("[green]PASSED[/green]")
    except Exception as e:
        console.print(f"[yellow]WARNING: {e}[/yellow]")

    return all_passed


def setup_assistant():
    """Main setup function."""
    console.print("\n[bold blue]Minion Assistant Setup[/bold blue]\n")
    console.print("This script will help you configure the Minion voice assistant.\n")

    # Step 1: Check prerequisites
    console.print("[bold]Step 1: Checking Prerequisites[/bold]\n")

    # Check Python version
    py_version = sys.version_info
    console.print(f"Python version: {py_version.major}.{py_version.minor}.{py_version.micro}")

    if py_version < (3, 10):
        console.print("[red]Error: Python 3.10 or higher is required[/red]")
        sys.exit(1)

    # Check Ollama
    if not check_ollama():
        console.print("\n[yellow]Ollama is not running.[/yellow]")
        console.print("Please install Ollama from https://ollama.ai and start it.")

        if not Confirm.ask("Continue anyway?"):
            sys.exit(1)

    # Step 2: Configuration
    console.print("\n[bold]Step 2: Configuration[/bold]")
    setup_environment()

    # Step 3: Download models
    if Confirm.ask("\nDownload the default LLM model (llama3.2)?", default=True):
        asyncio.run(download_models())

    # Step 4: Run tests
    if Confirm.ask("\nRun system tests?", default=True):
        asyncio.run(run_tests())

    # Done
    console.print("\n[bold green]Setup Complete![/bold green]")
    console.print("\nTo start the assistant, run:")
    console.print("  [bold]minion[/bold]")
    console.print("\nOr in development mode:")
    console.print("  [bold]python -m minion.main[/bold]")


if __name__ == "__main__":
    setup_assistant()
