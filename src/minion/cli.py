"""CLI interface for text-based interaction with the Minion assistant."""

import asyncio
import sys

from rich.console import Console
from rich.prompt import Prompt
from rich.panel import Panel
from rich.markdown import Markdown

from minion.utils.logger import setup_logger, get_logger
from minion.utils.config import get_settings
from minion.agents.orchestrator import AssistantOrchestrator

console = Console()


async def async_cli():
    """Async CLI entry point."""
    settings = get_settings()
    setup_logger(settings.log_level, settings.debug)

    logger = get_logger(__name__)

    console.print(
        Panel.fit(
            "[bold blue]Minion Assistant[/bold blue]\n"
            "[dim]Text-based CLI mode[/dim]",
            border_style="blue",
        )
    )

    console.print("\n[yellow]Initializing...[/yellow]")

    # Initialize orchestrator
    orchestrator = AssistantOrchestrator(settings)

    try:
        await orchestrator.initialize()
        console.print("[green]Ready![/green]\n")
        console.print("Type your questions or commands. Type 'exit' or 'quit' to stop.\n")

    except Exception as e:
        console.print(f"[red]Failed to initialize: {e}[/red]")
        console.print("\n[yellow]Make sure Ollama is running:[/yellow]")
        console.print("  ollama serve")
        console.print(f"  ollama pull {settings.ollama_model}")
        sys.exit(1)

    # Main loop
    while True:
        try:
            user_input = Prompt.ask("\n[bold cyan]You[/bold cyan]")

            if not user_input.strip():
                continue

            if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
                console.print("\n[yellow]Goodbye![/yellow]")
                break

            # Process the input
            console.print("\n[dim]Thinking...[/dim]")

            response = await orchestrator.process(user_input)

            # Display response
            console.print("\n[bold green]Minion[/bold green]:")
            console.print(Markdown(response))

        except KeyboardInterrupt:
            console.print("\n\n[yellow]Interrupted. Goodbye![/yellow]")
            break
        except Exception as e:
            logger.error("Error processing request", error=str(e))
            console.print(f"\n[red]Error: {e}[/red]")


def cli():
    """Main CLI entry point."""
    asyncio.run(async_cli())


if __name__ == "__main__":
    cli()
