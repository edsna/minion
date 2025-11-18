# Minion Assistant

A Python-based voice assistant powered entirely by open-source models and tools. Think Siri or Google Assistant, but running locally with full control over your data and capabilities.

## Features

- **Wake Word Detection**: Say "hey minion" or "hey bunny" to activate
- **Speech Recognition**: Uses OpenAI's Whisper (open-source) for accurate transcription
- **Natural Language Understanding**: Powered by Ollama with Llama, Mistral, or other open-source LLMs
- **Text-to-Speech**: Multiple TTS engines (Edge TTS, pyttsx3)
- **Multi-Agent Orchestration**: LangGraph-based system with specialized agents
- **Network Device Control**: Discover and control smart TVs, speakers, and IoT devices
- **Web Search**: DuckDuckGo integration for online searches
- **System Tools**: Time, weather, reminders, calculations, and unit conversions

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Minion Assistant                      │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐             │
│  │  Wake    │   │  Speech  │   │  Text    │             │
│  │  Word    │──▶│  to      │──▶│  to      │             │
│  │  Detect  │   │  Text    │   │  Speech  │             │
│  └──────────┘   └──────────┘   └──────────┘             │
│       │              │              ▲                    │
│       │              ▼              │                    │
│       │    ┌─────────────────────────────────┐          │
│       │    │    LangGraph Orchestrator       │          │
│       │    ├─────────────────────────────────┤          │
│       │    │  ┌─────────┐  ┌─────────┐      │          │
│       │    │  │Research │  │Network  │      │          │
│       │    │  │ Agent   │  │ Agent   │      │          │
│       │    │  └─────────┘  └─────────┘      │          │
│       │    │  ┌─────────┐  ┌─────────┐      │          │
│       │    │  │General  │  │ Tools   │      │          │
│       │    │  │ Agent   │  │         │      │          │
│       │    │  └─────────┘  └─────────┘      │          │
│       │    └─────────────────────────────────┘          │
│       │                   │                              │
│       ▼                   ▼                              │
│  ┌─────────────────────────────────────┐                │
│  │           Ollama (LLM)              │                │
│  └─────────────────────────────────────┘                │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

## Requirements

- Python 3.10+
- [Ollama](https://ollama.ai) for local LLM inference
- Audio input/output devices (microphone and speakers)
- Linux, macOS, or Windows

## Quick Start

### 1. Install Ollama

```bash
# Linux/macOS
curl -fsSL https://ollama.ai/install.sh | sh

# Start Ollama
ollama serve

# Pull a model
ollama pull llama3.2
```

### 2. Install Minion Assistant

```bash
# Clone the repository
git clone https://github.com/yourusername/minion.git
cd minion

# Run the installation script
./scripts/install.sh

# Or install manually
pip install -e ".[dev]"
```

### 3. Configure

```bash
# Run the setup wizard
minion-setup

# Or create a .env file manually
cp config/example.env .env
# Edit .env with your preferences
```

### 4. Start the Assistant

```bash
# Start with voice activation
minion

# Or use the CLI mode for testing
minion-cli
```

## Configuration

Configuration is done via environment variables or a `.env` file:

```bash
# Wake word settings
WAKE_WORDS=hey minion, hey bunny
WAKE_WORD_SENSITIVITY=0.5

# Audio settings
AUDIO_SAMPLE_RATE=16000
SILENCE_TIMEOUT=2.0

# Speech-to-text
STT_MODEL=base  # tiny, base, small, medium, large
USE_FASTER_WHISPER=true

# Text-to-speech
TTS_ENGINE=edge-tts  # or pyttsx3
TTS_VOICE=en-US-GuyNeural

# LLM settings
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=llama3.2
LLM_TEMPERATURE=0.7
```

## Usage

### Voice Commands

Once running, say "hey minion" followed by your command:

- **"Hey minion, what time is it?"**
- **"Hey minion, search for Python tutorials"**
- **"Hey minion, turn off the TV"**
- **"Hey minion, what's the weather like?"**
- **"Hey minion, set a reminder for 10 minutes"**
- **"Hey minion, convert 100 miles to kilometers"**

### Network Device Control

Minion can discover and control devices on your network:

```
"Hey minion, discover devices on my network"
"Hey minion, turn off the living room TV"
"Hey minion, mute the speaker"
"Hey minion, turn up the volume"
```

Supported protocols:
- UPnP/DLNA
- SSDP
- mDNS/Zeroconf
- HTTP-based APIs

## Docker Deployment

### Using Docker Compose

```bash
# Start all services
docker-compose up -d

# View logs
docker-compose logs -f minion

# Stop services
docker-compose down
```

### Building the Image

```bash
docker build -t minion-assistant .
docker run -it --rm \
    --device /dev/snd \
    -v ~/.minion:/home/minion/.minion \
    minion-assistant
```

## Development

### Running Tests

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run all tests
pytest

# Run with coverage
pytest --cov=minion --cov-report=html

# Run specific tests
pytest tests/test_tools.py -v
```

### Code Quality

```bash
# Format code
black src/ tests/

# Lint
ruff check src/ tests/

# Type checking
mypy src/
```

### Project Structure

```
minion/
├── src/minion/
│   ├── agents/          # LangGraph agents
│   │   ├── orchestrator.py
│   │   ├── research_agent.py
│   │   ├── network_agent.py
│   │   └── general_agent.py
│   ├── audio/           # Audio processing
│   │   ├── wake_word.py
│   │   ├── speech_to_text.py
│   │   ├── text_to_speech.py
│   │   └── audio_manager.py
│   ├── tools/           # LangChain tools
│   │   ├── web_search.py
│   │   ├── network_control.py
│   │   └── system_tools.py
│   ├── utils/           # Utilities
│   │   ├── config.py
│   │   └── logger.py
│   ├── main.py          # Main entry point
│   └── setup.py         # Setup wizard
├── tests/               # Test suite
├── config/              # Configuration examples
├── scripts/             # Utility scripts
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

## Extending the Assistant

### Adding Custom Tools

Create a new tool in `src/minion/tools/`:

```python
from langchain_core.tools import tool

@tool
async def my_custom_tool(parameter: str) -> str:
    """
    Description of what this tool does.

    Args:
        parameter: Description of the parameter

    Returns:
        Result description
    """
    # Your implementation
    return f"Result: {parameter}"
```

Then register it in the orchestrator.

### Adding Custom Agents

Create a new agent in `src/minion/agents/`:

```python
from langgraph.prebuilt import create_react_agent

def create_my_agent(settings):
    llm = ChatOllama(model=settings.ollama_model)
    tools = [my_tool_1, my_tool_2]

    return create_react_agent(llm, tools)
```

## Troubleshooting

### Common Issues

**No audio devices found**
```bash
# Check available devices
python -c "import sounddevice as sd; print(sd.query_devices())"

# Install PulseAudio (Linux)
sudo apt install pulseaudio
```

**Ollama connection failed**
```bash
# Make sure Ollama is running
ollama serve

# Check status
curl http://localhost:11434/api/tags
```

**Wake word not detecting**
- Speak clearly and at normal volume
- Adjust `WAKE_WORD_SENSITIVITY` in config
- Try "alexa" or "hey jarvis" which have better models

**Slow response times**
- Use a smaller STT model: `STT_MODEL=tiny`
- Use a smaller LLM: `OLLAMA_MODEL=phi3`
- Enable `USE_FASTER_WHISPER=true`

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Write tests for new functionality
4. Submit a pull request

## License

MIT License - see LICENSE file for details.

## Acknowledgments

- [OpenAI Whisper](https://github.com/openai/whisper) for speech recognition
- [Ollama](https://ollama.ai) for local LLM inference
- [LangGraph](https://github.com/langchain-ai/langgraph) for agent orchestration
- [OpenWakeWord](https://github.com/dscripka/openWakeWord) for wake word detection
