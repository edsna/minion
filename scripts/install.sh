#!/bin/bash
# Installation script for Minion Assistant

set -e

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}"
echo "╔═══════════════════════════════════════╗"
echo "║    Minion Assistant Installation      ║"
echo "╚═══════════════════════════════════════╝"
echo -e "${NC}"

# Check Python version
echo -n "Checking Python version... "
PYTHON_VERSION=$(python3 --version 2>&1 | cut -d' ' -f2)
MAJOR=$(echo $PYTHON_VERSION | cut -d'.' -f1)
MINOR=$(echo $PYTHON_VERSION | cut -d'.' -f2)

if [ "$MAJOR" -ge 3 ] && [ "$MINOR" -ge 10 ]; then
    echo -e "${GREEN}OK ($PYTHON_VERSION)${NC}"
else
    echo -e "${RED}FAILED${NC}"
    echo "Python 3.10 or higher is required. Found: $PYTHON_VERSION"
    exit 1
fi

# Check for pip
echo -n "Checking pip... "
if command -v pip3 &> /dev/null; then
    echo -e "${GREEN}OK${NC}"
else
    echo -e "${RED}FAILED${NC}"
    echo "pip is not installed. Please install pip first."
    exit 1
fi

# Install system dependencies
echo -e "\n${YELLOW}Installing system dependencies...${NC}"
if command -v apt-get &> /dev/null; then
    sudo apt-get update
    sudo apt-get install -y \
        portaudio19-dev \
        python3-pyaudio \
        ffmpeg \
        libespeak-ng1
elif command -v dnf &> /dev/null; then
    sudo dnf install -y \
        portaudio-devel \
        python3-pyaudio \
        ffmpeg \
        espeak-ng
elif command -v brew &> /dev/null; then
    brew install portaudio ffmpeg espeak
else
    echo -e "${YELLOW}Could not detect package manager. Please install audio dependencies manually.${NC}"
fi

# Create virtual environment
echo -e "\n${YELLOW}Creating virtual environment...${NC}"
python3 -m venv venv
source venv/bin/activate

# Install the package
echo -e "\n${YELLOW}Installing Minion Assistant...${NC}"
pip install --upgrade pip
pip install -e ".[dev]"

# Download models
echo -e "\n${YELLOW}Downloading speech recognition models...${NC}"
python3 -c "
try:
    from faster_whisper import WhisperModel
    model = WhisperModel('base', device='cpu', compute_type='int8')
    print('Faster Whisper model downloaded')
except Exception as e:
    print(f'Note: {e}')
    import whisper
    whisper.load_model('base')
    print('Whisper model downloaded')
"

# Check Ollama
echo -e "\n${YELLOW}Checking Ollama...${NC}"
if command -v ollama &> /dev/null; then
    echo -e "${GREEN}Ollama is installed${NC}"

    # Check if Ollama is running
    if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
        echo -e "${GREEN}Ollama is running${NC}"
    else
        echo -e "${YELLOW}Ollama is not running. Start it with: ollama serve${NC}"
    fi
else
    echo -e "${YELLOW}Ollama is not installed.${NC}"
    echo "Please install Ollama from: https://ollama.ai"
fi

# Run setup
echo -e "\n${YELLOW}Running setup wizard...${NC}"
minion-setup

echo -e "\n${GREEN}Installation complete!${NC}"
echo -e "\nTo activate the virtual environment:"
echo -e "  ${BLUE}source venv/bin/activate${NC}"
echo -e "\nTo start the assistant:"
echo -e "  ${BLUE}minion${NC}"
echo -e "\nFor help:"
echo -e "  ${BLUE}minion --help${NC}"
