#!/bin/bash
# Start script for Minion Assistant

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}Starting Minion Assistant${NC}"

# Check if running in Docker
if [ -f /.dockerenv ]; then
    echo "Running in Docker container"
fi

# Check Ollama connection
echo -n "Checking Ollama connection... "
OLLAMA_HOST=${OLLAMA_HOST:-http://localhost:11434}
if curl -s "${OLLAMA_HOST}/api/tags" > /dev/null 2>&1; then
    echo -e "${GREEN}OK${NC}"
else
    echo -e "${RED}FAILED${NC}"
    echo -e "${YELLOW}Warning: Ollama is not reachable at ${OLLAMA_HOST}${NC}"
    echo "Make sure Ollama is running with: ollama serve"
fi

# Check for required model
MODEL=${OLLAMA_MODEL:-llama3.2}
echo -n "Checking for model ${MODEL}... "
if curl -s "${OLLAMA_HOST}/api/tags" | grep -q "\"${MODEL}\""; then
    echo -e "${GREEN}OK${NC}"
else
    echo -e "${YELLOW}NOT FOUND${NC}"
    echo "Pulling model ${MODEL}..."
    curl -X POST "${OLLAMA_HOST}/api/pull" -d "{\"name\": \"${MODEL}\"}"
fi

# Check audio devices
echo -n "Checking audio devices... "
if python3 -c "import sounddevice as sd; sd.query_devices()" > /dev/null 2>&1; then
    echo -e "${GREEN}OK${NC}"
else
    echo -e "${YELLOW}WARNING${NC}"
    echo "No audio devices found. Voice features will be disabled."
fi

# Start the assistant
echo -e "\n${GREEN}Starting assistant...${NC}\n"
exec minion "$@"
