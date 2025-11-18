# Minion Assistant Dockerfile
FROM python:3.11-slim-bookworm

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    # Audio dependencies
    portaudio19-dev \
    python3-pyaudio \
    libasound2-dev \
    libpulse-dev \
    pulseaudio \
    # FFmpeg for audio processing
    ffmpeg \
    # Build tools
    build-essential \
    git \
    # Network tools
    iputils-ping \
    net-tools \
    # Clean up
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN useradd -m -s /bin/bash minion && \
    mkdir -p /home/minion/.minion && \
    chown -R minion:minion /home/minion

# Set working directory
WORKDIR /app

# Copy project files
COPY --chown=minion:minion pyproject.toml README.md ./
COPY --chown=minion:minion src/ ./src/

# Install Python dependencies
RUN pip install --no-cache-dir -e ".[dev]"

# Download whisper models (base model)
RUN python -c "import whisper; whisper.load_model('base')" || true

# Switch to non-root user
USER minion

# Set default environment variables
ENV HOME=/home/minion \
    OLLAMA_HOST=http://host.docker.internal:11434 \
    TTS_ENGINE=edge-tts \
    LOG_LEVEL=INFO

# Create volume mount points
VOLUME ["/home/minion/.minion"]

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "from minion.utils.config import get_settings; get_settings()" || exit 1

# Default command
CMD ["minion"]
