FROM runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404
COPY --from=ghcr.io/astral-sh/uv:0.9.14 /uv /uvx /bin/

# System dependencies
RUN apt-get update && apt-get install -y \
    vim \
    zip \
    tmux \
    iotop \
    nvtop \
    bmon \
    wget \
    nano \
    zsh \
    htop \
    redis-server \
    && rm -rf /var/lib/apt/lists/*
# Default dir
RUN mkdir -p /workspace
RUN mkdir -p /cache
RUN mkdir -p /workspace/scripts/datasets
RUN mkdir -p /app/checkpoints
WORKDIR /workspace/scripts

# Install main dependencies
COPY requirements.txt /workspace/scripts/requirements.txt
RUN python -m venv venv
RUN bash -c "source venv/bin/activate && \
    pip install uv setuptools wheel && \
    uv pip install --no-build-isolation --no-cache-dir -r requirements.txt && \
    deactivate"

# Copy current folder to /workspace/scripts
COPY . /workspace/scripts

RUN chmod +x ./main.sh

ENTRYPOINT ["./main.sh"]
