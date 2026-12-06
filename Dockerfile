# DermaFlow web app + A2A agents + MCP servers (CPU-only). The database runs in its own
# container (see docker-compose.yml).  Build: docker compose build
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

# CPU-only PyTorch first (keeps the image ~1 GB instead of several GB of CUDA libraries)
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0" "torchvision>=0.29.1,<0.30" \
 && pip install -r requirements.txt

COPY . .
RUN useradd --create-home dermaflow && mkdir -p var && chown -R dermaflow:dermaflow var
USER dermaflow

ENV DERMAFLOW_HOST=0.0.0.0 DERMAFLOW_PORT=5051
EXPOSE 5051
CMD ["python", "scripts/docker_entrypoint.py"]
