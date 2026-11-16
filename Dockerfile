# syntax=docker/dockerfile:1
FROM python:3.11-slim-bookworm

ARG WITH_CUDA=0
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# FFmpeg (con libass para subtítulos), fuentes y espeak-ng (solo para generar el VOD de prueba).
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg fontconfig fonts-dejavu-core espeak-ng \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 clipper \
    && mkdir -p /app /data /db /models \
    && chown -R clipper:clipper /app /data /db /models

WORKDIR /app

# Dependencias primero para aprovechar la caché de capas.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[postgres,test]"

# Librerías CUDA para faster-whisper en GPU (opcional: docker-compose.gpu.yml).
RUN if [ "$WITH_CUDA" = "1" ]; then pip install "nvidia-cublas-cu12" "nvidia-cudnn-cu12==9.*"; fi
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib

COPY templates ./templates
COPY tests ./tests
# Fuentes propias opcionales para subtítulos: ponlas en ./fonts
COPY fonts /usr/local/share/fonts/clipper
RUN fc-cache -f >/dev/null

USER clipper
ENV CLIPPER_DATA_DIR=/data \
    CLIPPER_TEMPLATES_DIR=/app/templates \
    HF_HOME=/models

VOLUME ["/data", "/db", "/models"]
EXPOSE 8000
ENTRYPOINT ["clipper"]
CMD ["--help"]
