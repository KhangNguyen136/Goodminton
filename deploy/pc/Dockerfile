# The analysis and the owner's pages (api/app.py + cv/), for your own PC. Never for the internet:
# app.py has no login. The public site has its own image, deploy/Dockerfile.
FROM python:3.12-slim
# ffmpeg: YouTube downloads and H.264 videos. libgl1, libglib2.0-0: OpenCV needs them.
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv==0.12.22
# app.py starts the analysis with `uv run`: it must use what is installed here, and change nothing
ENV UV_PYTHON_DOWNLOADS=never HF_HOME=/models/huggingface

WORKDIR /app
COPY cv/pyproject.toml cv/uv.lock cv/
RUN cd cv && uv sync --frozen --no-dev --no-cache
COPY api/pyproject.toml api/uv.lock api/
RUN cd api && uv sync --frozen --no-dev --no-cache
ENV UV_NO_SYNC=1

COPY cv cv
COPY api api
# the player detector keeps its model in the home folder: on the disk that survives a new image
RUN mkdir -p /models/roboflow && ln -s /models/roboflow /root/.roboflow

WORKDIR /app/api
EXPOSE 8000
CMD ["uv", "run", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
