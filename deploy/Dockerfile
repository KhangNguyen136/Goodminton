# Build from the repo root (see deploy/README.md). The public site only: club_site:site.
FROM python:3.12-slim
ENV UV_PROJECT_ENVIRONMENT=/app/.venv UV_PYTHON_DOWNLOADS=never UV_COMPILE_BYTECODE=1
RUN useradd --system --uid 10001 app

WORKDIR /app/api
COPY api/pyproject.toml api/uv.lock ./
RUN pip install --no-cache-dir uv==0.12.22 && uv sync --frozen --no-dev --no-cache && pip uninstall -y uv
COPY api/*.py ./
COPY api/static/*.html static/
COPY cv/court_model.py cv/geometry.py cv/download.py cv/edits.py cv/review.py cv/report.py /app/cv/

ENV PATH=/app/.venv/bin:$PATH SHUTTLE_DATA=/data PORT=8080
# Starts as root only to give the mounted disk to `app`, then drops to that user.
# One worker: the locks are in memory. No --proxy-headers: the app takes the visitor's
# address from Fly-Client-IP itself and never needs the scheme (cookies are always Secure, redirects are relative).
CMD ["sh", "-c", "mkdir -p \"$SHUTTLE_DATA\" && chown -R app:app \"$SHUTTLE_DATA\" && exec setpriv --reuid=app --regid=app --init-groups uvicorn club_site:site --host 0.0.0.0 --port \"$PORT\" --workers 1"]
