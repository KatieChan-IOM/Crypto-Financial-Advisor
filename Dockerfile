FROM python:3.15-slim

# Install git and configure it for proper line endings and safe directory handling.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

RUN git config --system core.autocrlf input \
    && git config --system --add safe.directory '*'

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg

WORKDIR /app

# Dependencies first
COPY requirements-lock.txt .
RUN python -m pip install -r requirements-lock.txt

COPY . .

RUN python -m pip install --no-deps -e .

CMD ["sh", "-c", "ruff check . && ruff format --check src tests scripts && mypy && pytest -q --cov=advisor --cov-fail-under=85"]