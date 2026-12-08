FROM ghcr.io/astral-sh/uv:0.13-debian-slim AS base

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=automatic \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/huggingface \
    PATH="/app/.venv/bin:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

EXPOSE 8080

ENTRYPOINT ["ai-illust-detector", "--server", "--host", "0.0.0.0"]


FROM base AS cpu

COPY pyproject.toml .python-version ./
RUN uv venv && uv pip install --torch-backend=cpu -r pyproject.toml

COPY README.md ./
COPY src ./src
RUN uv pip install --no-deps .


FROM base AS nvidia

COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-install-project --no-dev

COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable
