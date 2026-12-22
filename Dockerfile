FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_DEV=1 \
    PATH="/app/.venv/bin:$PATH" \
    PORT="8080"

WORKDIR /app

# Install dependencies in a separate layer first so code-only edits reuse the cached venv
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project

# Copy application files (respecting .dockerignore) and install the local package
COPY . .
RUN uv sync --frozen

EXPOSE 8080

CMD ["python", "-m", "research_agent.web_app"]