FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9.11 /uv /bin/
WORKDIR /app
# Only the locked dependencies: scw/ and tests/ are mounted read-only (compose.yaml), so code changes need no rebuild.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project
ENTRYPOINT ["uv", "run", "--frozen", "--no-sync", "python", "-m", "scw"]
