# Simulator + training image. CPU only, by design: this project has no
# NVIDIA GPU, so there is no CUDA here and `torch` resolves to the CPU build
# through the explicit index in pyproject.toml. The inference code is written
# so a CUDA/TensorRT backend can be added later on a different machine; that
# would be a separate image, not a flag on this one.
#
# Build:  docker build -t regatta-rl .
# Test:   docker run --rm regatta-rl
# Train:  docker run --rm -v "$PWD/runs:/app/runs" regatta-rl uv run python -m regatta_rl.train
FROM python:3.11-slim-bookworm

# Pinned to the uv version this project's lockfile was produced with.
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /uvx /usr/local/bin/

# Pinned explicitly so config resolution does not depend on whether the
# project was installed editable (where it would be inferred from the source
# tree) or not.
ENV REGATTA_RL_CONFIG_DIR=/app/configs \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Dependencies first, as their own layer: editing source does not reinstall
# torch. --no-install-project is what keeps the two steps separable.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra sim --extra train --no-install-project

COPY src/ ./src/
COPY configs/ ./configs/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra sim --extra train

# Training writes here; mount a volume over it to keep the results.
RUN mkdir -p /app/runs && useradd --create-home --uid 1000 sailor \
    && chown -R sailor:sailor /app
USER sailor

# Default command is a self-check: imports the package and loads the control
# map, so a broken image fails immediately instead of ten minutes into a run.
CMD ["python", "-c", "import regatta_rl; from regatta_rl.controls import load_controls; c = load_controls(); print(f'regatta-rl {regatta_rl.__version__}: {len(c.controls)} controls, unresolved={c.unresolved_actions()}')"]
