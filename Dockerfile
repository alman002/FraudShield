FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH"
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv==0.13.15 \
    && useradd --create-home --uid 10001 fraudshield && chown fraudshield /app
USER fraudshield
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-cache
COPY fraudshield/ fraudshield/
RUN python -m fraudshield.train
COPY dashboard.py .
COPY .streamlit/config.toml .streamlit/
EXPOSE 8000 8501
CMD ["python", "-m", "uvicorn", "fraudshield.api:app", "--host", "0.0.0.0", "--port", "8000"]
