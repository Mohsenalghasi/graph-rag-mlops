FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml .
COPY app/ app/
COPY core/ core/
COPY pipelines/ pipelines/
COPY services/ services/
COPY scripts/ scripts/
RUN pip install --no-cache-dir .

# don't run as root
RUN useradd --create-home appuser
USER appuser

ENV APP_ENV=prod
ENV APP_PORT=8000

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
