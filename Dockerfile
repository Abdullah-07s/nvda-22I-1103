FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

COPY requirements-docker.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
  pip install -r requirements-docker.txt

COPY src ./src
COPY tests ./tests
COPY models ./models
COPY pytest.ini .

RUN mkdir -p /evidence
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --retries=5 \
  CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/ready')"
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]