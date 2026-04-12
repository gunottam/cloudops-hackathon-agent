FROM python:3.11-slim

WORKDIR /app
ENV PYTHONPATH=/app:/app/server

# Install dependencies
RUN pip install --no-cache-dir fastapi uvicorn pydantic requests openai openenv-core PyYAML

COPY . /app

EXPOSE 7860

CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860"]
