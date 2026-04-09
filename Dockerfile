FROM python:3.11-slim

WORKDIR /app
ENV PYTHONPATH=/app:/app/server


# In a real environment, you'd have a requirements.txt, 
# but installing directly here per standard quickstart.
RUN pip install --no-cache-dir fastapi uvicorn pydantic requests openai openenv-core

COPY . /app

EXPOSE 8000

CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860"]
