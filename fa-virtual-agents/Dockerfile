FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install runtime dependency
RUN pip install --no-cache-dir paho-mqtt

# Copy simulator script
COPY sensor-agent.py /app/sensor-agent.py

# Default entrypoint – we only pass simulator CLI args from docker run/compose
ENTRYPOINT ["python", "/app/sensor-agent.py"]
