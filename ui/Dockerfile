# syntax=docker/dockerfile:1
FROM python:3.15-slim
# Security fixes Debian has released since the base image was published (openssl, libc...).
RUN apt-get update && apt-get upgrade -y --no-install-recommends && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py client.py ./
USER app
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false PYTHONUNBUFFERED=1 DO_NOT_TRACK=1
EXPOSE 8501
HEALTHCHECK --interval=15s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health')"
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--client.toolbarMode=viewer", \
     "--server.maxUploadSize=25"]
