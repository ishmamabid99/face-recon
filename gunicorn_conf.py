"""Gunicorn configuration for Face Verification API."""

import multiprocessing
import os

bind = os.getenv("GUNICORN_BIND", "0.0.0.0:8000")
worker_class = "uvicorn.workers.UvicornWorker"

# Requirements:
# - Workers = (CPU cores * 2) + 1
# - Timeout = 120
# - Preload app
workers = int(os.getenv("GUNICORN_WORKERS", (multiprocessing.cpu_count() * 2) + 1))
timeout = int(os.getenv("GUNICORN_TIMEOUT", "120"))
preload_app = True

# Log level configurable
loglevel = os.getenv("LOG_LEVEL", "info")
accesslog = "-"
errorlog = "-"
