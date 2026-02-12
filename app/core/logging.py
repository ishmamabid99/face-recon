"""
Structured JSON logging configuration.
"""
import logging
import json
import sys
from datetime import datetime
from typing import Any
import uuid

from app.core.config import get_settings


class JSONFormatter(logging.Formatter):
    """Custom JSON formatter for structured logging."""
    
    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        
        # Add extra fields if present
        if hasattr(record, "request_id"):
            log_data["request_id"] = record.request_id
        if hasattr(record, "processing_time_ms"):
            log_data["processing_time_ms"] = record.processing_time_ms
        if hasattr(record, "match_result"):
            log_data["match_result"] = record.match_result
        if hasattr(record, "similarity_score"):
            log_data["similarity_score"] = record.similarity_score
        
        # Add exception info if present
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)
        
        return json.dumps(log_data)


def setup_logging() -> logging.Logger:
    """Configure and return the application logger."""
    settings = get_settings()
    
    # Create logger
    logger = logging.getLogger("face_verification")
    logger.setLevel(getattr(logging, settings.LOG_LEVEL.upper()))
    
    # Remove existing handlers
    logger.handlers.clear()
    
    # Create console handler with JSON formatter
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter())
    logger.addHandler(handler)
    
    return logger


def get_logger() -> logging.Logger:
    """Get the application logger."""
    return logging.getLogger("face_verification")


def generate_request_id() -> str:
    """Generate a unique request ID."""
    return str(uuid.uuid4())[:8]


class LogContext:
    """Context manager for logging with request context."""
    
    def __init__(self, request_id: str = None):
        self.request_id = request_id or generate_request_id()
        self.logger = get_logger()
    
    def log(
        self,
        level: str,
        message: str,
        **kwargs: Any
    ) -> None:
        """Log a message with context."""
        extra = {"request_id": self.request_id, **kwargs}
        record = self.logger.makeRecord(
            self.logger.name,
            getattr(logging, level.upper()),
            "",
            0,
            message,
            (),
            None,
        )
        for key, value in extra.items():
            setattr(record, key, value)
        self.logger.handle(record)
    
    def info(self, message: str, **kwargs: Any) -> None:
        self.log("INFO", message, **kwargs)
    
    def error(self, message: str, **kwargs: Any) -> None:
        self.log("ERROR", message, **kwargs)
    
    def warning(self, message: str, **kwargs: Any) -> None:
        self.log("WARNING", message, **kwargs)
    
    def debug(self, message: str, **kwargs: Any) -> None:
        self.log("DEBUG", message, **kwargs)
