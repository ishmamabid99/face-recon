"""
FastAPI dependency injection utilities.
"""
from fastapi import Depends, HTTPException, status

from app.core.config import Settings, get_settings
from app.core.model_loader import is_model_loaded, get_face_model
from app.core.logging import LogContext, generate_request_id


def get_config() -> Settings:
    """Dependency to get application settings."""
    return get_settings()


def verify_model_loaded() -> bool:
    """
    Dependency to verify the model is loaded.
    
    Raises:
        HTTPException: If model is not loaded.
    """
    if not is_model_loaded():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error_code": "MODEL_NOT_LOADED",
                "message": "Face recognition model is not loaded. Service is starting up."
            }
        )
    return True


def get_request_context() -> LogContext:
    """
    Dependency to get a logging context with request ID.
    
    Returns:
        LogContext: Logging context for the request.
    """
    return LogContext(request_id=generate_request_id())


class RateLimiter:
    """Simple rate limiting dependency (placeholder for production implementation)."""
    
    def __init__(self, requests_per_minute: int = 60):
        self.requests_per_minute = requests_per_minute
    
    async def __call__(self):
        # In production, implement actual rate limiting
        # using Redis or similar
        return True


# Default rate limiter
rate_limiter = RateLimiter()
