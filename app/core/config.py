"""
Configuration settings for the Face Verification API.
"""
import os
from functools import lru_cache
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # API Settings
    API_VERSION: str = "1.0.0"
    API_TITLE: str = "Face Verification API"
    API_PREFIX: str = "/api/v1"
    
    # Model Settings
    MODEL_NAME: str = "buffalo_l"
    SIMILARITY_THRESHOLD: float = 0.45
    MAX_IMAGE_SIZE: int = 640
    
    # Performance Settings
    OMP_NUM_THREADS: int = 1
    ONNX_PROVIDERS: list = ["CPUExecutionProvider"]
    
    # Logging
    LOG_LEVEL: str = "INFO"
    
    # Server Settings
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    WORKERS: int = 1
    
    class Config:
        env_file = ".env"
        case_sensitive = True


@lru_cache()
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()


# Set OMP_NUM_THREADS early to limit ONNX thread usage
os.environ["OMP_NUM_THREADS"] = str(get_settings().OMP_NUM_THREADS)
