from __future__ import annotations

"""Singleton model loader for InsightFace buffalo_l model.

Thread-safe implementation with one-time loading at startup.
Imports InsightFace lazily so unit tests and lightweight tooling can run
without importing heavy native deps at module import time.
"""

import os
import threading
from typing import Optional, TYPE_CHECKING

from app.core.config import get_settings
from app.core.logging import get_logger

if TYPE_CHECKING:
    from insightface.app import FaceAnalysis

# Set environment variables before any ONNX operations
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"


class FaceModelSingleton:
    """
    Thread-safe singleton for InsightFace model.
    
    Ensures model is loaded only once at startup and
    shared across all requests.
    """
    
    _instance: Optional["FaceModelSingleton"] = None
    _lock = threading.Lock()
    _model: Optional["FaceAnalysis"] = None
    _initialized: bool = False
    
    def __new__(cls) -> "FaceModelSingleton":
        if cls._instance is None:
            with cls._lock:
                # Double-check locking pattern
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def initialize(self) -> None:
        """
        Initialize the model. Called once at application startup.
        Thread-safe initialization.
        """
        if self._initialized:
            return
        
        with self._lock:
            if self._initialized:
                return
            
            settings = get_settings()
            logger = get_logger()
            
            logger.info(f"Loading InsightFace model: {settings.MODEL_NAME}")
            
            # Lazy import to keep module import light
            from insightface.app import FaceAnalysis

            # Initialize InsightFace with CPU provider only
            self._model = FaceAnalysis(name=settings.MODEL_NAME, providers=settings.ONNX_PROVIDERS)
            
            # Prepare model with context size
            # det_size determines the detection resolution
            self._model.prepare(
                ctx_id=-1,  # -1 for CPU
                det_size=(640, 640)
            )
            
            self._initialized = True
            logger.info("Model loaded successfully")
    
    @property
    def model(self) -> "FaceAnalysis":
        """Get the loaded model. Raises if not initialized."""
        if not self._initialized or self._model is None:
            raise RuntimeError(
                "Model not initialized. Call initialize() first."
            )
        return self._model
    
    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._initialized and self._model is not None


# Global instance getter
_singleton: Optional[FaceModelSingleton] = None


def get_face_model() -> "FaceAnalysis":
    """
    Get the singleton face model instance.
    
    Returns:
        FaceAnalysis: The initialized InsightFace model.
        
    Raises:
        RuntimeError: If model is not initialized.
    """
    global _singleton
    if _singleton is None:
        _singleton = FaceModelSingleton()
    return _singleton.model


def initialize_model() -> None:
    """
    Initialize the face model singleton.
    Should be called once at application startup.
    """
    global _singleton
    if _singleton is None:
        _singleton = FaceModelSingleton()
    _singleton.initialize()


def is_model_loaded() -> bool:
    """Check if the model is loaded and ready."""
    global _singleton
    if _singleton is None:
        return False
    return _singleton.is_loaded
