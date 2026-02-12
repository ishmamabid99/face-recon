"""
Pydantic schemas for API responses.
"""
from typing import Optional
from pydantic import BaseModel, Field


class VerificationResponse(BaseModel):
    """Response schema for face verification endpoint."""
    
    match: bool = Field(
        ...,
        description="Whether the faces match"
    )
    similarity_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Cosine similarity score between faces"
    )
    distance: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Distance metric (1 - similarity)"
    )
    threshold: float = Field(
        ...,
        description="Threshold used for match determination"
    )
    embedding_dimension: int = Field(
        default=512,
        description="Dimension of face embedding vector"
    )
    face_detected_base: bool = Field(
        ...,
        description="Whether a face was detected in base image"
    )
    face_detected_check: bool = Field(
        ...,
        description="Whether a face was detected in check image"
    )
    processing_time_ms: float = Field(
        ...,
        description="Total processing time in milliseconds"
    )
    model: str = Field(
        default="buffalo_l",
        description="Face recognition model used"
    )
    provider: str = Field(
        default="onnxruntime-cpu",
        description="ONNX execution provider"
    )
    version: str = Field(
        default="1.0.0",
        description="API version"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "match": True,
                "similarity_score": 0.67,
                "distance": 0.33,
                "threshold": 0.45,
                "embedding_dimension": 512,
                "face_detected_base": True,
                "face_detected_check": True,
                "processing_time_ms": 82.5,
                "model": "buffalo_l",
                "provider": "onnxruntime-cpu",
                "version": "1.0.0"
            }
        }


class HealthResponse(BaseModel):
    """Response schema for health check endpoint."""
    
    status: str = Field(
        default="ok",
        description="Health status"
    )
    model_loaded: bool = Field(
        ...,
        description="Whether the face model is loaded"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "status": "ok",
                "model_loaded": True
            }
        }


class ErrorResponse(BaseModel):
    """Response schema for error responses."""
    
    error_code: str = Field(
        ...,
        description="Machine-readable error code"
    )
    message: str = Field(
        ...,
        description="Human-readable error message"
    )
    details: Optional[dict] = Field(
        default=None,
        description="Additional error details"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "error_code": "MULTIPLE_FACES_DETECTED",
                "message": "More than one face detected in base image",
                "details": {"faces_count": 2}
            }
        }


class ValidationErrorResponse(BaseModel):
    """Response schema for validation errors."""
    
    error_code: str = Field(
        default="VALIDATION_ERROR",
        description="Error code"
    )
    message: str = Field(
        ...,
        description="Validation error message"
    )
    field_errors: Optional[list] = Field(
        default=None,
        description="List of field-specific errors"
    )
