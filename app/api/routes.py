"""API routes for face verification."""

import time

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.core.config import get_settings
from app.core.model_loader import is_model_loaded
from app.core.logging import LogContext
from app.dependencies import get_request_context, verify_model_loaded
from app.schemas.response import ErrorResponse, HealthResponse, VerificationResponse
from app.services.face_service import FaceExtractionError, extract_embedding
from app.services.similarity import compare_embeddings

router = APIRouter()


@router.post(
    "/verify",
    response_model=VerificationResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Bad request"},
        422: {"model": ErrorResponse, "description": "Validation error"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
    summary="Verify two faces",
    description="Compare two face images and determine if they belong to the same person."
)
async def verify_faces(
    base_image: UploadFile = File(..., description="Base/reference face image"),
    check_image: UploadFile = File(..., description="Face image to verify against base"),
    model_ready: bool = Depends(verify_model_loaded),
    log_context: LogContext = Depends(get_request_context)
) -> VerificationResponse:
    """
    Verify if two face images belong to the same person.
    
    - **base_image**: Reference face image (JPEG, PNG)
    - **check_image**: Face image to compare against the base
    
    Returns verification result with similarity score and match status.
    """
    start_time = time.perf_counter()
    settings = get_settings()
    
    log_context.info("Starting face verification request")
    
    # Validate file types
    allowed_types = {"image/jpeg", "image/png", "image/jpg"}
    
    if base_image.content_type not in allowed_types:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error_code": "INVALID_FILE_TYPE",
                "message": f"Invalid base image type: {base_image.content_type}. Allowed: {allowed_types}"
            }
        )
    
    if check_image.content_type not in allowed_types:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error_code": "INVALID_FILE_TYPE",
                "message": f"Invalid check image type: {check_image.content_type}. Allowed: {allowed_types}"
            }
        )
    
    try:
        # Read image bytes
        base_bytes = await base_image.read()
        check_bytes = await check_image.read()
        
        # Validate file sizes (max 10MB)
        max_size = 10 * 1024 * 1024
        if len(base_bytes) > max_size or len(check_bytes) > max_size:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error_code": "FILE_TOO_LARGE",
                    "message": "Image file exceeds maximum size of 10MB"
                }
            )
        
        # Extract embeddings
        try:
            base_embedding = extract_embedding(base_bytes)
            face_detected_base = True
        except FaceExtractionError as e:
            log_context.error(f"Base image error: {e.error_code}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error_code": e.error_code,
                    "message": f"Base image: {e.message}"
                }
            )
        
        try:
            check_embedding = extract_embedding(check_bytes)
            face_detected_check = True
        except FaceExtractionError as e:
            log_context.error(f"Check image error: {e.error_code}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error_code": e.error_code,
                    "message": f"Check image: {e.message}"
                }
            )
        
        # Compare embeddings
        result = compare_embeddings(
            base_embedding,
            check_embedding,
            threshold=settings.SIMILARITY_THRESHOLD
        )
        
        # Calculate processing time
        processing_time_ms = (time.perf_counter() - start_time) * 1000
        
        # Log result
        log_context.info(
            "Verification completed",
            processing_time_ms=round(processing_time_ms, 2),
            match_result=result["match"],
            similarity_score=result["similarity_score"]
        )
        
        return VerificationResponse(
            match=result["match"],
            similarity_score=result["similarity_score"],
            distance=result["distance"],
            threshold=result["threshold"],
            embedding_dimension=len(base_embedding),
            face_detected_base=face_detected_base,
            face_detected_check=face_detected_check,
            processing_time_ms=round(processing_time_ms, 2),
            model=settings.MODEL_NAME,
            provider="onnxruntime-cpu",
            version=settings.API_VERSION
        )
        
    except HTTPException:
        raise
    except Exception as e:
        log_context.error(f"Unexpected error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error_code": "INTERNAL_ERROR",
                "message": "An unexpected error occurred during face verification"
            }
        )
    finally:
        # Clean up file handles
        await base_image.close()
        await check_image.close()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Check if the service is healthy and model is loaded."
)
async def health_check() -> HealthResponse:
    """
    Health check endpoint for Kubernetes probes.
    
    Returns service status and model loading state.
    """
    return HealthResponse(status="ok", model_loaded=is_model_loaded())
