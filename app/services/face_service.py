"""
Face extraction service for embedding generation.
"""
import numpy as np
from typing import Dict, Any, Union

from app.core.model_loader import get_face_model
from app.services.image_utils import preprocess_image


class FaceExtractionError(Exception):
    """Custom exception for face extraction errors."""
    
    def __init__(self, error_code: str, message: str):
        self.error_code = error_code
        self.message = message
        super().__init__(message)


def extract_embedding(image_bytes: bytes) -> np.ndarray:
    """
    Extract face embedding from image bytes.
    
    Args:
        image_bytes: Raw image bytes (JPEG, PNG, etc.).
        
    Returns:
        np.ndarray: 512-dimensional face embedding vector.
        
    Raises:
        FaceExtractionError: If no face or multiple faces detected.
        ValueError: If image cannot be processed.
    """
    # Preprocess image
    try:
        image = preprocess_image(image_bytes)
    except ValueError as e:
        raise FaceExtractionError(
            error_code="INVALID_IMAGE",
            message=str(e)
        )
    
    # Get model and detect faces
    model = get_face_model()
    faces = model.get(image)
    
    # Validate face detection results
    if len(faces) == 0:
        raise FaceExtractionError(
            error_code="NO_FACE_DETECTED",
            message="No face detected in the image"
        )
    
    if len(faces) > 1:
        raise FaceExtractionError(
            error_code="MULTIPLE_FACES_DETECTED",
            message=f"Multiple faces detected ({len(faces)}). Please provide an image with exactly one face."
        )
    
    # Extract embedding from the single detected face
    face = faces[0]
    embedding = face.embedding
    
    # Ensure embedding is proper numpy array
    if embedding is None:
        raise FaceExtractionError(
            error_code="EMBEDDING_EXTRACTION_FAILED",
            message="Failed to extract embedding from detected face"
        )
    
    return np.array(embedding, dtype=np.float32)


def extract_embedding_with_metadata(
    image_bytes: bytes
) -> Dict[str, Any]:
    """
    Extract face embedding with additional metadata.
    
    Args:
        image_bytes: Raw image bytes.
        
    Returns:
        Dict containing:
            - embedding: np.ndarray
            - face_detected: bool
            - embedding_dimension: int
            - detection_score: float
    """
    try:
        image = preprocess_image(image_bytes)
    except ValueError as e:
        return {
            "embedding": None,
            "face_detected": False,
            "error_code": "INVALID_IMAGE",
            "error_message": str(e)
        }
    
    model = get_face_model()
    faces = model.get(image)
    
    if len(faces) == 0:
        return {
            "embedding": None,
            "face_detected": False,
            "error_code": "NO_FACE_DETECTED",
            "error_message": "No face detected in the image"
        }
    
    if len(faces) > 1:
        return {
            "embedding": None,
            "face_detected": True,
            "faces_count": len(faces),
            "error_code": "MULTIPLE_FACES_DETECTED",
            "error_message": f"Multiple faces detected ({len(faces)})"
        }
    
    face = faces[0]
    embedding = np.array(face.embedding, dtype=np.float32)
    
    return {
        "embedding": embedding,
        "face_detected": True,
        "embedding_dimension": len(embedding),
        "detection_score": float(face.det_score),
        "bbox": face.bbox.tolist() if hasattr(face, 'bbox') else None
    }


def validate_face_image(image_bytes: bytes) -> Dict[str, Union[bool, str]]:
    """
    Validate that an image contains exactly one face.
    
    Args:
        image_bytes: Raw image bytes.
        
    Returns:
        Dict with validation results.
    """
    try:
        image = preprocess_image(image_bytes)
        model = get_face_model()
        faces = model.get(image)
        
        if len(faces) == 0:
            return {
                "valid": False,
                "error_code": "NO_FACE_DETECTED",
                "message": "No face detected"
            }
        
        if len(faces) > 1:
            return {
                "valid": False,
                "error_code": "MULTIPLE_FACES_DETECTED",
                "message": f"Multiple faces detected: {len(faces)}"
            }
        
        return {
            "valid": True,
            "faces_count": 1,
            "detection_score": float(faces[0].det_score)
        }
        
    except ValueError as e:
        return {
            "valid": False,
            "error_code": "INVALID_IMAGE",
            "message": str(e)
        }
