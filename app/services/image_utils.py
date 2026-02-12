"""
Image processing utilities for face verification.
"""
import cv2
import numpy as np
from typing import Tuple

from app.core.config import get_settings


def decode_image(image_bytes: bytes) -> np.ndarray:
    """
    Decode image bytes to OpenCV format (BGR).
    
    Args:
        image_bytes: Raw image bytes.
        
    Returns:
        np.ndarray: Decoded image in BGR format.
        
    Raises:
        ValueError: If image cannot be decoded.
    """
    # Convert bytes to numpy array
    nparr = np.frombuffer(image_bytes, np.uint8)
    
    # Decode image
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if image is None:
        raise ValueError("Failed to decode image. Invalid image format.")
    
    return image


def resize_image(
    image: np.ndarray,
    max_size: int = None
) -> np.ndarray:
    """
    Resize image to fit within max_size while preserving aspect ratio.
    
    Args:
        image: Input image (BGR format).
        max_size: Maximum dimension size. Uses config default if None.
        
    Returns:
        np.ndarray: Resized image.
    """
    if max_size is None:
        max_size = get_settings().MAX_IMAGE_SIZE
    
    height, width = image.shape[:2]
    
    # Calculate scale factor
    if max(height, width) <= max_size:
        return image
    
    scale = max_size / max(height, width)
    new_width = int(width * scale)
    new_height = int(height * scale)
    
    # Resize with high-quality interpolation
    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )
    
    return resized


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Full preprocessing pipeline for face detection.
    
    Args:
        image_bytes: Raw image bytes.
        
    Returns:
        np.ndarray: Preprocessed image ready for face detection.
        
    Raises:
        ValueError: If image processing fails.
    """
    # Decode
    image = decode_image(image_bytes)
    
    # Resize to prevent memory issues and speed up detection
    image = resize_image(image)
    
    # Convert BGR to RGB (InsightFace expects RGB)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    return image_rgb


def get_image_dimensions(image: np.ndarray) -> Tuple[int, int]:
    """
    Get image dimensions.
    
    Args:
        image: Input image.
        
    Returns:
        Tuple of (height, width).
    """
    return image.shape[:2]


def validate_image_bytes(image_bytes: bytes) -> bool:
    """
    Validate that image bytes can be decoded.
    
    Args:
        image_bytes: Raw image bytes.
        
    Returns:
        bool: True if valid, False otherwise.
    """
    try:
        decode_image(image_bytes)
        return True
    except ValueError:
        return False
