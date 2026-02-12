"""
Similarity computation for face embeddings.
"""
import numpy as np
from typing import Dict, Any, Optional

from app.core.config import get_settings


def cosine_similarity(
    embedding1: np.ndarray,
    embedding2: np.ndarray
) -> float:
    """
    Compute cosine similarity between two embeddings.
    
    Args:
        embedding1: First embedding vector.
        embedding2: Second embedding vector.
        
    Returns:
        float: Cosine similarity score between -1 and 1.
    """
    # Normalize vectors
    norm1 = np.linalg.norm(embedding1)
    norm2 = np.linalg.norm(embedding2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    # Compute cosine similarity
    similarity = np.dot(embedding1, embedding2) / (norm1 * norm2)
    
    return float(similarity)


def euclidean_distance(
    embedding1: np.ndarray,
    embedding2: np.ndarray
) -> float:
    """
    Compute Euclidean distance between two embeddings.
    
    Args:
        embedding1: First embedding vector.
        embedding2: Second embedding vector.
        
    Returns:
        float: Euclidean distance.
    """
    return float(np.linalg.norm(embedding1 - embedding2))


def compare_embeddings(
    emb1: np.ndarray,
    emb2: np.ndarray,
    threshold: Optional[float] = None
) -> Dict[str, Any]:
    """
    Compare two face embeddings and determine if they match.
    
    Args:
        emb1: First embedding vector (512-d).
        emb2: Second embedding vector (512-d).
        threshold: Similarity threshold for match. Uses default if None.
        
    Returns:
        Dict containing:
            - match: bool - Whether embeddings match
            - similarity_score: float - Cosine similarity (0 to 1)
            - distance: float - 1 - similarity_score
            - threshold: float - Threshold used for comparison
    """
    if threshold is None:
        threshold = get_settings().SIMILARITY_THRESHOLD
    
    # Compute similarity
    similarity = cosine_similarity(emb1, emb2)
    
    # Convert to 0-1 range if needed (cosine can be -1 to 1)
    # InsightFace embeddings are typically normalized, so usually 0 to 1
    similarity_normalized = max(0.0, min(1.0, similarity))
    
    # Distance is inverse of similarity
    distance = 1.0 - similarity_normalized
    
    # Determine match
    is_match = similarity_normalized >= threshold
    
    return {
        "match": is_match,
        "similarity_score": round(similarity_normalized, 4),
        "distance": round(distance, 4),
        "threshold": threshold
    }


def batch_compare(
    base_embedding: np.ndarray,
    check_embeddings: list[np.ndarray],
    threshold: Optional[float] = None
) -> list[Dict[str, Any]]:
    """
    Compare a base embedding against multiple check embeddings.
    
    Args:
        base_embedding: Reference embedding.
        check_embeddings: List of embeddings to compare against.
        threshold: Similarity threshold.
        
    Returns:
        List of comparison results.
    """
    results = []
    for idx, check_emb in enumerate(check_embeddings):
        result = compare_embeddings(base_embedding, check_emb, threshold)
        result["index"] = idx
        results.append(result)
    
    return results


def find_best_match(
    base_embedding: np.ndarray,
    candidates: list[np.ndarray],
    threshold: Optional[float] = None
) -> Optional[Dict[str, Any]]:
    """
    Find the best matching embedding from candidates.
    
    Args:
        base_embedding: Reference embedding.
        candidates: List of candidate embeddings.
        threshold: Minimum threshold for a valid match.
        
    Returns:
        Best match result or None if no match above threshold.
    """
    if not candidates:
        return None
    
    if threshold is None:
        threshold = get_settings().SIMILARITY_THRESHOLD
    
    best_match = None
    best_similarity = -1.0
    
    for idx, candidate in enumerate(candidates):
        similarity = cosine_similarity(base_embedding, candidate)
        if similarity > best_similarity:
            best_similarity = similarity
            best_match = {
                "index": idx,
                "similarity_score": round(max(0.0, min(1.0, similarity)), 4),
                "distance": round(1.0 - max(0.0, min(1.0, similarity)), 4),
            }
    
    if best_match and best_match["similarity_score"] >= threshold:
        best_match["match"] = True
        best_match["threshold"] = threshold
        return best_match
    
    return None
