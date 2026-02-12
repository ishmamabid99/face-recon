"""
Unit tests for face verification API.
"""
import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock
import sys

# Mock insightface before importing our modules
sys.modules['insightface'] = MagicMock()
sys.modules['insightface.app'] = MagicMock()


class TestSimilarity:
    """Tests for similarity computation."""
    
    def test_cosine_similarity_identical(self):
        """Test cosine similarity of identical vectors."""
        from app.services.similarity import cosine_similarity
        
        vec = np.random.randn(512).astype(np.float32)
        similarity = cosine_similarity(vec, vec)
        
        assert similarity == pytest.approx(1.0, rel=1e-5)
    
    def test_cosine_similarity_orthogonal(self):
        """Test cosine similarity of orthogonal vectors."""
        from app.services.similarity import cosine_similarity
        
        vec1 = np.zeros(512, dtype=np.float32)
        vec1[0] = 1.0
        vec2 = np.zeros(512, dtype=np.float32)
        vec2[1] = 1.0
        
        similarity = cosine_similarity(vec1, vec2)
        
        assert similarity == pytest.approx(0.0, abs=1e-5)
    
    def test_cosine_similarity_opposite(self):
        """Test cosine similarity of opposite vectors."""
        from app.services.similarity import cosine_similarity
        
        vec = np.random.randn(512).astype(np.float32)
        similarity = cosine_similarity(vec, -vec)
        
        assert similarity == pytest.approx(-1.0, rel=1e-5)
    
    def test_compare_embeddings_match(self):
        """Test embedding comparison with matching faces."""
        from app.services.similarity import compare_embeddings
        
        # Create similar embeddings (simulating same person)
        base = np.random.randn(512).astype(np.float32)
        base = base / np.linalg.norm(base)
        
        # Add small noise
        noise = np.random.randn(512).astype(np.float32) * 0.1
        check = base + noise
        check = check / np.linalg.norm(check)
        
        result = compare_embeddings(base, check, threshold=0.3)
        
        assert result["match"] is True
        assert 0 <= result["similarity_score"] <= 1
        assert result["threshold"] == 0.3
    
    def test_compare_embeddings_no_match(self):
        """Test embedding comparison with different faces."""
        from app.services.similarity import compare_embeddings
        
        # Create very different embeddings
        emb1 = np.random.randn(512).astype(np.float32)
        emb1 = emb1 / np.linalg.norm(emb1)
        
        emb2 = np.random.randn(512).astype(np.float32)
        emb2 = emb2 / np.linalg.norm(emb2)
        
        result = compare_embeddings(emb1, emb2, threshold=0.9)
        
        # Random vectors have low similarity
        assert result["similarity_score"] < 0.9
        assert result["match"] is False
    
    def test_compare_embeddings_threshold_behavior(self):
        """Test threshold edge cases."""
        from app.services.similarity import compare_embeddings
        
        vec = np.random.randn(512).astype(np.float32)
        vec = vec / np.linalg.norm(vec)
        
        # Same vector should always match
        result_high = compare_embeddings(vec, vec, threshold=0.99)
        result_low = compare_embeddings(vec, vec, threshold=0.1)
        
        assert result_high["match"] is True
        assert result_low["match"] is True


class TestImageUtils:
    """Tests for image utilities."""
    
    def test_decode_valid_image(self):
        """Test decoding a valid image."""
        # Create a simple test image bytes (1x1 white pixel JPEG)
        import cv2
        
        # Create test image
        test_img = np.ones((100, 100, 3), dtype=np.uint8) * 255
        _, encoded = cv2.imencode('.jpg', test_img)
        image_bytes = encoded.tobytes()
        
        from app.services.image_utils import decode_image
        
        result = decode_image(image_bytes)
        
        assert result is not None
        assert result.shape[0] == 100
        assert result.shape[1] == 100
    
    def test_decode_invalid_image(self):
        """Test decoding invalid image bytes."""
        from app.services.image_utils import decode_image
        
        with pytest.raises(ValueError, match="Failed to decode"):
            decode_image(b"not an image")
    
    def test_resize_image_downscale(self):
        """Test image downsizing."""
        from app.services.image_utils import resize_image
        
        # Create large image
        large_img = np.ones((1000, 1000, 3), dtype=np.uint8)
        
        result = resize_image(large_img, max_size=640)
        
        assert max(result.shape[:2]) == 640
    
    def test_resize_image_no_upscale(self):
        """Test that small images aren't upscaled."""
        from app.services.image_utils import resize_image
        
        small_img = np.ones((100, 100, 3), dtype=np.uint8)
        
        result = resize_image(small_img, max_size=640)
        
        assert result.shape == small_img.shape
    
    def test_validate_image_bytes_valid(self):
        """Test image validation with valid image."""
        import cv2
        
        test_img = np.ones((100, 100, 3), dtype=np.uint8) * 255
        _, encoded = cv2.imencode('.jpg', test_img)
        image_bytes = encoded.tobytes()
        
        from app.services.image_utils import validate_image_bytes
        
        assert validate_image_bytes(image_bytes) is True
    
    def test_validate_image_bytes_invalid(self):
        """Test image validation with invalid data."""
        from app.services.image_utils import validate_image_bytes
        
        assert validate_image_bytes(b"invalid") is False


class TestFaceService:
    """Tests for face extraction service."""
    
    def test_face_extraction_error_class(self):
        """Test FaceExtractionError exception."""
        from app.services.face_service import FaceExtractionError
        
        error = FaceExtractionError(
            error_code="NO_FACE_DETECTED",
            message="No face found"
        )
        
        assert error.error_code == "NO_FACE_DETECTED"
        assert error.message == "No face found"
        assert str(error) == "No face found"


class TestConfig:
    """Tests for configuration."""
    
    def test_settings_defaults(self):
        """Test default settings values."""
        from app.core.config import Settings
        
        settings = Settings()
        
        assert settings.API_VERSION == "1.0.0"
        assert settings.MODEL_NAME == "buffalo_l"
        assert settings.SIMILARITY_THRESHOLD == 0.45
        assert settings.OMP_NUM_THREADS == 1


class TestSchemas:
    """Tests for Pydantic schemas."""
    
    def test_verification_response_schema(self):
        """Test VerificationResponse schema."""
        from app.schemas.response import VerificationResponse
        
        response = VerificationResponse(
            match=True,
            similarity_score=0.75,
            distance=0.25,
            threshold=0.45,
            face_detected_base=True,
            face_detected_check=True,
            processing_time_ms=100.5
        )
        
        assert response.match is True
        assert response.similarity_score == 0.75
        assert response.distance == 0.25
    
    def test_health_response_schema(self):
        """Test HealthResponse schema."""
        from app.schemas.response import HealthResponse
        
        response = HealthResponse(
            status="ok",
            model_loaded=True
        )
        
        assert response.status == "ok"
        assert response.model_loaded is True
    
    def test_error_response_schema(self):
        """Test ErrorResponse schema."""
        from app.schemas.response import ErrorResponse
        
        response = ErrorResponse(
            error_code="NO_FACE_DETECTED",
            message="No face found in image"
        )
        
        assert response.error_code == "NO_FACE_DETECTED"
        assert response.message == "No face found in image"


class TestBatchCompare:
    """Tests for batch comparison functionality."""
    
    def test_batch_compare(self):
        """Test batch embedding comparison."""
        from app.services.similarity import batch_compare
        
        base = np.random.randn(512).astype(np.float32)
        base = base / np.linalg.norm(base)
        
        candidates = [
            np.random.randn(512).astype(np.float32) / np.linalg.norm(np.random.randn(512))
            for _ in range(5)
        ]
        
        results = batch_compare(base, candidates, threshold=0.5)
        
        assert len(results) == 5
        for i, result in enumerate(results):
            assert result["index"] == i
            assert "match" in result
            assert "similarity_score" in result
    
    def test_find_best_match(self):
        """Test finding best match from candidates."""
        from app.services.similarity import find_best_match
        
        base = np.random.randn(512).astype(np.float32)
        base = base / np.linalg.norm(base)
        
        # Create candidates with one being similar to base
        candidates = [
            np.random.randn(512).astype(np.float32)
            for _ in range(4)
        ]
        # Add the base itself as one candidate (should be best match)
        candidates.append(base.copy())
        
        # Normalize all candidates
        candidates = [c / np.linalg.norm(c) for c in candidates]
        
        result = find_best_match(base, candidates, threshold=0.5)
        
        assert result is not None
        assert result["index"] == 4  # The copy of base
        assert result["similarity_score"] >= 0.99


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
