"""
Load testing script for Face Verification API using Locust.

Usage:
    locust -f locustfile.py --host=http://localhost:8000

Or run headless:
    locust -f locustfile.py --host=http://localhost:8000 --headless -u 10 -r 2 -t 60s
"""
import os
import io
from locust import HttpUser, task, between
import numpy as np
import cv2


def generate_test_image(with_face: bool = True) -> bytes:
    """
    Generate a test image for load testing.
    
    In production testing, use real face images.
    This generates synthetic images for demonstration.
    """
    # Create a simple colored image
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    
    if with_face:
        # Draw a "face-like" oval (not a real face, for testing only)
        center = (320, 320)
        axes = (100, 130)
        cv2.ellipse(img, center, axes, 0, 0, 360, (200, 180, 170), -1)
        
        # Draw "eyes"
        cv2.circle(img, (280, 290), 15, (50, 50, 50), -1)
        cv2.circle(img, (360, 290), 15, (50, 50, 50), -1)
        
        # Draw "mouth"
        cv2.ellipse(img, (320, 380), (40, 20), 0, 0, 180, (150, 100, 100), 2)
    else:
        # Just noise
        img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    
    # Encode to JPEG
    _, encoded = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return encoded.tobytes()


class FaceVerificationUser(HttpUser):
    """
    Simulated user for load testing face verification API.
    """
    
    # Wait time between tasks (simulates real user behavior)
    wait_time = between(0.5, 2.0)
    
    def on_start(self):
        """Called when a simulated user starts."""
        # Pre-generate test images
        self.base_image = generate_test_image(with_face=True)
        self.check_image = generate_test_image(with_face=True)
        self.no_face_image = generate_test_image(with_face=False)
    
    @task(10)
    def verify_faces(self):
        """
        Main verification task - most common operation.
        Weight: 10 (high frequency)
        """
        files = {
            "base_image": ("base.jpg", io.BytesIO(self.base_image), "image/jpeg"),
            "check_image": ("check.jpg", io.BytesIO(self.check_image), "image/jpeg")
        }
        
        with self.client.post(
            "/api/v1/verify",
            files=files,
            catch_response=True
        ) as response:
            if response.status_code == 200:
                response.success()
            elif response.status_code == 400:
                # Expected for no-face images in test
                response.success()
            else:
                response.failure(f"Unexpected status: {response.status_code}")
    
    @task(3)
    def health_check(self):
        """
        Health check endpoint.
        Weight: 3 (moderate frequency)
        """
        with self.client.get("/api/v1/health", catch_response=True) as response:
            if response.status_code == 200:
                data = response.json()
                if data.get("status") == "ok":
                    response.success()
                else:
                    response.failure("Health check returned non-ok status")
            else:
                response.failure(f"Health check failed: {response.status_code}")
    
    @task(2)
    def readiness_check(self):
        """
        Readiness check endpoint.
        Weight: 2 (lower frequency)
        """
        with self.client.get("/api/v1/ready", catch_response=True) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(f"Readiness check failed: {response.status_code}")
    
    @task(1)
    def root_endpoint(self):
        """
        Root endpoint check.
        Weight: 1 (low frequency)
        """
        with self.client.get("/", catch_response=True) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(f"Root endpoint failed: {response.status_code}")


class HighLoadUser(HttpUser):
    """
    High-frequency user for stress testing.
    """
    
    wait_time = between(0.1, 0.5)
    
    def on_start(self):
        self.base_image = generate_test_image(with_face=True)
        self.check_image = generate_test_image(with_face=True)
    
    @task
    def rapid_verify(self):
        """Rapid-fire verification requests."""
        files = {
            "base_image": ("base.jpg", io.BytesIO(self.base_image), "image/jpeg"),
            "check_image": ("check.jpg", io.BytesIO(self.check_image), "image/jpeg")
        }
        
        self.client.post("/api/v1/verify", files=files)


if __name__ == "__main__":
    print("Run this script with: locust -f locustfile.py --host=http://localhost:8000")
