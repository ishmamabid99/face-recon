#!/usr/bin/env python3
"""
Simple async HTTP benchmark script for Face Verification API.

Alternative to Locust for quick performance testing.

Usage:
    python benchmark_async.py --url http://localhost:8000 --concurrency 10 --requests 100
"""
import asyncio
import argparse
import time
import statistics
from dataclasses import dataclass
from typing import List
import io

import httpx
import numpy as np
import cv2


@dataclass
class BenchmarkResult:
    """Results from a benchmark run."""
    total_requests: int
    successful_requests: int
    failed_requests: int
    total_time_seconds: float
    requests_per_second: float
    latencies_ms: List[float]
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    avg_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float


def generate_test_image() -> bytes:
    """Generate a synthetic test image."""
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    
    # Draw face-like shape
    cv2.ellipse(img, (320, 320), (100, 130), 0, 0, 360, (200, 180, 170), -1)
    cv2.circle(img, (280, 290), 15, (50, 50, 50), -1)
    cv2.circle(img, (360, 290), 15, (50, 50, 50), -1)
    cv2.ellipse(img, (320, 380), (40, 20), 0, 0, 180, (150, 100, 100), 2)
    
    _, encoded = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return encoded.tobytes()


async def make_verify_request(
    client: httpx.AsyncClient,
    url: str,
    base_image: bytes,
    check_image: bytes
) -> tuple[bool, float]:
    """
    Make a single verification request.
    
    Returns:
        Tuple of (success, latency_ms)
    """
    start = time.perf_counter()
    
    try:
        files = {
            "base_image": ("base.jpg", io.BytesIO(base_image), "image/jpeg"),
            "check_image": ("check.jpg", io.BytesIO(check_image), "image/jpeg")
        }
        
        response = await client.post(f"{url}/api/v1/verify", files=files)
        latency = (time.perf_counter() - start) * 1000
        
        success = response.status_code in (200, 400)  # 400 is expected for test images
        return success, latency
        
    except Exception as e:
        latency = (time.perf_counter() - start) * 1000
        print(f"Request failed: {e}")
        return False, latency


async def run_benchmark(
    url: str,
    concurrency: int,
    total_requests: int,
    timeout: float = 30.0
) -> BenchmarkResult:
    """Run the benchmark with specified parameters."""
    
    print(f"\n🚀 Starting benchmark:")
    print(f"   URL: {url}")
    print(f"   Concurrency: {concurrency}")
    print(f"   Total requests: {total_requests}")
    print(f"   Timeout: {timeout}s")
    print()
    
    # Generate test images
    base_image = generate_test_image()
    check_image = generate_test_image()
    
    # Semaphore to limit concurrency
    semaphore = asyncio.Semaphore(concurrency)
    
    latencies = []
    successes = 0
    failures = 0
    
    async def bounded_request(client: httpx.AsyncClient) -> None:
        nonlocal successes, failures
        async with semaphore:
            success, latency = await make_verify_request(
                client, url, base_image, check_image
            )
            latencies.append(latency)
            if success:
                successes += 1
            else:
                failures += 1
    
    # Create client with connection pooling
    async with httpx.AsyncClient(
        timeout=timeout,
        limits=httpx.Limits(max_connections=concurrency * 2)
    ) as client:
        
        # Warm up
        print("🔥 Warming up...")
        for _ in range(min(5, total_requests)):
            await make_verify_request(client, url, base_image, check_image)
        
        # Clear warmup results
        latencies.clear()
        successes = 0
        failures = 0
        
        # Run benchmark
        print("📊 Running benchmark...")
        start_time = time.perf_counter()
        
        tasks = [bounded_request(client) for _ in range(total_requests)]
        await asyncio.gather(*tasks)
        
        total_time = time.perf_counter() - start_time
    
    # Calculate statistics
    sorted_latencies = sorted(latencies)
    
    result = BenchmarkResult(
        total_requests=total_requests,
        successful_requests=successes,
        failed_requests=failures,
        total_time_seconds=total_time,
        requests_per_second=total_requests / total_time,
        latencies_ms=latencies,
        p50_latency_ms=sorted_latencies[int(len(sorted_latencies) * 0.50)],
        p95_latency_ms=sorted_latencies[int(len(sorted_latencies) * 0.95)],
        p99_latency_ms=sorted_latencies[int(len(sorted_latencies) * 0.99)],
        avg_latency_ms=statistics.mean(latencies),
        min_latency_ms=min(latencies),
        max_latency_ms=max(latencies)
    )
    
    return result


def print_results(result: BenchmarkResult) -> None:
    """Print benchmark results in a formatted way."""
    
    print("\n" + "=" * 60)
    print("📈 BENCHMARK RESULTS")
    print("=" * 60)
    
    print(f"\n📊 Request Statistics:")
    print(f"   Total Requests:     {result.total_requests}")
    print(f"   Successful:         {result.successful_requests}")
    print(f"   Failed:             {result.failed_requests}")
    print(f"   Success Rate:       {result.successful_requests/result.total_requests*100:.1f}%")
    
    print(f"\n⚡ Performance:")
    print(f"   Total Time:         {result.total_time_seconds:.2f}s")
    print(f"   Requests/Second:    {result.requests_per_second:.2f}")
    
    print(f"\n⏱️  Latency (ms):")
    print(f"   Average:            {result.avg_latency_ms:.2f}")
    print(f"   Min:                {result.min_latency_ms:.2f}")
    print(f"   Max:                {result.max_latency_ms:.2f}")
    print(f"   P50 (median):       {result.p50_latency_ms:.2f}")
    print(f"   P95:                {result.p95_latency_ms:.2f}")
    print(f"   P99:                {result.p99_latency_ms:.2f}")
    
    print("\n" + "=" * 60)


async def main():
    parser = argparse.ArgumentParser(
        description="Benchmark Face Verification API"
    )
    parser.add_argument(
        "--url",
        default="http://localhost:8000",
        help="API base URL"
    )
    parser.add_argument(
        "--concurrency", "-c",
        type=int,
        default=10,
        help="Number of concurrent requests"
    )
    parser.add_argument(
        "--requests", "-n",
        type=int,
        default=100,
        help="Total number of requests"
    )
    parser.add_argument(
        "--timeout", "-t",
        type=float,
        default=30.0,
        help="Request timeout in seconds"
    )
    
    args = parser.parse_args()
    
    # Check if server is available
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(f"{args.url}/api/v1/health")
            if response.status_code != 200:
                print(f"⚠️  Server health check failed: {response.status_code}")
                return
        except Exception as e:
            print(f"❌ Cannot connect to server at {args.url}: {e}")
            return
    
    print("✅ Server is healthy")
    
    # Run benchmark
    result = await run_benchmark(
        url=args.url,
        concurrency=args.concurrency,
        total_requests=args.requests,
        timeout=args.timeout
    )
    
    print_results(result)


if __name__ == "__main__":
    asyncio.run(main())
