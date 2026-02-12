#!/usr/bin/env python3
"""Threshold Calibration Script for Face Verification API.

Outputs similarity score distributions for genuine (same-person) vs impostor
(different-person) pairs to help tune the match threshold.

This script is intentionally dependency-light (no matplotlib/scipy).

Usage:
    python scripts/calibrate_threshold.py --api-url http://localhost:8000 \
      --genuine-dir ./genuine_pairs --impostor-dir ./impostor_pairs --json-output calibration.json

Directory structure expected:
    genuine_pairs/pair_001/{image1.jpg,image2.jpg}
    impostor_pairs/pair_001/{image1.jpg,image2.jpg}
"""
import os
import sys
import argparse
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple, Optional
import json

import numpy as np


@dataclass
class CalibrationResult:
    """Results from threshold calibration."""
    genuine_scores: List[float]
    impostor_scores: List[float]
    genuine_mean: float
    genuine_std: float
    impostor_mean: float
    impostor_std: float
    optimal_threshold: float
    eer: float  # Equal Error Rate
    far_at_threshold: float  # False Accept Rate
    frr_at_threshold: float  # False Reject Rate


def compute_far_frr(
    genuine_scores: List[float],
    impostor_scores: List[float],
    threshold: float
) -> Tuple[float, float]:
    """
    Compute False Accept Rate and False Reject Rate at a given threshold.
    
    FAR = impostor scores >= threshold / total impostor
    FRR = genuine scores < threshold / total genuine
    """
    if not genuine_scores or not impostor_scores:
        return 0.0, 0.0
    
    # False Accept Rate: impostors incorrectly accepted
    far = sum(1 for s in impostor_scores if s >= threshold) / len(impostor_scores)
    
    # False Reject Rate: genuine incorrectly rejected
    frr = sum(1 for s in genuine_scores if s < threshold) / len(genuine_scores)
    
    return far, frr


def find_eer_threshold(
    genuine_scores: List[float],
    impostor_scores: List[float]
) -> Tuple[float, float]:
    """
    Find the threshold where FAR equals FRR (Equal Error Rate point).
    
    Returns:
        Tuple of (optimal_threshold, eer)
    """
    thresholds = np.linspace(0, 1, 1000)
    
    min_diff = float('inf')
    best_threshold = 0.5
    best_far = 0.5
    best_frr = 0.5
    
    for threshold in thresholds:
        far, frr = compute_far_frr(genuine_scores, impostor_scores, threshold)
        diff = abs(far - frr)
        
        if diff < min_diff:
            min_diff = diff
            best_threshold = threshold
            best_far = far
            best_frr = frr
    
    eer = (best_far + best_frr) / 2
    return best_threshold, eer


def plot_score_distributions(
    genuine_scores: List[float],
    impostor_scores: List[float],
    threshold: float,
    output_path: str
) -> None:
    """Plot the distribution of genuine and impostor scores."""
    
    # Keep the script dependency-light: write histogram data to JSON instead of plotting.
    genuine_hist, genuine_bins = np.histogram(genuine_scores, bins=50, range=(0, 1), density=True)
    impostor_hist, impostor_bins = np.histogram(impostor_scores, bins=50, range=(0, 1), density=True)

    payload = {
        "threshold": float(threshold),
        "genuine": {
            "bins": genuine_bins.tolist(),
            "density": genuine_hist.tolist(),
        },
        "impostor": {
            "bins": impostor_bins.tolist(),
            "density": impostor_hist.tolist(),
        },
    }

    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"📊 Distribution JSON saved to: {output_path}")


def simulate_scores(
    n_genuine: int = 100,
    n_impostor: int = 100,
    genuine_mean: float = 0.75,
    genuine_std: float = 0.1,
    impostor_mean: float = 0.25,
    impostor_std: float = 0.1
) -> Tuple[List[float], List[float]]:
    """
    Generate simulated scores for demonstration/testing.
    
    In production, replace this with actual API calls.
    """
    np.random.seed(42)
    
    # Generate genuine scores (should be high - same person)
    genuine = np.random.normal(genuine_mean, genuine_std, n_genuine)
    genuine = np.clip(genuine, 0, 1)
    
    # Generate impostor scores (should be low - different people)
    impostor = np.random.normal(impostor_mean, impostor_std, n_impostor)
    impostor = np.clip(impostor, 0, 1)
    
    return genuine.tolist(), impostor.tolist()


async def get_scores_from_api(
    api_url: str,
    pairs_dir: Path,
    is_genuine: bool
) -> List[float]:
    """
    Get similarity scores from the API for image pairs.
    
    Args:
        api_url: Base URL of the face verification API
        pairs_dir: Directory containing pair subdirectories
        is_genuine: Whether these are genuine (same person) pairs
    
    Returns:
        List of similarity scores
    """
    import httpx
    import io
    
    scores = []
    pair_type = "genuine" if is_genuine else "impostor"
    
    if not pairs_dir.exists():
        print(f"⚠️  Directory not found: {pairs_dir}")
        return scores
    
    pair_dirs = [d for d in pairs_dir.iterdir() if d.is_dir()]
    
    if not pair_dirs:
        print(f"⚠️  No pair directories found in {pairs_dir}")
        return scores
    
    print(f"📁 Processing {len(pair_dirs)} {pair_type} pairs...")
    
    async with httpx.AsyncClient(timeout=30.0) as client:
        for pair_dir in pair_dirs:
            images = list(pair_dir.glob("*.jpg")) + list(pair_dir.glob("*.png"))
            
            if len(images) < 2:
                print(f"   ⚠️  Skipping {pair_dir.name}: needs 2 images")
                continue
            
            # Read the first two images
            with open(images[0], 'rb') as f:
                base_bytes = f.read()
            with open(images[1], 'rb') as f:
                check_bytes = f.read()
            
            try:
                files = {
                    "base_image": (images[0].name, io.BytesIO(base_bytes), "image/jpeg"),
                    "check_image": (images[1].name, io.BytesIO(check_bytes), "image/jpeg")
                }
                
                response = await client.post(f"{api_url}/api/v1/verify", files=files)
                
                if response.status_code == 200:
                    data = response.json()
                    score = data.get("similarity_score", 0)
                    scores.append(score)
                    print(f"   ✓ {pair_dir.name}: {score:.4f}")
                else:
                    print(f"   ✗ {pair_dir.name}: API error {response.status_code}")
                    
            except Exception as e:
                print(f"   ✗ {pair_dir.name}: {e}")
    
    return scores


def run_calibration(
    genuine_scores: List[float],
    impostor_scores: List[float]
) -> CalibrationResult:
    """Run the threshold calibration analysis."""
    
    if not genuine_scores or not impostor_scores:
        raise ValueError("Need both genuine and impostor scores for calibration")
    
    # Find optimal threshold (EER point)
    optimal_threshold, eer = find_eer_threshold(genuine_scores, impostor_scores)
    
    # Calculate metrics at optimal threshold
    far, frr = compute_far_frr(genuine_scores, impostor_scores, optimal_threshold)
    
    return CalibrationResult(
        genuine_scores=genuine_scores,
        impostor_scores=impostor_scores,
        genuine_mean=float(np.mean(genuine_scores)),
        genuine_std=float(np.std(genuine_scores)),
        impostor_mean=float(np.mean(impostor_scores)),
        impostor_std=float(np.std(impostor_scores)),
        optimal_threshold=optimal_threshold,
        eer=eer,
        far_at_threshold=far,
        frr_at_threshold=frr
    )


def print_calibration_results(result: CalibrationResult) -> None:
    """Print calibration results in a formatted way."""
    
    print("\n" + "=" * 60)
    print("🎯 THRESHOLD CALIBRATION RESULTS")
    print("=" * 60)
    
    print(f"\n📊 Genuine Pairs (same person):")
    print(f"   Count:     {len(result.genuine_scores)}")
    print(f"   Mean:      {result.genuine_mean:.4f}")
    print(f"   Std Dev:   {result.genuine_std:.4f}")
    
    print(f"\n📊 Impostor Pairs (different people):")
    print(f"   Count:     {len(result.impostor_scores)}")
    print(f"   Mean:      {result.impostor_mean:.4f}")
    print(f"   Std Dev:   {result.impostor_std:.4f}")
    
    print(f"\n🎯 Recommended Threshold: {result.optimal_threshold:.4f}")
    print(f"   Equal Error Rate (EER): {result.eer:.4%}")
    
    print(f"\n📈 At recommended threshold:")
    print(f"   False Accept Rate (FAR): {result.far_at_threshold:.4%}")
    print(f"   False Reject Rate (FRR): {result.frr_at_threshold:.4%}")
    
    # Provide security-focused recommendations
    print("\n💡 Recommendations:")
    if result.optimal_threshold < 0.4:
        print("   ⚠️  Low threshold - higher security but more false rejects")
    elif result.optimal_threshold > 0.6:
        print("   ⚠️  High threshold - more convenient but less secure")
    else:
        print("   ✅ Threshold in good range for balanced security/convenience")
    
    # Suggest alternative thresholds
    high_security = result.optimal_threshold + 0.05
    high_convenience = result.optimal_threshold - 0.05
    
    far_hs, frr_hs = compute_far_frr(result.genuine_scores, result.impostor_scores, high_security)
    far_hc, frr_hc = compute_far_frr(result.genuine_scores, result.impostor_scores, high_convenience)
    
    print(f"\n🔒 High Security Threshold: {high_security:.4f}")
    print(f"   FAR: {far_hs:.4%}, FRR: {frr_hs:.4%}")
    
    print(f"\n🚀 High Convenience Threshold: {high_convenience:.4f}")
    print(f"   FAR: {far_hc:.4%}, FRR: {frr_hc:.4%}")
    
    print("\n" + "=" * 60)


async def main():
    parser = argparse.ArgumentParser(
        description="Calibrate face verification threshold"
    )
    parser.add_argument(
        "--api-url",
        default="http://localhost:8000",
        help="Face verification API URL"
    )
    parser.add_argument(
        "--genuine-dir",
        type=Path,
        help="Directory containing genuine (same person) image pairs"
    )
    parser.add_argument(
        "--impostor-dir",
        type=Path,
        help="Directory containing impostor (different person) image pairs"
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Use simulated scores instead of real API calls"
    )
    parser.add_argument(
        "--output",
        default="calibration_distribution.json",
        help="Output path for distribution JSON"
    )
    parser.add_argument(
        "--json-output",
        help="Output path for JSON results"
    )
    
    args = parser.parse_args()
    
    if args.simulate:
        print("🎲 Using simulated scores for demonstration...")
        genuine_scores, impostor_scores = simulate_scores(
            n_genuine=200,
            n_impostor=200
        )
    else:
        if not args.genuine_dir or not args.impostor_dir:
            print("❌ Please provide --genuine-dir and --impostor-dir, or use --simulate")
            return
        
        genuine_scores = await get_scores_from_api(
            args.api_url, args.genuine_dir, is_genuine=True
        )
        impostor_scores = await get_scores_from_api(
            args.api_url, args.impostor_dir, is_genuine=False
        )
    
    if not genuine_scores or not impostor_scores:
        print("❌ Not enough data for calibration")
        return
    
    # Run calibration
    result = run_calibration(genuine_scores, impostor_scores)
    
    # Print results
    print_calibration_results(result)
    
    # Generate plot
    plot_score_distributions(
        genuine_scores,
        impostor_scores,
        result.optimal_threshold,
        args.output
    )
    
    # Save JSON results if requested
    if args.json_output:
        output_data = {
            "optimal_threshold": result.optimal_threshold,
            "eer": result.eer,
            "far_at_threshold": result.far_at_threshold,
            "frr_at_threshold": result.frr_at_threshold,
            "genuine_stats": {
                "count": len(result.genuine_scores),
                "mean": result.genuine_mean,
                "std": result.genuine_std
            },
            "impostor_stats": {
                "count": len(result.impostor_scores),
                "mean": result.impostor_mean,
                "std": result.impostor_std
            }
        }
        
        with open(args.json_output, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        print(f"📄 JSON results saved to: {args.json_output}")


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
