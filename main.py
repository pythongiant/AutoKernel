#!/usr/bin/env python3
"""
GPU Performance Diagnosis Tool - Main Entry Point
Profiles PyTorch models and diagnoses performance bottlenecks.
"""

import argparse
import torch
import torch.nn as nn
from typing import Optional, Callable
import sys

from profiler.collect import ProfileCollector
from profiler.metrics import MetricsCalculator
from profiler.roofline import RooflineAnalyzer
from profiler.diagnose import DiagnosisEngine
from profiler.report import ReportGenerator


def create_test_model(model_name: str) -> nn.Module:
    """Create a test model for profiling."""
    if model_name == "resnet50":
        try:
            from torchvision.models import resnet50
            return resnet50()
        except ImportError:
            print("torchvision not available, using simple CNN")
            return create_simple_cnn()
    elif model_name == "transformer":
        return create_simple_transformer()
    else:
        return create_simple_cnn()


def create_simple_cnn() -> nn.Module:
    """Simple CNN for testing when torchvision unavailable."""
    return nn.Sequential(
        nn.Conv2d(3, 64, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, 128, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(128, 1000)
    )


def create_simple_transformer() -> nn.Module:
    """Simple transformer for testing."""
    return nn.TransformerEncoder(
        nn.TransformerEncoderLayer(d_model=512, nhead=8, batch_first=True),
        num_layers=6
    )


def profile_model(
    model: nn.Module,
    input_generator: Callable,
    steps: int = 50,
    device: str = "cuda",
    warmup_steps: int = 5
) -> dict:
    """
    Profile a PyTorch model and diagnose bottlenecks.
    
    Args:
        model: PyTorch model to profile
        input_generator: Function that generates input tensors
        steps: Number of profiling steps
        device: Device to run on
        warmup_steps: Number of warmup steps before profiling
        
    Returns:
        Dictionary containing diagnosis results
    """
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available")
        sys.exit(1)
    
    # Move model to device
    model = model.to(device)
    model.eval()
    
    print(f"Profiling {model.__class__.__name__} for {steps} steps...")
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Version: {torch.version.cuda}")
    print()
    
    # Warmup
    print("Warming up...")
    with torch.no_grad():
        for _ in range(warmup_steps):
            input_data = input_generator()
            _ = model(input_data)
    torch.cuda.synchronize()
    
    # Collect profiling data
    print("Collecting profiling data...")
    collector = ProfileCollector()
    profile_data = collector.profile(model, input_generator, steps)
    
    # Calculate metrics
    print("Computing derived metrics...")
    calculator = MetricsCalculator(torch.cuda.get_device_properties(0))
    metrics = calculator.calculate(profile_data)
    
    # Roofline analysis
    print("Performing roofline analysis...")
    roofline = RooflineAnalyzer(torch.cuda.get_device_properties(0))
    roofline_results = roofline.analyze(metrics)
    
    # Diagnose bottlenecks
    print("Diagnosing bottlenecks...")
    engine = DiagnosisEngine(torch.cuda.get_device_properties(0))
    diagnosis = engine.diagnose(profile_data, metrics, roofline_results)
    
    # Generate report
    print("\n" + "="*60)
    reporter = ReportGenerator()
    report = reporter.generate(diagnosis, metrics, roofline_results)
    print(report)
    print("="*60)
    
    return {
        "profile_data": profile_data,
        "metrics": metrics,
        "roofline": roofline_results,
        "diagnosis": diagnosis
    }


def main():
    parser = argparse.ArgumentParser(
        description="GPU Performance Diagnosis Tool for PyTorch"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="resnet50",
        choices=["resnet50", "transformer", "simple_cnn"],
        help="Model to profile"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size"
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=50,
        help="Number of profiling steps"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run on"
    )
    
    args = parser.parse_args()
    
    # Create model
    model = create_test_model(args.model)
    
    # Create input generator
    if args.model == "transformer":
        def input_gen():
            return torch.randn(args.batch_size, 128, 512).to(args.device)
    else:
        def input_gen():
            return torch.randn(args.batch_size, 3, 224, 224).to(args.device)
    
    # Profile
    results = profile_model(model, input_gen, args.steps, args.device)
    
    return results


if __name__ == "__main__":
    main()