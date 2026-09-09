"""
COMPUTE
=======

1. WHAT IS COMPUTE IN AI ENGINEERING?
--------------------------------------
Compute refers to the processing resources used to train, fine-tune, and run
machine learning models. The type and scale of compute directly affect training
time, inference latency, and cost.

In AI Engineering:
- Training large models often requires GPUs or TPUs.
- Inference can run on CPUs for small models or GPUs/TPUs for larger ones.
- Serverless and auto-scaling help match compute to demand.

2. CORE CONCEPTS
----------------
A. CPU (Central Processing Unit)
   - General-purpose processor.
   - Good for data preprocessing, small models, and orchestration.
   - Not efficient for large matrix operations.

B. GPU (Graphics Processing Unit)
   - Massively parallel architecture ideal for matrix and tensor operations.
   - NVIDIA GPUs dominate ML training with CUDA.
   - Used for training deep neural networks and serving large models.

C. TPU (Tensor Processing Unit)
   - Google's custom accelerator optimised for TensorFlow/JAX workloads.
   - Very efficient for specific ML operations.

D. Cloud Compute Services
   - AWS EC2, Google Compute Engine, Azure Virtual Machines.
   - Instances can be CPU-only, GPU-enabled, or specialised accelerators.

E. Serverless / Managed Compute
   - AWS Lambda, Google Cloud Functions, Azure Functions.
   - Pay per request, auto-scaling, but limited runtime/resources.

F. Training vs Inference
   - Training: needs high throughput, often distributed across many GPUs.
   - Inference: needs low latency or high throughput depending on use case.

G. Quantisation and Distillation
   - Techniques to reduce model size and compute requirements for inference.

3. CODE IMPLEMENTATION
----------------------
Compare theoretical throughput of CPU vs GPU for matrix multiplication and
discuss compute choices.
"""

import time
import random
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Naive matrix multiplication (simulates CPU-like sequential work)
# ---------------------------------------------------------------------------
def matmul_cpu(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    rows_a, cols_a = len(A), len(A[0])
    cols_b = len(B[0])
    result = [[0.0] * cols_b for _ in range(rows_a)]
    for i in range(rows_a):
        for j in range(cols_b):
            for k in range(cols_a):
                result[i][j] += A[i][k] * B[k][j]
    return result


def generate_matrix(rows: int, cols: int) -> List[List[float]]:
    random.seed(42)
    return [[random.random() for _ in range(cols)] for _ in range(rows)]


def demo_compute_comparison():
    size = 150
    A = generate_matrix(size, size)
    B = generate_matrix(size, size)

    start = time.perf_counter()
    _ = matmul_cpu(A, B)
    elapsed = time.perf_counter() - start

    print("Compute Comparison Demo")
    print(f"  CPU-style matrix multiply {size}x{size}: {elapsed:.4f} seconds")
    print("  GPUs can parallelise this operation much faster using CUDA/Metal kernels.")


# ---------------------------------------------------------------------------
# Hardware options table
# ---------------------------------------------------------------------------
def demo_hardware_options():
    print("\nHardware Options for ML")
    options = [
        ("CPU", "General purpose, low cost, slow for deep learning"),
        ("GPU", "Parallel processing, best for training and large inference"),
        ("TPU", "Google accelerator, excellent for TensorFlow/JAX"),
        ("Edge TPU / NPU", "On-device inference, low power"),
        ("Cloud VM", "Flexible, scalable, pay-as-you-go"),
        ("Serverless", "Event-driven, auto-scaling, limited runtime"),
    ]
    for name, desc in options:
        print(f"  {name:<18}: {desc}")


# ---------------------------------------------------------------------------
# Compute cost estimation concept
# ---------------------------------------------------------------------------
def estimate_training_cost(hours: float, gpu_count: int, cost_per_gpu_hour: float) -> float:
    return hours * gpu_count * cost_per_gpu_hour


def demo_cost_estimation():
    print("\nTraining Cost Estimation")
    scenarios = [
        ("Small experiment", 2, 1, 1.5),
        ("Medium fine-tuning", 24, 4, 2.0),
        ("Large pre-training", 168, 64, 3.5),
    ]
    print(f"{'Scenario':<20} | {'Hours':>6} | {'GPUs':>5} | {'$/h':>6} | {'Total $':>10}")
    print("-" * 60)
    for name, hours, gpus, price in scenarios:
        cost = estimate_training_cost(hours, gpus, price)
        print(f"{name:<20} | {hours:>6} | {gpus:>5} | {price:>6.2f} | {cost:>10,.2f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_compute_comparison()
    demo_hardware_options()
    demo_cost_estimation()
