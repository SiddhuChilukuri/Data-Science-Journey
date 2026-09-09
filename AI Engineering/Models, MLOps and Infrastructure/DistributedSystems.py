"""
DISTRIBUTED SYSTEMS
===================

1. WHAT ARE DISTRIBUTED SYSTEMS?
--------------------------------
A distributed system is a collection of independent computers that work together
as a single system. In AI Engineering, distributed systems enable training large
models across many machines, serving models at scale, and processing big datasets
in parallel.

2. CORE CONCEPTS
----------------
A. Parallelism
   - Data parallelism: split data across workers, each with a copy of the model.
   - Model parallelism: split the model itself across workers.
   - Pipeline parallelism: split the model into stages processed sequentially.

B. Synchronisation
   Workers need to coordinate, e.g., gradient averaging in distributed training.

C. Communication
   AllReduce, broadcast, gather, scatter operations combine results from workers.

D. Fault Tolerance
   Systems must handle node failures without crashing the entire job.

E. Distributed Training Frameworks
   Horovod, PyTorch Distributed, TensorFlow Distribution Strategies, DeepSpeed, FSDP.

F. Distributed Serving
   Load balancers route requests to multiple model replicas.

G. Cluster Orchestration
   Kubernetes manages containers across a cluster of machines.

3. CODE IMPLEMENTATION
----------------------
Simulate distributed MapReduce and data-parallel gradient averaging.
"""

from typing import List, Dict, Callable, Any, Tuple
from collections import defaultdict


# ---------------------------------------------------------------------------
# MapReduce simulation
# ---------------------------------------------------------------------------
def map_reduce(
    data: List[Any],
    mapper: Callable[[Any], List[Tuple[str, Any]]],
    reducer: Callable[[str, List[Any]], Any],
    num_workers: int = 4,
) -> Dict[str, Any]:
    """
    Simulate a simple MapReduce job.
    """
    # Map phase: each worker processes a chunk
    chunks = [data[i::num_workers] for i in range(num_workers)]
    mapped = []
    for chunk in chunks:
        for item in chunk:
            mapped.extend(mapper(item))

    # Shuffle phase: group by key
    grouped = defaultdict(list)
    for key, value in mapped:
        grouped[key].append(value)

    # Reduce phase
    result = {key: reducer(key, values) for key, values in grouped.items()}
    return result


def demo_mapreduce():
    documents = [
        "the quick brown fox",
        "the lazy dog",
        "the quick dog jumps",
    ]

    def mapper(doc: str) -> List[Tuple[str, int]]:
        return [(word, 1) for word in doc.split()]

    def reducer(word: str, counts: List[int]) -> int:
        return sum(counts)

    word_counts = map_reduce(documents, mapper, reducer, num_workers=2)

    print("Distributed MapReduce Demo")
    print("Word counts:")
    for word, count in sorted(word_counts.items()):
        print(f"  {word}: {count}")


# ---------------------------------------------------------------------------
# Data-parallel gradient averaging simulation
# ---------------------------------------------------------------------------
def demo_data_parallel_averaging():
    """
    Simulate data-parallel training where each worker computes gradients on a
    batch and gradients are averaged before updating the model.
    """
    # Three workers compute local gradients
    worker_gradients = [
        [0.1, 0.2, -0.05],
        [0.12, 0.18, -0.04],
        [0.09, 0.22, -0.06],
    ]

    # AllReduce: average gradients across workers
    num_workers = len(worker_gradients)
    averaged = [
        sum(g[i] for g in worker_gradients) / num_workers
        for i in range(len(worker_gradients[0]))
    ]

    print("\nData-Parallel Gradient Averaging")
    print(f"  Worker gradients: {worker_gradients}")
    print(f"  Averaged gradient: {[round(g, 4) for g in averaged]}")


# ---------------------------------------------------------------------------
# Model parallelism concept
# ---------------------------------------------------------------------------
def demo_model_parallelism():
    print("\nModel Parallelism Concept")
    print("  Layer 1-4  → GPU 0")
    print("  Layer 5-8  → GPU 1")
    print("  Layer 9-12 → GPU 2")
    print("  Activations flow sequentially across GPUs during forward/backward pass.")


# ---------------------------------------------------------------------------
# Distributed training frameworks
# ---------------------------------------------------------------------------
def demo_frameworks():
    print("\nCommon Distributed Training Frameworks")
    frameworks = [
        ("PyTorch DistributedDataParallel (DDP)", "Data parallelism with AllReduce"),
        ("TensorFlow Distribution Strategies", "Built-in TF distribution API"),
        ("Horovod", "Uber's distributed training framework"),
        ("DeepSpeed", "Microsoft's library for large models"),
        ("FSDP (Fully Sharded Data Parallel)", "PyTorch sharding for large models"),
        ("Ray Train", "Distributed training with Ray"),
    ]
    for name, desc in frameworks:
        print(f"  {name:<40}: {desc}")


# ---------------------------------------------------------------------------
# CAP theorem concept
# ---------------------------------------------------------------------------
def demo_cap_theorem():
    print("\nCAP Theorem")
    print("  In a distributed system, you can guarantee at most two of:")
    print("    Consistency: all nodes see the same data at the same time")
    print("    Availability: every request receives a response")
    print("    Partition tolerance: system continues despite network failures")
    print("  Distributed ML systems usually prioritise availability and partition tolerance.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_mapreduce()
    demo_data_parallel_averaging()
    demo_model_parallelism()
    demo_frameworks()
    demo_cap_theorem()
