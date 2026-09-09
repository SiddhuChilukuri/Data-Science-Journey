"""
MODELS (MLOps)
===============

1. WHAT IS MODEL MANAGEMENT?
----------------------------
In MLOps, "models" refers to the lifecycle of machine learning models: training,
saving, versioning, deploying, serving, and monitoring. A trained model is an asset
that must be tracked, tested, and deployed like software.

In AI Engineering:
- Models are saved as artifacts (pickle, ONNX, TensorFlow SavedModel, PyTorch .pt).
- Versioning tracks experiments and model lineage.
- Serving exposes models via APIs for inference.
- Monitoring detects drift and degradation in production.

2. CORE CONCEPTS
----------------
A. Model Artifact
   A serialized version of a trained model that can be loaded later.
   Formats: pickle, joblib, ONNX, TensorFlow SavedModel, PyTorch torch.save.

B. Model Versioning
   Track versions of models alongside code, data, and metrics.
   Tools: MLflow, Weights & Biases, DVC, Git LFS.

C. Model Registry
   A central place to store and manage model versions, stages (staging, production),
   and metadata.

D. Inference / Serving
   Running the model to make predictions.
   Patterns: batch inference, real-time REST/gRPC API, edge deployment.

E. Model Monitoring
   - Data drift: input distribution changes.
   - Concept drift: relationship between inputs and outputs changes.
   - Latency, throughput, error rates.

F. A/B Testing for Models
   Serve two model versions and compare business metrics.

3. CODE IMPLEMENTATION
----------------------
Simulate model training, saving, loading, versioning, and serving in pure Python.
"""

import json
import os
import pickle
from datetime import datetime
from typing import Dict, Any, List, Tuple


# ---------------------------------------------------------------------------
# A simple linear model
# ---------------------------------------------------------------------------
class SimpleModel:
    def __init__(self, weights: List[float] = None, bias: float = 0.0):
        self.weights = weights or []
        self.bias = bias

    def predict(self, x: List[float]) -> float:
        return sum(w * xi for w, xi in zip(self.weights, x)) + self.bias

    def train(self, data: List[Tuple[List[float], float]], lr: float = 0.01, epochs: int = 100):
        n_features = len(data[0][0])
        self.weights = [0.0] * n_features
        for _ in range(epochs):
            for x, y in data:
                pred = self.predict(x)
                error = pred - y
                for i in range(n_features):
                    self.weights[i] -= lr * error * x[i]
                self.bias -= lr * error


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------
class ModelRegistry:
    def __init__(self, path: str = "models"):
        self.path = path
        os.makedirs(path, exist_ok=True)
        self.metadata_file = os.path.join(path, "registry.json")
        self.registry = self._load_registry()

    def _load_registry(self) -> List[Dict[str, Any]]:
        if os.path.exists(self.metadata_file):
            with open(self.metadata_file, "r") as f:
                return json.load(f)
        return []

    def _save_registry(self):
        with open(self.metadata_file, "w") as f:
            json.dump(self.registry, f, indent=2)

    def register(self, model: SimpleModel, name: str, metrics: Dict[str, float]) -> str:
        version = f"{name}_v{len([e for e in self.registry if e['name'] == name]) + 1}"
        timestamp = datetime.now().isoformat()
        artifact_path = os.path.join(self.path, f"{version}.pkl")

        with open(artifact_path, "wb") as f:
            pickle.dump(model, f)

        entry = {
            "name": name,
            "version": version,
            "timestamp": timestamp,
            "artifact_path": artifact_path,
            "metrics": metrics,
            "stage": "staging",
        }
        self.registry.append(entry)
        self._save_registry()
        return version

    def load_model(self, version: str) -> SimpleModel:
        entry = next((e for e in self.registry if e["version"] == version), None)
        if not entry:
            raise ValueError(f"Version {version} not found")
        with open(entry["artifact_path"], "rb") as f:
            return pickle.load(f)

    def promote(self, version: str, stage: str):
        for entry in self.registry:
            if entry["version"] == version:
                entry["stage"] = stage
        self._save_registry()


# ---------------------------------------------------------------------------
# Model server (simulated)
# ---------------------------------------------------------------------------
class ModelServer:
    def __init__(self, registry: ModelRegistry, version: str):
        self.model = registry.load_model(version)

    def predict(self, inputs: List[List[float]]) -> List[float]:
        return [self.model.predict(x) for x in inputs]


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------
def demo_model_lifecycle():
    print("Model Lifecycle Demo")

    # Train
    data = [
        ([1.0], 2.0),
        ([2.0], 4.0),
        ([3.0], 6.0),
        ([4.0], 8.0),
    ]
    model = SimpleModel()
    model.train(data, lr=0.05, epochs=100)
    print(f"  Trained model: weights={model.weights}, bias={model.bias}")

    # Register
    registry = ModelRegistry()
    version = registry.register(model, "linear_regressor", metrics={"mse": 0.01})
    print(f"  Registered as {version}")

    # Load and serve
    server = ModelServer(registry, version)
    predictions = server.predict([[5.0], [10.0]])
    print(f"  Predictions for [5.0], [10.0]: {predictions}")

    # Promote
    registry.promote(version, "production")
    print(f"  Promoted {version} to production")
    print(f"  Registry: {registry.registry}")


# ---------------------------------------------------------------------------
# Demo: Model metadata and monitoring concept
# ---------------------------------------------------------------------------
def demo_monitoring_concepts():
    print("\nModel Monitoring Concepts")
    concepts = [
        ("Data Drift", "Input feature distributions change over time"),
        ("Concept Drift", "Relationship between inputs and outputs changes"),
        ("Latency", "Time to return a prediction"),
        ("Throughput", "Number of predictions per second"),
        ("Error Rate", "Percentage of failed requests"),
    ]
    for name, desc in concepts:
        print(f"  {name:<15}: {desc}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_model_lifecycle()
    demo_monitoring_concepts()
