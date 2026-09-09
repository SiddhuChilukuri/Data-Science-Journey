"""
CONTAINERS
==========

1. WHAT ARE CONTAINERS?
-----------------------
Containers are lightweight, portable units that package an application and all
its dependencies so it runs consistently across different environments.

Containers share the host operating system kernel but isolate the application
processes, filesystem, and network. This makes them more lightweight than virtual
machines (VMs).

In AI Engineering:
- Reproducible ML environments for training and inference.
- Deploy models at scale with orchestrators like Kubernetes.
- Isolate dependencies to avoid "it works on my machine" problems.

2. CORE CONCEPTS
----------------
A. Container vs Virtual Machine
   - VM: full OS per instance, heavy, slow to start.
   - Container: shares host OS kernel, lightweight, fast to start.

B. Container Runtime
   The engine that runs containers, e.g., Docker, containerd, Podman.

C. Image Layers
   Docker images are built in layers. Reusable layers reduce storage and build time.

D. Portability
   A container built on one machine runs the same way on another (if architectures match).

E. Isolation
   Containers use Linux namespaces and cgroups to isolate processes and resources.

F. Orchestration
   Tools like Kubernetes manage many containers across a cluster: scaling, load balancing,
self-healing, rolling updates.

3. CODE IMPLEMENTATION
----------------------
Simulate a simple container runtime concept: process isolation, resource limits,
and image layering.
"""

from typing import Dict, List


# ---------------------------------------------------------------------------
# Simulate a container image as layers
# ---------------------------------------------------------------------------
class ContainerImage:
    def __init__(self, name: str, base: str = None):
        self.name = name
        self.base = base
        self.layers: List[str] = []

    def add_layer(self, instruction: str):
        self.layers.append(instruction)

    def describe(self, indent: int = 0) -> str:
        lines = ["  " * indent + f"Image: {self.name}"]
        if self.base:
            lines.append("  " * (indent + 1) + f"Base: {self.base}")
        for layer in self.layers:
            lines.append("  " * (indent + 1) + f"Layer: {layer}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Simulate a running container
# ---------------------------------------------------------------------------
class Container:
    def __init__(self, container_id: str, image: ContainerImage, cpu_limit: float = 1.0, memory_limit_mb: int = 512):
        self.container_id = container_id
        self.image = image
        self.cpu_limit = cpu_limit
        self.memory_limit_mb = memory_limit_mb
        self.running = False
        self.processes: List[str] = []

    def start(self, command: str):
        self.running = True
        self.processes.append(command)
        return f"Container {self.container_id} started: {command}"

    def stop(self):
        self.running = False
        self.processes.clear()
        return f"Container {self.container_id} stopped"

    def info(self) -> Dict[str, any]:
        return {
            "id": self.container_id,
            "image": self.image.name,
            "cpu_limit": self.cpu_limit,
            "memory_limit_mb": self.memory_limit_mb,
            "running": self.running,
            "processes": self.processes,
        }


# ---------------------------------------------------------------------------
# Container runtime simulator
# ---------------------------------------------------------------------------
class ContainerRuntime:
    def __init__(self):
        self.images: Dict[str, ContainerImage] = {}
        self.containers: Dict[str, Container] = {}
        self.next_id = 1

    def build_image(self, name: str, base: str, instructions: List[str]) -> ContainerImage:
        image = ContainerImage(name, base)
        for instruction in instructions:
            image.add_layer(instruction)
        self.images[name] = image
        return image

    def run(self, image_name: str, command: str, cpu: float = 1.0, memory: int = 512) -> Container:
        if image_name not in self.images:
            raise ValueError(f"Image {image_name} not found")
        image = self.images[image_name]
        container_id = f"container_{self.next_id}"
        self.next_id += 1
        container = Container(container_id, image, cpu, memory)
        container.start(command)
        self.containers[container_id] = container
        return container


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------
def demo_container_vs_vm():
    print("Containers vs Virtual Machines")
    comparison = [
        ("Isolation", "OS-level (namespaces/cgroups)", "Hardware-level (hypervisor)"),
        ("Size", "MBs", "GBs"),
        ("Startup", "Seconds", "Minutes"),
        ("OS Kernel", "Shared with host", "Separate per VM"),
        ("Use case", "Microservices, ML APIs", "Multi-OS, strong isolation"),
    ]
    for aspect, container, vm in comparison:
        print(f"  {aspect:<12} | Container: {container:<30} | VM: {vm}")


def demo_image_layers():
    print("\nContainer Image Layers")
    runtime = ContainerRuntime()
    runtime.build_image(
        "python-ml-base",
        "ubuntu:22.04",
        ["Install Python 3.11", "Install common ML libraries"],
    )
    runtime.build_image(
        "my-ml-api",
        "python-ml-base",
        ["Copy application code", "Install app requirements", "Expose port 8000"],
    )

    for image in runtime.images.values():
        print(image.describe())


def demo_run_container():
    print("\nRunning a Container")
    runtime = ContainerRuntime()
    runtime.build_image(
        "my-ml-api",
        "python:3.11-slim",
        ["Copy app code", "Install requirements", "Expose 8000"],
    )
    container = runtime.run("my-ml-api", "uvicorn app:app --host 0.0.0.0 --port 8000", cpu=2.0, memory=1024)
    print(f"  {container.info()}")
    print(f"  Stopping container: {container.stop()}")


def demo_orchestration_concepts():
    print("\nContainer Orchestration Concepts")
    concepts = [
        ("Pod", "Smallest deployable unit in Kubernetes"),
        ("Deployment", "Manages replicas and rolling updates"),
        ("Service", "Exposes pods via a stable network endpoint"),
        ("Ingress", "Routes external HTTP traffic to services"),
        ("ConfigMap/Secret", "Manage configuration and sensitive data"),
        ("Horizontal Pod Autoscaler", "Scales pods based on CPU/memory load"),
    ]
    for name, desc in concepts:
        print(f"  {name:<28}: {desc}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_container_vs_vm()
    demo_image_layers()
    demo_run_container()
    demo_orchestration_concepts()
