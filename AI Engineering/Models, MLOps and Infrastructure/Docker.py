"""
DOCKER
======

1. WHAT IS DOCKER?
------------------
Docker is a platform for developing, shipping, and running applications inside
containers. A container packages an application with all its dependencies
(libraries, runtime, system tools) so it runs consistently across environments.

In AI Engineering:
- Containerise ML training, inference, and data pipelines.
- Ensure reproducibility across local, staging, and production.
- Deploy models as microservices (e.g., Flask/FastAPI + Docker).

2. CORE CONCEPTS
----------------
A. Dockerfile
   A script with instructions to build a Docker image.
   Key instructions: FROM, RUN, COPY, WORKDIR, CMD, EXPOSE.

B. Image
   A read-only template used to create containers.

C. Container
   A runnable instance of an image.

D. Docker Hub / Registry
   Stores and shares Docker images.

E. docker-compose
   Defines multi-container applications (e.g., app + database + cache).

F. Best Practices
   - Use small base images (python:3.11-slim).
   - Install dependencies in a requirements.txt.
   - Don't run as root.
   - Use .dockerignore to avoid copying unnecessary files.

3. CODE IMPLEMENTATION
----------------------
Generate a Dockerfile, .dockerignore, and docker-compose.yml for an ML API service.
"""

import os


# ---------------------------------------------------------------------------
# Generate Dockerfile
# ---------------------------------------------------------------------------
def generate_dockerfile() -> str:
    return """# Use a lightweight Python base image
FROM python:3.11-slim

# Set working directory inside the container
WORKDIR /app

# Copy requirements first to leverage Docker layer caching
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Expose the port the app runs on
EXPOSE 8000

# Command to run the application
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
"""


# ---------------------------------------------------------------------------
# Generate requirements.txt
# ---------------------------------------------------------------------------
def generate_requirements() -> str:
    return """fastapi==0.111.0
uvicorn==0.30.0
pydantic==2.7.0
scikit-learn==1.5.0
"""


# ---------------------------------------------------------------------------
# Generate .dockerignore
# ---------------------------------------------------------------------------
def generate_dockerignore() -> str:
    return """__pycache__
*.pyc
*.pyo
*.pyd
.git
.env
.venv
venv/
*.egg-info
.ipynb_checkpoints
models/*.pkl
.DS_Store
"""


# ---------------------------------------------------------------------------
# Generate docker-compose.yml
# ---------------------------------------------------------------------------
def generate_docker_compose() -> str:
    return """version: '3.8'

services:
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - MODEL_PATH=/app/models/model.pkl
    volumes:
      - ./models:/app/models
    depends_on:
      - redis

  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"
"""


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
def demo_docker_files():
    print("Docker Configuration for an ML API Service\n")

    print("=" * 50)
    print("Dockerfile")
    print("=" * 50)
    print(generate_dockerfile())

    print("=" * 50)
    print("requirements.txt")
    print("=" * 50)
    print(generate_requirements())

    print("=" * 50)
    print(".dockerignore")
    print("=" * 50)
    print(generate_dockerignore())

    print("=" * 50)
    print("docker-compose.yml")
    print("=" * 50)
    print(generate_docker_compose())


def demo_commands():
    print("\nCommon Docker Commands")
    commands = [
        ("docker build -t my-ml-api .", "Build an image from Dockerfile"),
        ("docker run -p 8000:8000 my-ml-api", "Run a container"),
        ("docker ps", "List running containers"),
        ("docker stop <container_id>", "Stop a container"),
        ("docker push my-ml-api", "Push image to registry"),
        ("docker-compose up", "Start multi-container app"),
        ("docker-compose down", "Stop multi-container app"),
    ]
    for cmd, desc in commands:
        print(f"  {cmd:<40} # {desc}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_docker_files()
    demo_commands()
