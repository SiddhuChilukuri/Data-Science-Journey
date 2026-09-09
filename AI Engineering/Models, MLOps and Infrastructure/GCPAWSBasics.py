"""
GCP / AWS BASICS
================

1. WHAT ARE CLOUD PLATFORMS?
----------------------------
Cloud platforms like Google Cloud Platform (GCP) and Amazon Web Services (AWS) provide
on-demand computing, storage, networking, and machine learning services over the
internet. They allow AI engineers to train models, deploy APIs, and store data
without managing physical hardware.

2. CORE CONCEPTS
----------------
A. Regions and Availability Zones
   - Region: a geographic area with multiple data centres.
   - Availability Zone (AZ): isolated data centre within a region.
   - Choose regions close to users for low latency and to meet compliance.

B. Identity and Access Management (IAM)
   Control who can access resources and what actions they can perform.

C. Compute Services
   - AWS EC2 / GCP Compute Engine: virtual machines.
   - AWS Lambda / GCP Cloud Functions: serverless compute.
   - AWS SageMaker / GCP Vertex AI: managed ML platform.

D. Storage Services
   - AWS S3 / GCP Cloud Storage: object storage.
   - AWS EBS / GCP Persistent Disk: block storage for VMs.
   - AWS RDS / GCP Cloud SQL: managed relational databases.

E. Networking
   - VPC: isolated virtual network.
   - Load balancers: distribute traffic.
   - CDN: cache content near users.

F. Managed ML Services
   - AWS SageMaker: training, deployment, notebooks, feature store.
   - GCP Vertex AI: unified ML platform.
   - Both support pre-trained models, AutoML, and custom training.

3. CODE IMPLEMENTATION
----------------------
Summarise services in a comparison table and simulate a cloud resource provisioning
workflow.
"""

from typing import List, Dict


# ---------------------------------------------------------------------------
# Service comparison
# ---------------------------------------------------------------------------
def demo_service_comparison():
    services: List[Dict[str, str]] = [
        {"Category": "Compute", "AWS": "EC2", "GCP": "Compute Engine"},
        {"Category": "Serverless", "AWS": "Lambda", "GCP": "Cloud Functions"},
        {"Category": "Object Storage", "AWS": "S3", "GCP": "Cloud Storage"},
        {"Category": "Block Storage", "AWS": "EBS", "GCP": "Persistent Disk"},
        {"Category": "Managed SQL", "AWS": "RDS", "GCP": "Cloud SQL"},
        {"Category": "NoSQL", "AWS": "DynamoDB", "GCP": "Firestore / Bigtable"},
        {"Category": "Managed ML", "AWS": "SageMaker", "GCP": "Vertex AI"},
        {"Category": "Vector Search", "AWS": "OpenSearch / Bedrock", "GCP": "Vertex AI Vector Search"},
        {"Category": "IAM", "AWS": "AWS IAM", "GCP": "Cloud IAM"},
        {"Category": "Container Orchestration", "AWS": "EKS / ECS", "GCP": "GKE / Cloud Run"},
    ]

    print("AWS vs GCP Service Comparison")
    print(f"{'Category':<25} | {'AWS':<22} | {'GCP':<25}")
    print("-" * 75)
    for svc in services:
        print(f"{svc['Category']:<25} | {svc['AWS']:<22} | {svc['GCP']:<25}")


# ---------------------------------------------------------------------------
# Simulate resource provisioning
# ---------------------------------------------------------------------------
class CloudProvisioner:
    def __init__(self, provider: str):
        self.provider = provider
        self.resources: List[Dict[str, str]] = []

    def create_vm(self, name: str, machine_type: str, region: str):
        self.resources.append({
            "type": "VM",
            "name": name,
            "spec": machine_type,
            "region": region,
        })
        print(f"  [{self.provider}] Created VM '{name}' ({machine_type}) in {region}")

    def create_bucket(self, name: str):
        self.resources.append({
            "type": "Object Storage",
            "name": name,
        })
        print(f"  [{self.provider}] Created bucket '{name}'")

    def create_managed_db(self, name: str, engine: str):
        self.resources.append({
            "type": "Managed DB",
            "name": name,
            "engine": engine,
        })
        print(f"  [{self.provider}] Created managed database '{name}' ({engine})")

    def list_resources(self):
        print(f"\n  Resources on {self.provider}:")
        for r in self.resources:
            print(f"    - {r['type']}: {r}")


def demo_provisioning():
    print("\nSimulated Cloud Provisioning Workflow")

    aws = CloudProvisioner("AWS")
    aws.create_vm("training-node-1", "p3.2xlarge", "us-east-1")
    aws.create_bucket("my-ml-datasets")
    aws.create_managed_db("experiment-db", "postgres")
    aws.list_resources()

    gcp = CloudProvisioner("GCP")
    gcp.create_vm("inference-node-1", "n1-standard-4", "us-central1")
    gcp.create_bucket("my-ml-artifacts")
    gcp.create_managed_db("prod-db", "cloud-sql-postgres")
    gcp.list_resources()


# ---------------------------------------------------------------------------
# Best practices
# ---------------------------------------------------------------------------
def demo_best_practices():
    print("\nCloud Best Practices for AI Engineering")
    practices = [
        "Use IAM least-privilege access for services and users",
        "Tag resources by project, environment, and owner",
        "Enable billing alerts and cost monitoring",
        "Use spot/preemptible instances for non-critical training",
        "Store datasets and models in object storage near compute",
        "Automate infrastructure with Terraform or Pulumi",
        "Monitor model endpoints for latency, errors, and drift",
        "Use managed ML platforms to reduce operational overhead",
    ]
    for practice in practices:
        print(f"  - {practice}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_service_comparison()
    demo_provisioning()
    demo_best_practices()
