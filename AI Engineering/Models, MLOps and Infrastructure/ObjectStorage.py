"""
OBJECT STORAGE
==============

1. WHAT IS OBJECT STORAGE?
--------------------------
Object storage stores data as objects rather than files or blocks. Each object
includes the data itself, metadata, and a unique identifier. It is designed for
scalability, durability, and cost-effective storage of unstructured data.

In AI Engineering:
- Store training datasets (images, videos, text, parquet files).
- Store model artifacts, checkpoints, and logs.
- Serve as a data lake for analytics and feature stores.

2. CORE CONCEPTS
----------------
A. Bucket
   A logical container for objects (like a top-level folder).

B. Object
   A file + metadata + unique key.

C. Key
   The identifier used to retrieve an object, e.g., "models/v1/model.pkl".

D. Metadata
   Additional information stored with the object (content type, tags, version).

E. Providers
   AWS S3, Google Cloud Storage (GCS), Azure Blob Storage, MinIO (self-hosted).

F. Access Patterns
   - Upload (PUT): store an object.
   - Download (GET): retrieve an object.
   - List: list objects by prefix.
   - Delete: remove an object.

G. Durability and Availability
   Object storage replicates data across multiple locations for reliability.

3. CODE IMPLEMENTATION
----------------------
Simulate object storage operations locally using Python dictionaries and files.
"""

import os
import hashlib
from datetime import datetime
from typing import Dict, Any, List, Optional


# ---------------------------------------------------------------------------
# In-memory object store simulator
# ---------------------------------------------------------------------------
class ObjectStore:
    def __init__(self, base_path: str = "object_store"):
        self.base_path = base_path
        os.makedirs(base_path, exist_ok=True)
        self.buckets: Dict[str, Dict[str, Dict[str, Any]]] = {}

    def create_bucket(self, name: str):
        if name not in self.buckets:
            self.buckets[name] = {}
            os.makedirs(os.path.join(self.base_path, name), exist_ok=True)

    def put_object(self, bucket: str, key: str, data: bytes, metadata: Dict[str, str] = None) -> Dict[str, Any]:
        if bucket not in self.buckets:
            self.create_bucket(bucket)

        # Save to disk
        object_path = os.path.join(self.base_path, bucket, key.replace("/", os.sep))
        os.makedirs(os.path.dirname(object_path), exist_ok=True)
        with open(object_path, "wb") as f:
            f.write(data)

        # Metadata
        obj_info = {
            "key": key,
            "size": len(data),
            "etag": hashlib.md5(data).hexdigest(),
            "last_modified": datetime.now().isoformat(),
            "metadata": metadata or {},
        }
        self.buckets[bucket][key] = obj_info
        return obj_info

    def get_object(self, bucket: str, key: str) -> Optional[bytes]:
        object_path = os.path.join(self.base_path, bucket, key.replace("/", os.sep))
        if not os.path.exists(object_path):
            return None
        with open(object_path, "rb") as f:
            return f.read()

    def list_objects(self, bucket: str, prefix: str = "") -> List[Dict[str, Any]]:
        if bucket not in self.buckets:
            return []
        return [info for key, info in self.buckets[bucket].items() if key.startswith(prefix)]

    def delete_object(self, bucket: str, key: str) -> bool:
        object_path = os.path.join(self.base_path, bucket, key.replace("/", os.sep))
        if os.path.exists(object_path):
            os.remove(object_path)
        if bucket in self.buckets and key in self.buckets[bucket]:
            del self.buckets[bucket][key]
            return True
        return False


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------
def demo_object_storage():
    store = ObjectStore()

    # Upload
    store.put_object(
        "ml-models",
        "v1/linear_model.pkl",
        b"<serialized model bytes>",
        metadata={"version": "1.0", "framework": "sklearn"},
    )
    store.put_object(
        "training-data",
        "2024/dataset.parquet",
        b"<parquet data>",
        metadata={"rows": "100000"},
    )
    store.put_object(
        "training-data",
        "2024/labels.csv",
        b"id,label\n1,cat\n2,dog",
    )

    print("Object Storage Demo")
    print("Uploaded objects:")
    for bucket in store.buckets:
        for info in store.list_objects(bucket):
            print(f"  {bucket}/{info['key']} ({info['size']} bytes, etag={info['etag']})")

    # Retrieve
    data = store.get_object("training-data", "2024/labels.csv")
    print(f"\nRetrieved labels.csv:\n  {data.decode()}")

    # List with prefix
    print("\nObjects with prefix '2024/' in training-data:")
    for info in store.list_objects("training-data", "2024/"):
        print(f"  {info['key']}")

    # Delete
    store.delete_object("training-data", "2024/labels.csv")
    print("\nAfter deleting labels.csv, remaining objects:")
    for info in store.list_objects("training-data"):
        print(f"  {info['key']}")


def demo_providers():
    print("\nObject Storage Providers")
    providers = [
        ("AWS S3", "Simple Storage Service, most widely used"),
        ("Google Cloud Storage", "GCP object storage with multi-region options"),
        ("Azure Blob Storage", "Microsoft cloud object storage"),
        ("MinIO", "Open-source, S3-compatible self-hosted option"),
        ("Cloudflare R2", "S3-compatible with zero egress fees"),
    ]
    for name, desc in providers:
        print(f"  {name:<22}: {desc}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_object_storage()
    demo_providers()
