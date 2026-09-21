import os
import json
from datetime import datetime
from minio import Minio
from minio.error import S3Error

MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "localhost:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ROOT_USER", "minioadmin")
MINIO_SECRET_KEY = os.getenv("MINIO_ROOT_PASSWORD", "minioadmin")
BUCKET_NAME = "evidence"
LOCAL_STORAGE_DIR = "local_storage/evidence"

class EvidenceStorage:
    def __init__(self):
        self.client = None
        self.is_local = False
        try:
            self.client = Minio(
                MINIO_ENDPOINT,
                access_key=MINIO_ACCESS_KEY,
                secret_key=MINIO_SECRET_KEY,
                secure=False
            )
            if not self.client.bucket_exists(BUCKET_NAME):
                self.client.make_bucket(BUCKET_NAME)
            print("Storage: Connected to MinIO.")
        except Exception as e:
            print(f"Storage: MinIO unavailable ({e}). Falling back to local filesystem.")
            self.is_local = True
            os.makedirs(LOCAL_STORAGE_DIR, exist_ok=True)

    def upload_bundle(self, filename: str, data: bytes) -> str:
        if self.is_local:
            filepath = os.path.join(LOCAL_STORAGE_DIR, filename)
            with open(filepath, "wb") as f:
                f.write(data)
            return f"file://{filepath}"
        else:
            import io
            self.client.put_object(BUCKET_NAME, filename, io.BytesIO(data), length=len(data), content_type="application/json")
            return f"s3://{BUCKET_NAME}/{filename}"

    def download_bundle(self, uri: str) -> bytes:
        if uri.startswith("file://"):
            filepath = uri.replace("file://", "")
            with open(filepath, "rb") as f:
                return f.read()
        else:
            parts = uri.replace("s3://", "").split("/")
            bucket = parts[0]
            obj = "/".join(parts[1:])
            response = self.client.get_object(bucket, obj)
            data = response.read()
            response.close()
            response.release_conn()
            return data

evidence_storage = EvidenceStorage()
