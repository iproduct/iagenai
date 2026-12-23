"""Complete local RustFS/S3 artifact demo: store bytes in object storage, metadata in SQLite.

One-time: python scripts/configure_rustfs.py
Terminal 1 (Windows): use RustFS Launcher or scripts/start_rustfs_windows.ps1
Terminal 1 (Linux): bash scripts/start_rustfs_local.sh
Terminal 2: python -m pip install -e '.[s3]'
            python examples/s3_rustfs_memory.py --file data/vision/asset_label.png --namespace student1

No Docker, cloud account, or GPU is required for this S3 storage example.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from agentic_local_lab.config import load_env_file
from agentic_local_lab.memory import MemoryDB


def require_namespace(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}", value):
        raise ValueError("namespace must be 1-63 letters/numbers/underscore/hyphen, starting alphanumeric")
    return value


def configured_client():
    # Delayed import keeps core offline tests independent of boto3.
    import boto3
    from botocore.config import Config

    load_env_file()
    endpoint = os.getenv("S3_ENDPOINT_URL", "http://127.0.0.1:9000")
    if not (endpoint.startswith("http://127.0.0.1:") or endpoint.startswith("http://localhost:")):
        raise RuntimeError("The teaching lab accepts only a localhost RustFS endpoint")
    access_key = os.getenv("S3_ACCESS_KEY_ID", "")
    secret_key = os.getenv("S3_SECRET_ACCESS_KEY", "")
    if not access_key or not secret_key:
        raise RuntimeError("Run: python scripts/configure_rustfs.py (generates .env credentials)")
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name=os.getenv("S3_REGION", "us-east-1"),
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )


def ensure_bucket(s3, bucket: str) -> None:
    from botocore.exceptions import ClientError

    try:
        s3.head_bucket(Bucket=bucket)
    except ClientError as error:
        code = str(error.response.get("Error", {}).get("Code", ""))
        if code not in {"404", "NoSuchBucket", "NotFound"}:
            raise
        s3.create_bucket(Bucket=bucket)


def put_blob(data: bytes, namespace: str = "demo", filename: str = "research-note.txt") -> dict:
    require_namespace(namespace)
    s3 = configured_client()
    bucket = os.getenv("S3_BUCKET", "agentic-lab")
    ensure_bucket(s3, bucket)
    digest = hashlib.sha256(data).hexdigest()
    suffix = Path(filename).suffix.lower()
    if suffix not in {".txt", ".md", ".json", ".png", ".jpg", ".jpeg", ".pdf"}:
        suffix = ".bin"
    key = f"{namespace}/artifacts/{uuid.uuid4()}{suffix}"
    content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=data,
        ContentType=content_type,
        Metadata={"sha256": digest},
    )
    uri = f"s3://{bucket}/{key}"
    db = MemoryDB()
    try:
        db.conn.execute(
            "INSERT INTO artifacts VALUES (?,?,?,?,?,?,?)",
            (str(uuid.uuid4()), namespace, "large-memory", uri, digest, len(data), datetime.now(timezone.utc).timestamp()),
        )
        db.conn.commit()
    finally:
        db.close()
    return {"uri": uri, "sha256": digest, "bytes": len(data), "content_type": content_type}


def fetch_blob(uri: str, expected_hash: str, namespace: str = "demo") -> bytes:
    require_namespace(namespace)
    if not uri.startswith("s3://") or "/" not in uri[5:]:
        raise ValueError("invalid S3 URI")
    bucket, key = uri[5:].split("/", 1)
    if not key.startswith(namespace + "/artifacts/"):
        raise PermissionError("namespace mismatch: denied")
    data = configured_client().get_object(Bucket=bucket, Key=key)["Body"].read()
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError("SHA-256 checksum mismatch")
    return data


def main():
    load_env_file()
    parser = argparse.ArgumentParser(description="Store and recover a memory artifact using native RustFS")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--file", type=Path, help="upload any supported local image, PDF or document")
    group.add_argument("--text", default=None, help="upload a research note as text")
    parser.add_argument("--namespace", default="demo", help="scoped prefix (educational, not authentication)")
    args = parser.parse_args()
    if args.file:
        data = args.file.read_bytes()
        filename = args.file.name
    else:
        data = (args.text or "Research notes about agent memory and MCP.").encode("utf-8")
        filename = "research-note.txt"
    item = put_blob(data, namespace=args.namespace, filename=filename)
    recovered = fetch_blob(item["uri"], item["sha256"], namespace=args.namespace)
    print(json.dumps({"saved": item, "verified": recovered == data, "read_bytes": len(recovered)}, indent=2))


if __name__ == "__main__":
    main()
