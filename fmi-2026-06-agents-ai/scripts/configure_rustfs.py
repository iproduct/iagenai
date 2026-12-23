"""Generate secure local RustFS credentials and matching boto3 client settings in .env.

Run once from the repository root: python scripts/configure_rustfs.py
The file is gitignored. A deliberate --reset overwrites the RustFS portion.
"""
import argparse
import re
import secrets
from pathlib import Path

BLOCK = ("S3_ENDPOINT_URL", "S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY", "S3_BUCKET", "S3_REGION")


def configure(path=Path(".env"), reset=False):
    original = path.read_text(encoding="utf-8") if path.exists() else ""
    old = dict(re.findall(r"^([A-Z0-9_]+)=(.*)$", original, re.M))
    if not reset and all(old.get(key) for key in ("S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY")):
        print(f"{path}: S3 credentials already exist; use --reset to regenerate")
        return
    access = "LAB" + secrets.token_hex(10).upper()
    secret = secrets.token_urlsafe(36)
    retained = [line for line in original.splitlines() if not any(line.startswith(k + "=") for k in BLOCK)]
    retained += [
        "# Native RustFS local storage: never commit this file",
        "S3_ENDPOINT_URL=http://127.0.0.1:9000",
        f"S3_ACCESS_KEY_ID={access}",
        f"S3_SECRET_ACCESS_KEY={secret}",
        "S3_BUCKET=agentic-lab",
        "S3_REGION=us-east-1",
    ]
    path.write_text("\n".join(retained).rstrip() + "\n", encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        pass
    print(f"Wrote {path}. Windows: configure RustFS Launcher with these values or run scripts/start_rustfs_windows.ps1. Linux: bash scripts/start_rustfs_local.sh")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reset", action="store_true", help="replace current lab RustFS credentials")
    a = p.parse_args()
    configure(reset=a.reset)
