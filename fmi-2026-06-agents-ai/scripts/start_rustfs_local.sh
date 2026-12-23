#!/usr/bin/env bash
# Launch a native RustFS server in one terminal. No Docker or system service required.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if ! command -v rustfs >/dev/null 2>&1; then
  echo "RustFS binary not on PATH. Install from https://docs.rustfs.com/en/installation/linux/quick-start" >&2
  exit 1
fi
if [[ ! -f .env ]]; then
  echo "First run: python scripts/configure_rustfs.py" >&2
  exit 1
fi
set -a
# .env is generated locally and must remain trusted/owned by the current user.
source .env
set +a
: "${S3_ACCESS_KEY_ID:?Run python scripts/configure_rustfs.py}"
: "${S3_SECRET_ACCESS_KEY:?Run python scripts/configure_rustfs.py}"
export RUSTFS_ACCESS_KEY="$S3_ACCESS_KEY_ID"
export RUSTFS_SECRET_KEY="$S3_SECRET_ACCESS_KEY"
mkdir -p .rustfs_data
printf 'RustFS local API: http://127.0.0.1:9000\nConsole: http://127.0.0.1:9001\nData: %s/.rustfs_data\n' "$PWD"
exec rustfs server --address '127.0.0.1:9000' --console-enable true \
  --console-address '127.0.0.1:9001' "$PWD/.rustfs_data"
