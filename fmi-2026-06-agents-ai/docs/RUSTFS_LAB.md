# Demo D — Native RustFS local object storage (no Docker Compose)

For **Windows**, begin with [WINDOWS_SETUP.md](WINDOWS_SETUP.md) (RustFS Launcher, no Docker). The shell script commands below are Linux-only.

This lab stores large memory objects, reports, and example images in **RustFS**, an
S3-compatible server running on your own computer. Small searchable metadata and SHA-256
integrity checks remain in SQLite. RustFS uses CPU/disk; your GTX 1080 is used only by
Ollama inference, not by the object store.

## Requirements

- Linux x86_64 or aarch64, or Windows x86_64 (development mode). RustFS native server binary.
- Python 3.11+ and package extra `boto3` (`python -m pip install -e '.[s3]'`).
- API port **9000**, management console **9001** available locally.
- No Docker, Docker Compose, cloud account, AWS account or GPU required for this demo.
- Official sources: https://docs.rustfs.com/en/installation/linux/quick-start and
  https://docs.rustfs.com/en/installation/windows .

## Simplest Linux setup: native process in a terminal

1. Install the RustFS binary. The official Linux quick-start command is:

   ```bash
   curl -O https://rustfs.com/install_rustfs.sh
   bash install_rustfs.sh
   rustfs --version
   ```

   **Note:** This official installer creates a **systemd service** and uses `/data/rustfs0`
   by default. To run the supplied foreground script instead, stop that service once so
   ports 9000 and 9001 are free: `sudo systemctl stop rustfs` (optional: `sudo systemctl disable rustfs`).
   Alternatively keep the systemd service and point the client at its endpoint, configuring
   its credentials through `/etc/default/rustfs`; then skip the foreground script.

2. In the extracted project directory:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -e '.[s3]'
   cp .env.example .env
   python scripts/configure_rustfs.py  # generates random local access + secret keys
   ```

3. **Terminal 1** — launch the binary directly, restricted to localhost:

   ```bash
   bash scripts/start_rustfs_local.sh
   ```

   The script runs:

   ```bash
   rustfs server --address 127.0.0.1:9000 --console-enable true \
     --console-address 127.0.0.1:9001 "$PWD/.rustfs_data"
   ```

   It maps the credentials from `.env` to canonical `RUSTFS_ACCESS_KEY` and
   `RUSTFS_SECRET_KEY` environment variables. **Keep this terminal open.**

4. **Terminal 2** — upload a research note, then the included sample vision image:

   ```bash
   source .venv/bin/activate
   python examples/s3_rustfs_memory.py --text 'Large memory note' --namespace student1
   python examples/s3_rustfs_memory.py --file data/vision/asset_label.png --namespace student1
   python -m unittest discover -s tests -v
   ```

   The application automatically creates bucket `agentic-lab` (if missing), uploads an
   object, stores its `s3://` URI and hash in SQLite, downloads the object, and checks
   the SHA-256 digest. The namespace prefix is an educational example **not** an
   authentication boundary.

5. Browse the local Console at http://127.0.0.1:9001 with the generated credentials
   in `.env`. The program uses the S3-compatible API at http://127.0.0.1:9000.
   Stop the foreground server with **Ctrl+C**.

## Windows (without Docker)

Use the official **RustFS Launcher** as the easiest Windows option:
https://docs.rustfs.com/en/installation/windows . In the launcher select `127.0.0.1`,
ports `9000`/`9001`, an empty writable data directory and non-default access/secret keys.
Copy the same keys to `.env` under `S3_ACCESS_KEY_ID` and `S3_SECRET_ACCESS_KEY`.
Then run the same Python `examples/s3_rustfs_memory.py` commands.

The official docs also show a standalone `rustfs.exe server --address ...` command.
Windows support is aimed at development/testing rather than production.

## What the students learn

- Object bytes are independent of metadata search and retrieval.
- `s3://` references + SHA-256 hashes enable large objects without bloating LLM context.
- One S3 boto3 client works with a locally hosted RustFS endpoint.
- `--file` accepts PDF, PNG, JPEG, Markdown or text; image pipelines can pass their
  processed images to the same storage interface.
- The namespace prefix and checksum are integrity/scoping demonstrations, not full IAM.

## Troubleshooting

- `Connection refused`: start RustFS and check that `9000` is listening.
- `Address already in use`: stop the existing RustFS systemd service if you want to use
  the terminal script. Do not start two servers on the same ports.
- `SignatureDoesNotMatch`/`403`: client and RustFS credentials must match exactly;
  regenerate through `python scripts/configure_rustfs.py --reset` **only after stopping**
  the server and then restart it with matching values.
- `AccessDenied`: check keys, bucket policies and time synchronization.
- HTTPS is intentionally not configured in the localhost classroom example. Do not
  expose API/Console to other computers without TLS, IAM/service accounts and policies.
- Single-node/single-disk is **not redundant**. Keep separate backups for important data.

## Official references

- https://docs.rustfs.com/en/installation/linux/quick-start
- https://docs.rustfs.com/en/installation/windows
- https://docs.rustfs.com/en/operations/credentials
- https://docs.rustfs.com/en/installation/linux/single-node-single-disk
