# Windows 10/11 setup — Ollama + LangGraph + RustFS (no Docker/WSL)

**Recommended:** Windows x64, Python 3.11 or 3.12, PowerShell, NVIDIA GTX 1080 (8 GB). No cloud API keys required. RustFS on Windows is for local development/testing, not production.

## 1. Ollama

Install Ollama from https://ollama.com/download/windows, launch it, and in PowerShell:

```powershell
nvidia-smi
ollama pull qwen2.5:3b
ollama pull qwen2.5vl:3b  # optional vision lab
ollama list
```

## 2. Python virtual environment (PowerShell in agentic_local_lab)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
Copy-Item .env.example .env
python -m pip install -e '.[langgraph,s3,vision]'
python scripts/check_langgraph_sqlite.py
python -m unittest discover -s tests -v
```

If PowerShell blocks activation, use the venv interpreter directly instead of changing machine-wide policy:

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[langgraph,s3,vision]'
.\.venv\Scripts\python.exe scripts/check_langgraph_sqlite.py
```

For DSPy also install `python -m pip install -e '.[dspy]'` (many local model requests may be slow on GTX 1080).

## 3. SQLite import / IDE troubleshooting

**Correct import:**

```python
from langgraph.checkpoint.sqlite import SqliteSaver
```

It requires an additional distribution, `langgraph-checkpoint-sqlite`, separate from `langgraph`:

```powershell
python -m pip install --upgrade langgraph-checkpoint-sqlite
python -m pip show langgraph langgraph-checkpoint-sqlite
python -c "from langgraph.checkpoint.sqlite import SqliteSaver; print('OK')"
python -c "import sys; print(sys.executable)"
```

If the import works in this terminal but the editor says `Cannot find reference sqlite`, select **`.venv\Scripts\python.exe`** as the Python interpreter in VS Code or PyCharm and reload/re-index the IDE. `sqlite3` from the standard library is *not* this package. In VS Code use **Python: Select Interpreter**. If it still fails, run `python scripts/check_langgraph_sqlite.py` in the same terminal as the app.

Try the graph without any Ollama dependency:

```powershell
python examples/langgraph_research.py --offline --auto-approve
```

## 4. RustFS (preferred: RustFS Launcher GUI)

Official Windows instructions: https://docs.rustfs.com/en/installation/windows

1. Download/install **RustFS Launcher** from https://github.com/rustfs/launcher/releases.
2. Create an empty local data directory such as `C:\rustfs\data`.
3. Run `python scripts/configure_rustfs.py` once; open the local `.env` and copy `S3_ACCESS_KEY_ID` / `S3_SECRET_ACCESS_KEY` into the launcher's **Access Key** / **Secret Key** fields. The names differ between boto3 and the RustFS process; the values must match.
4. Configure Launcher: **Host `127.0.0.1`**, **API `9000`**, enable **Console Endpoint**, **Console `9001`**, **Data Path `C:\rustfs\data`**.
5. Click **Launch RustFS** and verify `http://127.0.0.1:9001`. API endpoint is `http://127.0.0.1:9000`.
6. In a separate PowerShell terminal run:

```powershell
python -m pip install -e '.[s3]'
python examples/s3_rustfs_memory.py --text 'Large memory note' --namespace student1
python examples/s3_rustfs_memory.py --file data/vision/asset_label.png --namespace student1
```

**No Docker or Docker Compose.** Do not expose ports 9000/9001 to your LAN. The Launcher owns the server process, so do not simultaneously start the standalone server.

## 5. RustFS alternative: native binary and PowerShell

Download the Windows x64 RustFS binary from https://github.com/rustfs/rustfs/releases and extract `rustfs.exe` to `C:\rustfs\bin\rustfs.exe` (or any folder). Then:

```powershell
python scripts/configure_rustfs.py
.\scripts\start_rustfs_windows.ps1 -RustfsExe 'C:\rustfs\bin\rustfs.exe'
```

The included script reads the same `.env`, sets `RUSTFS_ACCESS_KEY` and `RUSTFS_SECRET_KEY` **for that process**, creates a local data directory, and binds ports to loopback. Keep the PowerShell terminal open; press Ctrl+C to stop. If PowerShell's execution policy blocks the script, either inspect the script and run its commands manually or use the Launcher.

## 6. Quick demo sequence

```powershell
python -m agentic_local_lab research 'Compare retrieval with memory' --offline
python examples/langgraph_research.py --offline --auto-approve
python examples/vision_asset_intake.py --offline
python examples/s3_rustfs_memory.py --file data/vision/asset_label.png --namespace student1
```

For actual Ollama inference, omit `--offline`. Local vision model: `qwen2.5vl:3b`.

## Troubleshooting

- **No `sqlite` module in editor:** install optional group into the active venv, confirm `sys.executable`, reselect interpreter.
- **`ModuleNotFoundError: langgraph.checkpoint.sqlite`:** `python -m pip install langgraph-checkpoint-sqlite` using the *same* interpreter.
- **PowerShell activation denied:** use `.\.venv\Scripts\python.exe` explicitly.
- **RustFS 403 / signature mismatch:** `.env` S3 keys and Launcher credentials must match exactly. Do not regenerate keys while RustFS is running without updating Launcher.
- **RustFS connection refused:** ensure Launcher indicates online and endpoint is `http://127.0.0.1:9000`; console port `9001` is not the S3 API.
- **CUDA model unexpectedly on CPU:** check `nvidia-smi`, drivers, and `ollama ps`; lower context/model size.
