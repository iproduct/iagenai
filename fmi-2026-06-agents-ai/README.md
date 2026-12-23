# Local-first Agentic AI Labs — Ollama + GTX 1080 (8 GB)

**Complete working examples, not just lecture snippets.** A self-contained, no-cloud-key academic research assistant; a LangGraph parallel research team with persistent checkpointing and human approval; a DSPy ticket classifier with local optimization; optional RustFS-backed large artifacts. Smaller, non-runnable illustrations live in `fragments/`.

## Streamlit web interface (Windows-first; optional)

The `app.py` dashboard provides a visual UI with **Research**, **LangGraph supervisor/worker with Approve/Reject**, **SQLite Memory**, **Vision intake**, **RustFS uploads/downloads**, and **DSPy evaluation/optimization**. The CLI demos remain available.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[web,langgraph,vision,s3,dspy]"
Copy-Item .env.example .env
python -m streamlit run app.py
```

Open `http://127.0.0.1:8501`. For offline classroom use, leave **Offline fixture mode** enabled. Ollama is required for model calls and DSPy; RustFS is required only for the S3 tab. See **[docs/STREAMLIT_DASHBOARD.md](docs/STREAMLIT_DASHBOARD.md)** for complete setup, troubleshooting and controls.

## Hardware and software

- NVIDIA **GTX 1080 8 GB**, compute capability 6.1 (supported by Ollama's NVIDIA listing), driver recognized by `nvidia-smi`.
- Linux (Ubuntu recommended) or Windows with Ollama. Python **3.11–3.13**; these demos were authored for Python 3.11+. RustFS native binary for optional large-memory storage (no Docker or Compose required).
- At least 8 GB system RAM (16 GB recommended), 5–10 GB disk for model/dependencies.
- A small quantized model only. Default `qwen2.5:3b` ~1.9 GB download; alternate `qwen3:4b` ~2.5 GB. Long context, parallel calls, high token counts and optimization can exceed practical VRAM or be slow. **No performance promise is made.**

## Windows quick start (recommended for this lecture)

See **[docs/WINDOWS_SETUP.md](docs/WINDOWS_SETUP.md)** for complete PowerShell instructions, RustFS Launcher settings and SQLite troubleshooting.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
Copy-Item .env.example .env
python -m pip install -e '.[langgraph,s3,vision]'
python scripts/check_langgraph_sqlite.py
python examples/langgraph_research.py --offline --auto-approve
```

**SQLite import note:** `from langgraph.checkpoint.sqlite import SqliteSaver` requires the separate `langgraph-checkpoint-sqlite` package. If the command works but your IDE flags an unresolved import, select `.venv\Scripts\python.exe` in the IDE. The optional `.[langgraph]` group installs this package.

**RustFS on Windows:** install the [RustFS Launcher](https://docs.rustfs.com/en/installation/windows), set Host `127.0.0.1`, API `9000`, Console `9001`, and copy the generated S3 keys from `.env` into the Launcher. Alternatively run `scripts/start_rustfs_windows.ps1` with a downloaded native `rustfs.exe`. No Docker required.

## Install: Ubuntu/Linux

```bash
# 0. Check NVIDIA driver (if present):
nvidia-smi
# 1. Install Ollama using the instructions at https://docs.ollama.com/linux
#    The upstream convenience installer is:
curl -fsSL https://ollama.com/install.sh | sh
# 2. Ollama typically runs as a service; otherwise launch a terminal: ollama serve
ollama pull qwen2.5:3b
ollama list
ollama ps
# 3. Python
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
cp .env.example .env
python -m pip install -e .
python scripts/check_models.py
```

Windows (PowerShell): install Ollama from the official website, run `ollama pull qwen2.5:3b`, then use `py -3.11 -m venv .venv`, `.venv\\Scripts\\Activate.ps1`, `Copy-Item .env.example .env`, `pip install -e .`. No WSL or Docker is necessary for the core lab.

**GPU check**: perform a first model request and then run `ollama ps`. Look for GPU residency. If Ollama uses CPU only, investigate drivers and the Ollama log. Reduce `OLLAMA_NUM_CTX` to `2048`, use one request at a time, and avoid large models. Model size is not total VRAM use (KV cache and buffers matter).

## Demo A: core, dependency-free research assistant + SQLite memory

```bash
python -m agentic_local_lab health
python -m agentic_local_lab research "Compare retrieval and memory for agents"
python -m agentic_local_lab remember "Student prefers concise, cited answers" --namespace student1
python -m agentic_local_lab recall "prefers concise" --namespace student1
python -m agentic_local_lab research "Explain memory and context" --namespace student1
python -m agentic_local_lab consolidate --namespace student1 --model
# Offline deterministic version — no Ollama required:
python -m agentic_local_lab research "Compare retrieval and memory" --offline
python -m unittest discover -s tests -v
```

Architecture: deterministic corpus search -> authorized evidence -> local Ollama -> check citation IDs -> SQLite episodic memory -> external artifact file. All output stays local. Memory is namespace-scoped, but this is a teaching demo, **not an enterprise authentication boundary**.

## Demo B: complete LangGraph supervisor + parallel workers + checkpoint + HITL

```bash
python -m pip install -e '.[langgraph]'
python examples/langgraph_research.py --query "Compare retrieval, memory, and orchestration" --auto-approve
# Manual approval across separate processes, using SQLite checkpoint:
python examples/langgraph_research.py --query "Contrast retrieval and memory"
# Copy the printed thread ID; restart/resume:
python examples/langgraph_research.py --resume YOUR_THREAD_ID --approve
# Fully offline deterministic graph (still needs LangGraph installed):
python examples/langgraph_research.py --offline --auto-approve
```

`plan -> Send(worker per topic) -> reduce evidence -> local synthesis -> interrupt for approval -> persist artifact`. Nodes use shared `TypedDict` state with list reducer. `langgraph-checkpoint-sqlite` saves the graph across processes. The local corpus is deliberately deterministic; substitute trusted tools/MCP later.

## Demo C: DSPy classification and prompt optimization on Ollama

```bash
python -m pip install -e '.[dspy]'
python examples/dspy_helpdesk.py --optimizer none
python examples/dspy_helpdesk.py --optimizer bootstrap
# Optional, potentially much slower (many calls on old 8 GB GPU):
python examples/dspy_helpdesk.py --optimizer mipro
```

Train/test helpdesk datasets are included in `data/`. The script reports pre/post exact-match accuracy, saves predictions and the optimized DSPy program. Results depend on the local model; optimization does **not guarantee improved accuracy**. MIPROv2 is intentionally optional because optimization may take many model calls.

## Demo D: native RustFS for large memory objects (no Docker)

**Windows users:** follow the Launcher-first instructions in **[docs/WINDOWS_SETUP.md](docs/WINDOWS_SETUP.md)**. The `bash`, `cp` and `systemctl` commands below are **Linux-only**.

RustFS runs as a native local binary and exposes an S3-compatible API. `boto3` stores
large objects in RustFS; SQLite stores metadata references, content hashes and namespaces.
The included script demonstrates both large research notes and image artifacts.

```bash
# Install RustFS via https://docs.rustfs.com/en/installation/linux/quick-start
# The official installer starts a systemd service by default. To use the direct
# foreground demo, stop that service first: sudo systemctl stop rustfs
python -m pip install -e '.[s3]'
cp .env.example .env
python scripts/configure_rustfs.py

# Terminal 1 — localhost-only RustFS (keep open)
bash scripts/start_rustfs_local.sh

# Terminal 2 — boto3 uploads + SQLite metadata
python examples/s3_rustfs_memory.py --text "Large memory / research report" --namespace student1
python examples/s3_rustfs_memory.py --file data/vision/asset_label.png --namespace student1
```

S3 API: `http://127.0.0.1:9000`; Console: `http://127.0.0.1:9001`. Local credentials
are randomly generated into `.env`; do not commit `.env`. `Ctrl+C` stops the foreground
server. The example verifies SHA-256 after downloading and denies a mismatched namespace.
No Docker, Compose or cloud provider is necessary. For Windows, use the official
[RustFS Launcher](https://docs.rustfs.com/en/installation/windows).

Full instructions are in **[docs/RUSTFS_LAB.md](docs/RUSTFS_LAB.md)**, with Windows-specific instructions in **[docs/WINDOWS_SETUP.md](docs/WINDOWS_SETUP.md)**.

## Files

| Path | Runnable? | Purpose |
|---|---|---|
| `src/agentic_local_lab/cli.py` | yes | Core research + memory CLI |
| `src/agentic_local_lab/memory.py` | yes | SQLite memory and integrity-checked files |
| `examples/langgraph_research.py` | yes with `.[langgraph]` | Parallel workers, HITL, SQLite checkpoint |
| `examples/dspy_helpdesk.py` | yes with `.[dspy]` | DSPy baseline/optimization/evaluation |
| `examples/s3_rustfs_memory.py` | yes with `.[s3]` and RustFS | Local S3 upload/download of text and vision images |
| `data/papers.json` | data | Offline evidence corpus |
| `data/helpdesk_*.jsonl` | data | Train/test splits |
| `skills/research-brief/SKILL.md` | skill instructions | Minimal portable research procedure |
| `fragments/` | no | Small excerpts for teaching |
| `examples/vision_asset_intake.py` | yes with `.[vision]` + local VLM | Image intake and structured JSON |
| `data/vision/asset_label.png` | data | Synthetic IT asset label |
| `docs/VISION_LAB.md` | documentation | Install, run, safety and evaluation |
| `tests/` | yes | Offline unit tests |

## Security and reproducibility

This bundle is educational, not a fully hardened agent harness. Sources are fixture excerpts, not a connected scientific database. No arbitrary shell execution is permitted. LLM outputs can hallucinate; the citation validator checks IDs only, not entailment. The approval step is an example of review, not a formal safety guarantee. Secure production deployments need authenticated namespaces, permissions for tools and storage, stronger traceability, redaction, sandboxing and evaluation.

## Documentation verified against

- Ollama GPU support: https://docs.ollama.com/gpu
- Ollama local API: https://docs.ollama.com/api/chat
- Ollama model catalog: https://ollama.com/library/qwen2.5
- LangGraph Graph API + Send: https://docs.langchain.com/oss/python/langgraph/use-graph-api
- LangGraph persistence: https://docs.langchain.com/oss/python/langgraph/persistence
- DSPy local Ollama setup: https://dspy.ai/getting-started/installation/
- DSPy BootstrapFewShot: https://dspy.ai/api/optimizers/BootstrapFewShot/
- DSPy MIPROv2: https://dspy.ai/api/optimizers/MIPROv2/

## Demo E: local vision image pipeline — IT equipment asset intake

This standalone image-processing example is designed for the same GTX 1080 8 GB
GPU. Recommended model: `qwen2.5vl:3b` (about **3.2 GB download**; actual VRAM
use is higher). Alternative: `gemma3:4b` (~3.4 GB download). Both are local
vision-language models in Ollama, **not cloud APIs**.

```bash
ollama pull qwen2.5vl:3b
python -m pip install -e '.[vision]'
python examples/vision_asset_intake.py --image data/vision/asset_label.png
# Deterministic off-GPU test fixture; clearly labeled and not a model benchmark:
python examples/vision_asset_intake.py --offline
python -m unittest discover -s tests -v
```

Flow: PNG/JPEG/WebP validation -> EXIF-aware resize -> base64 Ollama `/api/chat`
with image -> JSON schema/type checks -> `needs_review` gating -> SHA-256 checked
image/report artifacts -> SQLite episodic processing history. The supplied
`data/vision/asset_label.png` is a synthetic IT inventory label, not a real
student or private document. See **`docs/VISION_LAB.md`** for setup, field
contract, memory integration, limitations, and evaluation exercises. Do not
assume that valid model JSON is semantically correct.

- RustFS native binary: https://docs.rustfs.com/en/installation/linux/quick-start
- RustFS credentials: https://docs.rustfs.com/en/operations/credentials


### Unsupported citation IDs in LangGraph

If you see `Blocked: unsupported citations ['context-2026']`, see
`docs/CITATION_TROUBLESHOOTING.md`. The fixed workflow retrieves the `context` topic
and retries once if the model cites an ID not in the retrieved evidence.


## NEW: free arXiv / web search and MCP tool demonstration

```powershell
python -m pip install -e ".[web,search,mcp]"
python examples/arxiv_discovery.py "agent memory" --offline
python examples/arxiv_discovery.py "agent memory" --max-results 5
mcp run examples/mcp_research_server.py --transport streamable-http
# In another terminal:
python examples/mcp_research_client.py --query "agent memory" --offline
python -m streamlit run app.py
```

See `docs/RESEARCH_MCP_LAB.md`. Public arXiv metadata is preferred over HTML scraping.
