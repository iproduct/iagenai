# Streamlit dashboard — Windows local-first labs

The optional Streamlit UI presents the existing lab commands as tabs, with no cloud API keys. The CLI demos are still available.

## Windows installation

From the extracted `agentic_local_lab` folder, open **PowerShell**:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[web,langgraph,vision,s3,dspy]"
Copy-Item .env.example .env
ollama pull qwen2.5:3b
ollama pull qwen2.5vl:3b
python -m streamlit run app.py
```

Open <http://127.0.0.1:8501>. Alternatively, run `scripts/run_dashboard_windows.ps1` after the setup. The `.streamlit/config.toml` binds the server to **127.0.0.1**, not a public network interface. `Ctrl+C` stops the dashboard.

If activation is blocked by the PowerShell execution policy, use the direct interpreter:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[web,langgraph,vision,s3,dspy]"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Dashboard sections

| Tab | Controls | Required service/dependency |
| --- | --- | --- |
| Research assistant | Question, namespace, Offline checkbox, Run | Python core; Ollama for model mode |
| LangGraph team | Task, Run until review, thread ID, Approve/Reject | `.[langgraph]`; Ollama for model mode |
| Memory | Remember, recall, list, consolidate | Python core; Ollama for model consolidation |
| Vision intake | Upload/sample image, model, image size, context, Analyze | `.[vision]`; Ollama vision model for real inference |
| RustFS artifacts | Upload file/note, list, retrieve/verify/download | `.[s3]` and running RustFS on port 9000 |
| DSPy | Optimizer: none/bootstrap/mipro, Run | `.[dspy]`; Ollama always required |
| Setup | Windows setup commands, dependencies | None |

**Important:** The Offline toggle is not a universal emulator. Research, LangGraph and Vision support fixtures; DSPy still calls Ollama and RustFS operations still require a local RustFS server.

## Optional services

### Ollama

Install Ollama for Windows and run `ollama pull qwen2.5:3b` (text) and `ollama pull qwen2.5vl:3b` (vision). For the GTX 1080 (8 GB), start with one request at a time and small context windows. Check `ollama ps` for GPU usage.

### RustFS

Use the Windows RustFS Launcher, localhost API endpoint at `http://127.0.0.1:9000`, console port 9001. Use the same credentials in your `.env` file and in RustFS Launcher. See `docs/WINDOWS_SETUP.md` and `docs/RUSTFS_LAB.md`.

### LangGraph checkpointer

`SqliteSaver` requires `langgraph-checkpoint-sqlite` installed in **the same Python environment**. The `[langgraph]` extra installs it. Verify with `python scripts/check_langgraph_sqlite.py`.

## Teaching sequence

1. Start with **Offline fixture mode ON**, run Research and Vision without an LLM; observe evidence, structured output and memory persistence.
2. Start Ollama and disable Offline mode; compare model output and citation-validation behavior.
3. Run LangGraph until it interrupts, inspect the draft, and explicitly approve or reject; the checkpoint is persisted across runs.
4. Store a note, recall it, and perform consolidation after at least two episodic memories exist.
5. Start RustFS and upload the sample image; retrieve it and verify the checksum.
6. Run DSPy with `none`, then `bootstrap`; MIPRO may take substantially longer on 8 GB GPUs.

## Safety and limitations

- This is a **single-user teaching UI**, not a production service. Namespace filters are not user authentication. Do not expose port 8501 to a public network.
- Uploads are limited to 12 MiB, and the image pipeline validates dimensions/content. Do not upload sensitive data unless you control the local workstation and services.
- Do not use shared SQLite storage for concurrent multi-user deployments without upgrading the database and authorization model.
- The LangGraph and DSPy tabs start bounded **local Python processes** and display captured output; no user-supplied shell commands are executed.
- Offline fixture results are not model evaluations.
- The app requires installed optional dependencies for the corresponding tabs; missing packages are reported in the UI.

## Troubleshooting

| Issue | Fix |
| --- | --- |
| `No module named streamlit` | Install `python -m pip install -e ".[web]"` in the active `.venv`. |
| `Cannot find langgraph.checkpoint.sqlite` | Install `.[langgraph]`, then run `scripts/check_langgraph_sqlite.py`. |
| Ollama connection refused | Start Ollama and check `http://127.0.0.1:11434/api/tags`. |
| Vision model missing | `ollama pull qwen2.5vl:3b` and select that model in the UI. |
| RustFS connection refused / AccessDenied | Start RustFS, verify `.env` keys match the server and port 9000 is listening. |
| No memories on recall | Check the namespace and use overlapping query terms; retriever is keyword-based. |
| Running from an unrelated folder | `cd` to the extracted `agentic_local_lab` directory before launching. |
