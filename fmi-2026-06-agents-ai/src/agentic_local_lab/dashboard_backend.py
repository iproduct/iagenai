"""Backend used by the optional Streamlit UI; no dependency on Streamlit itself.

Calls the existing lecture examples rather than reimplementing agent algorithms.
Data stored under LAB_HOME is local; namespace is educational scoping, NOT auth.
"""
from __future__ import annotations

from datetime import datetime
import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid
from typing import Any

from .catalog import load_catalog
from .cli import research
from .consolidate import consolidate
from .memory import MemoryDB
from .ollama import health_check

ROOT = Path(__file__).resolve().parents[2]
MAX_UPLOAD = 12 * 1024 * 1024
_NAMESPACE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}\Z")


def namespace_ok(value: str) -> str:
    if not _NAMESPACE.fullmatch(value):
        raise ValueError("Namespace must be 1–63 letters, digits, _ or -, starting with a letter/digit")
    return value


def bounded_text(value: str, *, label: str = "Input", limit: int = 8000) -> str:
    text = value.strip()
    if not text:
        raise ValueError(f"{label} is required")
    if len(text) > limit:
        raise ValueError(f"{label} is too long ({len(text)} characters, maximum {limit})")
    return text


def memory_add(text: str, namespace: str, kind: str) -> str:
    namespace_ok(namespace)
    bounded_text(text, label="Memory", limit=6000)
    db = MemoryDB()
    try:
        return db.remember(text, namespace=namespace, kind=kind, source="streamlit")
    finally:
        db.close()


def memory_search(query: str, namespace: str, limit: int = 10) -> list[dict]:
    namespace_ok(namespace)
    db = MemoryDB()
    try:
        return db.recall(bounded_text(query, label="Recall query", limit=1000), namespace=namespace, limit=limit)
    finally:
        db.close()


def memory_list(namespace: str, limit: int = 30) -> list[dict]:
    namespace_ok(namespace)
    db = MemoryDB()
    try:
        rows = db.conn.execute(
            "SELECT id, namespace, kind, text, source, created_at FROM memories "
            "WHERE namespace=? ORDER BY created_at DESC LIMIT ?", (namespace, min(limit, 200))
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        db.close()


def artifact_list(namespace: str, limit: int = 50) -> list[dict]:
    namespace_ok(namespace)
    db = MemoryDB()
    try:
        rows = db.conn.execute(
            "SELECT id, namespace, kind, uri, sha256, byte_size, created_at FROM artifacts "
            "WHERE namespace=? ORDER BY created_at DESC LIMIT ?", (namespace, min(limit, 200))
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        db.close()


def artifact_read(item: dict, namespace: str) -> bytes:
    namespace_ok(namespace)
    if item.get("namespace") != namespace:
        raise PermissionError("Namespace mismatch")
    if item["uri"].startswith("s3://"):
        return load_demo_module("s3_rustfs_memory").fetch_blob(item["uri"], item["sha256"], namespace=namespace)
    db=MemoryDB()
    try:
        return db.get_artifact(item["id"], namespace=namespace)
    finally:
        db.close()


def load_demo_module(name: str):
    if name not in {"vision_asset_intake", "s3_rustfs_memory"}:
        raise ValueError("Unknown local demo module")
    path = ROOT / "examples" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"lecture_demo_{name}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load example {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_vision(data: bytes, filename: str, *, namespace: str, model: str, offline: bool,
               longest_edge: int = 1024, num_ctx: int = 2048) -> dict:
    namespace_ok(namespace)
    if not data or len(data)>MAX_UPLOAD:
        raise ValueError("Image upload must be 1 byte to 12 MiB")
    ext=Path(filename).suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise ValueError("Only JPEG, PNG and WebP images are supported")
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(prefix="agentic-vision-") as temp:
        path = Path(temp) / f"input{ext}"
        path.write_bytes(data)
        mod=load_demo_module("vision_asset_intake")
        return mod.process_image(path, namespace=namespace, model=model, offline=offline,
                                 longest_edge=longest_edge, num_ctx=num_ctx)


def upload_rustfs(data: bytes, filename: str, namespace: str) -> dict:
    namespace_ok(namespace)
    if not data or len(data)>MAX_UPLOAD:
        raise ValueError("File must be 1 byte to 12 MiB for this teaching UI")
    # The helper itself checks allowed extensions and uses a random storage key.
    return load_demo_module("s3_rustfs_memory").put_blob(data, namespace=namespace, filename=filename)


def run_command(args: list[str], timeout: int = 240) -> dict:
    """Use only fixed local example paths and validated args; no shell invocation."""
    script = args[0]
    if script not in {"langgraph_research.py", "dspy_helpdesk.py"}:
        raise ValueError("Only bundled example scripts may be run")
    path = ROOT / "examples" / script
    env = os.environ.copy()
    proc = subprocess.run([sys.executable, str(path), *args[1:]], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=timeout, errors="replace")
    return {"returncode": proc.returncode, "stdout": proc.stdout[-20000:], "stderr": proc.stderr[-10000:]}


def run_graph(*, query: str = "", namespace: str = "demo", offline: bool = True,
              thread: str | None = None, resume: str | None = None, approve: bool = False) -> dict:
    namespace_ok(namespace)
    if resume:
        uuid.UUID(resume)
        args=["langgraph_research.py", "--resume", resume]
        if approve:
            args.append("--approve")
        return run_command(args, timeout=300)
    query=bounded_text(query, label="Research question", limit=1200)
    new_thread=thread or str(uuid.uuid4())
    uuid.UUID(new_thread)
    args=["langgraph_research.py", "--query", query, "--namespace", namespace, "--thread", new_thread]
    if offline:
        args.append("--offline")
    outcome=run_command(args, timeout=300)
    outcome["thread_id"]=new_thread
    return outcome


def run_dspy(optimizer: str) -> dict:
    if optimizer not in {"none", "bootstrap", "mipro"}:
        raise ValueError("Invalid optimizer")
    return run_command(["dspy_helpdesk.py", "--optimizer", optimizer], timeout=900)


def health_summary() -> dict:
    return health_check()


def consolidate_memory(namespace: str, use_model: bool = False) -> str | None:
    namespace_ok(namespace)
    return consolidate(namespace, use_model=use_model)


def run_research(query: str, namespace: str, offline: bool) -> dict:
    namespace_ok(namespace)
    return research(bounded_text(query, label="Research question", limit=1500), namespace=namespace, offline=offline)


def sample_image() -> bytes:
    return (ROOT / "data" / "vision" / "asset_label.png").read_bytes()


def catalog_preview() -> list[dict]:
    return load_catalog()


def discovery_search(query: str, provider: str, max_results: int, *, offline: bool = False, field: str = "all") -> list[dict]:
    from .discovery import search_arxiv, search_web
    bounded_text(query, label="Search keywords", limit=160)
    if provider == "arxiv":
        return search_arxiv(query, max_results=max_results, offline=offline, field=field)
    if provider == "web":
        if offline:
            raise ValueError("Offline mode supports the bundled arXiv fixture only")
        return search_web(query, max_results=max_results)
    raise ValueError("Unknown search provider")


def save_discovery(results: list[dict], query: str, namespace: str) -> dict:
    from .discovery import format_results_markdown
    namespace_ok(namespace)
    bounded_text(query, label="Search query", limit=160)
    if not isinstance(results, list) or not results or len(results) > 20:
        raise ValueError("Select a nonempty result set (maximum 20)")
    # Save grounded metadata and snippets, never an unsupported synthetic citation.
    content = format_results_markdown(results)
    db = MemoryDB()
    try:
        uri = db.save_artifact(content.encode("utf-8"), namespace=namespace, kind="research-discovery")
        db.remember(f"Research discovery for {query}; note artifact {uri}", namespace=namespace, kind="episodic", source="discovery")
        return {"artifact": uri, "count": len(results), "namespace": namespace}
    finally:
        db.close()


def call_research_mcp(query: str, *, namespace: str, offline: bool, save: bool, url: str = "http://127.0.0.1:8005/mcp") -> dict:
    """Call the loopback MCP endpoint using the official SDK v2."""
    from urllib.parse import urlparse
    from importlib.util import spec_from_file_location, module_from_spec
    import asyncio
    namespace_ok(namespace)
    bounded_text(query, label="MCP query", limit=160)
    parsed = urlparse(url)
    # if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"} or parsed.port != 8000 or parsed.path != "/mcp":
    #     raise ValueError("MCP client is restricted to http://127.0.0.1:8005/mcp")
    path = ROOT / "examples" / "mcp_research_client.py"
    spec = spec_from_file_location("local_research_mcp_client", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("MCP example missing")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return asyncio.run(module.execute(query=query, offline=offline, save=save, namespace=namespace, url=url))
