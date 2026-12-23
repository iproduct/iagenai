"""Windows-first local Streamlit interface for the agentic AI teaching labs.

Run from the repository root: streamlit run app.py
No cloud APIs; optional tabs require their corresponding extras and local services.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import uuid

import streamlit as st

# Editable install is recommended, but allow running from source checkout too.
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from agentic_local_lab.config import load_env_file
from agentic_local_lab import dashboard_backend as backend

load_env_file()
st.set_page_config(page_title="Agentic AI — Local Labs", page_icon="🧠", layout="wide")

st.title("Agentic AI · Local Lab Dashboard")
st.caption("Ollama + LangGraph + SQLite memory + DSPy + Vision + RustFS · Windows-first · No required cloud APIs")

with st.sidebar:
    st.header("Runtime settings")
    namespace = st.text_input("Memory namespace", value="demo", help="Demo namespace, not a security or authentication boundary")
    try:
        backend.namespace_ok(namespace)
    except ValueError as exc:
        st.error(str(exc)); st.stop()
    offline = st.toggle("Offline fixture mode", value=True, help="Use deterministic examples where available; no Ollama call")
    st.divider()
    st.caption(f"Ollama: `{os.getenv('OLLAMA_URL', 'http://127.0.0.1:11434')}`")
    st.caption(f"Text: `{os.getenv('OLLAMA_MODEL', 'qwen2.5:3b')}`")
    st.caption(f"Vision: `{os.getenv('OLLAMA_VISION_MODEL', 'qwen2.5vl:3b')}`")
    st.caption(f"RustFS: `{os.getenv('S3_ENDPOINT_URL', 'http://127.0.0.1:9000')}`")
    if st.button("Check Ollama connection", use_container_width=True):
        try:
            status=backend.health_summary()
            st.success("Ollama is reachable")
            st.write("Installed models:", [x.get("name") for x in status.get("models", [])])
        except Exception as exc:
            st.error(str(exc))
    st.info("If a module is not installed, install the matching optional dependencies from the Setup tab.")

research_tab, discover_tab, mcp_tab, graph_tab, memory_tab, vision_tab, rust_tab, dspy_tab, setup_tab = st.tabs([
    "Research assistant", "Paper & web search", "MCP tools", "LangGraph team", "Memory", "Vision intake", "RustFS artifacts", "DSPy", "Setup"
])

with research_tab:
    st.subheader("Local research assistant")
    st.caption("Local corpus → retrieval → Ollama/fixture answer → citation validation → SQLite memory → saved report")
    question = st.text_area("Research question", value="Compare retrieval, memory and context engineering in agent systems", height=90)
    if st.button("Run research", type="primary", key="research_go"):
        try:
            with st.spinner("Running research pipeline..."):
                st.session_state["research_result"] = backend.run_research(question, namespace, offline)
        except Exception as exc:
            st.error(f"Research failed: {exc}")
    result=st.session_state.get("research_result")
    if result:
        st.markdown("#### Answer")
        st.text(result["answer"])
        st.caption("Evidence IDs: " + ", ".join(result["evidence_ids"]))
        st.json({"artifact": result["artifact"], "recalled": result.get("recalled", [])})
    with st.expander("Browse bundled research corpus"):
        st.dataframe(backend.catalog_preview(), use_container_width=True)

with discover_tab:
    st.subheader("Free research discovery")
    st.caption("arXiv official Atom API (preferred; no key) or optional keyless ddgs metasearch (unofficial; may be rate-limited).")
    source=st.radio("Source", ["arxiv", "web"], horizontal=True)
    query=st.text_input("Topic / keywords", value="multi agent memory", key="discovery_query")
    ca,cb=st.columns(2)
    with ca:
        max_count=st.slider("Maximum results", 1, 10, 5)
    with cb:
        field=st.selectbox("arXiv field", ["all", "ti", "abs", "au"], index=0, disabled=source != "arxiv")
    if st.button("Search papers / web", type="primary"):
        try:
            with st.spinner("Searching public sources..."):
                st.session_state["search_results"] = backend.discovery_search(query,source,max_count,offline=offline,field=field)
                st.session_state["search_query"] = query
        except Exception as exc:
            st.error(str(exc))
    found=st.session_state.get("search_results", [])
    if found:
        st.caption(f"{len(found)} results. Only metadata and abstracts/snippets have been fetched.")
        for p in found:
            with st.expander(f"{p['title']} [{p['citation_id']}]", expanded=False):
                st.write(p['summary'])
                if p.get('authors'): st.caption("Authors: " + ", ".join(p['authors']))
                if p.get('published'): st.caption("Published: " + p['published'])
                if p.get('url'): st.link_button("Open original source",p['url'])
        if st.button("Save result set to local memory/artifacts"):
            try:
                st.success(str(backend.save_discovery(found, st.session_state.get('search_query',query), namespace)))
            except Exception as exc: st.error(str(exc))

with mcp_tab:
    st.subheader("MCP tool-use demonstration")
    st.caption("Local MCP v2 server → discover tools → call search_papers → inspect citations → optionally save notes.")
    st.code('python -m pip install -e ".[mcp]"\nmcp run examples/mcp_research_server.py --transport streamable-http', language="powershell")
    mcp_query=st.text_input("MCP research query", value="agent memory", key="mcp_query")
    mcp_save=st.checkbox("Save notes through MCP tool after search (explicit approval)", value=False)
    if st.button("Discover and call MCP tools", type="primary"):
        try:
            with st.spinner("Calling local MCP server..."):
                st.session_state["mcp_result"] = backend.call_research_mcp(mcp_query, namespace=namespace, offline=offline, save=mcp_save)
        except Exception as exc:
            st.error(str(exc))
    mcp_res=st.session_state.get("mcp_result")
    if mcp_res:
        st.write("Discovered tools:", mcp_res.get("tools", []))
        st.markdown(mcp_res.get("markdown", ""))
        if mcp_res.get("saved"):
            st.success("Artifact saved through MCP save_research_notes")
            st.json(mcp_res["saved"])

with graph_tab:
    st.subheader("LangGraph supervisor/worker research")
    st.caption("Parallel corpus workers → synthesis → persisted SQLite checkpoint → explicit approve/reject")
    graph_query=st.text_area("Team task", value="Compare retrieval, memory and orchestration", height=75)
    c1,c2=st.columns([1,1])
    with c1:
        if st.button("Run until human review", type="primary"):
            try:
                with st.spinner("Executing graph..."):
                    response=backend.run_graph(query=graph_query, namespace=namespace, offline=offline)
                st.session_state["graph_response"]=response
                st.session_state["graph_thread"]=response["thread_id"]
            except Exception as exc:
                st.error(f"Graph run failed: {exc}")
    with c2:
        thread_text=st.text_input("Resume thread ID", value=st.session_state.get("graph_thread", ""))
    response=st.session_state.get("graph_response")
    if response:
        st.code(response.get("stdout") or response.get("stderr"), language="text")
        if response["returncode"]:
            st.error("Graph subprocess returned an error; see output above")
    approve_col, reject_col=st.columns(2)
    for col, label, decision in [(approve_col, "Approve and save", True), (reject_col, "Reject (no save)", False)]:
        with col:
            if st.button(label, disabled=not bool(thread_text)):
                try:
                    with st.spinner("Resuming checkpoint..."):
                        response=backend.run_graph(resume=thread_text, approve=decision)
                    st.session_state["graph_response"]=response
                    st.rerun()
                except Exception as exc:
                    st.error(f"Resume failed: {exc}")

with memory_tab:
    st.subheader("Persistent SQLite memory")
    recall_col, write_col=st.columns(2)
    with write_col:
        st.markdown("**Add a memory**")
        mem_kind=st.selectbox("Kind", ["semantic", "episodic", "procedural"])
        mem_text=st.text_area("Memory content", placeholder="Student prefers concise, cited answers")
        if st.button("Save memory"):
            try:
                memory_id=backend.memory_add(mem_text, namespace, mem_kind)
                st.success(f"Saved memory {memory_id}")
            except Exception as exc:
                st.error(str(exc))
    with recall_col:
        st.markdown("**Search / recall**")
        recall_query=st.text_input("Recall query", "agent memory")
        if st.button("Recall matching memories"):
            try:
                st.session_state["recall_result"]=backend.memory_search(recall_query, namespace)
            except Exception as exc:
                st.error(str(exc))
        if "recall_result" in st.session_state:
            st.json(st.session_state["recall_result"])
    col1,col2=st.columns(2)
    with col1:
        if st.button("Consolidate episodes"):
            try:
                result=backend.consolidate_memory(namespace, use_model=not offline)
                st.info(result or "At least two episodic memories are needed")
            except Exception as exc:
                st.error(str(exc))
    with col2:
        if st.button("Refresh memory list"):
            st.rerun()
    with st.expander("Recent memories", expanded=True):
        st.dataframe(backend.memory_list(namespace), use_container_width=True)

with vision_tab:
    st.subheader("Vision-based IT asset intake")
    st.caption("Image sanitization → local Ollama vision model/fixture → JSON validation → image/report artifacts + memory")
    uploaded_image=st.file_uploader("Upload image (JPEG / PNG / WebP, max 12 MB)", type=["jpg","jpeg","png","webp"])
    demo_image=st.checkbox("Use bundled synthetic sample image", value=True)
    vision_model=st.text_input("Vision model", value=os.getenv("OLLAMA_VISION_MODEL", "qwen2.5vl:3b"))
    vcol1,vcol2=st.columns(2)
    with vcol1:
        longest_edge=st.select_slider("Image maximum edge", options=[512,768,1024,1280,1600], value=1024)
    with vcol2:
        num_ctx=st.select_slider("Vision context tokens", options=[1024,2048,3072,4096], value=2048)
    image_data=uploaded_image.getvalue() if uploaded_image else (backend.sample_image() if demo_image else None)
    image_name=uploaded_image.name if uploaded_image else "asset_label.png"
    if image_data:
        st.image(image_data, caption=image_name, width=450)
    if st.button("Analyze image", type="primary", disabled=image_data is None):
        try:
            with st.spinner("Processing image..."):
                st.session_state["vision_result"]=backend.run_vision(
                    image_data, image_name, namespace=namespace, model=vision_model,
                    offline=offline, longest_edge=longest_edge, num_ctx=num_ctx)
        except Exception as exc:
            st.error(f"Vision pipeline failed: {exc}")
    if "vision_result" in st.session_state:
        st.json(st.session_state["vision_result"])

with rust_tab:
    st.subheader("RustFS S3-compatible artifacts")
    st.caption("Native RustFS at localhost:9000 + boto3 + SQLite object metadata; no Docker Compose")
    st.warning("RustFS must be running with credentials matching `.env`. Namespace scoping is educational and is not an authentication boundary.")
    uploaded_blob=st.file_uploader("Upload a text, PDF, JSON or image artifact (up to 12 MB)", type=["txt","md","pdf","json","png","jpg","jpeg"], key="rustfs_upload")
    note=st.text_area("Or upload a plain-text research note", key="rustfs_note")
    if st.button("Upload to RustFS"):
        try:
            if uploaded_blob:
                payload=uploaded_blob.getvalue(); filename=uploaded_blob.name
            else:
                payload=backend.bounded_text(note, label="Note").encode("utf-8"); filename="research-note.txt"
            with st.spinner("Uploading to local S3 endpoint..."):
                saved=backend.upload_rustfs(payload, filename, namespace)
            st.success(f"Uploaded {saved['bytes']} bytes")
            st.json(saved)
        except Exception as exc:
            st.error(f"Upload failed: {exc}")
    st.markdown("**Recent local and S3-backed artifacts**")
    rows=backend.artifact_list(namespace)
    st.dataframe(rows, use_container_width=True)
    if rows:
        choices={f"{r['kind']} · {r['id'][:8]} · {r['uri'][:65]}":r for r in rows}
        picked=st.selectbox("Select artifact to retrieve", list(choices))
        if st.button("Retrieve and check checksum"):
            try:
                data=backend.artifact_read(choices[picked], namespace)
                st.session_state["download_data"]=data
                st.session_state["download_name"]=f"artifact-{choices[picked]['id']}.bin"
                st.success(f"Checksum verified ({len(data)} bytes)")
            except Exception as exc:
                st.error(f"Retrieve failed: {exc}")
        if "download_data" in st.session_state:
            st.download_button("Download verified artifact", st.session_state["download_data"], file_name=st.session_state["download_name"])

with dspy_tab:
    st.subheader("DSPy helpdesk classification and prompt optimization")
    st.caption("Uses the bundled training/test data and local Ollama model. Optimizers may make many calls on 8 GB VRAM.")
    optimizer=st.selectbox("Optimization mode", ["none", "bootstrap", "mipro"], help="Start with none, then bootstrap; MIPRO may be slow")
    if st.button("Run DSPy evaluation", type="primary"):
        try:
            with st.spinner("Evaluating DSPy program..."):
                result=backend.run_dspy(optimizer)
                st.session_state["dspy_result"]=result
        except Exception as exc:
            st.error(f"DSPy run failed: {exc}")
    if "dspy_result" in st.session_state:
        result=st.session_state["dspy_result"]
        st.code((result["stdout"] + "\n" + result["stderr"]).strip(), language="text")
        if result["returncode"]:
            st.error("DSPy process returned an error")

with setup_tab:
    st.subheader("Install and run on Windows PowerShell")
    st.code('''py -3.11 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[web,langgraph,vision,s3,dspy]"
Copy-Item .env.example .env
ollama pull qwen2.5:3b
ollama pull qwen2.5vl:3b
streamlit run app.py''', language="powershell")
    st.markdown("**Research add-ons:** `python -m pip install -e \".[search,mcp]\"`. arXiv uses only Python stdlib; MCP needs the official SDK v2; keyless web uses `ddgs`.")
    st.markdown("**Optional dependency groups:** `web` (Streamlit UI), `langgraph` (supervisor/SQLite checkpointer), `vision` (Pillow), `s3` (boto3/RustFS), `dspy` (prompt optimization).")
    st.markdown("**Local services:** Ollama at `127.0.0.1:11434`; optional RustFS at `127.0.0.1:9000`, console `9001`.")
    st.markdown("**Offline mode:** Research, LangGraph and Vision can run without Ollama; DSPy still requires Ollama, RustFS operations still require RustFS.")
    st.markdown("**Security:** This is a classroom localhost dashboard, not an authenticated or hardened multi-user web service. Do not expose it directly to the Internet.")
