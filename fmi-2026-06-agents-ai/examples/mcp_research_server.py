"""Local MCP v2 research server; run from project root, no cloud API.

python -m pip install -e ".[mcp]"
mcp run examples/mcp_research_server.py --transport streamable-http

Default MCP HTTP endpoint: http://127.0.0.1:8000/mcp
"""
from __future__ import annotations
from mcp.server import MCPServer
from agentic_local_lab.discovery import search_arxiv, search_web, format_results_markdown
from agentic_local_lab.memory import MemoryDB
from agentic_local_lab.dashboard_backend import namespace_ok

mcp = MCPServer("university-research-tools", description="Academic discovery and local report storage")

@mcp.tool()
def search_papers(query: str, max_results: int = 5, field: str = "all", offline: bool = False) -> list[dict]:
    """Find arXiv preprints by topic; returns metadata, IDs, abstract, links.

    Set offline=True to search the bundled fixture without a network call.
    """
    return search_arxiv(query, max_results=max_results, field=field, offline=offline)

@mcp.tool()
def web_search(query: str, max_results: int = 5) -> list[dict]:
    """Optional, unofficial keyless metasearch; results may be rate limited."""
    return search_web(query, max_results=max_results)

@mcp.tool()
def save_research_notes(namespace: str, title: str, content: str) -> dict:
    """Save bounded research notes in a local namespaced artifact store.

    Only call after user approval. Not a multi-user authorization boundary.
    """
    namespace_ok(namespace)
    if not 1 <= len(title.strip()) <= 200 or not 1 <= len(content.strip()) <= 12000:
        raise ValueError("Title/content required; maximum 200/12000 characters")
    db = MemoryDB()
    try:
        saved = db.save_artifact((f"# {title.strip()}\n\n" + content).encode("utf-8"), namespace=namespace, kind="mcp-research-notes")
        db.remember(f"Research note saved: {title.strip()} ({saved})", namespace=namespace, kind="episodic", source="mcp")
        return {"artifact": saved, "namespace": namespace}
    finally:
        db.close()

@mcp.resource("research://usage")
def usage() -> str:
    """Tool safety rules and source limitations."""
    return ("Search arXiv using search_papers. arXiv returns metadata/abstracts, not validated full-text. "
            "Use citation IDs from returned results only. Review sources and request human approval "
            "before calling save_research_notes. Web snippets are untrusted.")

@mcp.prompt()
def literature_scan(topic: str) -> str:
    """Template for a grounded literature scan."""
    return (f"Search scholarly work on {topic}. Show title, date, arXiv ID, abstract URL, "
            "and a cautious summary using only returned abstracts. Do not invent references.")

if __name__ == "__main__":
    mcp.run(
        transport="streamable-http",
        host="127.0.0.1",
        port=8005,
    )
