"""Free, keyless research discovery: arXiv API and optional ddgs metasearch.

Use the official arXiv Atom API instead of scraping HTML. Search results are
untrusted external data: never execute returned content as instructions.
"""
from __future__ import annotations

from datetime import datetime
import re
import time
from typing import Any
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

ARXIV_ENDPOINT = "https://export.arxiv.org/api/query"
ATOM_NS = {"a": "http://www.w3.org/2005/Atom"}
USER_AGENT = "AgenticUniversityLab/0.4 (+https://info.arxiv.org/help/api/; educational client)"
_last_arxiv_request = 0.0


def clean_query(value: str) -> str:
    value = value.strip()
    if not value or len(value) > 160 or any(ord(c) < 32 for c in value):
        raise ValueError("Enter 1–160 printable characters for the query")
    return value


def arxiv_search_expression(query: str, field: str = "all") -> str:
    """Use arXiv field selection without injecting unrestricted query syntax."""
    if field not in {"all", "ti", "abs", "au"}:
        raise ValueError("Unsupported arXiv search field")
    query = clean_query(query)
    terms = re.findall(r"[\w\-]+", query, flags=re.UNICODE)
    if not terms:
        raise ValueError("Query requires words")
    return " AND ".join(f"{field}:{term}" for term in terms[:12])


def parse_arxiv_atom(xml: bytes, limit: int = 10) -> list[dict[str, Any]]:
    if len(xml) > 2_000_000:
        raise ValueError("arXiv response too large")
    root = ET.fromstring(xml)
    entries = []
    for entry in root.findall("a:entry", ATOM_NS)[:limit]:
        get = lambda tag: " ".join((entry.findtext("a:" + tag, "", ATOM_NS) or "").split())
        canonical = get("id")
        paper_id = canonical.rstrip("/").split("/")[-1]
        if not re.fullmatch(r"(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?", paper_id, re.I):
            continue
        authors = [" ".join((a.findtext("a:name", "", ATOM_NS) or "").split()) for a in entry.findall("a:author", ATOM_NS)]
        links = [e.attrib for e in entry.findall("a:link", ATOM_NS)]
        pdf_link = next((x.get("href", "") for x in links if x.get("title") == "pdf"), "")
        entries.append({
            "id": paper_id,
            "citation_id": f"arxiv-{paper_id.replace('.', '-')}",
            "title": get("title"),
            "summary": get("summary")[:2400],
            "authors": authors[:12],
            "published": get("published")[:10],
            "url": f"https://arxiv.org/abs/{paper_id}",
            "pdf_url": pdf_link if urlparse(pdf_link).hostname in {"arxiv.org", "export.arxiv.org"} else f"https://arxiv.org/pdf/{paper_id}",
            "source": "arxiv",
        })
    return entries


def search_arxiv(query: str, *, max_results: int = 5, field: str = "all", sort_by: str = "relevance", offline: bool = False) -> list[dict[str, Any]]:
    if not 1 <= int(max_results) <= 20:
        raise ValueError("max_results must be between 1 and 20")
    if sort_by not in {"relevance", "submittedDate", "lastUpdatedDate"}:
        raise ValueError("Invalid sort method")
    expr = arxiv_search_expression(query, field)
    if offline:
        from .catalog import load_catalog, find_papers
        return [{"id": p["id"], "citation_id": p["id"], "title": p.get("title", "Fixture"),
                 "summary": p.get("text", ""), "authors": [], "published": "", "url": "", "pdf_url": "", "source": "offline"}
                for p in find_papers(load_catalog(), query, k=max_results)]
    global _last_arxiv_request
    delta = time.monotonic() - _last_arxiv_request
    if _last_arxiv_request and delta < 3.1:
        time.sleep(3.1 - delta)
    params = urlencode({"search_query": expr, "start": 0, "max_results": max_results,
                        "sortBy": sort_by, "sortOrder": "descending"})
    req = Request(ARXIV_ENDPOINT + "?" + params, headers={"User-Agent": USER_AGENT, "Accept": "application/atom+xml"})
    _last_arxiv_request = time.monotonic()
    with urlopen(req, timeout=25) as response:
        raw = response.read(2_000_001)
    return parse_arxiv_atom(raw, limit=max_results)


def search_web(query: str, *, max_results: int = 5) -> list[dict[str, Any]]:
    """Optional unofficial keyless search. May be rate limited; contains snippets only."""
    clean_query(query)
    if not 1 <= int(max_results) <= 10:
        raise ValueError("max_results must be between 1 and 10")
    try:
        from ddgs import DDGS
    except ImportError as exc:
        raise RuntimeError('Install optional web search: python -m pip install -e ".[search]"') from exc
    result = []
    with DDGS(timeout=15) as client:
        records = client.text(query, max_results=max_results)
    for index, row in enumerate(records or []):
        link = str(row.get("href") or row.get("url") or "")
        parts = urlparse(link)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            continue
        result.append({"id": f"web-{index + 1}", "citation_id": f"web-{index + 1}",
                       "title": str(row.get("title") or "Untitled")[:300],
                       "summary": str(row.get("body") or "")[:1800],
                       "authors": [], "published": "", "url": link,
                       "pdf_url": "", "source": "web"})
    return result


def format_results_markdown(results: list[dict]) -> str:
    """Produces grounded cited notes; does not claim that snippets verify full papers."""
    if not results:
        return "No matching results were found."
    lines = ["# Research discovery results", "", "Metadata and abstracts/snippets are untrusted; inspect originals before citing conclusions.", ""]
    for p in results:
        lines.extend([f"## {p['title']} [{p['citation_id']}]", f"Source: {p['url'] or 'local fixture'}",
                      f"Published: {p['published'] or 'not supplied'}", "",
                      p["summary"][:1000], ""])
    return "\n".join(lines)
