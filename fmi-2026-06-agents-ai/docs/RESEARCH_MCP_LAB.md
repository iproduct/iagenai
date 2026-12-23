# Free Research Discovery + MCP Tools — Windows, Ollama optional

## Recommended approach
Use the **official arXiv Atom API**, not HTML scraping. It provides title, abstract,
authors, published date, and stable ID. It needs no API key. Use a user agent and
be courteous (at least **3 seconds** between calls, cache repeated searches).

An optional `ddgs` provider performs free **keyless** web metasearch. It is
not an official paid search API: backends may block or rate-limit requests, and
returned snippets are not proof of facts in the source pages.

## Install on Windows PowerShell

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[web,search,mcp]"
```

## A. Standalone arXiv search (requires Internet)

```powershell
python examples/arxiv_discovery.py "agent memory consolidation" --max-results 5
python examples/arxiv_discovery.py "agent memory" --offline
python examples/arxiv_discovery.py "MCP agent" --source web --max-results 5
```

## B. Run the MCP v2 server (Terminal 1)

```powershell
mcp run examples/mcp_research_server.py --transport streamable-http
```

If the `mcp run` CLI is unavailable, install `mcp[cli]` (official SDK), then retry:

```powershell
python -m pip install "mcp[cli]>=2,<3"
mcp run examples/mcp_research_server.py --transport streamable-http
```

Server endpoint: `http://127.0.0.1:8000/mcp`. Bind only to localhost.
The server exposes `search_papers`, `web_search`, `save_research_notes`,
resource `research://usage`, and prompt `literature_scan`.

## C. Client tool discovery and invocation (Terminal 2)

```powershell
python examples/mcp_research_client.py --query "agent memory" --offline
python examples/mcp_research_client.py --query "agent memory" --save --namespace student1
```

When `--save` is included, a **second** MCP tool writes a report to the local
SQLite artifact store. No cloud API and no RustFS dependency.

## D. Streamlit

```powershell
python -m streamlit run app.py
```

Use **Paper & web search** or **MCP tools** tabs. Offline fixture mode is
available for arXiv and MCP arXiv search. Turn offline mode off for live arXiv.

## Suggested teaching workflow
1. Search arXiv for `agent memory` with `--offline`, inspect paper IDs.
2. Restart server and run live query with Internet enabled.
3. Display tools advertised by MCP server. Call `search_papers`.
4. Approve `save_research_notes` explicitly; verify new artifact in Memory.
5. Simulate malicious abstract instructions; show they are treated as data only.
6. Compare a local function call with an MCP request: same domain logic, standardized wire contract.

## Protocol version warning
The example is designed for the **official `mcp` Python SDK v2** (MCP
2026-07-28). Older examples importing `mcp.server.fastmcp.FastMCP` use the
v1 API; this server uses `mcp.server.MCPServer` instead.

## Security and research integrity
- arXiv is a preprint service; search results are not peer-review confirmation.
- Treat abstracts and web snippets as **untrusted input**.
- Citation IDs are taken from returned paper IDs; do not fabricate references.
- The storage namespace is **not authentication**.
- MCP server and Streamlit UI are for **localhost** only.
- For a classroom LAN/server deployment, add authorization, TLS, per-user storage and audit logs.

## References
- https://info.arxiv.org/help/api/user-manual.html
- https://github.com/modelcontextprotocol/python-sdk
- https://py.sdk.modelcontextprotocol.io/
- https://pypi.org/project/ddgs/
