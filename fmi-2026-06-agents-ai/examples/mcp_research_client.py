"""MCP v2 client demonstration for Windows + local HTTP MCP research server.

python examples/mcp_research_client.py --query "agent memory" --offline
python examples/mcp_research_client.py --query "agent memory" --save --namespace demo
"""
from __future__ import annotations
import argparse
import asyncio
import json
from mcp import Client
from agentic_local_lab.discovery import format_results_markdown

MCP_URL = "http://127.0.0.1:8005/mcp"


def to_list(result):
    if result.is_error:
        raise RuntimeError("MCP tool reported an error: " + str(result.content))
    obj = result.structured_content
    if isinstance(obj, dict):
        obj = obj.get("result", obj)
    if isinstance(obj, list):
        return obj
    for part in result.content:
        text = getattr(part, "text", None)
        if text:
            try:
                decoded = json.loads(text)
                if isinstance(decoded, list):
                    return decoded
            except (TypeError, ValueError):
                pass
    raise ValueError("Unexpected search tool response")


async def execute(*, query: str, offline: bool, save: bool, namespace: str, url: str) -> dict:
    async with Client(url) as client:
        available = await client.list_tools()
        names = [t.name for t in available.tools]
        print("Discovered MCP tools:", ", ".join(names))
        if "search_papers" not in names:
            raise RuntimeError("search_papers tool missing")
        result = await client.call_tool("search_papers", {"query": query, "max_results": 5, "offline": offline})
        papers = to_list(result)
        brief = format_results_markdown(papers)
        print(brief)
        saved = None
        if save:
            # User must explicitly opt in via --save or UI button.
            result = await client.call_tool("save_research_notes", {"namespace": namespace, "title": f"Literature scan: {query}", "content": brief[:12000]})
            if result.is_error:
                raise RuntimeError(str(result.content))
            saved = result.structured_content
            print("Saved via MCP:", saved)
        return {"papers": papers, "markdown": brief, "saved": saved, "tools": names}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--query", default="agent memory")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--save", action="store_true")
    p.add_argument("--namespace", default="demo")
    p.add_argument("--url", default=MCP_URL)
    args=p.parse_args()
    asyncio.run(execute(query=args.query, offline=args.offline, save=args.save, namespace=args.namespace, url=args.url))

if __name__ == "__main__":
    main()
