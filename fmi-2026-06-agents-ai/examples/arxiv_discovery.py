"""Free arXiv discovery (no browser scraper, no API key)."""
import argparse
from agentic_local_lab.discovery import search_arxiv, search_web, format_results_markdown

def main():
    p = argparse.ArgumentParser()
    p.add_argument("query")
    p.add_argument("--source", choices=["arxiv", "web"], default="arxiv")
    p.add_argument("--max-results", type=int, default=5)
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    if args.source == "web" and args.offline:
        p.error("Offline fixtures are supported for arXiv only")
    results = (search_arxiv(args.query, max_results=args.max_results, offline=args.offline)
               if args.source == "arxiv" else search_web(args.query, max_results=args.max_results))
    print(format_results_markdown(results))

if __name__ == "__main__":
    main()
