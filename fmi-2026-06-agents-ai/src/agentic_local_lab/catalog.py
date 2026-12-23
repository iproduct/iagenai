"""Deterministic local research catalog; replaces external research APIs in the lab."""
from pathlib import Path
import json
import re


def load_catalog(path: str | Path = 'data/papers.json') -> list[dict]:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def find_papers(catalog: list[dict], query: str, k: int = 3) -> list[dict]:
    tokens = set(re.findall(r'[a-z0-9]+', query.lower())) - {'the', 'a', 'and', 'or', 'what', 'about', 'how', 'for', 'of', 'to'}
    if not tokens:
        return catalog[:k]
    ranked = []
    for paper in catalog:
        title_tokens = set(re.findall(r'[a-z0-9]+', paper['title'].lower()))
        all_tokens = set(re.findall(r'[a-z0-9]+', (paper['topic']+' '+paper['text']).lower()))
        score = 3*len(tokens & title_tokens) + len(tokens & all_tokens)
        if score:
            ranked.append((score, paper))
    ranked.sort(key=lambda x: (-x[0], x[1]['id']))
    return [p for _, p in ranked[:k]]


def evidence_text(paper: dict) -> str:
    return f"[{paper['id']}] {paper['title']} ({paper['year']})\n{paper['text']}"
