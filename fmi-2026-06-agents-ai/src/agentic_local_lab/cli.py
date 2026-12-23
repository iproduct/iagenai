"""Complete local research assistant: retrieval -> LLM draft -> deterministic citation check -> persistent memory."""
import argparse
import json
from pathlib import Path
from .config import load_env_file
from .catalog import load_catalog, find_papers, evidence_text
from .memory import MemoryDB
from .ollama import chat, health_check
from .consolidate import consolidate


def research(query: str, *, namespace: str, offline: bool) -> dict:
    db=MemoryDB()
    try:
        papers=find_papers(load_catalog(),query,k=3)
        evidence='\n\n'.join(evidence_text(p) for p in papers)
        recalled=db.recall(query,namespace=namespace)
        memory='\n'.join(m['text'] for m in recalled)
        if offline:
            answer='Offline demonstration (no model call):\n'+'\n'.join(f"- {p['text']} [{p['id']}]" for p in papers)
        else:
            answer=chat(
                'You are an academic research assistant. Only use the provided evidence and memories. '
                'Cite factual claims with [paper-id]. Do not cite anything absent from evidence. '
                'If evidence is insufficient, state it explicitly. Keep the answer concise.',
                f'QUESTION: {query}\n\nEVIDENCE:\n{evidence}\n\nRECALLED MEMORY (possibly stale):\n{memory}')
        known={p['id'] for p in papers}
        import re
        citations=set(re.findall(r'\[([a-z0-9-]+)\]',answer))
        unknown=citations-known
        if unknown:
            answer+='\n\n[VALIDATION WARNING: unsupported citation IDs: '+', '.join(sorted(unknown))+']'
        db.remember(f'Question: {query}\nSummary: {answer[:900]}',namespace=namespace,kind='episodic',source='research')
        artifact=db.save_artifact(answer.encode(),namespace=namespace,kind='report')
        return {'query':query,'evidence_ids':sorted(known),'answer':answer,'artifact':artifact,'recalled':recalled}
    finally:
        db.close()


def main():
    load_env_file()
    parser=argparse.ArgumentParser(description='Local-first research and memory lab')
    sub=parser.add_subparsers(dest='cmd',required=True)
    p=sub.add_parser('research'); p.add_argument('query'); p.add_argument('--namespace',default='demo'); p.add_argument('--offline',action='store_true')
    p=sub.add_parser('remember'); p.add_argument('text'); p.add_argument('--namespace',default='demo'); p.add_argument('--kind',default='semantic',choices=['semantic','episodic','procedural'])
    p=sub.add_parser('recall'); p.add_argument('query'); p.add_argument('--namespace',default='demo')
    p=sub.add_parser('consolidate'); p.add_argument('--namespace',default='demo'); p.add_argument('--model',action='store_true')
    sub.add_parser('health')
    args=parser.parse_args()
    if args.cmd=='research':
        print(json.dumps(research(args.query,namespace=args.namespace,offline=args.offline),indent=2,ensure_ascii=False))
    elif args.cmd=='remember':
        db=MemoryDB(); print(db.remember(args.text,namespace=args.namespace,kind=args.kind)); db.close()
    elif args.cmd=='recall':
        db=MemoryDB(); print(json.dumps(db.recall(args.query,namespace=args.namespace),indent=2)); db.close()
    elif args.cmd=='consolidate':
        print(consolidate(args.namespace,use_model=args.model))
    elif args.cmd=='health':
        print(json.dumps(health_check(),indent=2))

if __name__=='__main__':
    main()
