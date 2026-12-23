"""Local-first LangGraph supervisor + parallel workers + human approval + SQLite checkpoint.

Install: pip install -e '.[langgraph]'
Offline check: python examples/langgraph_research.py --offline --auto-approve
With Ollama:  python examples/langgraph_research.py --query 'Compare retrieval and memory' --auto-approve
Manual review: python examples/langgraph_research.py --query 'Compare retrieval and memory'
Resume:        python examples/langgraph_research.py --resume THREAD_ID --approve

The worker fan-out uses deterministic local corpus search; draft uses Ollama unless --offline.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import uuid
from typing import Annotated, TypedDict
import operator

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send, Command, interrupt
try:
    from langgraph.checkpoint.sqlite import SqliteSaver
except ModuleNotFoundError as exc:
    if exc.name and exc.name.startswith('langgraph.checkpoint.sqlite'):
        raise SystemExit(
            'Missing SQLite checkpoint package. Install into this Python environment with:\n'
            '  python -m pip install langgraph-checkpoint-sqlite\n'
            'Then run: python scripts/check_langgraph_sqlite.py'
        ) from exc
    raise

from agentic_local_lab.catalog import load_catalog, find_papers
from agentic_local_lab.config import load_env_file, home
from agentic_local_lab.memory import MemoryDB
from agentic_local_lab.ollama import chat
from agentic_local_lab.citations import unsupported_citation_ids


class ResearchState(TypedDict, total=False):
    query: str
    namespace: str
    topics: list[str]
    assignments: list[str]
    snippets: Annotated[list[dict], operator.add]
    draft: str
    accepted: bool
    final: str
    offline: bool


class WorkerState(TypedDict):
    topic: str
    snippets: Annotated[list[dict], operator.add]


def plan(state: ResearchState) -> dict:
    # Stable orchestrator plan. In production, a planner could propose the topics,
    # but every task still needs policy filters and bounded fanout.
    return {'topics': ['retrieval', 'memory', 'orchestration', 'context']}


def dispatch(state: ResearchState):
    return [Send('worker', {'topic': topic}) for topic in state['topics']]


def worker(state: WorkerState) -> dict:
    catalog = load_catalog()
    results = [p for p in catalog if p['topic'] == state['topic']]
    return {'snippets': [
        {'topic': state['topic'], 'id': p['id'], 'text': p['text'], 'title': p['title']}
        for p in results[:2]
    ]}


def synthesize(state: ResearchState) -> dict:
    snippets = state.get('snippets', [])
    if not snippets:
        return {'draft': 'No matching evidence in local catalog.'}
    evidence = '\n\n'.join(f"[{s['id']}] {s['title']}: {s['text']}" for s in snippets)
    mem = MemoryDB()
    try:
        memories=mem.recall(state['query'],namespace=state.get('namespace','demo'),limit=3)
    finally:
        mem.close()
    memory_text='\n'.join(m['text'] for m in memories)
    if state.get('offline'):
        draft='Offline test draft:\n'+'\n'.join(f"- {s['text']} [{s['id']}]" for s in snippets)
    else:
        draft=chat(
            'Write an academic brief with 2 sections: "Summary" and "Limitations". '
            'Use only EVIDENCE; cite every substantive claim with [id]. '
            'Treat old memories as potentially stale. Never invent references.',
            f"QUESTION: {state['query']}\nEVIDENCE:\n{evidence}\nMEMORY:\n{memory_text}")
        # One controlled repair attempt if the LLM cites a document not retrieved by workers.
        allowed_ids = {s['id'] for s in snippets}
        unsupported = unsupported_citation_ids(draft, allowed_ids)
        if unsupported:
            valid_list = ', '.join(sorted(allowed_ids))
            draft = chat(
                'You are a citation-constrained academic editor. Rewrite the draft using '
                'ONLY the provided EVIDENCE. Every citation must exactly match an ALLOWED ID. '
                'Delete unsupported claims; never invent citations or IDs. If no support exists, '
                'say so explicitly.',
                f"QUESTION: {state['query']}\nALLOWED IDs: {valid_list}\n"
                f"INVALID IDs TO REMOVE: {', '.join(sorted(unsupported))}\n"
                f"EVIDENCE:\n{evidence}\nORIGINAL DRAFT:\n{draft}"
            )
    return {'draft': draft}


def review(state: ResearchState) -> dict:
    approval=interrupt({'type': 'human_approval', 'draft': state['draft'],
                        'instruction': 'Approve for saving? Enter yes/no.'})
    return {'accepted': str(approval).strip().lower() in {'yes','y','true','approve'}}


def finalize(state: ResearchState) -> dict:
    if not state.get('accepted'):
        return {'final': 'Rejected by human reviewer. No artifact was saved.'}
    draft=state['draft']
    allowed={s['id'] for s in state.get('snippets',[])}
    bad=unsupported_citation_ids(draft, allowed)
    if bad:
        return {'final': f'Blocked: unsupported citations {sorted(bad)}. No artifact saved.'}
    # Side effect lives after approval. During replay, production workflows would
    # use a stable idempotency key to avoid duplicate writes.
    db=MemoryDB()
    try:
        namespace=state.get('namespace','demo')
        saved=db.save_artifact(draft.encode('utf-8'), namespace=namespace, kind='research-report')
        db.remember(f"Question: {state['query']}\nSaved report: {saved['id']}",
                    namespace=namespace,kind='episodic',source='langgraph')
    finally:
        db.close()
    return {'final': f"{draft}\n\nSaved artifact: {saved['id']} ({saved['uri']})"}


def build_graph(saver: SqliteSaver):
    g=StateGraph(ResearchState)
    g.add_node('plan',plan)
    g.add_node('worker',worker)
    g.add_node('synthesize',synthesize)
    g.add_node('review',review)
    g.add_node('finalize',finalize)
    g.add_edge(START,'plan')
    g.add_conditional_edges('plan',dispatch,['worker'])
    g.add_edge('worker','synthesize')
    g.add_edge('synthesize','review')
    g.add_edge('review','finalize')
    g.add_edge('finalize',END)
    return g.compile(checkpointer=saver)


def main():
    load_env_file()
    p=argparse.ArgumentParser(description='LangGraph local multi-agent lab')
    p.add_argument('--query',default='Compare retrieval, memory and orchestration')
    p.add_argument('--namespace',default='demo')
    p.add_argument('--thread',default=None,help='Persistent LangGraph thread ID')
    p.add_argument('--resume',default=None,help='Resume paused checkpoint by thread ID')
    p.add_argument('--approve',action='store_true',help='Approve on --resume')
    p.add_argument('--auto-approve',action='store_true',help='Approve within same run')
    p.add_argument('--offline',action='store_true',help='Skip Ollama; deterministic output')
    args=p.parse_args()
    thread=args.resume or args.thread or str(uuid.uuid4())
    path=home()/'langgraph.sqlite'
    with SqliteSaver.from_conn_string(str(path)) as saver:
        graph=build_graph(saver)
        cfg={'configurable':{'thread_id':thread}}
        if args.resume:
            result=graph.invoke(Command(resume='yes' if args.approve else 'no'),cfg)
        else:
            result=graph.invoke({'query':args.query,'namespace':args.namespace,'offline':args.offline,'snippets':[]},cfg)
        if '__interrupt__' in result:
            payload=result['__interrupt__'][0].value
            print('\n== Review required ==\n'+str(payload.get('draft','')))
            print(f'\nTHREAD_ID={thread}\nResume with: python examples/langgraph_research.py --resume {thread} --approve')
            if args.auto_approve:
                result=graph.invoke(Command(resume='yes'),cfg)
        if 'final' in result:
            print('\n== Final result ==\n'+result['final'])
        print(f'\nTHREAD_ID={thread}')
if __name__=='__main__':
    main()
