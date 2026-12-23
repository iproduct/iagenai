"""Demonstrate memory consolidation without claiming offline LLM changes model weights."""
from .memory import MemoryDB
from .ollama import chat


def consolidate(namespace: str = 'demo', *, use_model: bool = False) -> str | None:
    db=MemoryDB()
    try:
        rows=[dict(r) for r in db.conn.execute(
            "SELECT text FROM memories WHERE namespace=? AND kind='episodic' ORDER BY created_at DESC LIMIT 15", (namespace,))]
        if len(rows)<2:
            return None
        if use_model:
            summary=chat('Extract only repeated stable facts, do not invent facts; output one concise insight.',
                         '\n'.join(r['text'] for r in rows), temperature=0)
        else:
            summary=f'Task history contains {len(rows)} recorded episodes. Review sources before generalizing.'
        db.remember(summary, namespace=namespace, kind='semantic', source='consolidator')
        return summary
    finally:
        db.close()
