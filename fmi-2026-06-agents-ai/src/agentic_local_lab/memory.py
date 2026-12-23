"""SQLite episodic/semantic memory with provenance and file-backed large artifacts."""
import hashlib
import json
from pathlib import Path
import sqlite3
import time
import uuid
from .config import home


class MemoryDB:
    def __init__(self, path: str | Path | None = None):
        self.path = str(path or (home() / 'memory.sqlite'))
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute('PRAGMA journal_mode=WAL')
        self.conn.execute('''CREATE TABLE IF NOT EXISTS memories (
          id TEXT PRIMARY KEY, namespace TEXT NOT NULL, kind TEXT NOT NULL,
          text TEXT NOT NULL, source TEXT NOT NULL, created_at REAL NOT NULL)''')
        self.conn.execute('''CREATE TABLE IF NOT EXISTS artifacts (
          id TEXT PRIMARY KEY, namespace TEXT NOT NULL, kind TEXT NOT NULL,
          uri TEXT NOT NULL, sha256 TEXT NOT NULL, byte_size INTEGER NOT NULL,
          created_at REAL NOT NULL)''')
        self.conn.commit()

    def remember(self, text: str, *, namespace: str = 'demo', kind: str = 'episodic', source: str = 'user') -> str:
        if kind not in ('episodic', 'semantic', 'procedural'):
            raise ValueError(f'Unsupported memory kind: {kind}')
        mid = str(uuid.uuid4())
        self.conn.execute('INSERT INTO memories VALUES (?, ?, ?, ?, ?, ?)',
                          (mid, namespace, kind, text, source, time.time()))
        self.conn.commit()
        return mid

    def recall(self, query: str, *, namespace: str = 'demo', limit: int = 5) -> list[dict]:
        # Portable deterministic keyword retriever; replace with embeddings for a larger corpus.
        rows = [dict(r) for r in self.conn.execute(
            'SELECT * FROM memories WHERE namespace=? ORDER BY created_at DESC LIMIT 300', (namespace,))]
        keys = set(query.lower().split())
        scored=[]
        for row in rows:
            tokens=set(row['text'].lower().split())
            score=len(keys & tokens)
            if score:
                scored.append((score, row))
        return [r for _,r in sorted(scored, key=lambda x:(-x[0], -x[1]['created_at']))[:limit]]

    def save_artifact(self, data: bytes, *, namespace: str = 'demo', kind: str = 'report') -> dict:
        aid = str(uuid.uuid4())
        sha = hashlib.sha256(data).hexdigest()
        p = home() / 'artifacts' / f'{aid}.bin'
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        row = dict(id=aid, namespace=namespace, kind=kind, uri=p.absolute().as_uri(),
                   sha256=sha, byte_size=len(data), created_at=time.time())
        self.conn.execute('INSERT INTO artifacts VALUES (:id,:namespace,:kind,:uri,:sha256,:byte_size,:created_at)',row)
        self.conn.commit()
        return row

    def get_artifact(self, artifact_id: str, *, namespace: str = 'demo') -> bytes:
        row=self.conn.execute('SELECT uri,sha256 FROM artifacts WHERE id=? AND namespace=?',
                              (artifact_id,namespace)).fetchone()
        if row is None:
            raise KeyError('Not found or unauthorized namespace')
        from urllib.parse import urlparse, unquote
        from urllib.request import url2pathname
        parsed = urlparse(row['uri'])
        if parsed.scheme != "file":
            raise ValueError("Only file-backed artifacts can be read with get_artifact")
        # url2pathname converts /C:/... file URIs correctly on Windows.
        path = Path(url2pathname(unquote(parsed.path)))
        data=path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=row['sha256']:
            raise ValueError('Artifact checksum mismatch')
        return data

    def close(self):
        self.conn.close()
