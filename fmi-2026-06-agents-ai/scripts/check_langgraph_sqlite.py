"""Diagnose LangGraph SQLite dependency vs wrong Python interpreter.

Windows: python scripts/check_langgraph_sqlite.py
"""
import importlib.metadata as md
import sys

print('Python executable:', sys.executable)
print('Python version:', sys.version.split()[0])
for dist in ('langgraph', 'langgraph-checkpoint-sqlite'):
    try:
        print(f'{dist}: {md.version(dist)}')
    except md.PackageNotFoundError:
        print(f'{dist}: MISSING')
try:
    from langgraph.checkpoint.sqlite import SqliteSaver
    print('Import OK: langgraph.checkpoint.sqlite.SqliteSaver')
    with SqliteSaver.from_conn_string(':memory:') as saver:
        print('SQLite checkpointer created:', type(saver).__name__)
except (ImportError, ModuleNotFoundError) as exc:
    print('IMPORT FAILED:', exc)
    print('Fix: python -m pip install -e ".[langgraph]"')
    print('Or:  python -m pip install langgraph-checkpoint-sqlite')
    print('In your IDE select this Python executable:', sys.executable)
    raise SystemExit(1)
