"""Minimal env file loader, avoiding a mandatory dotenv dependency."""
from pathlib import Path
import os


def load_env_file(filename: str = '.env') -> None:
    path = Path(filename)
    if not path.exists():
        return
    for raw in path.read_text(encoding='utf-8').splitlines():
        line = raw.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def home() -> Path:
    root = Path(os.getenv('LAB_HOME', '.lab_state'))
    root.mkdir(parents=True, exist_ok=True)
    return root
