"""Ollama native local API adapter. No cloud API keys or extra packages."""
import json
import os
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError


def _base_url() -> str:
    return os.getenv('OLLAMA_URL', 'http://127.0.0.1:11434').rstrip('/')


def health_check() -> dict:
    try:
        with urlopen(_base_url() + '/api/tags', timeout=8) as response:
            return json.load(response)
    except (URLError, TimeoutError) as error:
        raise RuntimeError(f'Ollama unavailable at {_base_url()}. Start `ollama serve`. {error}') from error


def chat(system: str, user: str, *, temperature: float = 0.1, json_mode: bool = False) -> str:
    payload = {
        'model': os.getenv('OLLAMA_MODEL', 'qwen2.5:3b'),
        'messages': [
            {'role': 'system', 'content': system},
            {'role': 'user', 'content': user},
        ],
        'stream': False,
        'options': {'num_ctx': int(os.getenv('OLLAMA_NUM_CTX', '3072')), 'temperature': temperature},
    }
    if json_mode:
        payload['format'] = 'json'
    request = Request(
        _base_url() + '/api/chat',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    try:
        with urlopen(request, timeout=int(os.getenv('OLLAMA_TIMEOUT', '180'))) as response:
            result = json.load(response)
    except HTTPError as error:
        raise RuntimeError(f'Ollama HTTP {error.code}: {error.read().decode(errors="replace")[:300]}') from error
    except (URLError, TimeoutError) as error:
        raise RuntimeError(f'Ollama request failed: {error}') from error
    return result.get('message', {}).get('content', '').strip()
