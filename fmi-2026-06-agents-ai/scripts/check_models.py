import sys
import json
from urllib.request import urlopen
from urllib.error import URLError
url='http://127.0.0.1:11434/api/tags'
try:
    models=json.load(urlopen(url,timeout=5)).get('models',[])
except URLError as error:
    raise SystemExit(f'Ollama not running: {error}')
print('Installed models:')
for m in models: print(' •',m.get('name'))
print('\nTip: `ollama ps` shows CPU/GPU split after a request.')
