# Launch the local classroom dashboard on Windows, without Docker/WSL.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) {
    Write-Error 'Missing .venv. Run: py -3.11 -m venv .venv; .\.venv\Scripts\Activate.ps1; python -m pip install -e ".[web]"'
    exit 1
}
& $python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
