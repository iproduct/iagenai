# Start a standalone native RustFS server on Windows (PowerShell).
# Prefer RustFS Launcher for the easiest setup. This script uses the exact
# S3 credentials previously generated into .env by configure_rustfs.py.
param(
  [string]$RustfsExe = 'C:\rustfs\bin\rustfs.exe',
  [string]$DataDir = '.rustfs_data'
)
$ErrorActionPreference = 'Stop'
$LabRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $LabRoot
if (-not (Test-Path -LiteralPath $RustfsExe)) {
  throw "RustFS binary not found at $RustfsExe. Download Windows x64 binary from https://github.com/rustfs/rustfs/releases, or use RustFS Launcher."
}
$envPath = Join-Path $LabRoot '.env'
if (-not (Test-Path -LiteralPath $envPath)) {
  throw 'Missing .env. Run python scripts/configure_rustfs.py first.'
}
$props = @{}
Get-Content -LiteralPath $envPath | ForEach-Object {
  if ($_ -match '^\s*(S3_ACCESS_KEY_ID|S3_SECRET_ACCESS_KEY)=(.*)$') {
    $props[$Matches[1]] = $Matches[2].Trim()
  }
}
if (-not $props['S3_ACCESS_KEY_ID'] -or -not $props['S3_SECRET_ACCESS_KEY']) {
  throw 'S3 keys are missing in .env; run python scripts/configure_rustfs.py.'
}
$env:RUSTFS_ACCESS_KEY = $props['S3_ACCESS_KEY_ID']
$env:RUSTFS_SECRET_KEY = $props['S3_SECRET_ACCESS_KEY']
New-Item -ItemType Directory -Force -Path $DataDir | Out-Null
$FullDataDir = (Resolve-Path -LiteralPath $DataDir).Path
Write-Host 'RustFS API: http://127.0.0.1:9000'
Write-Host 'RustFS console: http://127.0.0.1:9001'
Write-Host "RustFS data: $FullDataDir"
& $RustfsExe server --address '127.0.0.1:9000' --console-enable true --console-address '127.0.0.1:9001' $FullDataDir
