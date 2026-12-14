# One-command start (Windows): creates the venv and .env on first run, prepares the login DB, checks the
# environment, then starts the app.   Usage: .\run.ps1 [-Dashboards]
param([switch]$Dashboards)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path .venv)) { python -m venv .venv; & .\.venv\Scripts\pip install -r requirements.txt }
if (-not (Test-Path .env))  { Copy-Item .env.example .env; Write-Host "Created .env - edit TESSERACT_CMD/models if needed." }

$py = ".\.venv\Scripts\python"
& $py init_database.py
& $py scripts\check_env.py
if ($Dashboards) {
    Start-Process -NoNewWindow $py "-m streamlit run evaluation_dashboard.py --server.port 8502"
    Start-Process -NoNewWindow $py "-m streamlit run retrieval_dashboard.py --server.port 8503"
}
& $py -m streamlit run app.py
