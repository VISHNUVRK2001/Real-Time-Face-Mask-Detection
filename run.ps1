# Real-Time Face Mask Detection Launcher
Set-Location $PSScriptRoot
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "       Real-Time Face Mask Detection System" -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan

$PythonExe = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (Test-Path $PythonExe) {
    Write-Host "Starting web application at http://127.0.0.1:5000 ..." -ForegroundColor Green
    & $PythonExe run.py
} else {
    Write-Host "[ERROR] Virtual environment not found in .venv." -ForegroundColor Red
}
