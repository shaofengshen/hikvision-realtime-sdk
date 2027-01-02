@echo off
setlocal
cd /d "%~dp0"
uv run --extra demo hikvision-camera-batch-yolo %*
exit /b %errorlevel%
