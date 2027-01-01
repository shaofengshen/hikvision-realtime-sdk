@echo off
setlocal
set "PROJECT_ROOT=%~dp0"
set "PYTHON_EXE=%PROJECT_ROOT%.venv\Scripts\python.exe"

if not exist "%PYTHON_EXE%" (
    echo Error: virtual environment not found. Run "uv sync --extra demo" first. 1>&2
    exit /b 1
)

pushd "%PROJECT_ROOT%" >nul
"%PYTHON_EXE%" -m realtime_video_sdk.live_cli %*
set "EXIT_CODE=%ERRORLEVEL%"
popd >nul
exit /b %EXIT_CODE%
