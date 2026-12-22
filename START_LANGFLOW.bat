@echo off
title Langflow - Generative AI Lab (Labs 6, 7, 8)
cd /d "%~dp0"
set DO_NOT_TRACK=true
set LANGFLOW_CONFIG_DIR=%~dp0.langflow_data
set LANGFLOW_AUTO_LOGIN=true
set LANGFLOW_LOAD_FLOWS_PATH=%~dp0langflow_flows
set LANGFLOW_STORE=false
tasklist /FI "IMAGENAME eq ollama.exe" | find /I "ollama.exe" >nul || (
  start "Ollama" /min "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" serve
  timeout /t 3 >nul
)
echo.
echo   Starting Langflow at http://localhost:7860  (first start takes ~1 minute)
echo.
start "" cmd /c "timeout /t 45 >nul & start http://localhost:7860"
".langflow_env\Scripts\langflow.exe" run --host 127.0.0.1 --port 7860
