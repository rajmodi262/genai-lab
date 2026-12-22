@echo off
title Generative AI Lab - OFFLINE
cd /d "%~dp0"
set GENAI_LAB_ONLINE=0
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
echo.
echo   ===============================================
echo     Generative AI Laboratory  -  OFFLINE MODE
echo   ===============================================
echo.
tasklist /FI "IMAGENAME eq ollama.exe" | find /I "ollama.exe" >nul || (
  echo   Starting the local LLM server ^(Ollama^)...
  start "Ollama" /min "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" serve
  timeout /t 3 >nul
)
echo   Opening the lab hub at http://localhost:8501
echo   ^(keep this window open; close it to stop^)
echo.
start "" http://localhost:8501
python -m streamlit run app\Home.py --server.port 8501
