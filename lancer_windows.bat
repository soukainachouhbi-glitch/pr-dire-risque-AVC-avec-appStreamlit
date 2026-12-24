@echo off
rem Installe les bibliotheques au premier lancement, puis ouvre l'application.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3 -m venv .venv || python -m venv .venv
)
if not exist ".venv\Scripts\python.exe" (
    echo Python est introuvable. Installez Python 3.13 depuis https://www.python.org/downloads/
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo L'installation a echoue. Il faut Python 3.12 ou plus recent et une connexion internet.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run app.py
pause
