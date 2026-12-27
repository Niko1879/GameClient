@echo off
rem Zero Hour with our AI in the skirmish menu: pick "Neural AI" in one slot to play it, or in two and yourself as
rem Observer to watch it play itself. Any army. Add --windowed, --decisions or --checkpoint FILE.
setlocal
cd /d "%~dp0"
".venv-torch-rocm\Scripts\python.exe" -B scripts\play_headed.py --skirmish --device cuda %*
