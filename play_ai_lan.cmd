@echo off
rem The model as a LAN opponent for Generals Online's official game on this PC: start this, then in the game choose
rem Multiplayer, Network, Direct Connect and the address shown here. It hosts a new game after each one; close to stop.
rem Add --army FactionGLA, --map "[RANK] Vendetta ZH v1", --pace-bias 0.15 or --delay-cap-ms 3000.
setlocal
cd /d "%~dp0"
".venv-torch-rocm\Scripts\python.exe" -B scripts\play_lan.py %*
pause
