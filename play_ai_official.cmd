@echo off
rem As play_ai_skirmish.cmd, on Generals Online's current official release: the replays play back in the official client.
rem They are kept in replay-watch\official. Add --windowed, --decisions, --pace-bias 0.15 or --delay-cap-ms 3000.
setlocal
cd /d "%~dp0"
".venv-torch-rocm\Scripts\python.exe" -B scripts\play_headed.py --skirmish --official --device cuda %*
