"""Start the ai7 loop and its guard (rl_ram_guard.py) like the collector that survives: each in its own
hidden console, its own process group, broken away from any job, ignoring Ctrl+C/Ctrl+Break, output to files.

    python scripts/rl_launch_detached.py TAG
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(r'C:\repos\GeneralsAI\GameClient')
RUN = ROOT/'.cache/rl-ai/ai7'
PY = str(ROOT/'.venv-torch-rocm/Scripts/python.exe')
TOOLS = ROOT/'scripts'
FLAGS = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP | 0x01000000  # BREAKAWAY_FROM_JOB
PRELUDE = ("import signal, sys; signal.signal(signal.SIGINT, signal.SIG_IGN); signal.signal(signal.SIGBREAK, signal.SIG_IGN); "
           f"sys.path.insert(0, r'{ROOT/'scripts'}'); from engine_runtime import disable_power_throttling; "
           "disable_power_throttling(); import runpy; ")


def start(argv, out, err=None):
    with open(out, 'ab') as o, open(err or out, 'ab') as e:
        try:
            p = subprocess.Popen(argv, cwd=ROOT, stdout=o, stderr=e, stdin=subprocess.DEVNULL, creationflags=FLAGS)
        except OSError:  # no breakaway right in this job
            p = subprocess.Popen(argv, cwd=ROOT, stdout=o, stderr=e, stdin=subprocess.DEVNULL,
                                 creationflags=FLAGS & ~0x01000000)
    return p.pid


def script(path, args):
    return [PY, '-B', '-c', PRELUDE + f"sys.argv = {[Path(path).name, *args]!r}; runpy.run_path(r'{path}', run_name='__main__')"]


tag = sys.argv[1]
loop = start(script(ROOT/'scripts/rl_vs_ai.py', ['run', 'ai7']), RUN/f'{tag}.log', RUN/f'{tag}.err')
guard = start(script(TOOLS/'rl_ram_guard.py', [str(loop)]), RUN/'guard.out', RUN/'guard.err')
print('loop', loop, 'guard', guard)
