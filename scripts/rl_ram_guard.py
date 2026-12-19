"""Overnight guard for ai7, detached from Claude Code (writes RUN/guard.log).

Every 60 s:
- free RAM below 3 GB on two checks in a row, or a new failed game whose log shows a memory error: parallel.txt
  minus 2 (floor 12), at most once per 5 min;
- the loop process gone without a 'stopped' event or STOP_LOOP (killed, crashed): parallel.txt minus 2, then the
  loop is started again (restartable by design; the collector carries on or is restarted by it), at most 6 times.
"""
import ctypes
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r'C:\repos\GeneralsAI\GameClient')
sys.path.insert(0, str(ROOT/'scripts'))
from engine_runtime import disable_power_throttling  # noqa: E402
from play_vs_hard_ai import set_parallel  # noqa: E402

RUN = ROOT/'.cache/rl-ai/ai7'
PYTHON = ROOT/'.venv-torch-rocm/Scripts/python.exe'
FLOOR, STEP, LOW_GB, MAX_RESTARTS = 12, 2, 3.0, 6
MEMORY = re.compile(r'MemoryError|out of memory|Not enough memory|bad_alloc|0xC0000017|paging file', re.I)
LOOP_CODE = (f"import signal, sys; signal.signal(signal.SIGINT, signal.SIG_IGN); signal.signal(signal.SIGBREAK, signal.SIG_IGN); sys.path.insert(0, r'{ROOT/'scripts'}'); from engine_runtime import disable_power_throttling; "
             f"disable_power_throttling(); import runpy; sys.argv = ['rl_vs_ai.py', 'run', 'ai7']; "
             f"runpy.run_path(r'{ROOT/'scripts/rl_vs_ai.py'}', run_name='__main__')")


class MemoryStatus(ctypes.Structure):
    _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong), ('ullTotalPhys', ctypes.c_ulonglong),
                ('ullAvailPhys', ctypes.c_ulonglong), ('ullTotalPageFile', ctypes.c_ulonglong),
                ('ullAvailPageFile', ctypes.c_ulonglong), ('ullTotalVirtual', ctypes.c_ulonglong),
                ('ullAvailVirtual', ctypes.c_ulonglong), ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]


def free_gb():
    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(MemoryStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.ullAvailPhys/2**30


def alive(pid):
    handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return False
    code = ctypes.c_ulong()
    ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
    ctypes.windll.kernel32.CloseHandle(handle)
    return code.value == 259


def say(**event):
    with (RUN/'guard.log').open('a', encoding='utf-8') as out:
        out.write(json.dumps({'time': time.strftime('%Y-%m-%d %H:%M:%S'), **event})+'\n')


def lower(reason, free, **extra):
    current = int((RUN/'parallel.txt').read_text().strip() or 0)
    target = min(current, max(FLOOR, current-STEP))  # never raise: a hand-set value below the floor stays
    if target < current:
        set_parallel(RUN/'parallel.txt', target)
    say(event='lowered', reason=reason, games_at_once=target, free_gb=round(free, 1), **extra)


def start_loop(n):
    flags = 0x00000008 | 0x00000200 | 0x08000000  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
    with (RUN/f'run-guard{n}.log').open('ab') as out, (RUN/f'run-guard{n}.err').open('ab') as err:
        process = subprocess.Popen([str(PYTHON), '-B', '-c', LOOP_CODE], cwd=ROOT, stdout=out, stderr=err,
                                   stdin=subprocess.DEVNULL, creationflags=flags)
    disable_power_throttling(int(process._handle))
    return process.pid


def last_event():
    lines = (RUN/'log.jsonl').read_text(encoding='utf-8').splitlines()
    return json.loads(lines[-1]).get('event') if lines else None


def main():
    disable_power_throttling()
    loop_pid, restarts = int(sys.argv[1]), 0
    say(event='guard_started', loop_pid=loop_pid)
    seen = {}
    low, last_cut = 0, 0.0
    while True:
        free = free_gb()
        if not alive(loop_pid):
            if (RUN/'STOP_LOOP').exists() or last_event() == 'stopped':
                say(event='loop_ended', note='stopped on purpose; guard exits')
                return
            if restarts >= MAX_RESTARTS:
                say(event='gave_up', restarts=restarts)
                return
            lower('loop died', free)
            time.sleep(20)
            restarts += 1
            loop_pid = start_loop(restarts)
            say(event='loop_restarted', loop_pid=loop_pid, restarts=restarts)
        memory_failure = None
        for collection_log in sorted(RUN.glob('c*.log'), key=lambda p: p.stat().st_mtime)[-1:]:
            entries = collection_log.read_text(encoding='utf-8', errors='replace').splitlines()
            start = seen.setdefault(collection_log.name, len(entries))
            for entry in entries[start:]:
                if '"game_failed"' in entry:
                    game_log = Path(json.loads(entry)['log'])
                    tail = game_log.read_text(encoding='utf-8', errors='replace')[-4000:] if game_log.exists() else ''
                    if MEMORY.search(tail):
                        memory_failure = game_log.name
            seen[collection_log.name] = len(entries)
        low = low+1 if free < LOW_GB else 0
        if (low >= 2 or memory_failure) and time.time()-last_cut > 300:
            lower('low RAM' if low >= 2 else 'memory error in a game', free, failed_game=memory_failure)
            last_cut = time.time()
        time.sleep(60)


if __name__ == '__main__':
    main()
