"""Back up what the other backups leave out: run scripts, the AI mods, engines, the archive, our own recorded games and
every local git branch, to r2:training-data/safekeeping/pc. Rerun it to send only what changed (30 Dec 2026).

  python -B scripts/safekeeping.py [--bwlimit "00:30,off 08:00,500k"] [--log FILE]

Files are compared by checksum. A changed file's old copy moves to safekeeping/pc-history/<time>, so a file damaged here
cannot destroy the good one. The scheduled task GeneralsAI-Cloud-Backup runs it after replay_backup.py, which holds the
replays, notes, settings and memory. RL games and models go up with .cache/rl18/upload.sh and tobucket.sh.
Never sent: .secrets, browser profiles, Claude transcripts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time

from cloud_storage import RCLONE
from engine_runtime import disable_power_throttling

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
REMOTE = 'r2:training-data/safekeeping'
# rclone filter rules relative to BASE, first match wins.
RULES = """
- .secrets/**
- .chrome-profile/**
- __pycache__/**
- *.tmp
+ /GameClient/.archive/**
+ /GameClient/Advanced AI/**
+ /GameClient/INI/**
+ /GameClient/SkirmishScripts.scb
+ /GameClient/My notes.txt
+ /GameClient/match_*.rep
+ /GameClient/replay-watch/official/**
+ /GameClient/replay-watch/skirmish/**
+ /GameClient/replay-runtime/genonline-12/**
+ /GameClient/replay-runtime/genonline-rl/**
+ /GameClient/replay-runtime/genonline-play/**
+ /GameClient/replay-runtime/revision-data/**
+ /GameClient/replay-runtime/players/**
+ /GameClient/replay-runtime/game/engine-78ee58a0e14b6afb.exe
+ /GameClient/replay-runtime/retail-104/*.exe
+ /GameClient/.cache/rl18/*
+ /GameClient/.cache/rl18/{update*,cloud}/*.{sh,py,txt,json,log}
+ /GameClient/.cache/rl18/h2h-*/{meta,results}.json
+ /GameClient/.cache/rl18/official-games/**
+ /GameClient/.cache/lan/**.{rep,json,jsonl,cmd,py}
+ /GameClient/.cache/safekeeping/*.bundle
+ /genonline-play/build/deps/**
- **
""".strip()+'\n'


def bundle(stage):
    """Every local branch's commits that are not on GitHub, as one git bundle."""
    partial = stage/'branches.partial'
    git = lambda *args: subprocess.run(['git', '-C', str(ROOT), *args], check=True, capture_output=True, text=True,
                                       creationflags=subprocess.CREATE_NO_WINDOW).stdout
    git('bundle', 'create', str(partial), '--branches', '--not', 'upstream/main')
    git('bundle', 'verify', str(partial))
    partial.replace(stage/'branches.bundle')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--bwlimit', default='off')
    parser.add_argument('--log')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    disable_power_throttling()
    stage = ROOT/'.cache/safekeeping'
    stage.mkdir(parents=True, exist_ok=True)

    def say(**row):
        line = json.dumps(dict(row, time=time.strftime('%Y-%m-%d %H:%M:%S')))
        if args.log:
            with open(args.log, 'a', encoding='utf-8') as log:
                log.write(line+'\n')
        else:
            print(line, flush=True)
    try:
        bundle(stage)
        (stage/'rules.txt').write_text(RULES, encoding='utf-8')
        history = f"{REMOTE}/pc-history/{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}"
        done = subprocess.run([str(RCLONE), 'copy', str(BASE), REMOTE+'/pc', '--filter-from', str(stage/'rules.txt'),
                               '--checksum', '--backup-dir', history, '--bwlimit', args.bwlimit, '--transfers', '8',
                               '--checkers', '16', '--stats-one-line', '--stats', '20s', '-v',
                               *(['--dry-run'] if args.dry_run else [])],
                              capture_output=True, text=True, encoding='utf-8', errors='replace',
                              creationflags=subprocess.CREATE_NO_WINDOW)
        tail = [line for line in done.stderr.splitlines() if line.strip()]
        say(exit=done.returncode, last=tail[-1][-200:] if tail else '',
            errors=[line[-200:] for line in tail if 'ERROR' in line][:5])
    except Exception as error:  # the scheduled task has no window: the log must say why
        say(failed=repr(error)[:400])
        raise
    raise SystemExit(done.returncode)


if __name__ == '__main__':
    main()
