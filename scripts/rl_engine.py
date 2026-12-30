"""The engine that plays the RL games and head-to-heads: Generals Online's current official release with our AI.

v2026.12.5 (branch ai-genonline-play, built by its scripts/build_headless.cmd, 30 Dec 2026). Its balance data equals the
older pinned engine's file for file; unit, weapon and pathfinding timings are the release's. The converter keeps its own
engines (replay_conversion.ENGINE, genonline_conversion.RELEASES): they replay human games of their own versions.

The release looks for loose files (a script AI mod's INIs and scripts) only in the game folder its profile's settings
name, not beside the exe: every profile of a run must therefore point at that run's runtime (write_settings). A profile
without settings plays another folder's data, which preflight's INI CRC shows.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT/'replay-runtime/genonline-rl'
ENGINE = FOLDER/'engine-a8b362e02cb00b8a.exe'
ENGINE_SHA = 'a8b362e02cb00b8ad501087f3dde35479e459b5c1863e722224ab375214af6a9'
INI_CRC = 0x37971BE8  # without a mod
PACKS = {'genonline_zerohour@2026.12.5.gpk': '4a4bf19d33c3c0b0e478d0a03e40cb6908979116b74a447d7555ee5c27a711f3',
         'community_patch@1.0.1.gpk': '6a02aca9aebe6602b3e4bb76bf6e2cf35086a33fec7c6f000d8e7a4048629775'}


def stage(runtime):
    """RUNTIME: a private copy of the game folder with this engine and its libraries. Any mod's files go on top."""
    from cycle_runtime import digest
    from engine_runtime import clone_file
    from replay_conversion import ENGINE as CONVERTER_ENGINE
    for name, sha in PACKS.items():
        if digest(FOLDER/'data'/name) != sha:
            raise ValueError('Data pack changed: '+name)
    if digest(ENGINE) != ENGINE_SHA:
        raise ValueError('RL engine changed')
    shutil.copytree(CONVERTER_ENGINE.parent, runtime, copy_function=clone_file, ignore=lambda folder, names: [
        n for n in names if n.lower().endswith(('.exe', '.log', '.dmp', '.tmp', '.jsonl'))])
    for path in (*FOLDER.glob('*.dll'), ENGINE):
        (runtime/path.name).unlink(missing_ok=True)  # a clone may be a hard link to the shared original
        clone_file(path, runtime/path.name)
    return runtime/ENGINE.name


def write_settings(profile, runtime):
    """Point a profile (GENERALS_AI_USER_DATA) at the run's runtime and the release's data packs, first listed wins."""
    path = Path(profile)/'genonline/settings.client.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'schema_version': 1, 'send_crash_reports': False, 'data': {
        'game_folders': {'zerohour': str(runtime)+'\\', 'generals': str(Path(runtime)/'ZH_Generals')+'\\'},
        'include': [str(FOLDER/'data'/name) for name in PACKS]}}), encoding='utf-8')
