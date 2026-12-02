"""Watch a human ladder replay (Generals Online or retail 1.04) windowed, on the converter's own playback setup.

The game's replay menu only lists replays of its own exact build. The converter plays any supported release on the
pinned engine with that release's historical data pack and, where needed, its older game logic; this launches the
same setup windowed, straight into the replay, on a private profile (replay-watch/human-profile, or
human-profile-retail). Generals Online builds keep their replay speed controls.

  python -B scripts/watch_human_replay.py inspect-replays/click-01*.rep
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def launch(replay, *, xres=1600, yres=900):
    from engine_runtime import PROFILE_ENV, disable_power_throttling, isolation_profile
    from harvest_china_replays import parse_replay
    from replay_bootstrap import data_pack
    import replay_conversion as rc
    import retail_conversion as retail

    replay = Path(replay).resolve()
    header = parse_replay(replay.read_bytes())
    crc = str(header['exe_crc']).upper()
    from random_sides import RETAIL_RELEASES
    retail_release = crc in RETAIL_RELEASES
    backend = retail.RETAIL_BACKEND if retail_release else rc.GENERALS_ONLINE
    profile = ROOT/'replay-watch'/('human-profile-retail' if retail_release else 'human-profile')
    if retail_release:
        isolation_profile(None, profile)
    backend.get('stage_maps', rc.stage_maps)(header, profile)
    (profile/'Replays').mkdir(parents=True, exist_ok=True)
    for old in (profile/'Replays').glob('*.rep'):
        old.unlink()
    shutil.copy2(replay, profile/'Replays'/replay.name)
    sidecar = replay.with_suffix('.json')
    metadata = json.loads(sidecar.read_text(encoding='utf-8-sig')) if sidecar.exists() else {}
    pack = None if header['ini_crc'] == backend['native_ini_crc'] else data_pack(
        dict(replay=str(replay), header=header, metadata=metadata), backend.get('rules_root', rc.RULES), False)
    engine = Path(backend['engine'])
    command = [str(engine), '-win', '-xres', str(xres), '-yres', str(yres), '-noshellmap', '-replay', replay.name]
    if pack is not None:
        command += ['-disableCommunityDataPatch', '-mod', str(pack)]
    logic = (backend['logic'] if isinstance(backend['logic'], str)
             else rc.replay_logic(crc) if backend['logic'] else 'current')
    if logic != 'current':
        command += ['-replayLogic', logic]
    os.environ[PROFILE_ENV] = str(profile)
    disable_power_throttling()
    print(f'{replay.name}: exe CRC {crc}, {"retail 1.04" if retail_release else "Generals Online"}, map {header["map"]}, '
          f'pack {pack.name if pack else "none"}, logic {logic}', flush=True)
    return subprocess.Popen(command, cwd=engine.parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('replay')
    parser.add_argument('--xres', type=int, default=1600)
    parser.add_argument('--yres', type=int, default=900)
    args = parser.parse_args()
    launch(args.replay, xres=args.xres, yres=args.yres)


if __name__ == '__main__':
    main()
