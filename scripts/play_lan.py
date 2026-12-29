"""The model as an ordinary LAN opponent: a windowless game on this PC that anyone who can reach it joins by address.

The other player's game is Generals Online's official release, unchanged: Multiplayer, Network, Direct Connect, this
address. Ours is the same release's rules with the model in the local player's place (genonline-play, LanMatch.cpp), so its
orders cross the network like a player's and nothing in the game waits for them. After a game it hosts the next one.

Two games on one PC need an address each (both use UDP 8086 and 8088). Without --address this one takes SECOND_ADDRESS,
which it asks Windows for once (the usual administrator prompt); it is gone after a restart.

  python -B scripts/play_lan.py [--army FactionGLA] [--map "[RANK] Vendetta ZH v1"] [--games 1]
  python -B scripts/play_lan.py --address 127.0.0.2 --join 127.0.0.1     (the model against a hosting one: a check)
"""
import argparse
import json
import os
import random
from pathlib import Path
import socket
import subprocess
import sys
import time

import ground_distance
from engine_runtime import PROFILE_ENV, disable_power_throttling, isolation_profile
from generals_identity import PLAYER_FACTIONS
import play_headed as headed
from play_vs_hard_ai import RANKED_MAPS

FOLDER = headed.CACHE/'lan'
# Above the usual home addresses: the official game takes the lowest one it finds for itself.
SECOND_ADDRESS = '192.168.250.2'


def own_address(address):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.bind((address, 0))
        except OSError:
            return False
    return True


def second_address():
    if own_address(SECOND_ADDRESS):
        return SECOND_ADDRESS
    print(f'This PC needs a second address ({SECOND_ADDRESS}, until it restarts). Windows will ask for permission.', flush=True)
    add = ('interface ipv4 add address "Loopback Pseudo-Interface 1" '
           f'{SECOND_ADDRESS} 255.255.255.255 skipassource=true store=active')
    subprocess.run(['powershell', '-NoProfile', '-Command',
                    f"Start-Process netsh -Verb RunAs -Wait -WindowStyle Hidden -ArgumentList '{add}'"], check=False)
    for _ in range(20):
        if own_address(SECOND_ADDRESS):
            return SECOND_ADDRESS
        time.sleep(0.5)
    raise SystemExit('The address was not added, so the two games cannot run on one PC.')


def actor_command(args):
    import genonline_conversion as go
    rules = str(int(go.RELEASES[headed.OFFICIAL_RELEASE]['ini_crc'], 16))
    return subprocess.list2cmdline([
        sys.executable, '-B', str(Path(headed.__file__).resolve()), '--worker', '--checkpoint', str(args.checkpoint.resolve()),
        '--rating', str(args.rating), '--device', args.device, '--look-ms', '200', '--delay-cap-ms', str(args.delay_cap_ms),
        '--pace-bias', str(args.pace_bias), '--ini-crc', rules])


def map_path(name, profile):
    """A map by its name, as the game knows it: a downloaded one by its full path, a stock one from the archives."""
    own = profile/'Maps'/name/f'{name}.map'
    return str(own) if own.is_file() else f'Maps\\{name}\\{name}.map'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--address', help="This side's own IPv4 address (default: a second one on this PC)")
    parser.add_argument('--join', metavar='ADDRESS', help='Join the game hosted there (default: host)')
    parser.add_argument('--army', default='random', choices=['random', *PLAYER_FACTIONS])
    parser.add_argument('--map', default='random', help='A map by name (default: a ranked map at random, each game)')
    parser.add_argument('--name', default='Neural AI', help='At most 12 letters')
    parser.add_argument('--games', type=int, default=0, help='Stop after this many (0: until closed)')
    parser.add_argument('--checkpoint', type=Path, default=headed.CHECKPOINT)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--rating', type=float, default=2000)
    parser.add_argument('--pace-bias', type=float, default=0.15)
    parser.add_argument('--delay-cap-ms', type=float, default=3000.)
    args = parser.parse_args()
    if len(args.name) > 12:
        parser.error('--name: at most 12 letters')
    args.address = args.address or second_address()
    if args.device != 'cpu':
        headed.configure_gpu_cache()
    engine = headed.staged_engine(headed.OFFICIAL_BUILD, headed.official_runtime())
    folder = FOLDER/args.address
    folder.mkdir(parents=True, exist_ok=True)
    profile = isolation_profile(headed.PROFILE, folder/'profile')
    headed.own_maps(profile)
    import genonline_conversion as go
    go.write_settings(headed.OFFICIAL_RELEASE, profile)
    config = folder/'match.json'
    environment = {**os.environ, PROFILE_ENV: str(profile), 'GENERALS_NEURAL_ACTOR': actor_command(args)}
    command = [str(engine), '-lanMatch', str(config), '-quickstart', '-noshellmap', *ground_distance.engine_arguments()]
    played = 0
    while True:
        name = random.choice(RANKED_MAPS) if args.map == 'random' else args.map
        config.write_text(json.dumps(dict(role='join' if args.join else 'host', local_ip=args.address,
                                          host_ip=args.join or args.address, name=args.name, army=args.army,
                                          map=map_path(name, profile))), encoding='utf-8')
        if not args.join:
            print(f'\nLoading the model. Map: {name}. Then Multiplayer > Network > Direct Connect > {args.address}', flush=True)
        process = subprocess.Popen(command, cwd=engine.parent, env=environment, stdout=subprocess.PIPE, text=True,
                                   errors='replace', creationflags=subprocess.CREATE_NO_WINDOW)
        disable_power_throttling(int(process._handle))
        try:
            for line in process.stdout:
                if line.startswith(('LAN ', 'ERROR')):
                    print(line.strip().removeprefix('LAN '), flush=True)
            code = process.wait()
        finally:
            if process.poll() is None:
                process.kill()
        for replay in (profile/'Replays').glob('00000000*.rep'):
            kept = folder/'replays'
            kept.mkdir(exist_ok=True)
            os.replace(replay, kept/f'game-{len(list(kept.glob("*.rep")))+1:03d}.rep')
        if code:
            raise SystemExit(f'Stopped with code {code}; the model\'s log: {profile/"neural-ai.log"}')
        played += 1
        if args.games and played >= args.games:
            return


if __name__ == '__main__':
    main()
