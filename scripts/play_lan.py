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
import base64
import json
import os
import random
import signal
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
from replay_converter import ProcessFamily

FOLDER = headed.CACHE/'lan'
# Above the usual home addresses: the official game takes the lowest one it finds for itself.
SECOND_ADDRESS = '192.168.250.2'


def reaches(source, target):
    """Whether two of this PC's addresses pass datagrams to each other."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as a, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as b:
        try:
            a.bind((source, 0))
            b.bind((target, 0))
            b.settimeout(0.5)
            a.sendto(b'?', b.getsockname())
            return b.recvfrom(8)[1][0] == source
        except OSError:
            return False


def network_address():
    """The address this PC uses on its network, which the official game takes too. Nothing is sent."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect(('192.0.2.1', 9))
        return probe.getsockname()[0]


# On the network connection itself: Windows passes nothing between that and the loopback interface. The coexistence setting
# comes first, since a fixed address would otherwise end DHCP there. Both last until a restart; undone if the PC's own
# address does not survive.
ADD_ADDRESS = """
$own = '%s'; $second = '%s'
$i = (Get-NetIPAddress -AddressFamily IPv4 -IPAddress $own).InterfaceIndex
if (-not $i) { exit 1 }
netsh interface ipv4 delete address 'Loopback Pseudo-Interface 1' $second store=active
if ((Get-NetIPInterface -InterfaceIndex $i -AddressFamily IPv4).Dhcp -eq 'Enabled') {
  netsh interface ipv4 set interface $i dhcpstaticipcoexistence=enabled store=active
  if ($LASTEXITCODE) { exit 2 }
}
netsh interface ipv4 add address $i $second 255.255.255.255 store=active skipassource=true
Start-Sleep 4
if (-not (Get-NetIPAddress -AddressFamily IPv4 -IPAddress $own -ErrorAction SilentlyContinue)) {
  netsh interface ipv4 delete address $i $second store=active
  ipconfig /renew
  exit 3
}
"""


def second_address():
    own = network_address()
    if reaches(own, SECOND_ADDRESS) and reaches(SECOND_ADDRESS, own):
        return SECOND_ADDRESS
    print(f'This PC needs a second address ({SECOND_ADDRESS}, until it restarts). Windows will ask for permission.', flush=True)
    script = base64.b64encode((ADD_ADDRESS % (own, SECOND_ADDRESS)).encode('utf-16-le')).decode()
    subprocess.run(['powershell', '-NoProfile', '-Command', 'Start-Process powershell -Verb RunAs -Wait -WindowStyle Hidden '
                    f"-ArgumentList '-NoProfile -EncodedCommand {script}'"], check=False)
    for _ in range(20):
        if reaches(own, SECOND_ADDRESS) and reaches(SECOND_ADDRESS, own):
            print(f'Added; {own} and {SECOND_ADDRESS} reach each other.', flush=True)
            return SECOND_ADDRESS
        time.sleep(0.5)
    raise SystemExit(f'{own} and {SECOND_ADDRESS} do not reach each other, so the two games cannot meet on one PC.')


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
    # Ctrl+C ends this at once: Python's own handler would wait for the hidden game's next line. ProcessFamily ends the game.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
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
        family = ProcessFamily(process.pid)  # closing this window ends the hidden game and its model
        try:
            for line in process.stdout:
                if line.startswith(('LAN ', 'ERROR')):
                    print(line.strip().removeprefix('LAN '), flush=True)
            code = process.wait()
        finally:
            if process.poll() is None:
                process.kill()
            family.close()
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
