"""Save local Metal scene inputs from the offline replay client."""

import argparse
import os
from pathlib import Path
import shlex
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/replay'))
import replay  # pylint: disable=wrong-import-position

SNAPSHOT_TIMEOUT = 30

VIEWS = {
    'jugner': (104, '-77.333,-8.03,-282.667,3', '11:56'),
    'bastok': (235, '-109,-4.02,-99,3', '17:06'),
    'yuhtunga': (123, '10.667,-6.497,122.667,229', '11:56'),
}

MARKETS = {
    'market': VIEWS['bastok'],
    'street': (235, '-346,-10.02,-161,227', '17:06'),
    'quay': (235, '-117,-4.02,-121,35', '11:56'),
    'portico': (235, '-97.4,-4.02,-94.4,198', '08:56'),
    'night': (235, '-334.7,-10.02,-160.2,16', '20:56'),
}

VALKURM = {
    'gate': (103, '71,-0.03,-41,70', '15:56'),
    'wreck': (103, '253,1.098,-130,92', '11:56'),
    'ridge': (103, '-189,2.447,-100,139', '17:05'),
    'shallows': (103, '-747,-4.715,161,105', '11:56'),
    'hull': (103, '240,2.87,-145,87', '14:30'),
    'stockade': (103, '125,-8.03,82,219', '16:18'),
}

PALMS = {
    'fronds': (103, '58,0,-38,12', '11:30'),
    'grove': (103, '71,-0.03,-41,11', '14:56'),
    'bark': (103, '83,0,-43,14', '10:56'),
    'flowers': (103, '70,0,-36,191', '12:56'),
    'lagoon': (103, '-757,-4.2,157,108', '12:56'),
    'night': (103, '71,-0.03,-41,11', '21:56'),
    'dynamis': (39, '334.05,-8.085,147.06,128', '11:56'),
}


def route(views, weather):
    scenes = ROOT / 'tools/replay/scenes'
    lines = [shlex.join([str(scenes / 'home-1.jsonl'), '--home'])]
    for name, (zone, at, hour) in views.items():
        lines.append(shlex.join([
            str(scenes / 'lighting-2.jsonl'), '--label', name, '--zone',
            str(zone), '--at=' + at, '--hour', hour, '--weather', weather,
            '--length', '25']))
    return '\n'.join(lines) + '\n'


def capture(ctl, folder, name, zone):
    request = folder / 'request'
    result = folder / 'frame.xiscene'
    target = folder / (name + '.xiscene')
    for path in (request, result, target):
        if path.exists():
            raise FileExistsError(f'Cannot capture {name} while {path} exists')
    if ctl('state')['zone']['id'] != zone:
        raise RuntimeError('Wrong zone for ' + name)
    ctl('chat_send', line='/names off')
    ctl('wait', frames=30)
    for key in ('scrolllock', 'numpad5'):
        ctl('keys', keys=[key], hold_ms=480)
        ctl('wait', frames=45)
    ctl('wait', frames=180)
    # The client removes the request before publishing the frame atomically.
    request.touch(exist_ok=False)
    deadline = time.monotonic() + SNAPSHOT_TIMEOUT
    while not result.exists():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            state = 'pending' if request.exists() else 'accepted'
            log = folder / 'client.log'
            raise RuntimeError(
                f'No snapshot for {name} after {SNAPSHOT_TIMEOUT}s. '
                f'Request {state}. Check {log} and use '
                'studio-client at native resolution.')
        time.sleep(min(.05, remaining))
    if request.exists():
        raise RuntimeError(f'{result} appeared before the request for {name} '
                           'was accepted')
    result.rename(target)
    for key in ('numpad5', 'scrolllock'):
        ctl('keys', keys=[key], hold_ms=480)
        ctl('wait', frames=32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--client', default=str(ROOT / 'build/studio-client'))
    parser.add_argument('--game', default=os.environ.get('FFXI_GAME'))
    parser.add_argument('--huffman', default=os.environ.get('FFXI_HUFFMAN'))
    parser.add_argument('--template', type=Path)
    parser.add_argument('--control-port', type=int, default=55300)
    presets = parser.add_mutually_exclusive_group()
    presets.add_argument('--view', choices=VIEWS, action='append')
    presets.add_argument('--markets', dest='preset', action='store_const',
                         const=MARKETS,
                         help='Capture five Bastok Markets reference views')
    presets.add_argument('--valkurm', dest='preset', action='store_const',
                         const=VALKURM,
                         help='Capture six Valkurm Dunes reference views')
    presets.add_argument('--palms', dest='preset', action='store_const',
                         const=PALMS,
                         help='Capture the grove and a shared palm in Dynamis')
    parser.add_argument('--zone', type=int)
    parser.add_argument('--at', help='Player x,y,z,heading')
    parser.add_argument('--hour', default='11:56')
    parser.add_argument('--weather', default='sunshine')
    argv = sys.argv[1:]
    end = argv.index('--') if '--' in argv else len(argv)
    args = parser.parse_args(argv[:end])
    if not args.game or not args.huffman:
        parser.error('Give --game and --huffman')
    if args.zone is not None or args.at is not None:
        if args.view or args.preset or not args.at or not args.zone:
            parser.error('Use --zone and --at together without a preset')
        views = {'custom': (args.zone, args.at, args.hour)}
    elif args.preset:
        views = args.preset
        if views is PALMS:
            os.environ['FFXI_STUDIO_PLANTS'] = '1'
    else:
        views = {k: VIEWS[k] for k in args.view or VIEWS}
    out = args.out = args.out.resolve()
    if args.template and args.template.resolve() in out.parents:
        parser.error('Choose an output outside the template')
    out.mkdir(parents=True)
    args.suite = str(out / 'suite.txt')
    Path(args.suite).write_text(route(views, args.weather), encoding='utf-8')
    args.data_dir = str(out / 'data')
    if args.template:
        shutil.copytree(args.template, args.data_dir,
                        ignore=shutil.ignore_patterns('frametrace-*'))
    (out / 'user').mkdir()
    args.client_args = argv[end + 1:] + ['--user-dir', str(out / 'user')]
    args.auth_port, args.data_port, args.view_port, args.zone_port = range(
        args.control_port + 1, args.control_port + 5)
    os.environ.setdefault('FFXI_FX_FILE',
                          str(ROOT / 'tools/studio/effects.txt'))
    os.environ.setdefault('FFXI_FX', '0')
    os.environ.update(FFXI_STUDIO_DIR=str(out), FFXI_SKY_EASE='0',
                      FFXI_PBR_SYNC='1', FFXI_SCENE_PIPE_SYNC='1',
                      FFXI_FX_SCENE='2', FFXI_FX_UPSCALE='0')

    def event(ctl, message, unused_out):
        parts = message.split('|')
        if len(parts) == 4 and parts[0] == 'mark' and parts[3] == 'noon':
            name = parts[2]
            capture(ctl, out, name, views[name][0])

    replay.session(args, 'all', on_event=event)
    for name in views:
        if not (out / (name + '.xiscene')).exists():
            raise RuntimeError('Missing view ' + name)


if __name__ == '__main__':
    main()
