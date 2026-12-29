"""Check Studio patches against a frozen tree in a private Git index."""

import contextlib
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tempfile

from studio import ledger

_METAL = 'runtime/portable/gfx/gfx_metal.m'
_PROGRAM = re.compile(r'^static const char (WORLD|CHARS)_MSL\[\] =', re.M)
_CONSTANT = re.compile(r'(\w+)\s*\[\[\s*function_constant\(\s*(\d+)\s*\)')
_SETTER = re.compile(r'setConstantValue:[^;]*?atIndex:\s*(\d+)\s*\]')


def _git(*args, env=None, data=None):
    result = subprocess.run(['git', *args], cwd=ledger.ROOT, env=env,
                            input=data, capture_output=True, check=False)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors='replace').strip())
    return result.stdout


def freeze(plan):
    """Pin the source inputs so resumed waves cannot drift to a new HEAD."""
    plan['commit'] = _git('rev-parse', 'HEAD').decode().strip()
    if plan.get('patch'):
        patch = (ledger.ROOT / plan['patch']).read_bytes()
        plan['sha256'] = hashlib.sha256(patch).hexdigest()


def _bindings(env):
    source = _git('show', ':' + _METAL, env=env).decode()
    parts = _PROGRAM.split(source)
    if parts[1::2] != ['WORLD', 'CHARS']:
        raise ValueError('Cannot locate the world and character Metal shaders')
    bindings = {}
    for name, body in zip(parts[1::2], parts[2::2]):
        shader, end, host = body.partition('";')
        if not end:
            raise ValueError(f'Cannot locate the end of {name}_MSL')
        prefix = f'metal/{name.lower()}/constant/'
        setters = _SETTER.findall(host.split('constantValues:fc', 1)[0])
        symbols = set()
        for symbol, slot in _CONSTANT.findall(shader):
            resource = prefix + str(int(slot))
            if resource in bindings or symbol in symbols:
                raise ValueError(f'Duplicate {resource} for {symbol}')
            symbols.add(symbol)
            bindings[resource] = (symbol, setters.count(slot))
        for slot in setters:
            if prefix + slot not in bindings:
                raise ValueError(f'Undeclared host setter {prefix}{slot}')
    return bindings


@contextlib.contextmanager
def _index(plan):
    # Keep blobs written by git apply out of the checkout's object store.
    objects = _git('rev-parse', '--git-path', 'objects').decode().strip()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / 'objects').mkdir()
        env = dict(os.environ, GIT_INDEX_FILE=str(root / 'index'),
                   GIT_OBJECT_DIRECTORY=str(root / 'objects'),
                   GIT_ALTERNATE_OBJECT_DIRECTORIES=str(ledger.ROOT / objects))
        _git('read-tree', plan['commit'], env=env)
        if plan.get('patch'):
            patch = (ledger.ROOT / plan['patch']).read_bytes()
            if hashlib.sha256(patch).hexdigest() != plan['sha256']:
                raise ValueError('Baseline patch changed')
            _git('apply', '--cached', '-', data=patch, env=env)
        yield env


def occupied(plan):
    with _index(plan) as env:
        return set(_bindings(env))


def _check_constants(before, after, scope):
    for resource, binding in before.items():
        if after.get(resource) != binding:
            raise ValueError(f'Changed existing binding {resource}')
    for resource in after.keys() - before.keys():
        if resource not in scope.split(','):
            raise ValueError(f'Unreserved {resource}. Assigned {scope}')
        if after[resource][1] != 1:
            raise ValueError(f'Expected one host setter for {resource}')


def patches(plan, jobs):
    """Test each delta on its own before checking the requested merge order."""
    hashes = {}
    with _index(plan) as env:
        baseline = _bindings(env)
        original = Path(env['GIT_INDEX_FILE']).read_bytes()
        for key, path, scope in jobs:
            patch = path.read_bytes()
            index = env['GIT_INDEX_FILE'] + '.one'
            individual = dict(env, GIT_INDEX_FILE=index)
            Path(individual['GIT_INDEX_FILE']).write_bytes(original)
            try:
                _git('apply', '--cached', '-', env=individual, data=patch)
                _check_constants(baseline, _bindings(individual), scope)
                _git('apply', '--cached', '-', env=env, data=patch)
            except ValueError as exc:
                prior = ', '.join(hashes) or 'baseline'
                raise ValueError(f'{key} after {prior} ({exc})') from exc
            hashes[key] = hashlib.sha256(patch).hexdigest()
        _check_constants(baseline, _bindings(env),
                         ','.join(scope for _, _, scope in jobs))
    return hashes
