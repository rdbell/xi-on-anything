"""Prepare a clean, isolated Studio checkout from a verified baseline."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lint  # pylint: disable=wrong-import-position


def _git(root, *args, data=None):
    result = subprocess.run(['git', *args], cwd=root, input=data,
                            capture_output=True, check=False)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors='replace').strip())
    return result.stdout.rstrip(b'\n')


def _changed(root):
    status = _git(root, 'status', '--porcelain', '-z',
                  '--untracked-files=normal')
    for entry in status.rstrip(b'\0').split(b'\0'):
        if not entry:
            continue
        # Git may normalize a fresh CRLF checkout against a CRLF blob.
        # Only excuse byte-identical, non-executable LuaJIT batch files.
        if not (entry.startswith(b' M third_party/luajit/src/') and
                entry.endswith(b'.bat')):
            return True
        name = os.fsdecode(entry[3:])
        file = root / name
        if (file.is_symlink() or not file.is_file() or
                file.stat().st_mode & 0o111):
            return True
        raw = _git(root, 'hash-object', '--no-filters', '--', name)
        index = _git(root, 'ls-files', '--stage', '-z', '--', name)
        if index != b'100644 ' + raw + b' 0\t' + entry[3:] + b'\0':
            return True
    return False


def check_tools():
    """Check the coordinator's existing environment without installing."""
    import numpy  # pylint: disable=import-outside-toplevel,unused-import
    from PIL import Image  # pylint: disable=import-outside-toplevel,unused-import
    for name, digest in lint.CHECKPATCH_FILES.items():
        file = Path(lint.CHECKPATCH_DIR) / name
        if not file.is_file() or lint.sha256_of(file) != digest:
            raise ValueError(f'Check the pinned lint tools at {file}')
    for name in ('clang-format', 'pylint'):
        path = Path(lint.VENV_DIR) / 'bin' / name
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError(f'Missing pinned tool at {path}')
    for line in Path(lint.REQUIREMENTS).read_text('utf-8').splitlines():
        name, version = line.split('==')
        metadata = name.replace('-', '_') + '-' + version + '.dist-info'
        if not any(Path(lint.VENV_DIR).glob('lib/*/site-packages/' + metadata)):
            raise ValueError(f'Missing pinned dependency {line}')


def _tools(root):
    # Copy the small launchers. Their shebangs use the pinned interpreter.
    # A shared writable build directory could let one job affect another.
    source = Path(lint.TOOLS_DIR)
    target = root / 'build/lint'
    if target.parent.is_symlink() or target.is_symlink():
        raise ValueError('Use private build and lint directories')
    target.parent.mkdir(exist_ok=True)
    paths = [Path('venv/bin') / name for name in ('clang-format', 'pylint')]
    paths.extend(Path(lint.CHECKPATCH_DIR).relative_to(source) / name
                 for name in lint.CHECKPATCH_FILES)
    if target.exists():
        if any(not (target / p).is_file() or
               (p.parts[0] == 'venv' and not os.access(target / p, os.X_OK)) or
               (target / p).read_bytes() != (source / p).read_bytes()
               for p in paths):
            raise ValueError(f'Preserving different lint tools at {target}')
        return
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        folder = Path(tmp) / 'lint'
        for path in paths:
            (folder / path.parent).mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / path, folder / path)
        folder.rename(target)


def prepare(root, commit, patch=None, sha256=None):
    """Stage once. Never clean, reset or apply over existing changes."""
    shared = Path(lint.ROOT).resolve()
    root = root.resolve()
    if root == shared or Path(_git(root, 'rev-parse', '--show-toplevel')
                              .decode()).resolve() != root:
        raise ValueError('Run at the root of the isolated checkout')
    if _git(root, 'rev-parse', 'HEAD').decode() != commit:
        raise ValueError('Unexpected checkout commit')
    for name in ('tools/lint.py', 'tools/lint_requirements.txt'):
        if (root / name).read_bytes() != (shared / name).read_bytes():
            raise ValueError(f'Mismatched tool inputs at {name}')
    check_tools()
    data = patch.read_bytes() if patch else None
    if data is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError('Baseline patch changed')
    if _changed(root):
        if not data:
            raise ValueError('Preserving existing changes')
        # A retry may come after the worker started its own unstaged edits.
        _git(root, 'apply', '--cached', '--reverse', '--check', '-', data=data)
        _tools(root)
        return 'Baseline already staged. Preserved existing edits.'
    if data:
        _git(root, 'apply', '--check', '--index', '-', data=data)
    _tools(root)
    if data:
        _git(root, 'apply', '--index', '-', data=data)
    return 'Verified checkout and prepared pinned tools.'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('commit')
    parser.add_argument('--patch', type=Path)
    parser.add_argument('--sha256')
    args = parser.parse_args()
    try:
        print(prepare(Path.cwd(), args.commit, args.patch, args.sha256))
    except (ImportError, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
