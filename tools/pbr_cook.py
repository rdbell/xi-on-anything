"""Builds and runs the native offline FFXI PBR baseline cooker.

Compiles tools/pbr/pbr_cook.c into build/pbr_cook whenever the binary is
missing or older than its sources, then forwards all command-line flags.

    python3 tools/pbr_cook.py --game /path/to/FFXI --zones 235,236 --out pack
    python3 tools/pbr_cook.py --game /path/to/FFXI --all-zones --dry-run
"""

import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PBR_DIR = os.path.join(ROOT, 'tools', 'pbr')
BUILD_DIR = os.path.join(ROOT, 'build')
SRC_FILE = os.path.join(PBR_DIR, 'pbr_cook.c')
DEP_FILES = (
    SRC_FILE,
    os.path.join(PBR_DIR, 'pbr_dat.h'),
    os.path.join(PBR_DIR, 'pbr_classify.h'),
    os.path.join(PBR_DIR, 'pbr_synth.h'),
    os.path.join(ROOT, 'third_party', 'stb', 'stb_image.h'),
)


def binary_path():
    """Returns the platform path for the compiled cooker binary."""
    name = 'pbr_cook.exe' if os.name == 'nt' else 'pbr_cook'
    return os.path.join(BUILD_DIR, name)


def needs_build(dst):
    """Returns True when dst does not exist or any source file is newer."""
    if not os.path.isfile(dst):
        return True
    dst_mtime = os.path.getmtime(dst)
    return any(os.path.getmtime(src) > dst_mtime for src in DEP_FILES)


def find_compiler():
    """Finds a usable C11 compiler on PATH or via CC."""
    candidates = []
    env_cc = os.environ.get('CC')
    if env_cc:
        candidates.append(env_cc)
    if os.name == 'nt':
        candidates.extend(['clang', 'gcc', 'cl'])
    else:
        candidates.extend(['clang', 'gcc', 'cc'])
    for name in candidates:
        path = shutil.which(name)
        if path:
            return path
    return None


def build_cooker(dst):
    """Compiles tools/pbr/pbr_cook.c into dst."""
    cc = find_compiler()
    if not cc:
        sys.stderr.write('pbr_cook.py: no C compiler found (set CC)\n')
        return False
    os.makedirs(BUILD_DIR, exist_ok=True)
    base = os.path.basename(cc).lower()
    if base in ('cl', 'cl.exe'):
        cmd = [cc, '/nologo', '/O2', '/W3', '/Fe:' + dst, SRC_FILE]
    else:
        cmd = [cc, '-O2', '-std=c11', '-Wall', '-Wextra', SRC_FILE, '-o', dst]
        if os.name != 'nt':
            cmd.extend(['-pthread', '-lm'])
    sys.stderr.write('pbr_cook.py: building ' + os.path.relpath(dst, ROOT)
                     + '\n')
    res = subprocess.run(cmd, cwd=ROOT, check=False)
    return res.returncode == 0


def main(argv):
    """Builds the cooker if stale and executes it with argv."""
    dst = binary_path()
    if needs_build(dst) and not build_cooker(dst):
        return 1
    res = subprocess.run([dst, *argv], check=False)
    return res.returncode


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
