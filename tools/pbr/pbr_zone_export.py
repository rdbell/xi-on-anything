"""Offline FFXI zone .DAT (MZB/MMB) to 1:1 glTF 2.0 (.glb) exporter.

Parses FFXI 0x1c (MZB object placements + collision walkmesh), 0x2e (MMB zone
submeshes), and 0x20 (DXT textures) directly from local .DAT files, computes
the static world mesh_hash used by host/scene.c and tex_hash used by
gfx_pbr_hash_tex(), and exports 1:1 Blender-ready .glb files plus Layer 3
zones/<zone_id>/zone.json manifests.

Standalone exports include the rest pose of morphing meshes. The game
draws these itself, so exports with a manifest leave them out.

    python3 tools/pbr/pbr_zone_export.py list --game "$GAME" --zone 235
    python3 tools/pbr/pbr_zone_export.py export --game "$GAME" --zone 235 \\
        --names 01_brige,arch_c,arch_c_s --with-collision \\
        --out work/bastok_bridge.glb --manifest pack/zones/235/zone.json
"""

import argparse
import json
import math
import os
import struct
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import pbr_model_export as mdl  # pylint: disable=wrong-import-position

GFX_TRIANGLELIST = 4
GFX_TRIANGLESTRIP = 5

_MMB_STATIC = struct.Struct('<6fI2f')
_MMB_MORPH = struct.Struct('<3f12x3fI2f')

KEY_TABLE = bytes((
    0xe2, 0xe5, 0x06, 0xa9, 0xed, 0x26, 0xf4, 0x42,
    0x15, 0xf4, 0x81, 0x7f, 0xde, 0x9a, 0xde, 0xd0,
    0x1a, 0x98, 0x20, 0x91, 0x39, 0x49, 0x48, 0xa4,
    0x0a, 0x9f, 0x40, 0x69, 0xec, 0xbd, 0x81, 0x81,
    0x8d, 0xad, 0x10, 0xb8, 0xc1, 0x88, 0x15, 0x05,
    0x11, 0xb1, 0xaa, 0xf0, 0x0f, 0x1e, 0x34, 0xe6,
    0x81, 0xaa, 0xcd, 0xac, 0x02, 0x84, 0x33, 0x0a,
    0x19, 0x38, 0x9e, 0xe6, 0x73, 0x4a, 0x11, 0x5d,
    0xbf, 0x85, 0x77, 0x08, 0xcd, 0xd9, 0x96, 0x0d,
    0x79, 0x78, 0xcc, 0x35, 0x06, 0x8e, 0xf9, 0xfe,
    0x66, 0xb9, 0x21, 0x03, 0x20, 0x29, 0x1e, 0x27,
    0xca, 0x86, 0x82, 0xe6, 0x45, 0x07, 0xdd, 0xa9,
    0xb6, 0xd5, 0xa2, 0x03, 0xec, 0xad, 0x62, 0x45,
    0x2d, 0xce, 0x79, 0xbd, 0x8f, 0x2d, 0x10, 0x18,
    0xe6, 0x0a, 0x6f, 0xaa, 0x6f, 0x46, 0x84, 0x32,
    0x9f, 0x29, 0x2c, 0xc2, 0xf0, 0xeb, 0x18, 0x6f,
    0xf2, 0x3a, 0xdc, 0xea, 0x7b, 0x0c, 0x81, 0x2d,
    0xcc, 0xeb, 0xa1, 0x51, 0x77, 0x2c, 0xfb, 0x49,
    0xe8, 0x90, 0xf7, 0x90, 0xce, 0x5c, 0x01, 0xf3,
    0x5c, 0xf4, 0x41, 0xab, 0x04, 0xe7, 0x16, 0xcc,
    0x3a, 0x05, 0x54, 0x55, 0xdc, 0xed, 0xa4, 0xd6,
    0xbf, 0x3f, 0x9e, 0x08, 0x93, 0xb5, 0x63, 0x38,
    0x90, 0xf7, 0x5a, 0xf0, 0xa2, 0x5f, 0x56, 0xc8,
    0x08, 0x70, 0xcb, 0x24, 0x16, 0xdd, 0xd2, 0x74,
    0x95, 0x3a, 0x1a, 0x2a, 0x74, 0xc4, 0x9d, 0xeb,
    0xaf, 0x69, 0xaa, 0x51, 0x39, 0x65, 0x94, 0xa2,
    0x4b, 0x1f, 0x1a, 0x60, 0x52, 0x39, 0xe8, 0x23,
    0xee, 0x58, 0x39, 0x06, 0x3d, 0x22, 0x6a, 0x2d,
    0xd2, 0x91, 0x25, 0xa5, 0x2e, 0x71, 0x62, 0xa5,
    0x0b, 0xc1, 0xe5, 0x6e, 0x43, 0x49, 0x7c, 0x58,
    0x46, 0x19, 0x9f, 0x45, 0x49, 0xc6, 0x40, 0x09,
    0xa2, 0x99, 0x5b, 0x7b, 0x98, 0x7f, 0xa0, 0xd0,
))

KEY_TABLE2 = bytes((
    0xb8, 0xc5, 0xf7, 0x84, 0xe4, 0x5a, 0x23, 0x7b,
    0xc8, 0x90, 0x1d, 0xf6, 0x5d, 0x09, 0x51, 0xc1,
    0xe9, 0xff, 0x89, 0x59, 0x64, 0x4f, 0x1f, 0x22,
    0x73, 0x33, 0x49, 0x02, 0x03, 0x44, 0xb8, 0x55,
    0x5a, 0x6b, 0xa9, 0x62, 0x7e, 0xf0, 0xa3, 0x35,
    0x6c, 0x54, 0x7c, 0x3e, 0x88, 0x16, 0x65, 0xe3,
    0x33, 0x42, 0x62, 0x0f, 0x5a, 0x80, 0x85, 0x28,
    0xd4, 0x60, 0x87, 0x08, 0x70, 0xb4, 0x20, 0x39,
    0x8c, 0x5b, 0x6e, 0x10, 0x3c, 0x02, 0x47, 0xbd,
    0xe4, 0x60, 0x0c, 0x65, 0x41, 0xac, 0xd8, 0x18,
    0x59, 0x82, 0x3e, 0x47, 0x02, 0xab, 0x28, 0x4b,
    0x27, 0x12, 0x06, 0xf0, 0x44, 0x82, 0xf5, 0x64,
    0xb4, 0x28, 0x2d, 0x37, 0x5e, 0x91, 0x24, 0x4c,
    0x95, 0x51, 0x08, 0x2f, 0x58, 0x6c, 0xe6, 0x71,
    0x88, 0x0b, 0x35, 0x48, 0x24, 0x02, 0x3e, 0x46,
    0xb7, 0x75, 0x3e, 0x49, 0xb9, 0x7e, 0x82, 0x9c,
    0x86, 0xd3, 0x0c, 0xfa, 0x80, 0x47, 0xa1, 0x52,
    0x80, 0xc6, 0x20, 0x02, 0x5a, 0xad, 0xd4, 0x82,
    0x90, 0x1e, 0x5c, 0x29, 0x8a, 0x14, 0xce, 0xf7,
    0x82, 0x50, 0x62, 0x0f, 0x80, 0x10, 0x0a, 0x58,
    0xf9, 0x73, 0x36, 0x6a, 0x31, 0x12, 0x4c, 0xa1,
    0x5a, 0x1f, 0x14, 0x8c, 0x4a, 0x60, 0x43, 0x52,
    0x32, 0x82, 0xd4, 0x92, 0x54, 0x27, 0x40, 0x01,
    0x5e, 0x36, 0x30, 0x5b, 0x7e, 0x80, 0x92, 0x3c,
    0xb6, 0x6c, 0x87, 0x92, 0x60, 0x99, 0xa5, 0x70,
    0x4c, 0x46, 0x89, 0xba, 0x42, 0x72, 0xe6, 0x49,
    0x8e, 0x7e, 0x46, 0x9a, 0xb2, 0xe8, 0x34, 0x55,
    0xa5, 0x8c, 0x77, 0x81, 0x47, 0xa8, 0x4e, 0xb4,
    0xce, 0xf4, 0x41, 0x02, 0x3a, 0x27, 0xb4, 0x62,
    0x49, 0xd5, 0x92, 0xa0, 0x2d, 0x92, 0x48, 0x59,
    0x58, 0x6d, 0x48, 0xa9, 0x71, 0x64, 0x3e, 0x6a,
    0x87, 0x90, 0xe4, 0x99, 0xa2, 0xa3, 0x57, 0x42,
))


def zone_fid(zone_id):
    """Maps an FFXI zone ID (1..299) to its VTABLE/FTABLE file ID."""
    if 1 <= zone_id <= 255:
        return 100 + zone_id
    if 256 <= zone_id <= 299:
        return 83891 + (zone_id - 256)
    return 0


def resolve_zone_dat(game_dir, zone_id):
    """Resolves a zone ID to its local .DAT path via VTABLE/FTABLE."""
    fid = zone_fid(zone_id)
    if not fid or not game_dir:
        return None
    for rom in range(1, 10):
        if rom == 1:
            vp = os.path.join(game_dir, 'VTABLE.DAT')
            fp = os.path.join(game_dir, 'FTABLE.DAT')
        else:
            vp = os.path.join(game_dir, f'ROM{rom}', f'VTABLE{rom}.DAT')
            fp = os.path.join(game_dir, f'ROM{rom}', f'FTABLE{rom}.DAT')
        if not (os.path.isfile(vp) and os.path.isfile(fp)):
            continue
        with open(vp, 'rb') as f:
            vt = f.read()
        if fid >= len(vt) or vt[fid] == 0:
            continue
        with open(fp, 'rb') as f:
            ft = f.read()
        if fid * 2 + 2 > len(ft):
            continue
        val = struct.unpack_from('<H', ft, fid * 2)[0]
        folder, file_no = val >> 7, val & 127
        sub = 'ROM' if rom == 1 else f'ROM{rom}'
        for ext in ('.DAT', '.dat'):
            cand = os.path.join(game_dir, sub, str(folder), f'{file_no}{ext}')
            if os.path.isfile(cand):
                return cand
    return None


def decrypt_mzb(data):
    """Decrypts an FFXI 0x1c MZB chunk payload."""
    b = bytearray(data)
    if len(b) < 32 or b[3] < 0x1b:
        return bytes(b)
    key = KEY_TABLE[b[7] ^ 0xff]
    kc = 0
    pos = 8
    n = len(b)
    while pos < n:
        xl = ((key >> 4) & 7) + 16
        if (key & 1) and (pos + xl < n):
            for i in range(xl):
                b[pos + i] ^= 0xff
        kc += 1
        key = (key + kc) & 0xff
        pos += xl
    return bytes(b)


def decrypt_mmb(data):
    """Decrypts an FFXI 0x2e MMB chunk payload (Pass 1 + optional Pass 2)."""
    b = bytearray(data)
    if len(b) < 16 or b[3] < 5:
        return bytes(b)
    sz = min(len(b), struct.unpack_from('<I', b, 0)[0] & 0xffffff)
    key = KEY_TABLE[b[5] ^ 0xf0]
    kc = 0
    for pos in range(8, sz):
        a = key & 0xff
        kc += 1
        key = (key + kc) & 0xffffffff
        x = (((a << 8) | a) >> (key & 7)) & 0xff
        kc += 1
        key = (key + kc) & 0xffffffff
        b[pos] ^= x
    if b[6] == 0xff and b[7] == 0xff:
        half = ((sz - 8) & ~0xf) // 2
        kk = b[5] ^ 0xf0
        k2 = KEY_TABLE2[kk & 0xff]
        for edx in range(0, half, 8):
            sw = k2 & 1
            kk = (kk + 9) & 0xffffffff
            k2 = (k2 + kk) & 0xffffffff
            if sw:
                p0 = 8 + edx
                p1 = 8 + edx + half
                b[p0:p0 + 8], b[p1:p1 + 8] = b[p1:p1 + 8], b[p0:p0 + 8]
    return bytes(b)


def row_mul(a, b):
    """Multiplies two 4x4 D3D row-major matrices (row-vector convention)."""
    return [
        sum(a[r * 4 + k] * b[k * 4 + c] for k in range(4))
        for r in range(4) for c in range(4)
    ]


def row_xform_pt(m, p):
    """Transforms a 3D point by a D3D row-major 4x4 matrix."""
    return (
        p[0] * m[0] + p[1] * m[4] + p[2] * m[8] + m[12],
        p[0] * m[1] + p[1] * m[5] + p[2] * m[9] + m[13],
        p[0] * m[2] + p[1] * m[6] + p[2] * m[10] + m[14],
    )


def row_xform_nrm(m, n):
    """Transforms a normal by the upper-left 3x3 of a D3D row-major matrix."""
    return mdl.norm3((
        n[0] * m[0] + n[1] * m[4] + n[2] * m[8],
        n[0] * m[1] + n[1] * m[5] + n[2] * m[9],
        n[0] * m[2] + n[1] * m[6] + n[2] * m[10],
    ))


def mat3_det(m):
    """Computes the determinant of the upper-left 3x3 of a 4x4 matrix."""
    return (
        m[0] * (m[5] * m[10] - m[6] * m[9]) -
        m[1] * (m[4] * m[10] - m[6] * m[8]) +
        m[2] * (m[4] * m[9] - m[5] * m[8])
    )


def make_trs_row(tx, ty, tz, rx, ry, rz, sx, sy, sz):
    """Builds a D3D row-major world matrix matching MZB S*Rx*Ry*Rz*T."""
    cx, sx_ = math.cos(rx), math.sin(rx)
    cy, sy_ = math.cos(ry), math.sin(ry)
    cz, sz_ = math.cos(rz), math.sin(rz)
    s_m = [sx, 0, 0, 0, 0, sy, 0, 0, 0, 0, sz, 0, 0, 0, 0, 1]
    rx_m = [1, 0, 0, 0, 0, cx, sx_, 0, 0, -sx_, cx, 0, 0, 0, 0, 1]
    ry_m = [cy, 0, -sy_, 0, 0, 1, 0, 0, sy_, 0, cy, 0, 0, 0, 0, 1]
    rz_m = [cz, sz_, 0, 0, -sz_, cz, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    t_m = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, tx, ty, tz, 1]
    return row_mul(row_mul(row_mul(row_mul(s_m, rx_m), ry_m), rz_m), t_m)


def parse_mzb(mzb):
    """Parses MZB object placements and collision walkmesh triangles."""
    if len(mzb) < 32:
        return [], []
    hdr = struct.unpack_from('<8I', mzb, 0)
    nobj = hdr[1] & 0xffffff
    col_off = hdr[2]
    use_precomp = False
    pre_off = 0
    if 0 < col_off <= len(mzb) - 32:
        chdr = struct.unpack_from('<8I', mzb, col_off)
        if chdr[6] == nobj and chdr[5] + nobj * 192 <= len(mzb):
            use_precomp = True
            pre_off = chdr[5]
    objs = []
    for i in range(nobj):
        o = 32 + i * 100
        if o + 100 > len(mzb):
            break
        raw_nm = bytes(x ^ 0x55 for x in mzb[o:o + 16])
        nm = raw_nm.decode('latin1', 'replace').rstrip('\x00 ')
        tx, ty, tz, rx, ry, rz, sx, sy, sz = struct.unpack_from(
            '<9f', mzb, o + 16)
        if use_precomp:
            mat = list(struct.unpack_from('<16f', mzb, pre_off + i * 192))
        else:
            mat = make_trs_row(tx, ty, tz, rx, ry, rz, sx, sy, sz)
        # The leading underscore marks cutouts in client draws.
        mode = 1 if nm.startswith('_') else 0
        objs.append({
            'index': i,
            'name': nm,
            'pos': (tx, ty, tz),
            'mode': mode,
            'rot': (rx, ry, rz),
            'scale': (sx, sy, sz),
            'world': mat,
        })
    col_tris = parse_mzb_collision(mzb, col_off)
    return objs, col_tris


def parse_mzb_collision(mzb, col_off):
    """Extracts world-space collision triangles from the MZB collision tree."""
    if col_off <= 0 or col_off + 32 > len(mzb):
        return []
    chdr = struct.unpack_from('<8I', mzb, col_off)
    n_entries, off_entries = chdr[2], chdr[3]
    if n_entries == 0 or off_entries + n_entries * 16 > len(mzb):
        return []
    mesh_cache = {}
    out = []
    for i in range(n_entries):
        eo = off_entries + i * 16
        _, mat_off, mesh_off, _ = struct.unpack_from('<4I', mzb, eo)
        if mat_off + 64 > len(mzb) or mesh_off + 16 > len(mzb):
            continue
        mat = struct.unpack_from('<16f', mzb, mat_off)
        mdata = mesh_cache.get(mesh_off)
        if mdata is None:
            vo, _, to, nt, _ = struct.unpack_from('<3IHH', mzb, mesh_off)
            if nt == 0 or nt > 20000 or to + nt * 8 > len(mzb):
                mesh_cache[mesh_off] = ()
                continue
            tris = []
            max_vi = -1
            for ti in range(nt):
                i0, i1, i2, _ = struct.unpack_from('<4H', mzb, to + ti * 8)
                i0 &= 0x3fff
                i1 &= 0x3fff
                i2 &= 0x3fff
                tris.append((i0, i1, i2))
                max_vi = max(max_vi, i0, i1, i2)
            if vo + (max_vi + 1) * 12 > len(mzb):
                mesh_cache[mesh_off] = ()
                continue
            verts = [
                struct.unpack_from('<3f', mzb, vo + vi * 12)
                for vi in range(max_vi + 1)
            ]
            mdata = (verts, tris)
            mesh_cache[mesh_off] = mdata
        if not mdata:
            continue
        verts, tris = mdata
        xverts = [row_xform_pt(mat, v) for v in verts]
        flip = mat3_det(mat) < 0.0
        for i0, i1, i2 in tris:
            p0, p1, p2 = xverts[i0], xverts[i1], xverts[i2]
            if flip:
                out.append((p0, p2, p1))
            else:
                out.append((p0, p1, p2))
    return out


def parse_mmb(data):
    """Parses one decrypted 0x2e MMB chunk into its named submeshes."""
    if len(data) < 64:
        return None
    name = data[16:32].decode('latin1', 'replace').rstrip('\x00 ')
    npieces = struct.unpack_from('<I', data, 32)[0]
    if data[4] > 3 or npieces == 0 or npieces > 100:
        return {'name': name, 'subs': []}
    vertex = _MMB_MORPH if data[4] == 2 else _MMB_STATIC
    # Morphing meshes store independent triangles. Static meshes use strips.
    step = 3 if vertex is _MMB_MORPH else 1
    off0 = struct.unpack_from('<I', data, 60)[0]
    if off0 == 0:
        offs = [64]
    elif 60 + npieces * 4 > len(data):
        return {'name': name, 'subs': []}
    else:
        offs = struct.unpack_from(f'<{npieces}I', data, 60)
    subs = []
    for po in offs:
        if po < 64 or po + 32 > len(data):
            continue
        nsub = struct.unpack_from('<I', data, po)[0]
        if nsub == 0 or nsub > 512:
            continue
        pos = po + 32
        for _ in range(nsub):
            if pos + 20 > len(data):
                break
            tex_raw = data[pos:pos + 16].decode('latin1', 'replace')
            cat = tex_raw[:8].rstrip('\x00 ').lower()
            tnm = tex_raw[8:16].rstrip('\x00 ').lower()
            nv, sflags = struct.unpack_from('<HH', data, pos + 16)
            vstart = pos + 20
            vend = vstart + nv * vertex.size
            if vend + 4 > len(data):
                break
            vraw = data[vstart:vend]
            nidx = struct.unpack_from('<I', data, vend)[0]
            istart = vend + 4
            iend = istart + nidx * 2
            if iend > len(data) or nidx < 3:
                break
            idxs = struct.unpack_from(f'<{nidx}H', data, istart)
            pos = (iend + 3) & ~3
            if nidx % step or max(idxs) >= nv:
                continue
            # host/scene.c hashes full static strips, including degenerates.
            # Morphing meshes stay with the game and have no host hash.
            hv = 0
            if vertex is _MMB_STATIC:
                exp_vb = bytearray()
                for idx in idxs:
                    start = idx * vertex.size
                    exp_vb.extend(vraw[start:start + vertex.size])
                hdr = struct.pack('<II', GFX_TRIANGLESTRIP, nidx - 2)
                hv = mdl.fnv1a(exp_vb, mdl.fnv1a(hdr)) or 1
            verts = []
            for px, py, pz, nx, ny, nz, bgra, u, v in vertex.iter_unpack(vraw):
                verts.append(((px, py, pz), (nx, ny, nz), bgra, (u, v)))
            tris = []
            for t in range(0, nidx - 2, step):
                a, b, c = idxs[t], idxs[t + 1], idxs[t + 2]
                if a == b or b == c or a == c:
                    continue
                if step == 1 and t & 1:
                    tris.append((a, c, b))
                else:
                    tris.append((a, b, c))
            subs.append({
                'tex_key': (cat, tnm),
                'tex_label': f'{cat}:{tnm}',
                'flags': sflags,
                'stride': vertex.size,
                'mesh_hash': hv,
                'verts': verts,
                'tris': tris,
            })
    return {'name': name, 'subs': subs}


def load_zone_dat(dat_path):
    """Loads MZB objects, MMB models, textures, and collision from a .DAT."""
    with open(dat_path, 'rb') as f:
        raw = f.read()
    texs = mdl.parse_dat_textures(raw)
    objs = []
    col_tris = []
    mmbs = {}
    for ct, _, payload in mdl.walk_dat_chunks(raw):
        if ct == 0x1c and not objs:
            objs, col_tris = parse_mzb(decrypt_mzb(payload))
        elif ct == 0x2e:
            m = parse_mmb(decrypt_mmb(payload))
            if m and m['name']:
                mmbs[m['name']] = m
    return objs, mmbs, texs, col_tris


def parse_box(spec):
    """Parses 'x0,y0,z0,x1,y1,z1' into ordered ((xmin..), (xmax..))."""
    if not spec:
        return None
    parts = [float(x.strip()) for x in spec.split(',')]
    if len(parts) != 6:
        raise ValueError('--box requires 6 numbers: x0,y0,z0,x1,y1,z1')
    mn = (min(parts[0], parts[3]), min(parts[1], parts[4]),
          min(parts[2], parts[5]))
    mx = (max(parts[0], parts[3]), max(parts[1], parts[4]),
          max(parts[2], parts[5]))
    return mn, mx


def obj_in_box(obj, box):
    """Returns True if an object's anchor lies inside box."""
    if not box:
        return True
    mn, mx = box
    px, py, pz = obj['pos']
    return (mn[0] <= px <= mx[0] and mn[1] <= py <= mx[1] and
            mn[2] <= pz <= mx[2])


def filter_objects(objs, mmbs, names_set, box, *, replacement=False):
    """Selects placements and leaves game-owned meshes out of replacements."""
    out = []
    for o in objs:
        if o['name'] not in mmbs:
            continue
        if names_set and o['name'].lower() not in names_set:
            continue
        if not obj_in_box(o, box):
            continue
        if replacement and not any(
                s['mesh_hash'] for s in mmbs[o['name']]['subs']):
            continue
        out.append(o)
    return out


def unpack_bgra_norm(bgra):
    """Unpacks D3DCOLOR BGRA u32 into linear RGBA floats scaled for FFXI."""
    b = (bgra & 0xff) / 255.0
    g = ((bgra >> 8) & 0xff) / 255.0
    r = ((bgra >> 16) & 0xff) / 255.0
    a = ((bgra >> 24) & 0xff) / 255.0
    # FFXI neutral vertex color is 0x80 (0.5 -> 1.0 in D3D MODULATE2X).
    return (min(1.0, r * 2.0), min(1.0, g * 2.0), min(1.0, b * 2.0), a)


def subdivide_world_mesh(verts, tris, bulge_scale=0.06):
    """Performs 1 midpoint subdivision pass with subtle bevel/curvature."""
    nv = list(verts)
    edge_mid = {}
    ntris = []

    def get_mid(ia, ib):
        key = (ia, ib) if ia < ib else (ib, ia)
        if key in edge_mid:
            return edge_mid[key]
        pa, na, ca, uva = nv[ia]
        pb, nb, cb, uvb = nv[ib]
        dx, dy, dz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]
        elen = math.sqrt(dx * dx + dy * dy + dz * dz)
        mn = mdl.norm3((na[0] + nb[0], na[1] + nb[1], na[2] + nb[2]))
        ndot = na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2]
        b = elen * bulge_scale * max(0.0, 1.0 - max(-1.0, min(1.0, ndot)))
        mp = (0.5 * (pa[0] + pb[0]) + mn[0] * b,
              0.5 * (pa[1] + pb[1]) + mn[1] * b,
              0.5 * (pa[2] + pb[2]) + mn[2] * b)
        mc = tuple(0.5 * (ca[c] + cb[c]) for c in range(4))
        muv = (0.5 * (uva[0] + uvb[0]), 0.5 * (uva[1] + uvb[1]))
        idx = len(nv)
        nv.append((mp, mn, mc, muv))
        edge_mid[key] = idx
        return idx

    for i0, i1, i2 in tris:
        m01 = get_mid(i0, i1)
        m12 = get_mid(i1, i2)
        m20 = get_mid(i2, i0)
        ntris.append((i0, m01, m20))
        ntris.append((m01, i1, m12))
        ntris.append((m20, m12, i2))
        ntris.append((m01, m12, m20))
    return nv, ntris


def synthesize_pbr_maps(rgba, w, h, mat_kind):
    """Synthesizes Sobel normal PNG and ORM PNG from an RGBA albedo texture."""
    lum = [0.0] * (w * h)
    for i in range(w * h):
        r, g, b = rgba[i * 4], rgba[i * 4 + 1], rgba[i * 4 + 2]
        lum[i] = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
    nrm_px = bytearray(w * h * 4)
    orm_px = bytearray(w * h * 4)
    strength = 2.6 if mat_kind == 'stone' else 1.8
    base_rough = 0.78 if mat_kind == 'stone' else 0.42
    base_metal = 0.04 if mat_kind == 'stone' else 0.78
    for y in range(h):
        ym = (y - 1) % h
        yp = (y + 1) % h
        for x in range(w):
            xm = (x - 1) % w
            xp = (x + 1) % w
            tl = lum[ym * w + xm]
            tc = lum[ym * w + x]
            tr = lum[ym * w + xp]
            ml = lum[y * w + xm]
            mc = lum[y * w + x]
            mr = lum[y * w + xp]
            bl = lum[yp * w + xm]
            bc = lum[yp * w + x]
            br = lum[yp * w + xp]
            gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl)
            gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr)
            nx = -gx * strength
            ny = -gy * strength
            nz = 1.0
            nl = math.sqrt(nx * nx + ny * ny + nz * nz)
            nx, ny, nz = nx / nl, ny / nl, nz / nl
            o = (y * w + x) * 4
            nrm_px[o] = int(max(0, min(255, (nx * 0.5 + 0.5) * 255.0)))
            nrm_px[o + 1] = int(max(0, min(255, (ny * 0.5 + 0.5) * 255.0)))
            nrm_px[o + 2] = int(max(0, min(255, (nz * 0.5 + 0.5) * 255.0)))
            nrm_px[o + 3] = 255
            # AO from local luminance cavity; roughness varies subtly with lum.
            ao = max(0.45, min(1.0, 0.72 + mc * 0.32))
            rg = max(0.18, min(0.96, base_rough + (0.5 - mc) * 0.28))
            mt = base_metal
            orm_px[o] = int(ao * 255.0)
            orm_px[o + 1] = int(rg * 255.0)
            orm_px[o + 2] = int(mt * 255.0)
            orm_px[o + 3] = 255
    return (mdl.encode_png_rgba(w, h, bytes(nrm_px)),
            mdl.encode_png_rgba(w, h, bytes(orm_px)))


def guess_mat_kind(tex_label):
    """Classifies a zone texture name into metal vs stone for demo PBR maps."""
    low = tex_label.lower()
    if any(k in low for k in ('metal', 'tetu', 'iron', '3fa', 'side1', 'light',
                              'bas_h', 'lamp')):
        return 'metal'
    return 'stone'


def write_zone_glb(out_path, prims, space, col_tris=None):
    """Writes world-space zone primitives (and optional collision) to .glb."""
    blob = bytearray()
    bvs = []
    accs = []
    imgs = []
    texs = []
    mats = []
    nodes = []
    meshes = []
    img_cache = {}
    flip_y = space == 'gltf'

    def add_bv(raw_bytes):
        while len(blob) & 3:
            blob.append(0)
        off = len(blob)
        blob.extend(raw_bytes)
        idx = len(bvs)
        bvs.append({'buffer': 0, 'byteOffset': off,
                    'byteLength': len(raw_bytes)})
        return idx

    def add_acc(bv, comp, count, atype, mn=None, mx=None):
        idx = len(accs)
        a = {'bufferView': bv, 'componentType': comp,
             'count': count, 'type': atype}
        if mn is not None and mx is not None:
            a['min'] = mn
            a['max'] = mx
        accs.append(a)
        return idx

    def add_png(key, png_bytes):
        if key in img_cache:
            return img_cache[key]
        bv = add_bv(png_bytes)
        ii = len(imgs)
        imgs.append({'bufferView': bv, 'mimeType': 'image/png'})
        ti = len(texs)
        texs.append({'source': ii})
        img_cache[key] = ti
        return ti

    for pi, pr in enumerate(prims):
        verts = pr['verts']
        tris = pr['tris']
        if not verts or not tris:
            continue
        pbuf = bytearray()
        nbuf = bytearray()
        cbuf = bytearray()
        tbuf = bytearray()
        mn = [1e30, 1e30, 1e30]
        mx = [-1e30, -1e30, -1e30]
        for p, n, c, uv in verts:
            px, py, pz = (p[0], -p[1], p[2]) if flip_y else p
            nx, ny, nz = (n[0], -n[1], n[2]) if flip_y else n
            for a, v in enumerate((px, py, pz)):
                mn[a] = min(mn[a], v)
                mx[a] = max(mx[a], v)
            pbuf.extend(struct.pack('<3f', px, py, pz))
            nbuf.extend(struct.pack('<3f', nx, ny, nz))
            cbuf.extend(struct.pack('<4f', c[0], c[1], c[2], c[3]))
            tbuf.extend(struct.pack('<2f', uv[0], uv[1]))
        ibuf = bytearray()
        for i0, i1, i2 in tris:
            if flip_y:
                ibuf.extend(struct.pack('<3I', i0, i2, i1))
            else:
                ibuf.extend(struct.pack('<3I', i0, i1, i2))
        nv = len(verts)
        a_pos = add_acc(add_bv(pbuf), 5126, nv, 'VEC3', mn, mx)
        a_nrm = add_acc(add_bv(nbuf), 5126, nv, 'VEC3')
        a_col = add_acc(add_bv(cbuf), 5126, nv, 'VEC4')
        a_uv = add_acc(add_bv(tbuf), 5126, nv, 'VEC2')
        a_idx = add_acc(add_bv(ibuf), 5125, len(tris) * 3, 'SCALAR')

        pbr = {
            'metallicFactor': pr.get('metallic', 0.05),
            'roughnessFactor': pr.get('roughness', 0.78),
        }
        if pr.get('albedo_png'):
            ti = add_png(('alb', pr['mat_key']), pr['albedo_png'])
            pbr['baseColorTexture'] = {'index': ti}
        if pr.get('orm_png'):
            ti = add_png(('orm', pr['mat_key']), pr['orm_png'])
            pbr['metallicRoughnessTexture'] = {'index': ti}
            pbr['metallicFactor'] = 1.0
            pbr['roughnessFactor'] = 1.0
        mat = {
            'name': pr['mat_name'],
            'pbrMetallicRoughness': pbr,
            'doubleSided': bool(pr.get('double_sided', False)),
        }
        if pr.get('normal_png'):
            ti = add_png(('nrm', pr['mat_key']), pr['normal_png'])
            mat['normalTexture'] = {'index': ti, 'scale': 1.0}
        if pr.get('orm_png'):
            ti = add_png(('orm', pr['mat_key']), pr['orm_png'])
            mat['occlusionTexture'] = {'index': ti}
        if pr.get('alpha_test'):
            mat['alphaMode'] = 'MASK'
            mat['alphaCutoff'] = 0.5
        if pr.get('extras'):
            mat['extras'] = pr['extras']
        mi = len(mats)
        mats.append(mat)
        mesh_idx = len(meshes)
        meshes.append({
            'name': pr.get('node_name', f'piece_{pi}'),
            'primitives': [{
                'attributes': {
                    'POSITION': a_pos,
                    'NORMAL': a_nrm,
                    'COLOR_0': a_col,
                    'TEXCOORD_0': a_uv,
                },
                'indices': a_idx,
                'material': mi,
            }],
        })
        nodes.append({'name': pr.get('node_name', f'piece_{pi}'),
                      'mesh': mesh_idx})

    if col_tris:
        cpbuf = bytearray()
        cibuf = bytearray()
        mn = [1e30, 1e30, 1e30]
        mx = [-1e30, -1e30, -1e30]
        for ti, (p0, p1, p2) in enumerate(col_tris):
            pts = (p0, p2, p1) if flip_y else (p0, p1, p2)
            for p in pts:
                q = (p[0], -p[1], p[2]) if flip_y else p
                for a, v in enumerate(q):
                    mn[a] = min(mn[a], v)
                    mx[a] = max(mx[a], v)
                cpbuf.extend(struct.pack('<3f', q[0], q[1], q[2]))
            b = ti * 3
            cibuf.extend(struct.pack('<3I', b, b + 1, b + 2))
        a_cp = add_acc(add_bv(cpbuf), 5126, len(col_tris) * 3, 'VEC3', mn, mx)
        a_ci = add_acc(add_bv(cibuf), 5125, len(col_tris) * 3, 'SCALAR')
        cmi = len(mats)
        mats.append({
            'name': '_collision_walkmesh',
            'pbrMetallicRoughness': {
                'baseColorFactor': [0.2, 0.8, 0.9, 0.35],
                'metallicFactor': 0.0,
                'roughnessFactor': 1.0,
            },
            'alphaMode': 'BLEND',
            'doubleSided': True,
        })
        cmesh = len(meshes)
        meshes.append({
            'name': '_collision',
            'primitives': [{
                'attributes': {'POSITION': a_cp},
                'indices': a_ci,
                'material': cmi,
            }],
        })
        nodes.append({'name': '_collision', 'mesh': cmesh})

    gltf = {
        'asset': {'version': '2.0', 'generator': 'xi-on-anything pbr_zone'},
        'scene': 0,
        'scenes': [{'nodes': list(range(len(nodes)))}],
        'nodes': nodes,
        'meshes': meshes,
        'materials': mats,
        'accessors': accs,
        'bufferViews': bvs,
        'buffers': [{'byteLength': len(blob)}],
    }
    if imgs:
        gltf['images'] = imgs
        gltf['textures'] = texs
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'wb') as f:
        f.write(mdl.pack_glb(gltf, blob))


def build_export_prims(sel_objs, mmbs, texs, subdivide, synth_pbr):
    """Transforms selected MZB/MMB objects into world-space GLB primitives."""
    prims = []
    hide_hashes = set()
    pbr_cache = {}
    for obj in sel_objs:
        mmb = mmbs[obj['name']]
        mat = obj['world']
        flip = mat3_det(mat) < 0.0
        for si, sub in enumerate(mmb['subs']):
            if not sub['tris']:
                continue
            mh_val = sub['mesh_hash']
            if mh_val:
                hide_hashes.add(mh_val)
                extras = {'mesh_hash': f'{mh_val:016x}'}
            else:
                extras = {'rest_pose': True}
            wverts = []
            for p, n, bgra, uv in sub['verts']:
                wp = row_xform_pt(mat, p)
                wn = row_xform_nrm(mat, n)
                if flip:
                    wn = (-wn[0], -wn[1], -wn[2])
                wverts.append((wp, wn, unpack_bgra_norm(bgra), uv))
            wtris = [(i0, i2, i1) for i0, i1, i2 in sub['tris']] if flip else (
                list(sub['tris']))
            for _ in range(subdivide):
                wverts, wtris = subdivide_world_mesh(wverts, wtris)
            tinfo = texs.get(sub['tex_key'])
            th = tinfo[0] if tinfo else 0
            alb_png = None
            nrm_png = None
            orm_png = None
            mkind = guess_mat_kind(sub['tex_label'])
            if tinfo:
                th, tw, thh, rgba = tinfo
                cached = pbr_cache.get(th)
                if cached is None:
                    alb_png = mdl.encode_png_rgba(tw, thh, rgba)
                    if synth_pbr:
                        nrm_png, orm_png = synthesize_pbr_maps(
                            rgba, tw, thh, mkind)
                    pbr_cache[th] = (alb_png, nrm_png, orm_png)
                else:
                    alb_png, nrm_png, orm_png = cached
            th_hex = f'{th:016x}'
            extras['tex_hash'] = th_hex
            extras['tex_name'] = sub['tex_label']
            oname = obj['name']
            oidx = obj['index']
            tname = sub['tex_key'][1]
            prims.append({
                'node_name': f'{oname}__{oidx}_{si}',
                'mat_key': f'{th_hex}_{mkind}',
                'mat_name': f'{th_hex}_{tname}',
                'verts': wverts,
                'tris': wtris,
                'albedo_png': alb_png,
                'normal_png': nrm_png,
                'orm_png': orm_png,
                'roughness': 0.45 if mkind == 'metal' else 0.78,
                'metallic': 0.75 if mkind == 'metal' else 0.04,
                'double_sided': bool(sub['flags'] & 1),
                'alpha_test': bool(sub['flags'] & 2),
                'extras': extras,
            })
    return prims, sorted(hide_hashes)


def write_zone_manifest(manifest_path, glb_path, space, hide_hashes,
                        water_y=None, lights=None):
    """Creates or updates a Layer 3 zones/<id>/zone.json manifest."""
    data = {}
    if os.path.isfile(manifest_path):
        with open(manifest_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    if water_y is not None:
        data['water_y'] = water_y
    hm = set(data.get('hide_meshes', []))
    for h in hide_hashes:
        hm.add(f'{h:016x}')
    data['hide_meshes'] = sorted(hm)
    rel_glb = os.path.basename(glb_path)
    meshes = [m for m in data.get('meshes', []) if m.get('file') != rel_glb]
    meshes.append({
        'file': rel_glb,
        'space': space,
        'world_space': True,
        'wet': True,
    })
    data['meshes'] = meshes
    if lights:
        data['lights'] = lights
    os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)
        f.write('\n')


def resolve_input_dat(args):
    """Resolves either --dat or (--game + --zone) to a .DAT file path."""
    if args.dat:
        return args.dat
    if args.game and args.zone:
        p = resolve_zone_dat(args.game, args.zone)
        if p:
            return p
        raise SystemExit(
            f'zone {args.zone} not found in VTABLE/FTABLE under {args.game}')
    raise SystemExit('specify --dat <file> or both --game <dir> and --zone N')


def cmd_list(args):
    """Lists zone objects, world positions, and submesh hashes."""
    dat_path = resolve_input_dat(args)
    objs, mmbs, texs, col_tris = load_zone_dat(dat_path)
    box = parse_box(args.box)
    names_set = {
        x.strip().lower() for x in args.names.split(',') if x.strip()
    } if args.names else None
    sel = filter_objects(objs, mmbs, names_set, box)
    print(f'{dat_path}: {len(objs)} placements, {len(mmbs)} models, '
          f'{len(texs)} textures, {len(col_tris)} collision tris '
          f'(showing {len(sel)})')
    for o in sel[:args.limit]:
        m = mmbs[o['name']]
        px, py, pz = o['pos']
        subs = m['subs']
        mhs = [x['mesh_hash'] for x in subs[:4]]
        hashes = ','.join(f'{h:016x}' if h else 'rest-pose' for h in mhs)
        oidx = o['index']
        oname = o['name']
        print(f'  [{oidx:4d}] {oname:16s} '
              f'pos=({px:7.2f},{py:6.2f},{pz:7.2f}) '
              f'subs={len(subs)} hashes={hashes}')
    return 0


def cmd_export(args):
    """Exports selected zone objects (+ optional collision) to 1:1 .glb."""
    dat_path = resolve_input_dat(args)
    objs, mmbs, texs, col_tris = load_zone_dat(dat_path)
    box = parse_box(args.box)
    names_set = {
        x.strip().lower() for x in args.names.split(',') if x.strip()
    } if args.names else None
    sel = filter_objects(objs, mmbs, names_set, box,
                         replacement=bool(args.manifest))
    if not sel:
        raise SystemExit('no matching zone objects found')
    prims, hide_hashes = build_export_prims(
        sel, mmbs, texs, args.subdivide, args.synth_pbr)
    exp_col = None
    if args.with_collision:
        if box:
            mn, mx = box
            exp_col = [
                t for t in col_tris
                if (mn[0] <= t[0][0] <= mx[0] and mn[1] <= t[0][1] <= mx[1] and
                    mn[2] <= t[0][2] <= mx[2])
            ]
        else:
            exp_col = col_tris
    write_zone_glb(args.out, prims, args.space, exp_col)
    total_t = sum(len(p['tris']) for p in prims)
    sys.stderr.write(
        f'exported {args.out}: objects={len(sel)} prims={len(prims)} '
        f'tris={total_t} hide_meshes={len(hide_hashes)} '
        f'col_tris={len(exp_col) if exp_col else 0} space={args.space}\n')
    if args.manifest:
        write_zone_manifest(args.manifest, args.out, args.space, hide_hashes,
                            args.water_y)
    return 0


def cmd_rebuild_demo(args):
    """Builds a 1:1 subdivided + PBR-textured zone rebuild demo pack."""
    dat_path = resolve_input_dat(args)
    objs, mmbs, texs, _ = load_zone_dat(dat_path)
    box = parse_box(args.box)
    names_set = {
        x.strip().lower() for x in args.names.split(',') if x.strip()
    } if args.names else None
    sel = filter_objects(objs, mmbs, names_set, box,
                         replacement=bool(args.manifest))
    if not sel:
        raise SystemExit('no matching zone objects found for rebuild-demo')
    prims, hide_hashes = build_export_prims(
        sel, mmbs, texs, max(1, args.subdivide), True)
    write_zone_glb(args.out, prims, 'gltf', None)
    lights = []
    for o in sel:
        if 'light' in o['name'].lower() and 'saf' in o['name'].lower():
            px, py, pz = o['pos']
            lights.append({
                'pos': [round(px, 3), round(py - 0.35, 3), round(pz, 3)],
                'range': 11.0,
                'color': [0.42, 0.28, 0.13],
            })
    total_t = sum(len(p['tris']) for p in prims)
    sys.stderr.write(
        f'rebuilt {args.out}: objects={len(sel)} prims={len(prims)} '
        f'tris={total_t} hide_meshes={len(hide_hashes)} '
        f'lights={len(lights)}\n')
    if args.manifest:
        write_zone_manifest(args.manifest, args.out, 'gltf', hide_hashes,
                            args.water_y, lights)
    return 0


def main(argv=None):
    """CLI entry point for zone .DAT inspection and 1:1 .glb export."""
    ap = argparse.ArgumentParser(
        description='FFXI zone .DAT (MZB/MMB) to 1:1 .glb exporter.')
    sub = ap.add_subparsers(dest='cmd', required=True)

    for cname, fn, desc in (
            ('list', cmd_list, 'List zone placements and submesh hashes'),
            ('export', cmd_export, 'Export 1:1 Blender-ready zone .glb'),
            ('rebuild-demo', cmd_rebuild_demo,
             'Build 1:1 subdivided + PBR zone rebuild pack'),
    ):
        p = sub.add_parser(cname, help=desc)
        p.add_argument('--game', default=None, help='FINAL FANTASY XI folder')
        p.add_argument('--zone', type=int, default=0, help='FFXI zone ID')
        p.add_argument('--dat', default=None, help='Explicit zone .DAT path')
        p.add_argument('--names', default='',
                       help='Comma-separated MZB object names')
        p.add_argument('--box', default='',
                       help='World AABB filter: x0,y0,z0,x1,y1,z1')
        if cname == 'list':
            p.add_argument('--limit', type=int, default=50)
        else:
            p.add_argument('--out', required=True, help='Output .glb path')
            p.add_argument('--manifest', default=None,
                           help='Write zone.json and omit morphing meshes')
            p.add_argument('--subdivide', type=int,
                           default=1 if cname == 'rebuild-demo' else 0,
                           help='Midpoint subdivision levels')
            p.add_argument('--water-y', type=float, default=None,
                           help='Optional zone.json water_y override')
            if cname == 'export':
                p.add_argument('--space', choices=('gltf', 'ffxi'),
                               default='gltf')
                p.add_argument('--with-collision', action='store_true',
                               help='Include _collision walkmesh node')
                p.add_argument('--synth-pbr', action='store_true',
                               help='Embed synthesized normal/ORM maps')
        p.set_defaults(func=fn)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
