"""Project the animated Valkurm palms into the static zone's light maps."""

from pbr import pbr_model_export
from pbr import pbr_zone_export as zone


def _crown(part):
    """Give the short inner fronds the same turn and bend as palm_build."""
    verts = part['verts']
    offset = len(verts) - 108
    turns = ((.94552, .32557), (.92050, .39073), (.96126, .27564))
    lengths = (.74, .70, .80, .77)
    for i in range(12):
        start = offset + 9 * i
        x, y, z = verts[start + 6][0]
        c, s = turns[i % 3]
        scale = lengths[i % 4]
        for (px, py, pz), normal, color, uv in verts[start:start + 9]:
            dx, dz = px - x, pz - z
            point = (x + scale * (c * dx - s * dz),
                     y + scale * (py - y) + .78 * (uv[1] - 1 / 128)**2,
                     z + scale * (s * dx + c * dz))
            yield point, normal, color, uv


def _branches(model):
    """Exclude the pale sand collar at the foot of each trunk."""
    for part in model['subs']:
        if part['tex_key'] != ('model', 'kin_w02c'):
            continue
        yield part['verts'], part['tris']
        if len(part['verts']) in (108, 228) and len(part['tris']) in (96, 208):
            offset = len(part['verts']) - 108
            tris = [tuple(i - offset for i in t) for t in part['tris'][-96:]]
            if not all(0 <= i < 108 for t in tris for i in t):
                raise ValueError('Unexpected Valkurm palm crown')
            yield list(_crown(part)), tris


def build(source, palm):
    """Include off-camera trees so turning cannot uncover sunlit patches."""
    verts, tris = [], []
    for obj in source[0]:
        if not obj['name'].startswith('_kin_w01'):
            continue
        key = obj['name'][:-2] + '_h'
        mat = zone.make_trs_row(*obj['pos'], *obj['rot'], *obj['scale'])
        for points, faces in _branches(source[1][key]):
            base = len(verts)
            for pos, normal, color, uv in points:
                verts.append((zone.row_xform_pt(mat, pos),
                              zone.row_xform_nrm(mat, normal),
                              zone.unpack_bgra_norm(color), uv))
            tris.extend((a + base, b + base, c + base) for a, b, c in faces)
    if not tris:
        raise ValueError('No Valkurm palms for the light maps')
    atlas = pbr_model_export.encode_png_rgba(*palm.size, palm.tobytes())
    return [dict(verts=verts, tris=tris, mat_key='shade', mat_name='shade',
                 node_name='shade', albedo_png=atlas, alpha_test=True,
                 metallic=0., roughness=.95, double_sided=True)]
