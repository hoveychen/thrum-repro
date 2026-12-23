"""Convert a Pixal3D GLB to the Tripo Studio 'original orientation' convention thrum reads (v2).

usage: convert_v2.py <in.glb> <out.glb> [--lut lut.json] [--alpha-thresh 128]

Same geometry/orientation/GLB layout as convert.py (see its docstring), plus two texture fixes
that convert.py lacked (it did tex.convert('RGB') and dropped alpha):

1. Speck repair. Pixal3D's o_voxel exporter writes RGBA baseColor; it predicts alpha ~0 on
   scattered single texels whose RGB is dark, which show up as black specks once alpha is dropped.
   Large low-alpha regions are left alone: where they fall varies per run (vesc: the eyelid rim,
   vesd: the eyeballs, whose RGB is correct), so filling them is not safe.
   Covered texels in low-alpha islands of <= --max-island texels get the mean colour of their 8
   nearest opaque texels in 3D (surface position), so the fill never bleeds across UV charts.
   Uncovered gutter texels are then refilled from the nearest covered texel (seam dilation).
2. Optional per-channel tone curve (--lut, 3x256 uint8, fitted by colormatch.py against the capture
   views) applied to the repaired texture.
"""
import sys, json, io, struct
from pathlib import Path
import numpy as np
import trimesh, cv2
from PIL import Image
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'pipeline'))
from raster import raster, interp

args = sys.argv[1:]
src, dst = args[0], args[1]
lut = np.array(json.load(open(args[args.index('--lut') + 1]))['lut'], np.uint8) if '--lut' in args else None
ATH = int(args[args.index('--alpha-thresh') + 1]) if '--alpha-thresh' in args else 128
MAXC = int(args[args.index('--max-island') + 1]) if '--max-island' in args else 64

scene = trimesh.load(src, force='scene')
geoms = list(scene.dump()) if hasattr(scene, 'dump') else [scene]
assert len(geoms) == 1, f'expected one textured mesh, got {len(geoms)}'
m = geoms[0]
info = dict(source_vertices=int(len(m.vertices)), source_faces=int(len(m.faces)))
mat = m.visual.material
tex = getattr(mat, 'baseColorTexture', None) or getattr(mat, 'image', None)
assert tex is not None, 'no base colour texture'
uv = np.asarray(m.visual.uv, np.float64)
v = np.asarray(m.vertices, np.float64)
f = np.asarray(m.faces, np.int64)
info['source_bbox'] = [v.min(0).round(5).tolist(), v.max(0).round(5).tolist()]

R = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], float)   # -Z forward -> +X forward, about +Y
v = v @ R.T
lo, hi = v.min(0), v.max(0)
scale = 1.0 / float((hi - lo).max())
offset = -np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
v = (v + offset) * scale
info.update(rotation=R.tolist(), translate_before_scale=offset.round(6).tolist(), scale=scale,
            bbox=[v.min(0).round(5).tolist(), v.max(0).round(5).tolist()])

uvg = np.c_[uv[:, 0], 1.0 - uv[:, 1]].astype(np.float32)   # glTF convention, v down
pos = v.astype(np.float32)
idx = f.astype(np.uint32)
nrm = trimesh.Trimesh(pos, idx, process=False).vertex_normals.astype(np.float32)

img = tex if isinstance(tex, Image.Image) else Image.open(io.BytesIO(tex))
rgba = np.asarray(img.convert('RGBA')).copy()
S = rgba.shape[0]
assert rgba.shape[1] == S
rgb, alpha = rgba[..., :3].copy(), rgba[..., 3]

# --- 1. alpha repair in 3D --------------------------------------------------------------------
# Rasterise the UV layout: texel centre (x+.5, y+.5) <-> uv*S.
uvpix = np.c_[uvg * S - .5, np.zeros(len(uvg), np.float32)]
q, b, _ = raster(uvpix, idx.astype(np.int32), S)
q2, b2, _ = raster(uvpix, idx[:, ::-1].astype(np.int32), S)   # in case the rasteriser culls one winding
use2 = (q < 0) & (q2 >= 0)
cov = (q >= 0) | use2
P3 = np.zeros((S, S, 3), np.float32)
P3[q >= 0] = interp(pos, idx.astype(np.int64), q[q >= 0], b[q >= 0])
P3[use2] = interp(pos, idx[:, ::-1].astype(np.int64), q2[use2], b2[use2])
# Only small isolated low-alpha islands (<= MAXC texels) are specks. Large low-alpha regions are
# real content: on vesd they are the eyeballs (sclera/iris RGB correct, alpha ~0), so keep them.
_, clab, cst, _ = cv2.connectedComponentsWithStats((alpha < ATH).astype(np.uint8), connectivity=8)
small = np.r_[False, cst[1:, 4] <= MAXC]
bad = cov & small[clab]
good = cov & (alpha >= 250)
info['alpha_repair'] = dict(threshold=ATH, max_island=MAXC, covered_texels=int(cov.sum()), repaired_texels=int(bad.sum()),
                            repaired_frac_of_covered=round(float(bad.sum() / cov.sum()), 5))
gy, gx = np.nonzero(good)
rng = np.random.default_rng(0)
if len(gy) > 3_000_000:
    sel = rng.choice(len(gy), 3_000_000, replace=False); gy, gx = gy[sel], gx[sel]
tree = cKDTree(P3[gy, gx])
by, bx = np.nonzero(bad)
if len(by):
    d, nn = tree.query(P3[by, bx], k=8)
    rgb[by, bx] = rgb[gy[nn], gx[nn]].astype(np.float32).mean(1).round().astype(np.uint8)
    info['alpha_repair']['nn_dist_median'] = float(np.median(d[:, 0]))
# gutter: every uncovered texel takes the colour of the nearest covered texel
_, lab = cv2.distanceTransformWithLabels((~cov).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
cy, cx = np.nonzero(~cov == False)  # covered texels, in label order (row-major zero pixels)
src_of_label = np.zeros(lab.max() + 1, np.int64)
src_of_label[lab[cy, cx]] = cy * S + cx
flat = rgb.reshape(-1, 3)
un = ~cov
rgb[un] = flat[src_of_label[lab[un]]]
info['coverage_frac'] = round(float(cov.mean()), 4)

# --- 2. optional tone curve ---------------------------------------------------------------------
if lut is not None:
    for c in range(3):
        rgb[..., c] = lut[c][rgb[..., c]]
    info['lut'] = args[args.index('--lut') + 1]

out_img = Image.fromarray(rgb, 'RGB')
jb = io.BytesIO(); out_img.save(jb, 'JPEG', quality=95); jpg = jb.getvalue()
info.update(texture_size=list(out_img.size), faces=int(len(idx)), vertices=int(len(pos)))

blobs, views = [], []
def add(data, target=None):
    off = sum(len(x) for x in blobs)
    bb = data + b'\0' * (-len(data) % 4)
    blobs.append(bb)
    view = dict(buffer=0, byteOffset=off, byteLength=len(data))
    if target: view['target'] = target
    views.append(view)
    return len(views) - 1
vp = add(pos.tobytes(), 34962); vn = add(nrm.tobytes(), 34962); vt = add(uvg.tobytes(), 34962)
vi = add(idx.tobytes(), 34963); vim = add(jpg)
acc = [
    dict(bufferView=vp, componentType=5126, count=len(pos), type='VEC3', min=pos.min(0).tolist(), max=pos.max(0).tolist()),
    dict(bufferView=vn, componentType=5126, count=len(pos), type='VEC3'),
    dict(bufferView=vt, componentType=5126, count=len(pos), type='VEC2'),
    dict(bufferView=vi, componentType=5125, count=idx.size, type='SCALAR'),
]
doc = dict(asset=dict(version='2.0', generator='thrum pixal3d->tripo convert v2'), scene=0,
           scenes=[dict(nodes=[0])], nodes=[dict(mesh=0, name='target')],
           meshes=[dict(primitives=[dict(attributes=dict(POSITION=0, NORMAL=1, TEXCOORD_0=2), indices=3, material=0)])],
           materials=[dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0.0, roughnessFactor=1.0))],
           textures=[dict(source=0, sampler=0)], samplers=[dict(magFilter=9729, minFilter=9987)],
           images=[dict(bufferView=vim, mimeType='image/jpeg')],
           accessors=acc, bufferViews=views, buffers=[dict(byteLength=sum(len(x) for x in blobs))])
js = json.dumps(doc, separators=(',', ':')).encode()
js += b' ' * (-len(js) % 4)
binb = b''.join(blobs)
total = 12 + 8 + len(js) + 8 + len(binb)
with open(dst, 'wb') as fh:
    fh.write(struct.pack('<4sII', b'glTF', 2, total))
    fh.write(struct.pack('<I4s', len(js), b'JSON')); fh.write(js)
    fh.write(struct.pack('<I4s', len(binb), b'BIN\0')); fh.write(binb)
json.dump(info, open(dst + '.convert.json', 'w'), indent=1)
print(json.dumps(info, indent=1))
