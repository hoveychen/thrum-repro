"""Prepare a Pixal3D multi-view directory (front + back) from a thrum capture folder.

usage: prep.py <sources/id> <outdir> [--fill 0.85]
Writes view00_front.png, view01_back.png (RGBA, square, shared scale/vertical frame),
transforms.json (Pixal3D Blender/NeRF convention, Z-up, front camera at (0,-d,0)),
prep.json (sha256 of inputs, crop parameters, mirror check).
"""
import sys, json, hashlib, math
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

src, out = Path(sys.argv[1]), Path(sys.argv[2])
fill = float(sys.argv[sys.argv.index('--fill') + 1]) if '--fill' in sys.argv else 0.85
FOUR = '--four' in sys.argv
out.mkdir(parents=True, exist_ok=True)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def matte(rgb):
    a = rgb.astype(np.int16)
    white = (a.min(-1) > 236) & (a.max(-1) - a.min(-1) < 14)
    lab, _ = ndimage.label(white)
    border = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    bg = np.isin(lab, border[border > 0])
    fg = ~bg
    lab2, n = ndimage.label(fg)
    if n > 1:
        sizes = ndimage.sum(fg, lab2, range(1, n + 1))
        fg = lab2 == (1 + int(np.argmax(sizes)))
    fg = ndimage.binary_fill_holes(fg)
    alpha = ndimage.gaussian_filter(fg.astype(np.float32), 0.8)
    return fg, (np.clip(alpha, 0, 1) * 255).astype(np.uint8)

views = {}
KEYS = ('face', 'west', 'back', 'east') if FOUR else ('face', 'back')
for k in KEYS:
    rgb = np.array(Image.open(src / f'{k}.jpg').convert('RGB'))
    fg, alpha = matte(rgb)
    ys, xs = np.nonzero(fg)
    views[k] = dict(rgb=rgb, fg=fg, alpha=alpha, box=(xs.min(), ys.min(), xs.max(), ys.max()))

# One scale and one vertical frame for both views (same sheet, same row heights).
top = min(v['box'][1] for v in views.values())
bot = max(v['box'][3] for v in views.values())
width = max(v['box'][2] - v['box'][0] for v in views.values())
side = int(math.ceil(max(bot - top, width) / fill))
cy = (top + bot) / 2

meta = dict(inputs={f'{k}.jpg': sha(src / f'{k}.jpg') for k in views}, fill=fill, side=side, crops={})
NAMES = {'face': 'front', 'west': 'azim090', 'back': 'back', 'east': 'azim270'}
for i, k in enumerate(KEYS):
    name = NAMES[k]
    v = views[k]
    cx = (v['box'][0] + v['box'][2]) / 2
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    rgba = np.dstack([v['rgb'], v['alpha']])
    canvas = np.zeros((side, side, 4), np.uint8)
    canvas[..., :3] = 255
    h, w = v['fg'].shape
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x0 + side), min(h, y0 + side)
    canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = rgba[sy0:sy1, sx0:sx1]
    Image.fromarray(canvas, 'RGBA').save(out / f'view0{i}_{name}.png')
    meta['crops'][k] = dict(origin=[x0, y0], box=[int(b) for b in v['box']])

# Mirror check: a rear view of the same head is the horizontally flipped front silhouette.
def norm(k):
    v = views[k]; x0, y0, x1, y1 = v['box']
    m = v['fg'][top:bot + 1, x0:x1 + 1]
    return np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((256, 256))) > 127
f, b = norm('face'), norm('back')
iou = lambda a, c: float((a & c).sum() / (a | c).sum())
meta['mirror_check'] = dict(iou_back_flipped_vs_front=iou(f, b[:, ::-1]), iou_back_raw_vs_front=iou(f, b))
# Ear rows: compare left/right silhouette extents in the ear band of each view.
def lateral(k):
    v = views[k]; m = v['fg']
    rows = np.arange(int(top + .30 * (bot - top)), int(top + .50 * (bot - top)))
    cx = (v['box'][0] + v['box'][2]) / 2
    left = np.array([cx - np.nonzero(m[r])[0].min() for r in rows])
    right = np.array([np.nonzero(m[r])[0].max() - cx for r in rows])
    return left, right
fl, fr = lateral('face'); bl, br = lateral('back')
# For a correct (unmirrored) rear view, image-left of back == image-right of front.
meta['mirror_check']['ear_band_err_unmirrored_px'] = float(np.abs(bl - fr).mean() + np.abs(br - fl).mean()) / 2
meta['mirror_check']['ear_band_err_if_mirrored_px'] = float(np.abs(bl - fl).mean() + np.abs(br - fr).mean()) / 2

d = 3.1192049980163574
meta_tf = {
    'camera_angle_x': 0.3490658503988659, 'mesh_scale': 1.0,
    'frames': [
        {'file_path': 'view00_front.png', 'name': 'front',
         'transform_matrix': [[1, 0, 0, 0], [0, 0, -1, -d], [0, 1, 0, 0], [0, 0, 0, 1]]},
    ]}
POSES = {'back': [[-1, 0, 0, 0], [0, 0, 1, d], [0, 1, 0, 0], [0, 0, 0, 1]],
         'azim090': [[0, 0, 1, d], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
         'azim270': [[0, 0, -1, -d], [-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]}
for i, k in enumerate(KEYS[1:], 1):
    n = NAMES[k]
    meta_tf['frames'].append({'file_path': f'view0{i}_{n}.png', 'name': n, 'transform_matrix': POSES[n]})
(out / 'transforms.json').write_text(json.dumps(meta_tf, indent=2))
(out / 'prep.json').write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))
