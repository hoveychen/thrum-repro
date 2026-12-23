"""Render a Tripo-convention target.glb with thrum's own rasteriser and overlay it on the capture views.

usage: overlay.py <sources/id> <target.glb> <outdir>
Cameras follow register.py (front: image x = -Z, y = -Y). west = nose to image left
(camera on -Z), east = nose to image right (camera on +Z), back = camera on -X.
Model silhouette is scaled/translated to the capture silhouette's height and bottom-centre;
the reported IoU therefore measures shape, not framing.
"""
import sys, json, subprocess, tempfile
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'pipeline'))
from raster import raster, interp, sample, read

src, glb, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
tmp = Path(tempfile.mkdtemp(dir=out))
subprocess.run(['node', str(REPO / 'scripts/unpack.mjs'), str(glb), str(tmp)], check=True, cwd=REPO)
v = np.fromfile(tmp / 'v.bin', 'f').reshape(-1, 3)
uv = np.fromfile(tmp / 'uv.bin', 'f').reshape(-1, 2)
f = np.fromfile(tmp / 'f.bin', 'i').reshape(-1, 3)
color = read(tmp / 'color.jpg')
print('vertices', len(v), 'faces', len(f), 'bbox', v.min(0).round(4), v.max(0).round(4), 'texture', color.shape)

VIEWS = {  # image-x axis, depth axis (toward camera)
    'face': (lambda p: -p[:, 2], lambda p: p[:, 0]),
    'west': (lambda p: -p[:, 0], lambda p: -p[:, 2]),
    'back': (lambda p: p[:, 2], lambda p: -p[:, 0]),
    'east': (lambda p: p[:, 0], lambda p: p[:, 2]),
}
N = 1600
def capture_mask(img):
    a = img.astype(np.int16)
    white = (a.min(-1) > 236) & (a.max(-1) - a.min(-1) < 14)
    from scipy import ndimage
    lab, _ = ndimage.label(white)
    border = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    fg = ~np.isin(lab, border[border > 0])
    lab2, n = ndimage.label(fg)
    if n > 1:
        s = ndimage.sum(fg, lab2, range(1, n + 1)); fg = lab2 == 1 + int(np.argmax(s))
    return ndimage.binary_fill_holes(fg)

report = {}
tiles = []
for k, (ax, dp) in VIEWS.items():
    cap = read(src / f'{k}.jpg')
    cm = capture_mask(cap)
    ys, xs = np.nonzero(cm)
    ch, cy1, cx = ys.max() - ys.min(), ys.max(), (xs.min() + xs.max()) / 2
    # render model at fixed scale, then fit to the capture silhouette
    x, y, z = ax(v), v[:, 1], dp(v)
    s = N * .9
    pos = np.c_[x * s + N / 2, -(y - .5) * s + N / 2, z]
    q, b, _ = raster(pos, f, N)
    m = q >= 0
    rgb = np.full((N, N, 3), 255, np.uint8)
    rgb[m] = sample(color, interp(uv, f, q[m], b[m]) * color.shape[0])
    my, mx = np.nonzero(m)
    k_s = ch / (my.max() - my.min())
    M = np.float32([[k_s, 0, cx - k_s * (mx.min() + mx.max()) / 2], [0, k_s, cy1 - k_s * my.max()]])
    H, W = cm.shape
    mm = cv2.warpAffine(m.astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST) > 0
    mr = cv2.warpAffine(rgb, M, (W, H), borderValue=(255, 255, 255))
    iou = float((mm & cm).sum() / (mm | cm).sum())
    both = mm & cm & mm[:, ::-1] & cm[:, ::-1]
    def ncc(a, b):
        a = cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 2)[both]
        b = cv2.GaussianBlur(cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 2)[both]
        a, b = a - a.mean(), b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
    report[k] = dict(iou=round(iou, 4), ncc_vs_capture=round(ncc(mr, cap), 4), ncc_vs_flipped_capture=round(ncc(mr, np.ascontiguousarray(cap[:, ::-1])), 4), model_px_outside=int((mm & ~cm).sum()), capture_px_uncovered=int((cm & ~mm).sum()))
    ov = (cap * .55 + mr * .45).astype(np.uint8)
    for mask, col in ((cm, (0, 200, 0)), (mm, (230, 0, 0))):
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(ov, cs, -1, col, 2)
    cv2.putText(ov, f'{k} IoU {iou:.3f}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .9, (0, 0, 0), 2)
    side = np.hstack([cap, mr, ov])
    cv2.imwrite(str(out / f'overlay-{k}.jpg'), side[:, :, ::-1])
    tiles.append(cv2.resize(ov, (int(ov.shape[1] * 600 / ov.shape[0]), 600)))
cv2.imwrite(str(out / 'overlay-all.jpg'), np.hstack(tiles)[:, :, ::-1])
(out / 'overlay.json').write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
