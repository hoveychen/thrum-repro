"""Fit a per-channel tone curve that maps a Pixal3D texture onto the capture's colours.

usage: colormatch.py <overlay_dump_dir> <out_lut.json>
Reads pair-<view>.npz (cap, mr, cm, mm) written by overlay.py --dump for face/west/back/east,
pools the interior skin pixels both silhouettes cover (eroded 15 px, so edges and background
never enter), and matches per-channel quantiles 0.5..99.5 % (model -> capture). The curve is
made monotone, linearly extended to 0/255 and stored as a 3x256 uint8 LUT for convert_v2.py --lut.
Quantile matching only needs the two distributions, so small registration errors do not matter.
"""
import sys, json
from pathlib import Path
import numpy as np, cv2

d, out = Path(sys.argv[1]), Path(sys.argv[2])
C, M = [], []
for k in ('face', 'west', 'back', 'east'):
    z = np.load(d / f'pair-{k}.npz')
    m = cv2.erode((z['cm'] & z['mm']).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    C.append(z['cap'][m]); M.append(z['mr'][m])
C, M = np.concatenate(C).astype(float), np.concatenate(M).astype(float)
qs = np.linspace(.5, 99.5, 199)
lut, report = [], {}
for c in range(3):
    xm, xc = np.percentile(M[:, c], qs), np.percentile(C[:, c], qs)
    xm = np.maximum.accumulate(xm + np.arange(len(xm)) * 1e-6)
    xc = np.maximum.accumulate(xc)
    x = np.arange(256, dtype=float)
    y = np.interp(x, xm, xc)
    lo_s = (xc[10] - xc[0]) / max(xm[10] - xm[0], 1e-3); hi_s = (xc[-1] - xc[-11]) / max(xm[-1] - xm[-11], 1e-3)
    y = np.where(x < xm[0], xc[0] + (x - xm[0]) * lo_s, y)
    y = np.where(x > xm[-1], xc[-1] + (x - xm[-1]) * hi_s, y)
    y = np.clip(np.maximum.accumulate(y), 0, 255)
    lut.append(np.round(y).astype(int).tolist())
    report['RGB'[c]] = dict(model_median=float(np.median(M[:, c])), capture_median=float(np.median(C[:, c])))
out.write_text(json.dumps(dict(lut=lut, pixels=int(len(C)), views=['face', 'west', 'back', 'east'], medians=report)))
print(json.dumps(dict(pixels=int(len(C)), medians=report), indent=1))
