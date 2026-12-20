"""Post-process existing perception depth maps: replace the white (infinity)
background with the depth of the nearest subject pixel, panel by panel.

Same result as the remote encoder's extend_background() for maps produced
before that change. Copying the nearest non-white RGB equals decode ->
nearest-edge extension -> re-encode, because the palette is per pixel.

Usage: .venv/bin/python scripts/depth_extend_local.py vesd [--dry-run]
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from fleet_perception import cells  # noqa: E402

TAG = 'background extended outward from the subject edge locally (scripts/depth_extend_local.py; was white)'


def extend(rgb, box):
    x0, y0, x1, y1 = box
    sub = rgb[y0:y1, x0:x1]
    bad = (sub == 255).all(-1)
    if not bad.any() or bad.all():
        return 0
    idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
    rgb[y0:y1, x0:x1] = sub[tuple(idx)]
    return int(bad.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    d = ROOT/'sources'/a.name
    report = []
    for png in sorted(list(d.glob('**/*-depth.png')) + [d/'depth.png']):
        if not png.is_file():
            continue
        rec_path = png.with_suffix('.json')
        rec = json.loads(rec_path.read_text())
        if TAG in (rec.get('note') or ''):
            report.append(dict(file=str(png.relative_to(d)), skipped='already extended'))
            continue
        key = next(iter(rec['inputs']))
        ref = png.parent/key if (png.parent/key).is_file() else d/key
        rgb = np.array(Image.open(png).convert('RGB'))
        h, w = rgb.shape[:2]
        boxes = cells(ref, png.relative_to(d).with_suffix('')) or [[0, 0, w, h]]
        filled = sum(extend(rgb, b) for b in boxes)
        report.append(dict(file=str(png.relative_to(d)), cells=len(boxes), filled=filled,
                           fraction=round(filled/(w*h), 4), stillWhite=int((rgb == 255).all(-1).sum())))
        if a.dry_run:
            continue
        Image.fromarray(rgb).save(png, compress_level=3)
        rec['sha256BeforeExtend'] = rec['sha256']
        rec['sha256'] = hashlib.sha256(png.read_bytes()).hexdigest()
        rec['note'] = (rec.get('note') or '') + '; ' + TAG
        rec_path.write_text(json.dumps(rec, indent=2) + '\n')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
