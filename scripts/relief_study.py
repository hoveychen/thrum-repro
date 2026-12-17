"""Rebake just the two facial relief paths offline. Never change a published rig.

Keep the capture, registered cameras, expression maps, colour and roughness fixed.
Run after a fitted build, e.g. python scripts/relief_study.py ren ivar mara.
The maps can be previewed with matched.py --maps .cache/relief/fields.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import cv2
import numpy as np
from plate import ROOT, selection


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def statistics(folder, paths):
    # Evaluate only high-confidence frontal chart texels. Report detail power
    # and signed association with pigment edges, never an identity score.
    def rgb(p):
        return cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    src = folder/'scan'
    face = rgb(src/'zones.png')[:, :, 0] > 225
    face &= rgb(src/'confidence.png')[:, :, 0] > 225
    face &= cv2.imread(str(src/'valid.png'), 0) > 127
    face = cv2.erode(face.astype('uint8'), np.ones((9, 9), 'uint8')) > 0
    if not face.any():
        raise ValueError('No valid high-confidence face region')
    a = cv2.imread(str(folder/'maps/skin.jpg'), 0).astype('f')
    a -= cv2.GaussianBlur(a, (0, 0), 2.1)
    g = np.stack([cv2.Sobel(a, cv2.CV_32F, 1-k, k, ksize=3)[face]/8 for k in (0,1)], 1)
    result = dict(samples=int(face.sum()))
    vectors = []
    for mode, path in paths.items():
        n = rgb(path).astype('f')/127.5 - 1
        ns = n[face]
        vectors.append(ns/np.maximum(np.linalg.norm(ns,axis=1,keepdims=True),1.e-6))
        d = (n - cv2.GaussianBlur(n, (0, 0), 2.1))[face,:2]
        corr = np.sum(d*g)/max(float(np.linalg.norm(d)*np.linalg.norm(g)), 1.e-8)
        result[mode] = dict(fineSlopeRMS=float(np.sqrt((d**2).sum(1).mean())),
                            slopeVsColorGradient=float(corr), sha256=digest(path))
    angle = np.degrees(np.arccos(np.clip(np.sum(vectors[0]*vectors[1],axis=1), -1, 1)))
    result.update(medianDegrees=float(np.median(angle)), p95Degrees=float(np.percentile(angle,95)))
    return result


def compare(name, out):
    from anatomy import conform, face_shapes, head_mesh, skeleton
    from bake import bake_head
    from skincam import prep
    from skin import composite
    from skin_relief import MODES
    # conform reads the existing fitted identity. Redirect all subsequent writes
    # to an independent copy. Neither the published materials nor source scans
    # should depend on which test ran last.
    base = ROOT/'sources'/name
    if not (base/'scan/frontal/base.jpg').is_file():
        raise ValueError(f'{name} needs a fitted skin bake')
    fit = conform(name)
    if not fit.identity:
        raise ValueError('Run a fitted build first')
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        fit.d = shutil.copytree(base, Path(tmp)/'sources'/name)
        fit.cache = shutil.copytree(fit.cache, Path(tmp)/'scratch'/name)
        shapes = face_shapes(fit)
        mesh = head_mesh(fit, shapes, skeleton(fit.v)[0])
        paths, effects = {}, {}
        for mode in MODES:
            # The downstream reflectance and socket compensation use the normal
            # field when estimating colour. Record that interaction separately.
            fit.cfg['skinRelief'] = mode
            bake_head(fit, prep(fit)[0], fit.d/'scan/frontal', roots=False)
            composite(fit.d, fit, mesh)
            maps = fit.d/'maps'
            effects[mode] = {}
            for key in ('skin.jpg', 'base.jpg', 'orm.png'):
                reference, other = cv2.imread(str(base/'maps'/key)), cv2.imread(str(maps/key))
                diff = cv2.absdiff(reference, other)
                effects[mode][key] = dict(meanAbsVsPublished=float(diff.mean()),
                                          maxAbsVsPublished=int(diff.max()), sha256=digest(maps/key))
            # Only the normal is mounted by relief_render. The albedo and ORM
            # remain those of the original GLB in both arms of the A/B.
            dst = out/mode/name/'maps'
            dst.mkdir(exist_ok=True, parents=True)
            paths[mode] = dst/'normal.jpg'
            shutil.copyfile(maps/'normal.jpg', paths[mode])
        report = statistics(fit.d, paths)
        report['rebakeInteractions'] = effects
        report['sourceNormal'] = digest(base/'normal.png')
        report['sourceFront'] = digest(base/'front.png')
        (out/(name+'.json')).write_text(json.dumps(report,indent=2)+'\n')
        print(name, json.dumps(report), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='+')
    p.add_argument('--out',type=Path,default=ROOT/'.cache/relief')
    args = p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    os.environ['THRUM_OFFLINE'] = '1'
    sys.path.insert(0,str(ROOT/'pipeline'))
    for subject in selection(args.names):
        compare(subject,args.out.resolve())
