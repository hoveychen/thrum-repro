"""Measure dense hair maps directly on the lossless turnaround pixels, without resampling."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from capture_set import roster
from hair_reference import VIEWS, check_map


def boundary(mask):
    return mask & ~cv2.erode(mask.astype('uint8'),np.ones((3,3),'uint8')).astype(bool)


def compare(a,b):
    # Report symmetric errors. IoU alone hides a missing isolated curl.
    edge,other=boundary(a),boundary(b)
    def distance(p,q):
        return cv2.distanceTransform((~q).astype('uint8'),cv2.DIST_L2,5)[p]
    err = np.r_[distance(edge,other),distance(other,edge)]
    if not len(err) or not other.any():
        return dict(iou=0.,px=None)
    return dict(iou=round(float((a&b).sum()/(a|b).sum()),5),
                medianPx=round(float(np.median(err)),2), p95Px=round(float(np.percentile(err,95)),2),
                withinTwoPx=round(float(np.mean(err<=2)),4))


def measure(folder,key):
    source = folder/(key+'.png')
    files = [folder/(key+'-'+alias+'.png') for alias in ('normal','depth')]
    for file in files:
        check_map(file,source)
    image = cv2.imread(str(source))
    n,z = [cv2.imread(str(f)) for f in files]
    # Input tiles are on white. Avoid including antialias halos. The
    # documented normal background requested here is black, depth white.
    hair = image.mean(axis=2)<187
    normal = n.max(axis=2)>100
    depth = z.min(axis=2)<210
    stats = dict(normal=compare(hair,normal),depth=compare(hair,depth))
    row = []
    for im in [image,n,z]:
        row.append(cv2.resize(im,(520,520),interpolation=cv2.INTER_AREA))
    return stats,np.hstack(row)


def report(name):
    folder = ROOT/'sources'/name/'hair'
    report = {}
    plates = []
    dest = ROOT/'proof/58-hair/reference'/name
    dest.mkdir(exist_ok=True,parents=True)
    for view in VIEWS:
        if all((folder/(view+'-'+m+'.png')).exists() for m in ['depth','normal']):
            stats,row = measure(folder,view)
            plates.append(row)
            report[view] = stats
            print(name,view,stats,flush=True)
    if not plates:
        raise ValueError('No complete hair observations for '+name)
    cv2.imwrite(str(dest/'perception.jpg'),np.vstack(plates),[cv2.IMWRITE_JPEG_QUALITY,94])
    (dest/'alignment.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    for name in roster(sys.argv[1:]):
        report(name)
