"""Audit local beard detection and flat attachment on independent texture samples.

Use the same fixtures, input digests and pupil calibration on both versions.
A flat attachment tests spatial support, length and colour. It cannot test the
profile or the behaviour of the groom on the moving, curved jaw.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tests'))
from facial_growth import CASES,fixture


def samples(seed,count):
    rng=np.random.default_rng(seed)
    for i in range(count):
        yield dict(seed=int(rng.integers(10_000,10**9)),
                   lighting=round(float(rng.uniform(-1.,1.)),3),
                   scale=round(float(rng.uniform(.78,1.42)),3))


def compare(truth,mask):
    matched=int(np.count_nonzero(truth&mask))
    guess=int(mask.sum())
    actual=int(truth.sum())
    return dict(truth=actual,detected=guess,overlap=matched,
                recall=round(matched/actual,5) if actual else None,
                precision=round(matched/guess,5) if guess else None)


def inspect(detector,kind,params):
    rgb,q,truth=fixture(kind,**params)
    h=hashlib.sha256(rgb.tobytes()+q.tobytes()+truth.tobytes()).hexdigest()
    d=detector.evidence(rgb,q)
    active=bool(d['report']['active'])
    mask=(d['weight']>.14)&active
    scores=compare(truth,mask)
    height,width=truth.shape
    p=np.array([[0.,0.,0.],[width,0.,0.],[0.,height,0.],[width,height,0.]])
    triangles=np.array([[0,1,2],[2,1,3]])
    pixels=p[:,:2]@d['axes']+d['origin']
    roots=detector.bind(d,p,triangles,pixels)
    rows=dict(count=len(roots),insideLipGuard=int((mask&(d['margin']<=2.8)).sum()))
    if len(roots):
        a,b,c=p[triangles[roots[:,0].astype(int)]].transpose(1,0,2)
        xy=a+(b-a)*roots[:,1:2]+(c-a)*roots[:,2:3]
        x,y=np.rint(xy[:,:2]).astype(int).T
        within=truth[y,x]
        rows['insideTruth']=int(within.sum())
        rows['inGuard']=int((d['margin'][y,x]<=2.8).sum())
        rows['p95LengthMm']=round(float(np.percentile(roots[:,5],95)),4)
        rows['medianRGB']=np.median(roots[:,9:12],axis=0).round(1).astype(float).round(1).tolist()
    return dict(case=kind,**params,sha256=h,active=active,**scores,flat=rows)


def group(items):
    def ratio(a,b):
        n=sum(x[b] for x in items)
        return round(sum(x[a] for x in items)/n,4) if n else None
    return dict(n=len(items),present=sum(bool(x['truth']) for x in items),
                active=sum(x['active'] for x in items),
                attached=sum(bool(x['flat']['count']) for x in items),
                roots=sum(x['flat']['count'] for x in items),
                inGuard=sum(x['flat'].get('inGuard',0) for x in items),
                recall=ratio('overlap','truth'),precision=ratio('overlap','detected'))


def run(detector,options):
    rows=[inspect(detector,k,p) for p in samples(options.seed,options.count) for k in CASES]
    totals={k:group([x for x in rows if x['case']==k]) for k in CASES}
    for key,value in totals.items():
        print(key,value,flush=True)
    return dict(seed=options.seed,rounds=options.count,
                detector=hashlib.sha256(Path(detector.__file__).read_bytes()).hexdigest(),
                cases=totals,rows=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pipeline',type=Path,default=ROOT/'pipeline')
    parser.add_argument('--seed',type=int,default=20261217)
    parser.add_argument('--count',type=int,default=5)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.count<1:parser.error('Need at least one sample set')
    if not (args.pipeline/'beard.py').is_file():parser.error('Missing detector')
    sys.path.insert(0,str(args.pipeline.resolve()))
    import beard
    report=run(beard,args)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
