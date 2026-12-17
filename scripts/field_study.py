"""Paired offline solve. Change the sampling of training fields only.

Keep the camera frames, silhouettes, landmarks, cage, constraints, channel sign
test and both held-out 47 degree views identical. Never writes an identity.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import cv2
import numpy as np
from plate import ROOT, selection
sys.path.insert(0,str(ROOT/'pipeline'))
from conform import conform
from multifit import HELD, N, Observation, solve, depth_axis, unit, read, sample


def coordinates(field, xy):
    # Same pixel-centre convention as the area-reduced camera.
    return (xy + .5) * np.array(field.shape[1::-1]) / N - .5


class Native(Observation):
    def __init__(self, fit, key):
        super().__init__(fit,key)
        def file(layer):
            return fit.d/(layer+'.png' if key=='front' else f'scan/{key}-{layer}.png')
        if self.normal is not None:
            n=read(file('normal')).astype('f')/127.5-1
            self.full_n=cv2.GaussianBlur(n,(0,0),1.7)
            self.full_n[:,:,0]*=-1
        if self.depth is not None:
            self.full_d=depth_axis(read(file('depth')))

    def normal_at(self, xy):
        return unit(sample(self.full_n,coordinates(self.full_n,xy)) * np.float32(self.orientation))

    def depth_at(self, xy):
        return sample(self.full_d,coordinates(self.full_d,xy))


def run(name, out):
    results = {}
    fits = []
    for mode, cls in [('standard', Observation), ('native',Native)]:
        fit=conform(name,prior=True)
        report=solve(fit,observation=cls)
        fits.append(fit.v.copy())
        res=results[mode]=dict(displacementMm=report['displacementMm'],
                               start=report['iterations'][0]['holdout'],
                               final=report['iterations'][-1]['holdout'],
                               held={})
        for k in HELD:
            row=report['final'][k]
            res['held'][k]={item:row.get(item) for item in
                ('contourMeanMm','normalDeg','relativeDepthMm','landmarksMm','depthConfidence')}
    if results['standard']['start']!=results['native']['start']:
        raise RuntimeError('Held-out observations do not share the same starting point')
    delta=np.linalg.norm(fits[0]-fits[1],axis=1)*100
    results['maxChangeMm']=float(delta.max())
    results['heldChange']={k:round(v-results['standard']['final'][k],5)
                           for k,v in results['native']['final'].items()}
    (out/(name+'.json')).write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    print(name, results['heldChange'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='+')
    p.add_argument('--out',type=Path,default=ROOT/'.cache/fields')
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    os.environ['THRUM_OFFLINE']='1'
    for subject in selection(args.names):
        run(subject,args.out)
