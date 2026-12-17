"""Audit actual Three.js shaft positions, independently skinned roots and motion.

The viewer recomputes a local hair frame at every sample. Sweep the
triangles between the returned buffers against all five moving surfaces.
An interval is a chord between evaluated poses, not an analytic guarantee
for arbitrary weights. This audit cannot measure a shading change.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from base import unit
from beard_motion import (Anatomy,rest_frame,ribbons,topology,trim,sweep,ROOT_SKIP_MM,
                         viewer_sequence,viewer_id,schedule_id,verified_runtime)
from capture_set import digest
from workflow import write


def buffers(folder,frames):
    with subprocess.Popen(['node',ROOT/'scripts/beard_pose.mjs',folder],cwd=ROOT,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        try:
            proc.stdin.write(json.dumps(frames,allow_nan=False).encode())
            proc.stdin.close()
            for _ in frames:
                line=proc.stdout.readline()
                if not line:raise ValueError('Viewer did not return every frame')
                header=json.loads(line)
                count=header['count']
                edges=np.frombuffer(proc.stdout.read(24*count*4),'<f4').reshape(count,4,2,3)
                if not np.isfinite(edges).all():raise ValueError('Nonfinite viewer positions')
                yield header,edges.astype(float)
            if proc.stdout.read() or proc.wait():raise ValueError('Unexpected viewer stream')
        finally:
            if proc.poll() is None:proc.kill()


def audit(folder,mode):
    info=json.loads((folder/'asset.json').read_text())
    scale=info['pupilSpanMm']/info['ipd']
    origin=np.asarray(info['eye'])*scale
    frames=viewer_sequence(mode,info['subject'].get('performance')!='quiet')
    revision=viewer_id()
    anatomy=Anatomy(folder/'lod0.glb',scale)
    from beard_motion import stride
    rows=np.fromfile(folder/'beard.bin',dtype='<f4').astype(float).reshape(-1,stride(info['beard']['format']))
    indices=topology(anatomy,len(rows))
    version=info['beard']['format']
    rest=rest_frame(anatomy.pos,anatomy.face,rows,version)
    count=len(rows)
    previous=None
    positions=[]
    by_interval=[]
    touched=np.zeros(count,bool)
    turns=slip=error=drift=0.
    worst=-1
    for i,(meta,edges) in enumerate(buffers(folder,frames)):
        if meta['count']!=count:raise ValueError('Changing strand count')
        p=anatomy.pose(meta['weights'])
        edges+=origin
        expected=ribbons(p,anatomy.face,rows,rest)
        slip=max(slip,meta['slip'])
        error=max(error,np.linalg.norm(edges-expected,axis=-1).max())
        vector=edges[:,-1].mean(1)-edges[:,0].mean(1)
        if previous is None:
            lengths=np.linalg.norm(vector,axis=1)
        else:
            angle=np.rad2deg(np.arccos(np.clip(np.sum(previous*unit(vector),axis=1),-1.,1.)))
            if angle.max()>turns:turns,worst=angle.max(),i-1
            drift=max(drift,abs(np.linalg.norm(vector,axis=1)-lengths).max())
        previous=unit(vector)
        positions.append(np.vstack([p,trim(edges).reshape(-1,3)]))
        if len(positions)>=12 or i==len(frames)-1:
            j=np.arange(len(positions)-1)
            mask=sweep(positions,indices,np.c_[j,j+1],len(anatomy.tri))
            touched|=mask.any(0)
            by_interval.extend(mask.sum(1).tolist())
            positions=positions[-1:]
    return dict(mode=mode,format=version,mesh=digest(folder/'lod0.glb'),sha256=digest(folder/'beard.bin'),
                schedule=schedule_id(frames),viewer=revision,
                frames=len(frames),roots=count,parts=anatomy.parts,
                rootComparisons=count*len(frames),vertexComparisons=count*len(frames)*8,
                shaftIntervals=count*len(by_interval),rootSkipMm=ROOT_SKIP_MM,
                maxRootSlipMm=float(slip),maxBufferErrorMm=float(error),
                maxLengthChangeMm=float(drift),maxStepDegrees=float(turns),peakStep=worst,
                contacts=sum(by_interval),flaggedRoots=int(touched.sum()),
                contactsByInterval=by_interval)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--mode',choices=('mix','smile','turn'),default='mix')
    parser.add_argument('--out',type=Path,required=True)
    opt=parser.parse_args()
    result=audit(opt.folder.resolve(),opt.mode)
    write(opt.out,result)
    print(json.dumps({k:v for k,v in result.items() if k!='contactsByInterval'}))
    try:
        verified_runtime(result,json.loads((opt.folder/'asset.json').read_text()),opt.mode)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
