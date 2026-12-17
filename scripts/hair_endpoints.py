"""Cross-check hidden depth recovery on paired strokes in an exported groom.

Hold the attachment and the tangent fixed. Hide the remaining depth known
from the second view and compare the old tangent extension with the estimate
from neighbouring locks. This is a conditional, in-sample diagnostic. The
root, contacts and carrier guides have already been fitted to these views.
A second count describes straight tips in the *actual* one-view curves.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from base import unit
from capture_set import digest,roster
from workflow import write
from hair_projection import length,extrapolate,Support


def errors(path,target,axis):
    difference=abs(path[:,axis]-target[:,axis])
    direction=unit(np.diff(path,axis=0))-unit(np.diff(target,axis=0))
    return [difference.mean(),difference[-1],np.linalg.norm(direction,axis=1).mean()]


def straight(path,axis):
    """Report a long nearly straight projection, without judging style or failing the fit."""
    tip=path[len(path)//2:][:,[axis,1]]
    deviation=np.linalg.svd(tip-tip.mean(0),compute_uv=False)[1]/np.sqrt(len(tip))
    return bool(np.ptp(tip[:,1])>18. and deviation<.38)


def withheld(support,guide,start,axis):
    target=guide[start:]
    known=[2-axis,1]
    distance=length(target[:,known])
    if distance[-1]<.28*support.span:return
    slope=unit(target[0]-guide[start-2])[axis]
    prior=target.copy()
    prior[:,axis]=target[0,axis]+extrapolate(distance,slope)
    corrected=support.turn(prior,axis,slope)
    if corrected is None:corrected=prior
    if not np.isfinite(corrected).all() or not np.array_equal(target[:,known],corrected[:,known]):
        raise ValueError('Invalid projection of a measured hair trace')
    return [errors(candidate,target,axis) for candidate in (prior,corrected)]


def summary(data):
    result={'testedDirections':len(data)}
    if not data:return result
    values=np.asarray(data)
    for k,i in [('tangent',0),('neighbours',1)]:
        def aggregate(method):
            return dict(zip(('depthMm','tipMm','tangentChord'),method(values[:,i],axis=0).round(5).tolist()))
        result[k]=dict(mean=aggregate(np.mean),median=aggregate(np.median))
    delta=values[:,1,1]-values[:,0,1]
    result['tipCounts']=dict(improved=int((delta<-.001).sum()),worse=int((delta>.001).sum()),
                            unchanged=int((abs(delta)<=.001).sum()))
    return result


def measure(work,name):
    folder=work/'exports'/name/'hair'
    source=folder/'master.npz'
    meta=json.loads((folder/'hair.json').read_text())
    span=json.loads((work/'web/public/characters'/name/'asset.json').read_text())['ipd']*1000
    with np.load(source) as g:
        guide=g['points']
        released=g['release']
        use=(g['observed']==0)&~g['fine']&(released==0)
    volume=meta.get('volume',{}) or {}
    strokes=volume.get('separateStrokes',{}).get('guides',[])
    report=dict(master=digest(source),state='unavailable',carrierCount=int(use.sum()))
    if use.sum()<24 or not strokes:return report,[]
    support=Support(guide[use],span)
    data=[]
    singles=[]
    for i,views,frac,_ in strokes:
        start=max(2,int(round(released[i]*(guide.shape[1]-1))))
        if start>=guide.shape[1]-4:continue
        for v,_ in views:
            axis=0 if v%2 else 2
            if len(views)==1:
                if length(guide[i,start:][:,[2-axis,1]])[-1]>=.28*span:
                    singles.append(straight(guide[i,start:],axis))
            elif len({view%2 for view,_ in views})==2:
                test=withheld(support,guide[i],start,axis)
                if test is not None:data.append(test)
    report.update(state='measured',oneView=len(singles),longStraightEnds=sum(singles),
                  depthFit=volume.get('singleViewDepth'),**summary(data))
    return report,data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names',nargs='+')
    parser.add_argument('--work',type=Path,default=ROOT)
    parser.add_argument('--out',type=Path,required=True)
    opt=parser.parse_args()
    data=[]
    items={}
    for name in roster(opt.names):
        items[name],rows=measure(opt.work,name)
        data+=rows
    combined=summary(data)
    write(opt.out,dict(scope=__doc__,subjects=items,aggregate=combined))
    print(combined)


if __name__=='__main__':main()
