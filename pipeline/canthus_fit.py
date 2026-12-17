"""Close residual wedges between the temporal eyelids and their target arcs."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import triangles,ramp
from orbital import visible,X,surface
from palpebral import chart
from articulation import pose_weights


def pinch(points,rings,sign,source,current):
    """Compress an entire lid section about the aperture's centre.

    Moving only the two outside curves can poke the lining through them.
    A positive, bounded vertical scale also carries the buried return.
    """
    top,bot=gaussian_filter1d(current,1.52,axis=1)
    target=gaussian_filter1d(source,1.52,axis=1)
    x,y,z=points[rings].transpose(2,0,1)
    outward=x*sign
    layer=2.*np.arange(rings.shape[0])[:,None]/(rings.shape[1]/28.)
    amount=ramp(4.4,9.3,outward)*ramp(15.,11.25,outward)*ramp(19.,7.,layer)
    middle=np.interp(outward,X,(top+bot)*.5)
    narrow=np.clip((top-bot-(target[0]-target[1]))/np.maximum(2.42,top-bot),-.083,.325)
    axis=target.mean(0)-.5*(top+bot)
    offset=np.interp(outward,X,np.clip(axis,-.34,.34))
    shift=offset-np.interp(outward,X,narrow)*np.clip(y-middle,-3.6,3.6)
    lift=np.clip(shift,-.69,.69)*amount*.76
    lift=gaussian_filter1d(lift,.72,axis=1,mode='wrap')
    slide=-lift*(y+.5*lift)/np.maximum(z,7.5)*ramp(2.,7.,z)
    return np.stack((lift*0.,lift,slide),axis=-1)


def fit_side(fit,mesh,center,side,rings,sign,tri,depth):
    bank=pose_weights()
    report=fit.lid_report[side]
    import bpy
    from mathutils.bvhtree import BVHTree
    local=(mesh.v-center)*[100*sign,100,100]
    area=local[tri].mean(1)
    keep=(abs(area-[10.,0.,6.])<[12.,13.,17.]).all(1)
    ids,faces=np.unique(tri[keep],return_inverse=True)
    faces=faces.reshape(-1,3).tolist()
    sets=[set(face) for face in faces]
    def safe(p):
        tree=BVHTree.FromPolygons(p.tolist(),faces,all_triangles=True)
        return not any(i<j and sets[i].isdisjoint(sets[j]) for i,j in tree.overlap(tree))
    def reserve(key,proposed):
        # Keep a motion reserve behind the visible edge. Check the
        # whole return against the corneal side of the upper fold.
        checks=[bank[key]]
        if key=='neutral':
            checks+=list(bank.values())
            checks+=[{k+side:1.} for k in ('eyeSquint','eyeWide','eyeLookOut','eyeLookIn')]
        start=(mesh.v[ids]-center)*100.
        change=np.zeros_like(mesh.v)
        change[rings]=proposed
        scale=1.
        for weights in checks:
            if weights.get('eyeBlink'+side,0.)>.9:continue
            p=start+sum(d[ids]*(100*weights[k]) for k,d in mesh.shapes.items() if weights.get(k))
            while scale>.2 and not safe(p+change[ids]*(scale*1.16)):
                scale*=.78
        return scale if scale>.2 else 0.
    base=(mesh.v-center)*100.
    for key in ['neutral',*(k for k in report if k!='neutral')]:
        w=bank[key]
        channel='__lid_'+key
        if key!='neutral':
            if channel+side in mesh.shapes:channel+=side
            if channel not in mesh.shapes or w.get(channel,0.)<.6:continue
        pos=base+sum(d*(100*w[k]) for k,d in mesh.shapes.items() if w.get(k))
        target=fit.eyeTraces[key,side][0]
        shift=np.zeros((*rings.shape,3))
        for _ in range(2 if key=='neutral' else 1):
            arc=visible(pos,tri,depth,sign)
            if arc is None:break
            change=pinch(pos,rings,sign,target,arc)
            pos[rings]+=change
            shift+=change
        fraction=reserve(key,shift)
        shift*=fraction
        report[key]['temporalScale']=round(fraction,3)
        if key=='neutral':
            base[rings]+=shift
            mesh.v[rings]+=.01*shift
            mesh.shapes['eyeBlink'+side][rings]-=.01*shift
        else:
            mesh.shapes[channel][rings]+=shift*(.01/w[channel])

