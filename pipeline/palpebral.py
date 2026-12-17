"""Contact between the two eyelids in the canonical annular topology.

Follow the actual subdivision rings so that each pose transports the whole
thickness of the wet rim. At the ends of the slit a shared canthal attachment
replaces two unrelated field samples. The blink has a common piecewise-linear
contact curve, including the two extra segments of the inferior arc.
"""
import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.ndimage import gaussian_filter1d
from base import ramp,subset
from conform import islands,neighbor

def chart(mesh,ring,center,lod):
    f,ft,tag=islands()
    ids=subset(f,ft,tag==0)[0]
    ix=np.searchsorted(ids,np.roll(ring,6))
    W=neighbor(len(mesh.v),mesh.f)
    if not lod:
        mid=[np.intersect1d(W[i].indices,W[j].indices)[0] for i,j in zip(ix,np.roll(ix,-1))]
        ix=np.c_[ix,mid].ravel()
    edge=np.c_[mesh.f.ravel(),np.roll(mesh.f,-1,1).ravel()]
    _,first,count=np.unique(np.sort(edge,axis=1),axis=0,return_index=True,return_counts=True)
    b=np.unique(edge[first[count==1]])
    inner=b[np.linalg.norm(mesh.v[b]-center,axis=1)<.215]
    layer=dijkstra(W,directed=False,unweighted=True,indices=inner,min_only=True,limit=25)
    rows=[ix]
    for j in range(3 if lod else 6):
        rows.append(np.array([W[i].indices[layer[W[i].indices]==layer[i]-1][0] for i in rows[-1]]))
    rows=rows[::-1]
    for j in range(8 if lod else 16):
        ring=[W[i].indices[layer[W[i].indices]==layer[i]+1] for i in rows[-1]]
        if any(len(i)!=1 for i in ring):break
        rows.append(np.ravel(ring))
    return np.array(rows)

def condition(mesh,ring,center,radius,lod,landmark=None,fit=None):
    ids=chart(mesh,ring,center,lod)
    sign=np.sign(center[0])
    side='Left' if sign>0 else 'Right'
    # All local measurements in model mm, x oriented towards the temple.
    axes=np.array([100.*sign,100.,100.])
    v=(mesh.v[ids]-center)*axes
    r,f=ids.shape
    d=f//28
    layer=2.*np.arange(r)[:,None]/d
    u=np.arange(f)/d
    upper=(u>0)&(u<13)
    lid=upper.astype(float)*2.-1.
    lid[(u==0)|(u==13)]=0.
    weights=ramp(20.,9.,layer)
    x,y,z=v.transpose(2,0,1)
    outward=ramp(5.35,2.4,abs(u-13.))[None,:]
    inward=ramp(3.9,.85,abs((u+14.)%28.-14.))[None,:]
    up=np.arange(13*d+1)
    low=np.r_[0,np.arange(1,13*d)+d,15*d]
    join=np.arange(15*d+1)
    at=np.interp(join,low,up)
    def recover(a):
        paired=.5*(a[up]+a[-low])
        return merge(paired)
    def merge(line):
        bottom=np.stack([np.interp(at,up,v) for v in line.T],1)
        return np.vstack([line,bottom[-2:0:-1]])
    # Handle a fragile, nearly tangent outer corner before any animation.
    taper=ramp(0,2.1,abs(u-13.))
    cushion=lid*taper*outward*weights
    v[:,:,1]+=.156*cushion
    # Regularise the inner bend longitudinally while leaving the lash roots
    # and attachment to the face in place.
    gain=.19*ramp(0.,2.3,layer)*ramp(6.6,2.,layer)
    v+=gain[:,:,None]*(gaussian_filter1d(v,.44*d,axis=1,mode='wrap')-v)
    blinker='eyeBlink'+side
    # The skin must converge before it reaches the equator of the globe.
    # Otherwise a square band of wet tissue is visible past the sclera.
    # The lateral canthus follows the landmark for *this* eye. Fade the
    # change over the entire thickness of the rim, into the temple.
    if landmark is not None:
        x0=np.clip(landmark[0],10.,13.)
        y0=np.clip(landmark[1],-2.85,.13)
        pinch=.667*ramp(x0-3.1,x0+1.86,x)*ramp(22.,7.,layer)
        # Apply the same compression to the neutral and isolated controls.
        # The seal is solved independently in the closed frame.
        shift=pinch*(y0-y)
        v[:,:,1]+=shift
        for k,a in mesh.shapes.items():
            if k==blinker:a[ids,1]-=shift/100.
            else:a[ids,1]*=1.-pinch
    mesh.v[ids]=center+v/axes
    # Carry expression and gaze along the entire closing rim. The private
    # aperture corrections and isolated narrowing release during a blink.
    for key,delta in mesh.shapes.items():
        if key==blinker or not np.any(abs(delta[ids])>1.e-8):continue
        off=delta[ids]*axes
        soft=gaussian_filter1d(off,.63*d,axis=1,mode='wrap')
        a=np.mean(soft[:min(r,4),:2*d],axis=(0,1))
        b=np.mean(soft[:min(r,4),12*d:15*d],axis=(0,1))
        bound=soft+(a-soft)*inward[:,:,None]+(b-soft)*outward[:,:,None]
        # Curl and lift stay independent on the exposed arcs.
        blend=weights*np.maximum(.135,np.maximum(inward,outward))
        off+=(bound-off)*blend[:,:,None]*[.28,1.,.26]
        if not (key.startswith('__lid_') or key in ('eyeSquint'+side,'eyeWide'+side)):
            shared=recover(gaussian_filter1d(off[0],.57*d,axis=0,mode='wrap'))
            common=np.mean(shared,axis=0)
            shared+=(common-shared)*.82
            off+=(shared[None,:,:]-off)*ramp(18.,4.,layer)[:,:,None]
        elif key=='eyeWide'+side:
            off*=.724
        delta[ids]=off/axes
    closed=v+mesh.shapes[blinker][ids]*axes
    curve=.5*(closed[0,up]+closed[0,-low])
    curve=gaussian_filter1d(curve,.54*d,axis=0,mode='nearest')
    # Preserve the measured shape of the closed lid. Round the curvature
    # where the medial and temporal tangent would otherwise turn back.
    xline=curve[:,0].copy()
    xline=np.maximum.accumulate(xline-.04*up/d)+.04*up/d
    curve[:,0]=xline
    curve[:,1]=gaussian_filter1d(curve[:,1],1.33*d)
    shared=merge(curve)
    closed+=(shared-closed[0])[None,:,:]*ramp(4.5,.0,layer)[:,:,None]*[.64,1.,.9]
    line=np.interp(closed[:,:,0],curve[:,0],curve[:,1])
    phase=np.minimum(abs(u-13.),abs((u+14.)%28.-14.))
    gap=(.004+.069*layer+.003*layer**2)*ramp(0.,2.,phase)
    safe=lid*np.maximum(lid*(closed[:,:,1]-line),gap)
    accept=ramp(22.,15.,layer)
    closed[:,:,1]+=(line+safe-closed[:,:,1])*accept
    # Resolve short reverse bends at the row where the upper hood unfolds.
    gain=ramp(2.,6.,layer)*ramp(22.,15.,layer)
    for _ in range(4):
        closed+=.38*gain[:,:,None]*(gaussian_filter1d(closed,1.05*d*.5,axis=0)-closed)
    closed[0]=shared
    # A finite gap between the two curves keeps coplanar faces out of
    # contact. Carry the entire rim in front of the swept corneal cap. A
    # straight edge between two contact samples can cut through a rotated
    # globe even when both endpoint vertices lie outside it.
    closed[0,:,1]+=lid*.00067
    lateral=np.abs(closed[:,:,0])
    clear=(.95 if not lod else 1.61)*ramp(16.7,9.,lateral)
    clear+=(.18 if not lod else .83)*ramp(8.,13.5,lateral)
    closed[:,:,2]+=clear*ramp(18.,3.,layer)
    # Roll the closing upper margin over the lower one. Apply the same
    # shear to both surfaces as a function of distance from their common
    # edge, preserving the seal while recessing the lower lid in profile.
    span=ramp(14.5,8.,lateral)
    hinge=ramp(0.,3.45,layer)*ramp(15.,6.,layer)
    closed[:,:,1]-=.675*span*ramp(15.,6.,layer)
    closed[:,:,2]+=span*hinge*(.145+.421*lid)
    if fit is not None and not lod:
        from closure import align_closed
        align_closed(fit,center,closed,layer,up,merge)
    mesh.shapes[blinker][ids]=(closed-v)/axes
    # Limit longitudinal inversions on a very short quad at the canthus.
    # This operator is linear, so it commutes with arbitrary control mixes.
    perimeter=ramp(0.,2.8,layer)*ramp(22.,20.,layer)
    quiet=ramp(5.2,12.,layer)
    tarsus=ramp(3.1,.55,layer)
    for a in [mesh.v,*mesh.shapes.values()]:
        fragment=a[ids]
        if not np.any(abs(fragment)>1.e-9):continue
        for _ in range(5 if not lod else 5):
            avg=gaussian_filter1d(fragment,.49*d if not lod else .632,axis=0)
            avg=gaussian_filter1d(avg,.34*d if not lod else .46,axis=1,mode='wrap')
            fragment+=perimeter[:,:,None]*(.224+.523*quiet[:,:,None]+.63*tarsus[:,:,None])*(avg-fragment)
        a[ids]=fragment
    # A finite wall thickness on either side of the common seam avoids
    # a crossing on the return behind each canthus. The attachment, lash
    # roots and actual edge of the seal are fixed points of this taper.
    cushion=ramp(5.5,2.,layer)*ramp(0,1.3,layer)*ramp(1.3,2.1,phase)*ramp(8.,4.,phase)
    mesh.shapes[blinker][ids,1]+=.00066*lid*cushion
    # A blink releases widening and narrowing independently for each eye.
    for control in ('eyeSquint','eyeWide'):
        key=control+side
        delta=np.zeros_like(mesh.v)
        delta[ids]=-mesh.shapes[key][ids]*ramp(22.,17.,layer)[:,:,None]
        mesh.shapes['__seal_'+key]=delta
    if fit is not None and not lod:
        from lid_envelope import close
        clearance=close(fit,mesh,ids,center,radius,side,up,low,merge)
        if hasattr(fit,'lid_report'):
            fit.lid_report[side]['neutral']['blinkReserveMm']=round(clearance,5)
    return ids

