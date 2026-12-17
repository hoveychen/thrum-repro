"""Form the F/V articulation on the subject's own fixed upper incisors.

The source can show a toothy smile even when the prompt describes F.
Preserve the measured outline of the upper lip and both mouth corners.
Bend the lower roll against the dental edge on the subdivided surface.
Only the F corrective is changed. All distances below use model mm.
"""
import numpy as np
from base import ramp,subset,catmull
from conform import islands
from lip_rings import BOOTH,patch
from lip_seal import margins

def arch_edge(x,upper):
    # The low point along each crown sets the contact line. Use a short
    # neighbourhood to bridge the small valleys between adjacent crowns.
    xx=np.linspace(-16.,16.,65)
    yz=[]
    for u in xx:
        band=upper[abs(upper[:,0]-u)<1.9]
        if len(band)<5:continue
        y=np.min(band[:,1])
        edge=band[band[:,1]<y+.71]
        z=edge[:,2].max()
        yz.append([u,y,z])
    if not yz:return
    t,y,z=np.array(yz).T
    if t[-1]-t[0]<20:return
    g=np.exp(-.5*((x[:,None]-t)/2.05)**2)
    g/=np.maximum(1e-10,g.sum(1,keepdims=True))
    return np.c_[g@y,g@z]

def correct(fit,shapes,teeth):
    from articulation import pose_weights,sample_mesh
    key='__F'
    w=pose_weights().get('F',{})
    if key not in shapes or w.get(key,0.)<.6 or 'F' not in fit.studies:return
    upper=(teeth.v[np.linalg.norm(teeth.shapes['jawOpen'],axis=1)<.0001]-fit.dental_origin)*100
    pose=(sample_mesh(fit,w,shapes)-fit.dental_origin)*100
    f,ft,tag=islands()
    ids,_,q,_=subset(f,ft,tag==0)
    P,_=catmull(len(ids),q)
    lip,path=[strip[1:6] for strip in margins(ids,q,False,True)]
    p=(P@pose[ids])[path]
    ridge=path[np.argmax(p[:,:,1],axis=0),np.arange(path.shape[1])]
    wet=P[ridge]@pose[ids]
    x=wet[:,0]
    target=arch_edge(x,upper)
    central=abs(x)<7.
    if target is None or central.sum()<2:return
    width=.5*fit.studies['F']['mouth']['width']
    gain=ramp(min(22.,width*.89),min(12.1,width*.48),abs(x))
    # Leave space for the bevel and for the wet edge to roll around it.
    pre=target-wet[:,1:]+[.632,1.055]
    offset=np.clip(pre,[0.,-2.2],[5.3,.5])*gain[:,None]
    # Do not push this lower strip through an already closed upper lip.
    top=(P@pose[ids])[lip]
    line=top[np.argmin(top[:,:,1],axis=0),np.arange(lip.shape[1])]
    line=line[np.argsort(line[:,0])]
    opening=np.interp(x,line[:,0],line[:,1])-wet[:,1]
    offset[:,0]=np.minimum(offset[:,0],np.maximum(0.,opening-.45))
    # Solve per column. The response profiles run from the lining over
    # the wet and dry lip into the chin. Regularise the lateral curvature.
    knots=np.c_[BOOTH[0][:,15:20],BOOTH[1][:,18:14:-1]]
    carry=np.array([.7,.95,1.,1.05,1.13,1.23,1.03,.69,.41,.18,0.])
    turn=np.array([.66,.86,1.,1.,1.,.86,.65,.38,.2,.08,0.])
    field=np.zeros_like(pose)
    for k,response in enumerate((carry,turn)):
        A=np.zeros((len(pose),knots.shape[1]))
        for j,col in enumerate(knots.T):A[col,j]=response
        B=P[ridge]@A[ids]
        d2=np.diff(np.eye(B.shape[1]),2,axis=0)
        step=np.linalg.solve(B.T@B+.29*d2.T@d2+.02*np.eye(B.shape[1]),B.T@offset[:,k])
        field[:,k+1]=A@step
    # Turn the vermilion inward as it lifts. Decay through the chin.
    tuck=np.array([0.,0.,0.,.26,.55,.89,1.,.72,.42,.18,0.])
    for col in knots.T:
        field[col,2]-=tuck*np.clip(.34*field[col[2],1],0.,1.43)
    _,indices,_,lock,system=patch()
    field[indices]=system.solve(lock[:,None]*field[indices])
    shapes[key]+=field*(.01/w[key])
    return dict(liftMm=round(float(field[:,1].max()),3),
        rimAboveEdgeMm=np.round([np.median((wet[:,1]-target[:,0]+u*(P[ridge]@field[ids,1]))[central]) for u in (0,1)],3).tolist())

