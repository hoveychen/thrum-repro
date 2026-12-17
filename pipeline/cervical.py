"""Seat gingival margins against the actual enamel at the cervical line.

A small depth projection in each tooth's own frame gives the emergence
profile even when a premolar is hidden behind its neighbour in front view.
Widths, depths and tilt are those of the final assembled dental arch.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d,maximum_filter
from base import unit,ramp
from raster import raster,sample

def profile(observed,t,side,lower):
    # The upper and lower profiles are already oriented edge down.
    # Preserve the asymmetry in the photographic scallop around the neck.
    if observed is None:return np.zeros_like(t)
    v=observed['profile']
    v=v[v[:,1]>.02]
    if len(v)<5:return np.zeros_like(t)
    u=side*(t-.5)
    heights=np.interp(u,*v[np.argsort(v[:,0])].T)
    centered=.5*np.sqrt(np.maximum(.0,1.-(u*1.98)**2))
    return np.clip(heights-centered,-.09,.09)*ramp(.5,.32,abs(u))

def seat(arch,crown,index,side,start,size,t,band,observed):
    if index>4:return band
    w,h,edge=size
    sign=-1. if arch.lower else 1.
    k=arch.cfg.get('scallop',.18)
    pivot=side*(start+.5*w)
    ref=edge+sign*.51*h
    a,b,o=arch.place(pivot+np.array([-.45,.45,0.])*w,np.full(3,ref),np.full(3,-1.07))
    tangent=unit((b-a)*[1.,0.,1.])
    axis=np.array([-tangent[2],0.,tangent[0]])
    basis=np.stack([tangent,np.array([0.,sign,0.]),axis],axis=-1)
    vertices,uv,tri,colors=crown
    q=(vertices-o)@basis
    # The seated crown may be slightly shorter than the requested height
    # after fitting the bite. Follow the measured peak and proximal faces.
    left,bot,_=q.min(0);right,top,_=q.max(0)
    full=top-bot
    tx=t-.5
    u=(left+right)*.5+tx*(right-left)*side
    # A tapered shoulder rolls through the contact into the interdental
    # papilla. Clamp the unseen neck away from the incisal edge.
    slope=profile(observed,t,side,arch.lower)
    rise=(k+.06)*(.91 if arch.lower else 1.)
    crown_height=(.926 if not arch.lower else .90)-rise*(abs(tx)*2.)**2.12
    rim=bot+full*np.clip(crown_height+.73*slope,.54,.974)
    # Evaluate depth just inside the boundary, where edge bevels are
    # reliable. A small support disk spans the gap between adjacent masks.
    s=13.
    zero=np.array([129.,129.,0.])
    def screen(v):return v*[s,-s,1.]+zero
    _,_,z=raster(screen(q),tri,258)
    z=maximum_filter(z,13)
    xy=np.c_[u,rim-.31]
    tall=sample(z,xy*[s,-s]+zero[:2])
    local=(band-o)@basis
    active=tall>-6.
    tall=np.maximum(tall,local[:,2,2]-.86)
    strength=np.clip(.99-.16*max(0,index-2),.53,1.)
    scalar=strength*np.where(active,1.,.53)
    # Free gingiva turns around the enamel at the gum line. The narrow
    # shadow between the two surfaces is geometric and follows the tooth.
    goal=local.copy()
    goal[:,:7,1]=rim[:,None]+[-2.65,-.42,-.082,.27,.87,1.78,3.8]
    goal[:,:7,2]=tall[:,None]+np.array([-2.17,-.76,-.22,.075,.216,.07,-.32])
    if arch.lower:
        goal[:,3:7,2]+=[.175,.51,.84,.52]
    shape=.5+.5*np.cos(2.*np.pi*t)
    goal[:,:7,2]-=shape[:,None]*[.16,.22,.21,.17,.23,.17,.1]
    strength=np.array([.56,.94,1.,1.,.98,.83 if arch.lower else .51,.32])
    change=goal[:,:7]-local[:,:7]
    change[:,:,1]=np.clip(change[:,:,1],-2.67,1.6)
    change[:,:,2]=np.clip(change[:,:,2],-1.05,2.38 if arch.lower else 1.88)
    local[:,:7]+=change*scalar[:,None,None]*strength[None,:,None]
    return local@basis.T+o

def smooth(samples,lod):
    # The free edge is continuous across asymmetric, independently fitted
    # teeth. Sweep out any step where consecutive tooth frames meet.
    a=np.asarray(samples)
    b=gaussian_filter1d(a,.51 if lod else .83,axis=0,mode='nearest')
    return a+(b-a)*np.array([.77,.68,.75,.73,.75,.89,.92,.94,.61,.41,.42,.49,.58])[None,:,None]

