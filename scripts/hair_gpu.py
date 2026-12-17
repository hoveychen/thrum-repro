"""Reconstruct strand centre lines from the viewer's binary files, independent of authoring."""
from types import SimpleNamespace
import numpy as np
from hair_segments import PosedStrands
from hair_contact import swept_edges,MAX_DRIVE
from hair_skin import coefficients,follow
from hair_strands import decode,positions


class ViewerStrands:
    def __init__(self,folder,profile,eye,head,v,tri,ears):
        pins,traits,tex,links=decode(folder,profile)
        root=profile['anchors']
        info=profile['strands']
        if pins[:,0].max()>=len(tri):
            raise ValueError('Strand pinned outside face topology')
        self.pins=pins[root['guides']:]
        self.tri=tri
        self.v=v
        self.p=positions(SimpleNamespace(eye=eye,head=head,v=v,tri=tri),profile,pins,tex)
        self.wind=np.asarray(info['wind'],'f')*1000
        self.amp=(tex[:,:,3]&1023).astype('f')/768.
        n,m=self.amp.shape
        phase=traits[:,0,None]*.21-np.linspace(0,.92,m,dtype='f')
        wave=np.stack((self.amp,self.amp*np.cos(phase),self.amp*np.sin(phase)),axis=-1)
        self.posed=PosedStrands(tri,self.p,links,wave,self.wind)
        margin=ears.distance_at(tri,self.pins[:,0],coefficients(self.pins))
        self.ear=ears.pinna
        self.meta=dict(format=info['format'],strandsSHA256=info['sha256'],rootsSHA256=root['sha256'],
                       observed=int((traits[:,3]>1.5).sum()),points=m,paths=n,
                       minMarginMm=round(float(margin.min()),4),onEar=int(self.ear[self.pins[:,0]].sum()))
        if self.meta['onEar'] or self.meta['minMarginMm']<2.74:
            raise ValueError('An individual strand root enters the pinna exclusion zone')

    def envelope(self,surf):
        flagged=spans=paths=0
        for start in range(0,len(self.p),8192):
            sl=slice(start,start+8192)
            safe=swept_edges(surf,self.p[sl],self.p[sl],self.amp[sl,:,None]*(self.wind*MAX_DRIVE))
            spans+=safe.size
            flagged+=int((safe<1.).sum())
            paths+=int((safe.min(1)<1.).sum())
        return dict(maxDrive=MAX_DRIVE,spans=spans,flaggedSpans=flagged,flaggedPaths=paths)

    def neutral(self,surf,loads,count):
        result=dict(**self.meta,drive={},envelope=self.envelope(surf))
        for load in loads:
            hit=surf.trace(self.p+self.amp[...,None]*(self.wind*load))
            result['drive'][str(load)]=count('fibres',hit,self.ear)
        print('Viewer strand sweep',result['envelope'],flush=True)
        return result

    def trace(self,surf,offset,drive,expected):
        hit,origins=self.posed.trace(surf,offset,drive)
        drift=float(np.linalg.norm(origins-expected,axis=1).max())
        keep=hit>=0
        return dict(fibres=int(keep.sum()),earFibres=int(self.ear[hit[keep]].sum())),drift

    def anchors(self,active):
        return follow(self.tri,active,self.pins)
