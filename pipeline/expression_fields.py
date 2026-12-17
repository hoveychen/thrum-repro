"""Fitting in the expression cameras, with separately registered surface fields.
The projected contour of the opening is independent of the outer vermilion.
"""
import numpy as np
import cv2
from scipy import sparse
from scipy.sparse.linalg import splu,spsolve
from scipy.ndimage import gaussian_filter1d
from pathlib import Path
from base import unit,ramp,normals
from observations import SAMPLES
from raster import read,sample,raster
from multifit import depth_axis,depth_scale
from fit_capture import calibration
from conform import mirror,UPPER,LOWER

def bind(stencils,p,m):
    """Attach the skin / vermilion boundary to sub-triangle positions at rest."""
    ids,S,t=stencils
    s=16.
    cy=np.mean(np.array(m['lips'])[1:3,20])
    a=(S@p[ids]-[0,cy,0])*[s,-s,1]+[720,454,0]
    q,b,z=raster(a,t,1440,908)
    xx=np.linspace(m['left'],m['right'],41)
    x,y=np.rint(np.c_[np.tile(xx,2),np.array(m['lips'])[[0,3]].ravel()-cy]*[s,-s]+[720,454]).astype(int).T
    if np.any(q[y,x]<0):raise ValueError('Neutral lip border outside calibrated front camera')
    tri=t[q[y,x]]
    weights=np.c_[1-b[y,x].sum(1),b[y,x]]
    P=sparse.csr_matrix((weights.ravel(),(np.arange(len(tri)).repeat(3),tri.ravel())),shape=(len(tri),S.shape[0]))
    return P@S

def expression_anchors(fit,pose,key,oblique):
    name=key+('-oblique' if oblique else '')
    path=fit.d/'performance'
    normal=path/(name+'-normal.png')
    if not oblique and not normal.exists():normal=fit.d/(key+'-normal.png')
    depth=path/(name+'-depth.png')
    if not normal.exists():return None
    if oblique:
        if 'obliqueMatrix' not in pose:return None
        M=np.array(pose['obliqueMatrix'])
        R,origin,_=calibration(fit,'obliqueLeft')
        translate=([0,fit.eye_y,fit.eye_z]-origin)*100
    else:
        M=np.array(pose.get('mouthMatrix',pose['matrix']))
        R=np.eye(3);translate=np.zeros(3)
    return normal,depth,M,R,translate

def image_normal(file,width=1024):
    # The low band shapes the geometry. The residual is reserved for the
    # dynamic tangent-space shader, avoiding double application.
    a=cv2.resize(read(file),(width,width),interpolation=cv2.INTER_AREA)
    return unit((cv2.GaussianBlur(a.astype('f'),(0,0),2.6)/127.5-1)*np.float32([-1,1,1]))

class FieldFit:
    def __init__(self,parent):
        self.p=parent
        self.fit=parent.fit
        self.sites=bind(parent.surface,parent.v,parent.neutral['mouth'])
        self.ids=parent.surface[0]
        self.where=parent.where[self.ids]
        # Map a neutral, visible colour boundary through the actual skin.
        D=sparse.csr_matrix((np.ones(len(self.ids)),(np.arange(len(self.ids)),self.where)),shape=(len(self.ids),len(parent.ids)))
        self.A=self.sites@D
        cross=np.tile(abs(SAMPLES),2)
        w=ramp(.997,.77,cross)
        self.border=sparse.diags(9.2*w)
        self.update=np.asarray((self.A.T@self.border).todense())
        force=parent.fixed.copy()
        force[force==7.5]=.08
        self.base=sparse.diags(parent.pin+.37*force)+3.6*parent.reg
        self.factor=splu((self.base+self.A.T@self.border@self.A).tocsc())
        S=parent.surface[1]
        self.ts=parent.surface[2]
        self.S=S@D
        self.edges=np.unique(np.sort(np.stack((self.ts,np.roll(self.ts,1,axis=1)),axis=2).reshape(-1,2),axis=1),axis=0)
        self.notes={}
    def outer(self,p,k):
        m=self.fit.studies[k]['mouth']
        neutral=self.p.neutral['mouth']
        a,u,l,b=np.array(m['lips'])
        x=np.linspace(m['left'],m['right'],41)
        # During eversion, the pigmented surface turns toward the light.
        # Its visible thickness is measured between the two separate masks.
        opened=ramp(1.6,9,m['aperture'])
        spread=ramp(1.01,1.25,m['width']/neutral['width'])
        lift=opened*(.31+.69*spread)
        e=.11*lift*ramp(.96,.61,abs(SAMPLES))
        a=u+(a-u)*(1.-e)
        b=l+(b-l)*(1.-.84*e)
        target=np.c_[np.tile(x,2),np.r_[a,b]]
        current=self.A@p[self.p.ids]
        err=target-current[:,:2]
        change=self.factor.solve(self.update@np.clip(err,-3.75,3.75))
        out=p.copy()
        out[self.p.ids,:2]+=change*[.89,.97]
        new=self.A@out[self.p.ids]
        mask=np.tile(abs(SAMPLES)<.89,2)
        report={'borderBeforeMm':np.mean(abs(err[mask,1])),'borderAfterMm':np.mean(abs((target-new[:,:2])[mask,1]))}
        for j,key in enumerate(('upper','lower')):
            q=slice(j*41+16,j*41+25)
            edge=np.mean([u,l][j][16:25])
            report[key+'Mm']=[abs(edge-np.mean(arr[q,1])) for arr in (target,current,new)]
        self.notes[k]=report
        return out
    def fields(self,p,k):
        parent=self.p;fit=self.fit
        pose=fit.studies[k]
        cage=p[parent.ids]
        hold=(self.S@cage)
        ns=normals(hold,self.ts)
        x,y,z=hold.T
        rel=y-parent.v[474,1]
        face=ramp(-28,-7,z)*ramp(52,37,abs(x))*ramp(45,28,abs(rel))
        # The same expression fields also measure the outer eye, brow
        # and cheek pad. Do not infer thickness from occluded socket rays.
        orbit=np.hypot((abs(x)-31.25)/18.7,y/10.8)
        cheek=ramp(-33,-9,z)*ramp(59,47,abs(x))*ramp(63,35,abs(y))*ramp(.91,1.58,orbit)
        face=np.maximum(face,.83*cheek)
        # Interior walls and silhouette pixels are constrained by contact.
        face*=ramp(.15,.55,ns[:,2])
        ref=parent.v[parent.ids]
        lx,ly,lz=(ref-parent.v[474]).T
        lock=ramp(13,23,abs(lx))*ramp(-17,-27,lz)
        pin=.58+3.1*parent.pin+7.5*lock
        pin+=.078*parent.fixed
        lhs=sparse.diags(pin)+4.*parent.reg
        rhs=np.zeros(len(parent.ids))
        seen=0
        for view in ('frontal','oblique','detail','rim-oblique','rim-profile'):
            ob=view=='oblique'
            lateral=view.startswith('rim-')
            local=view=='detail' or lateral
            if lateral:
                from returns import get,features,contour_y
                from oral_fields import fields
                mode=view[4:]
                sample_view=get(fit,k,mode)
                if not sample_view:continue
                q,M,B,R,origin=sample_view
                src=fields(fit.d,view)
                if not src:continue
                field,dep=src
                x0,y0=origin
                h,w=q.shape
                field=unit(cv2.GaussianBlur(field[y0:y0+h,x0:x0+w],(0,0),3.7))
                if dep is not None:dep=dep[y0:y0+h,x0:x0+w]
                coord=hold@R.T
                if mode=='profile':
                    ref=features(fit,k)
                    if not ref:continue
                    B=B-[0.,contour_y(fit,k,ref)]
                uv=(coord[:,:2]-B)@np.linalg.inv(M)
                hit,bar,zbuf=raster(np.c_[uv,coord[:,2]],self.ts,w,h)
                vis=(sample(zbuf,uv)<coord[:,2]+.83)&(ns@R[2]>.235)
                vis&=(uv.min(1)>11)&(uv[:,0]<w-12)&(uv[:,1]<h-12)
                usable=vis&(face>.045)&(abs(x)<45.)
            elif local:
                from oral_fields import panel
                field_set=panel(fit,k)
                if field_set is None:continue
                field,dep,project=field_set
                coord=hold;R=np.eye(3)
                uv=project(hold)
                field=unit(cv2.GaussianBlur(field,(0,0),3.7))
                center=project(np.array([[0,np.mean(np.array(pose['mouth']['lips'])[1:3,20])]]))[0]
                origin=np.floor(center/[1024,682.667])*[1024,682.667]
                pix=(uv-origin)*.625
                hit,bar,zbuf=raster(np.c_[pix,coord[:,2]],self.ts,640,427)
                vis=(sample(zbuf,pix)<coord[:,2]+.84)&(ns[:,2]>.23)
                vis&=(np.abs(pix-[320.,213.5])<[298.,198.]).all(1)
                usable=vis&(face>.15)&(abs(x)<39.)
            else:
                source=expression_anchors(fit,pose,k,ob)
                if source is None:continue
                normal,depth,M,R,move=source
                coord=(hold+move)@R.T
                uv=(coord[:,:2]-M[2])@np.linalg.inv(M[:2])*.5
                field=image_normal(normal)
                hit,bar,zbuf=raster(np.c_[uv,coord[:,2]],self.ts,1024)
                vis=(sample(zbuf,uv)<coord[:,2]+1.1)&(ns@R[2]>.29)&(uv.min(1)>0)&(uv.max(1)<1023)
                usable=vis&(face>.05)
            if usable.sum()<(44 if lateral else 100):continue
            obs=unit(sample(field,uv))
            expect=ns@R.T
            choices=[(1,1,1),(-1,1,1),(1,-1,1),(-1,-1,1)]
            def score(s):return np.median(((obs*s*expect).sum(1))[usable])
            orient=max(choices,key=score)
            if score(orient)<score(choices[0])+.022:orient=choices[0]
            target=(obs*orient)@R
            cos=np.clip(np.sum(ns*target,axis=1),-1,1)
            gate=usable&(cos>.48)&(target[:,2]>.19)
            edge0,edge1=self.edges.T
            ok=gate[edge0]&gate[edge1]
            a,b=edge0[ok],edge1[ok]
            direction=unit(target[a]+target[b])
            err=np.sum(direction*(hold[a]-hold[b]),axis=1)
            trust=(.62 if lateral else .46 if ob else .69 if local else 1.)*np.minimum(face[a],face[b])
            weight=(trust*np.minimum(cos[a],cos[b])**2)/(1.+(err/2.1)**2)
            A=sparse.diags(direction[:,2])@(self.S[a]-self.S[b])
            if lateral and dep is not None:
                # A profile depth is lateral. It can rank confidence in
                # sampled slopes, never push a lip forwards by itself.
                raw=sample(dep,uv)
                p0,p1,quality=depth_scale(raw[usable],coord[usable,2])
                dz=p0*raw+p1-coord[:,2]
                support=1/(1+(dz/4.5)**2)
                weight*=1-quality*(1.-np.minimum(support[a],support[b]))
            w=weight*1.98
            lhs+=A.T@sparse.diags(w)@A
            rhs-=A.T@(w*np.clip(err,-1.7,1.7))
            report={'normalSign':orient,'support':int(usable.sum()),'medianAngle':float(np.degrees(np.median(np.arccos(cos[usable]))))}
            if not local:dep=depth_axis(cv2.resize(read(depth),(704,704),interpolation=cv2.INTER_AREA)) if depth.is_file() else None
            if dep is not None:
                raw=sample(dep,uv if local else uv*(704/1024))
                p0,p1,quality=depth_scale(raw[usable],coord[usable,2])
                dz=p0*raw+p1-coord[:,2]
                weight=face*gate*quality/(1+(dz/4.5)**2)
                A=self.S*R[2,2]
                w=(.053 if local else .083)*weight
                lhs+=A.T@sparse.diags(w)@A
                rhs+=A.T@(w*np.clip(dz,-3,3))
                report.update(depthConfidence=quality,depthDeviation=float(np.median(abs(dz[usable]))))
            self.notes[k][view]=report
            seen+=1
        if not seen:return p
        depth=np.clip(spsolve(lhs.tocsc(),rhs),-1.42,1.42)
        out=p.copy()
        out[parent.ids,2]+=depth*parent.mask
        self.notes[k]['maxAdjustmentMm']=float(abs(depth).max())
        return out

