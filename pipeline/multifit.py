"""One coupled, regularised surface solve for all calibrated neutral views.

Internal distances in this module are model millimetres. Each iteration
rasterizes the current subdivided head. Only visible samples vote, and each
view keeps a separate uncertainty estimate. A withheld oblique pair measures
generalisation. The dense sculpt registration supplies the shape prior.
"""
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.ndimage import gaussian_filter1d
import cv2,json
from base import unit,normals,catmull,triangles,subset,ramp
from conform import islands,mirror,neighbor
from raster import read,raster,sample,interp
from fit_capture import CAMERAS,calibration
from cameras import project
from field_basis import estimate,rotate,angular

N=704
HELD=('obliqueLeft','obliqueRight')
def reduce_img(file):
    return cv2.resize(read(file),(N,N),interpolation=cv2.INTER_AREA)

def external(mask):
    contours=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
    out=np.zeros(mask.shape,'uint8')
    if contours:cv2.drawContours(out,[max(contours,key=cv2.contourArea)],-1,1,-1)
    return out

def signed(mask):
    return cv2.distanceTransform(mask,cv2.DIST_L2,5)-cv2.distanceTransform(1-mask,cv2.DIST_L2,5)

def depth_axis(rgb):
    # Invert the prescribed palette up to an unknown camera scale and
    # distance. Different images do not constitute a metric depth sensor.
    stops=np.float32([[0,0,0],[128,0,0],[255,0,0],[255,128,0],[255,255,0],
        [128,255,0],[0,255,0],[0,255,128],[0,255,255],[0,128,255],
        [0,0,255],[128,0,255],[255,0,255],[255,128,204],[255,192,218]])
    axis=np.float32([0,.38,.8,1.28,1.83,2.47,3.23,4.14,5.28,6.73,8.71,11.6,16.5,27.4,50])
    from scipy.spatial import cKDTree
    t=np.arange(0,14.01,.003)
    colors=np.stack([np.interp(t,np.arange(len(axis)),line) for line in stops.T],-1)
    uniq,idx=np.unique((rgb.astype('uint32')@[65536,256,1]).ravel(),return_inverse=True)
    colors_in=np.array([(uniq>>16)&255,(uniq>>8)&255,uniq&255]).T
    dist,id_=cKDTree(colors).query(colors_in)
    depth=-np.interp(t[id_],np.arange(len(axis)),axis)
    return np.float32(depth[idx].reshape(rgb.shape[:2]))

def depth_scale(raw,target):
    # IRLS, calibrated once against the registered sculpt. Flat, flipped or
    # unreliable predictions receive no geometric weight.
    mid=np.median(raw)
    x=raw-mid
    if len(x)<100 or np.std(x)<.002:return (0.,0.,0.)
    A=np.c_[x,np.ones_like(x)]
    w=np.ones_like(x)
    for _ in range(5):
        a,b=np.linalg.lstsq(A*w[:,None],target*w,rcond=None)[0]
        w=(1+((target-a*x-b)/8)**2)**-.5
    error=np.median(abs(a*x+b-target))
    quality=ramp(13.,3.,error)*float(a>0)*ramp(.3,.85,np.corrcoef(raw,target)[0,1])
    return float(a),float(b-mid*a),float(np.nan_to_num(quality))

def mask_rgb(rgb):
    return external((np.ptp(rgb,axis=2)>17)&(rgb.min(axis=2)<209))

def median(a):
    return round(float(np.median(a)),4) if len(a) else None

# These points identify a fixed anatomical site, unlike the moving silhouette.
SITES=[(133,168),(135,6),(294,4),(317,2),(474,13),(493,14),(455,0),(496,17),
       (733,199),(7191,291),(7086,327)]
class Observation:
    def __init__(self,fit,key):
        self.key=key
        self.use=key not in HELD
        self.factor={'front':2.8,'face':.68,'above':.69,'below':.68,'back':.69}.get(key,1.)
        s=fit.d/'scan'
        if key=='front':
            prefix=lambda t:fit.d/(t+'.png')
            self.cam=(np.eye(3), np.array([0,fit.eye_y,fit.eye_z]),fit.scale*N/2048)
            self.shift=fit.center*N/2048-(N/2-.5)
            photo=fit.d/'front.png'
        else:
            prefix=lambda t:s/(key+'-'+t+'.png')
            self.cam=calibration(fit,key,N)
            self.shift=np.zeros(2)
            photo=s/(key+'.png')
        self.px=self.cam[2]*.01
        self.r=self.cam[0]
        self.mask=None
        if prefix('mask').exists():
            lab=reduce_img(prefix('mask'))
            self.mask=external(lab.max(2)>144)
            self.segment=np.uint8(np.argmax(lab,-1)+1)*(lab.max(2)>144)
        if key!='front':
            image_mask=mask_rgb(reduce_img(photo))
            # The albedo border is an independent check on segmentation.
            if self.mask is None or np.mean(abs(self.mask.astype(float)-image_mask))>.035:
                self.mask=image_mask
            guide=s/('target-'+key+'.jpg')
            if guide.exists():
                orig=mask_rgb(reduce_img(guide))
                def center(m):
                    y,x=np.nonzero(m)
                    p=x[(y>.22*N)&(y<.56*N)]
                    if not len(p):return np.array([N/2,0])
                    return np.r_[np.percentile(p,[.1,99.9]).mean(),np.percentile(y,.1)]
                self.shift=np.clip(center(self.mask)-center(orig),-2.7*self.px,2.7*self.px)
        self.sdf=cv2.GaussianBlur(signed(self.mask),(0,0),1.2)/self.px
        self.gradient=unit(np.stack(np.gradient(self.sdf)[::-1],-1))
        self.normal=None
        self.orientation=None
        self.bias=None
        self.landmark_ids=None
        self.landmark_confidence=0.
        if prefix('normal').is_file():
            x=reduce_img(prefix('normal')).astype('f')/127.5-1
            self.normal=unit(cv2.GaussianBlur(x,(0,0),1.7)*np.float32([-1,1,1]))
        self.depth=depth_axis(reduce_img(prefix('depth'))) if prefix('depth').exists() else None
        self.affine=None
        self.lm=None
        marks=photo.with_suffix('.points.json')
        if marks.is_file():
            lm=np.asarray(json.loads(marks.read_text())['points'])
            if len(lm)==478:
                self.lm=lm[:,:2]*(N/2048)
                # The detector extrapolates an invisible iris near profile.
                # Trust neither its interocular width nor its inferred far lip.
                span=fit.cfg.get('pupilSpanMm',62.5)
                iris=np.linalg.norm(self.lm[468]-self.lm[473])/self.px
                projected=abs(self.r[0,0])*span
                self.landmark_confidence=float(ramp(.13,.41,abs(self.r[0,0]))*
                                               ramp(10.,2.,abs(iris-projected)))
        self.origin=fit.eye_y

    def freeze(self,initial):
        """Use the exact convention and depth gauge from the first iteration."""
        if self.normal is not None and 'normalSign' in initial:
            self.orientation=initial['normalSign']
            self.normal*=self.orientation
            self.bias=initial.get('normalCalibration',{'degrees':0.})
        if 'depthAffine' in initial:self.affine=tuple(initial['depthAffine'])
        self.landmark_ids=initial.get('landmarkIds')

    def project(self,v):
        out=project(v,self.cam,N)
        out[:,:2]+=self.shift
        return out

    def normal_at(self, xy):
        return unit(sample(self.normal, xy))

    def depth_at(self, xy):
        return sample(self.depth, xy)

    def equations(self,surface,collect=True):
        # Linear functions of the unknown normal offsets in the original cage.
        M=surface.M; v=surface.v; t=surface.tri
        self.rows=[]
        pos=self.project(v)
        q,b,depth=raster(pos,t,N)
        ok=q>=0
        meta={'role':'solve' if self.use else 'holdout','shiftPx2048':(self.shift*2048/N).round(3).tolist(),
              'pixelsPerMm2048':round(float(self.px*2048/N),4)}
        def add(A,rhs,weight):
            if collect and self.use:
                w=np.sqrt(weight*self.factor)
                self.rows.append((A.multiply(w[:,None]).tocsr(),w*rhs))
        # Sample the external contour. The internal cuts for eyes and mouth
        # are open surfaces, not holes in a reference silhouette.
        contour=external(ok)
        ring=(contour-cv2.erode(contour,np.ones((3,3),'B')))>0
        y,x=np.nonzero(ring&ok)
        tri=t[q[y,x]]
        bary=b[y,x];weights=np.c_[1-bary.sum(1),bary]
        height=(v[tri,1]*weights).sum(1)-self.origin
        # The neck would hide the underside of the chin in a front view.
        # Estimate vertical motion only on its visible contour in side views.
        if self.key in CAMERAS and 24<=abs(CAMERAS[self.key][0])<=92:
            xyz=(v[tri]*weights[:,:,None]).sum(1)
            offset=(xyz-surface.menton())*100.
            slope=self.gradient[y,x,1]
            residual=self.sdf[y,x]-.56/self.px
            chin=((abs(offset[:,0])<34)&(offset[:,1]<13)&(abs(offset[:,2])<36)&
                  (slope<-.38)&(abs(residual)<13))
            if chin.sum()>28:
                vertical=residual[chin]/slope[chin]
                meta['chinMoveMm']=median(vertical)
                meta['chinSpreadMm']=median(abs(vertical-np.median(vertical)))
        keep=(height>surface.cut)&(abs(self.sdf[y,x])<15)&(y>4)&(y<N-5)&(x>4)&(x<N-5)
        # Match the subpixel edge, not the centre of its last covered pixel.
        y,x,tri,weights=(a[keep] for a in (y,x,tri,weights))
        err=self.sdf[y,x]-.56/self.px
        meta['outlineSamples']=len(x)
        meta['contourMm']=median(abs(err))
        meta['contourMeanMm']=round(float(abs(err).mean()),4) if len(x) else None
        if collect and self.use and len(x):
            P=sparse.csr_matrix((weights.ravel(),(np.arange(len(tri)).repeat(3),tri.ravel())),shape=(len(tri),len(v)))
            grad=self.gradient[y,x]*[1,-1]@self.r[:2]
            A=sum(sparse.diags(grad[:,i])@P@M[i] for i in range(3))
            add(A,-np.clip(err,-4,4),.37/(1+(err/4.5)**2))
        # Re-evaluate visibility every iteration. Exclude true mesh boundaries
        # and grazing rays from both normal and depth constraints.
        xy=pos[:,:2];facing=surface.normal@self.r[2]
        vis=(sample(depth,xy)<pos[:,2]+.012)&(facing>.38)&(sample(self.sdf,xy)>2)
        vis&=(v[:,1]>self.origin+surface.cut)&(xy.min(1)>2)&(xy.max(1)<N-3)
        # A denser scalp changes the silhouette. Keep the same normal
        # and depth sampling sites as the original master for both scores.
        if hasattr(surface,'sample_count'):vis[surface.sample_count:]=False
        idx=np.where(vis)[0]
        if self.normal is not None and len(idx):
            if self.orientation is None:
                # Model outputs can silently reverse a channel, even within
                # one turntable. Decide signs once on the pre-fit surface.
                base=unit(sample(self.normal,xy[idx]))
                view=surface.normal[idx]@self.r.T
                score=lambda s:float(np.median(np.sum(view*base*s,axis=1)))
                signs=[(1,1,1),(-1,1,1),(1,-1,1),(-1,-1,1)]
                best=max(signs,key=score)
                self.orientation=best if score(best)>score(signs[0])+.024 else signs[0]
                self.normal*=self.orientation
            meta['normalSign']=self.orientation
            raw=self.normal_at(xy)
            view=surface.normal[idx]@self.r.T
            meta['normalDeg']=median(angular(raw[idx],view))
            if self.bias is None:
                self.bias={'degrees':0.}
                if self.use:
                    self.bias=estimate(raw[idx],view,surface.rest[idx])
            meta['normalCalibration']=self.bias
            obs=rotate(raw,self.bias['degrees'])@self.r
            cs=np.sum(obs*surface.normal,axis=1)
            meta['calibratedDeg']=median(angular(obs[idx],surface.normal[idx]))
            if collect and self.use:
                a,h=surface.edges.T
                ok=vis[a]&vis[h]&(cs[a]>.65)&(cs[h]>.65)
                a,h=a[ok],h[ok]
                nn=unit(obs[a]+obs[h])
                dv=100*(v[a]-v[h])
                err=(dv*nn).sum(1)
                # Tangency to predicted normals constrains surface slopes.
                A=sum(sparse.diags(nn[:,i])@(M[i][a]-M[i][h]) for i in range(3))
                weight=.68*np.minimum(cs[a],cs[h])**3/(1+(err/1.35)**2)
                # A resynthesised turn can move the lower half of the face
                # relative to the eye line. Discount slope data near moved
                # landmarks instead of imprinting a displaced nostril rim.
                if self.lm is not None and self.key!='front' and self.landmark_confidence>.12:
                    site,lid=np.asarray(SITES[:9]).T
                    fixed=surface.local[site]
                    disagreement=np.linalg.norm((xy[fixed]-self.lm[lid])/self.px,axis=1)
                    x,y,z=surface.rest[a].T
                    around=ramp(38.,13.,abs(x))*ramp(22.,-4.,y)*ramp(-41.,-10.,z)
                    local=np.interp(-y,[0,30,57,90],
                        [disagreement[:2].mean(),disagreement[2:4].mean(),disagreement[4:8].mean(),disagreement[8]])
                    weight*=1.-.82*around*ramp(1.35,4.0,local)
                add(A,-np.clip(err,-1.7,1.7),weight)
        if self.depth is not None and len(idx):
            raw=self.depth_at(xy[idx])
            z=pos[idx,2]*100
            if self.affine is None:self.affine=depth_scale(raw,z)
            scale,offset,reliability=self.affine
            meta['depthAffine']=self.affine
            dz=raw*scale+offset-z
            meta['relativeDepthMm']=median(abs(dz))
            meta['depthConfidence']=round(reliability,3)
            if collect and self.use and reliability>0:
                A=sum(self.r[2,i]*M[i][idx] for i in range(3))
                add(A,np.clip(dz,-4,4),.023*reliability/(1+(dz/4.4)**2))
        if self.lm is not None:
            sites=SITES+[(mirror()[7191],61),(mirror()[7086],98)]
            lx,lid=np.array(sites).T
            ix=surface.local[lx]
            # Score the same anatomical sites throughout. Moving a lip or
            # nostril through grazing incidence must not change the test set.
            if self.landmark_ids is None:
                self.landmark_ids=lid[(ix>=0)&(facing[ix]>.01)].tolist()
            keep=(ix>=0)&np.isin(lid,self.landmark_ids)
            ix,lid=ix[keep],lid[keep]
            meta['landmarkIds']=lid.tolist()
            residual=(xy[ix]-self.lm[lid])/self.px
            dist=np.linalg.norm(residual,axis=1)
            meta['landmarksMm']=median(dist)
            meta['sites']=len(ix)
            meta['landmarkWeight']=round(self.landmark_confidence,4)
            if collect and self.use and self.landmark_confidence>.01:
                ix=surface.local[lx]
                keep=(ix>=0)&(facing[ix]>.01)
                ix=ix[keep]
                residual=(xy[ix]-self.lm[np.array(sites)[keep,1]])/self.px
                dist=np.linalg.norm(residual,axis=1)
                for k,sign in enumerate([1,-1]):
                    A=sum(sign*self.r[k,i]*M[i][ix] for i in range(3))
                    strength=34. if self.key=='front' else 4.3*self.landmark_confidence
                    add(A,-np.clip(residual[:,k],-2.6,2.6),strength/(1+(dist/2.5)**2))
        return meta

class Surface:
    def __init__(self,fit):
        f,ft,tag=islands()
        ids,_,quad,_=subset(f,ft,tag==0)
        self.ids=ids
        self.local=np.full(len(fit.v),-1)
        self.local[ids]=np.arange(len(ids))
        self.base=fit.v[ids].copy()
        self.faces=quad
        self.stencil,self.quad=catmull(len(ids),quad)
        self.tri=triangles(self.quad)
        self.cut=fit.v[747,1]-fit.eye_y+.028
        self.axis=normals(self.base,quad)
        self.M=[self.stencil@sparse.diags(a) for a in self.axis.T]
        self.edges=np.unique(np.sort(np.c_[self.quad.ravel(),np.roll(self.quad,1,1).ravel()],1),axis=0)
        W=neighbor(len(ids),quad)
        # Lock oral interior, orbital margin, fine ear folds and neck join.
        x,y,z=(self.base-[0,fit.eye_y,fit.eye_z]).T
        self.rest=(self.stencil@self.base-[0,fit.eye_y,fit.eye_z])*100
        a=np.abs(x)
        ipd=fit.cfg.get('pupilSpanMm',62.5)/100
        lid=np.hypot((a-ipd*.5)/.19,y/.112)
        mouth=np.linalg.norm((self.base-fit.v[474])/np.array([.326,.149,.245]),axis=1)
        jaw=ramp(self.cut-.04,self.cut+.15,y)
        lip=ramp(.72,1.37,mouth)
        orbit=ramp(.86,1.5,lid)
        ear=ramp(.68,.56,a)*.88+.12
        self.free=jaw*np.minimum(lip,orbit)*np.where(z<-.41,ear,1.)
        self.free[fit.v[ids,1]<fit.eye_y+self.cut-.05]=0
        mid=ramp(.31,.09,a)*ramp(.19,.035,y)*ramp(-.51,-.39,y)*ramp(-.26,-.04,z)
        self.prior=sparse.diags(.198+2.15*mid+1.5*(1-self.free)**2+.035/(.003+self.free))
        self.L=sparse.eye(len(ids))-W
        self.step(np.zeros(len(ids)))
    def menton(self):
        return self.v[self.local[747]]

    def frame(self,fit,front):
        """Correct broad proportions before the bounded fine registration.
        A pointwise displacement cap alone leaves the template's chin and
        crown in place. Keep the orbital and dental frames fixed throughout.
        """
        axis=(N*.5-.5)+front.shift
        px=front.px
        mask=raster(front.project(self.v),self.tri,N)[0]>=0
        def spans(m):
            lo=m.argmax(1);hi=N-1-m[:,::-1].argmax(1)
            return (hi-lo)*.5/px
        def height(m):return (axis[1]-m.argmax(0))/px
        span=np.clip(spans(front.mask)-spans(mask),-6.,6.)
        vault=np.clip(height(front.mask)-height(mask),-6.,6.)
        x,y,z=((self.base-[0,fit.eye_y,fit.eye_z])*100).T
        X,Y=(np.arange(N)-axis[0])/px,(np.arange(N)-axis[1])/px
        # The same contour switches between scalp, pinna and cheek.
        # Fit the auricle independently of the temple or mandible.
        keep=((Y<-16.)|(Y>54.))&(Y>-71.)&(Y<81.)
        curve=gaussian_filter1d(np.interp(Y,Y[keep],span[keep]),px*9.)
        half=np.interp(-y,Y,curve)
        lateral=ramp(33.,65.,abs(x))*ramp(-112.,-59.,z)
        lateral*=ramp(-99.,-72.,y)*ramp(93.,62.,y)
        ear=ramp(56.,71.,abs(x))*ramp(-142.,-97.,z)*ramp(-27.,-57.,z)
        ear*=ramp(-59.,-34.,y)*ramp(18.,8.,y)
        ear_delta=np.median(span[(Y>5)&(Y<27)])
        dx=np.sign(x)*(.89*lateral*half*(1.-ear)+.56*ear_delta*ear)
        up=np.interp(x,X,gaussian_filter1d(vault,px*9.5))
        top=.96*np.clip(up,-5.4,5.4)*ramp(27.,91.,y)
        chin_index=self.local[747]
        lower=(front.lm[152,1]-axis[1])/(-px)-y[chin_index] if front.lm is not None else 0.
        chin=.89*np.clip(lower,-5.3,5.3)*ramp(-77.,-104.,y)*ramp(-62.,-15.,z)
        chin*=ramp(59.,23.,abs(x))
        shift=np.c_[dx,top+chin,np.zeros_like(dx)]
        for _ in range(3):shift-=.32*(self.L@shift)
        shift[(y<-129.)|(y<-92.)&(z<-98.)]=0.
        self.base+=shift*.01
        self.step(np.zeros_like(x))
        return dict(crownMm=median(top[(y>82.)&(abs(x)<26.)]),chinMm=float(chin[chin_index]),
                    earInsetMm=float(-.56*ear_delta),maxMm=float(np.linalg.norm(shift,axis=1).max()))

    def polish(self,fit,front,observations):
        """Reconcile low-frequency shape with the identity photograph.

        Auxiliary images are conditioned on the same sculpt. Counting the
        same peaked crown in every render overrules the original reference.
        Measure the dome in polar coordinates about the upper forehead, so
        neither a vertical temple nor the apex has a singular slope. Move
        broad sections, leaving the occipital profile under side-view control.
        """
        axis=(N*.5-.5)+front.shift
        mm=1./front.px
        x,y,z=((self.cage-[0,fit.eye_y,fit.eye_z])*100).T
        dome=28.
        angles=np.linspace(-1.51,1.51,203)
        radii=np.arange(39.,105.,.22)
        u=axis[0]+np.sin(angles)[:,None]*radii/mm
        v=axis[1]-(dome+np.cos(angles)[:,None]*radii)/mm
        def arc(mask):
            m=cv2.remap(mask.astype('f'),u.astype('f'),v.astype('f'),cv2.INTER_LINEAR)
            occupied=m>.49
            return radii[len(radii)-1-occupied[:,::-1].argmax(1)]
        mask=raster(front.project(self.v),self.tri,N)[0]>=0
        target=arc(front.mask)
        actual=arc(mask)
        # Encourage a continuous sweep over the sagittal plane, retaining
        # asymmetric masses but not the quantisation of tiny contour gaps.
        target=gaussian_filter1d(target,5.1)
        error=np.clip(target-gaussian_filter1d(actual,1.6),-5.2,5.2)
        theta=np.arctan2(x,y-dome)
        r=np.hypot(x,y-dome)
        # Similarity drift is shared across the guide renders. Protect the
        # shared size estimate but recover camera-independent curvature.
        trend=gaussian_filter1d(error,25.)
        d=np.interp(theta,angles,error-.42*trend)
        d*=ramp(33.,64.,r)*ramp(1.54,1.02,abs(theta))*ramp(-169.,-93.,z)
        # A low-frequency surface fairing term damps the angular ridge of
        # the sculpt. Estimate curvature using the local chord and subtract
        # the curvature of an ellipsoid with the same radii.
        W=sparse.eye(len(x))-self.L
        coords=np.c_[x,y,z]
        normal=self.normal[:len(x)]
        mean=W@coords
        area=(W@(coords**2)-2.*coords*mean+coords**2).sum(1)
        dot=((mean-coords)*normal).sum(1)
        bump=np.clip(dot+area/(2.*max(48.,float(np.median(target)))), -1.65,1.65)
        smooth=.57*bump*ramp(43.,80.,y)
        correction=.97*np.c_[d*np.sin(theta),d*np.cos(theta),np.zeros_like(x)]
        correction+=normal*smooth[:,None]
        # Fit pinna flare and chin independently. The face, globe and mouth
        # frames must not inherit the lateral travel of the ears.
        def span(m):
            lo=m.argmax(1);hi=N-1-m[:,::-1].argmax(1)
            return (hi-lo)*.5*mm
        Y=(np.arange(N)-axis[1])*mm
        delta=np.clip(span(front.mask)-span(mask),-5.,5.)
        ear=np.median(delta[(Y>6)&(Y<24)])
        gate=ramp(58.,73.,abs(x))*ramp(-144.,-103.,z)*ramp(-23.,-48.,z)
        gate*=ramp(-61.,-38.,y)*ramp(20.,6.,y)
        correction[:,0]+=.58*ear*gate*np.sign(x)
        compromise=None
        if front.lm is not None:
            dy=(axis[1]-front.lm[152,1])*mm-y[self.local[747]]
            relief=y[self.local[733]]
            scale=ramp(-72.,-107.,y)*ramp(-62.,-15.,z)*ramp(59.,23.,abs(x))
            # The side captures share a sculpt prior. Treat them as one
            # observation, including the disagreement between directions.
            support={}
            for camera in observations:
                if not camera.use or camera.key not in CAMERAS:continue
                if not 24<=abs(CAMERAS[camera.key][0])<=92:continue
                stats=camera.equations(self,False)
                if stats.get('chinSpreadMm',99.)<3.6:support[camera.key]=stats['chinMoveMm']
            if len(support)>=2:
                side=np.array(list(support.values()))
                motion=np.median(side)
                mad=np.median(abs(side-motion))
                weight=.405*ramp(3.1,.47,mad)
                target=dy+weight*np.clip(motion-dy,-6.8,6.8)
                compromise=dict(front=dy,auxiliary=support,weight=weight,target=target)
            else:target=dy
            scale=ramp(relief+17.,relief-14.,y)*ramp(-87.,-26.,z)*ramp(69.,23.,abs(x))
            scale*=ramp(y[self.local[747]]-38.,y[self.local[747]]-8.,y)
            correction[:,1]+=.91*np.clip(target,-4.5,4.5)*scale
        for _ in range(2):correction-=.20*(self.L@correction)
        self.base+=.01*correction
        self.step(self.x)
        return {'chinBalance':compromise,'apexMm':float(np.median(error[abs(angles)<.12])),
                'earInsetMm':float(-ear),'maximumMm':float(np.linalg.norm(correction,axis=1).max())}


    def step(self,mm):
        self.x=mm
        self.cage=self.base+self.axis*mm[:,None]*.01
        self.v=self.stencil@self.cage
        self.normal=normals(self.v,self.quad)

def summary(stats):
    return {key:round(float(np.mean([m[key] for m in stats.values() if m.get(key)!=None])),4)
            for key in ('contourMeanMm','normalDeg','landmarksMm') if any(m.get(key)!=None for m in stats.values())}
def solve(fit,iterations=3,*,training_views=None,observation=Observation):
    surface=Surface(fit)
    keys=['front']+[k for k in CAMERAS if (fit.d/'scan'/(k+'.png')).exists()]
    observations=[(observation if k not in HELD else Observation)(fit,k) for k in keys]
    report={'unit':'model mm','cutMm':float(surface.cut*100.),'iterations':[]}
    penalty=sparse.vstack([surface.prior,3.8*surface.L],format='csr')
    original=surface.base.copy()
    for it in range(iterations+2):
        before=it==0
        optimize=it<iterations+1
        if it==iterations:report['polish']=surface.polish(fit,observations[0],observations)
        if not optimize:
            from nasal import fit_rims
            shaped,features=fit_rims(fit,surface.cage,surface.ids,surface.faces)
            report['nostrils']=features
            surface.base+=shaped-surface.cage
            surface.step(surface.x)
            from median_plane import adjust
            report['profile']=adjust(fit,surface,observations)
            if len(features)==2:
                from nostril_fit import refine
                report['nasalApertures']=refine(fit,surface,observations)
        stats={cam.key:cam.equations(surface,optimize) for cam in observations}
        if before:report['initial']=stats
        active=summary({k:m for k,m in stats.items() if k not in HELD})
        test=summary({k:m for k,m in stats.items() if k in HELD})
        print('Neutral pass',it,'solve',active,'holdout',test,flush=True)
        report['iterations'].append({'solve':active,'holdout':test})
        if not optimize:break
        if before:
            frame=surface.frame(fit,observations[0])
            # A newly generated turnaround may have followed the sculpt
            # more closely than the original. Limit a single front view's
            # influence if this broad move disagrees with the other views.
            def score(measures):
                views=[m for k,m in measures.items() if k not in HELD]
                return float(np.mean([m['contourMeanMm'] for m in views])+
                    .18*measures['front']['contourMeanMm'])
            pre=score(stats)
            trial=score({obs.key:obs.equations(surface,False) for obs in observations if obs.use})
            authority=1.-.86*ramp(.01,.37,trial-pre)
            delta=surface.base-original
            # The crown's curvature survives an uncertain absolute height.
            x,y,z=((original-[0,fit.eye_y,fit.eye_z])*100).T
            bend=np.zeros_like(delta)
            band=(y>70.)&(abs(x)<42.)
            if band.any():
                bend[:,1]=ramp(52.,94.,y)*(delta[:,1]-np.median(delta[band,1]))
                bend[:,1]*=ramp(55.,28.,abs(x))
            surface.base=original+authority*delta+(1-authority)*bend
            surface.step(np.zeros_like(x))
            report['frame']={**frame,'acceptedFraction':float(authority),
                             'trainingBefore':pre,'trainingTrial':trial}
            for obs in observations:obs.rows=[]
            continue
        lhs=(penalty.T@penalty).tocsr()
        rhs=-lhs@surface.x
        lhs=lhs+sparse.eye(lhs.shape[0])*.12
        for obs in observations:
            for a,b in obs.rows:
                lhs+=a.T@a
                rhs+=a.T@b
            obs.rows=[]
        step=spsolve(lhs.tocsc(),rhs)
        assert np.isfinite(step).all()
        trial=surface.x+.83*np.clip(step,-1.7,1.7)
        limit=2.75*surface.free
        surface.step(np.clip(trial,-limit,limit))
    report['final']=stats
    distance=np.linalg.norm(surface.cage-original,axis=1)*100.
    report['displacementMm']={'max':round(float(distance.max()),4),'rms':round(float(np.mean(distance**2)**.5),4)}
    fit.v[surface.ids]=surface.cage
    if training_views is not None:
        training_views.update({o.key:o for o in observations if o.use})
    return report

if __name__=='__main__':
    from conform import conform
    import sys
    for name in sys.argv[1:]:
        fit=conform(name,prior=True)
        report=solve(fit)
        (fit.cache/'multifit.json').write_text(json.dumps(report,default=lambda a:a.tolist(),indent=2))
        np.save(fit.cache/'multi.npy',fit.v)
