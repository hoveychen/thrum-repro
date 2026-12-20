"""Measure reference hair in the portrait camera and attach roots to the exported head.

All construction is in millimetres about the midpoint of the two eyes, Y up, Z forward.
Only the final export converts to metres. The spherical chart has no seam at the nape.
"""
import json
import subprocess
from tempfile import TemporaryDirectory
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates, maximum_filter, gaussian_filter

from base import ROOT, ramp, unit
from exported import parse, joint_origins
from raster import raster, sample


def eyes(path):
    points = np.asarray(json.loads(path.read_text())['points'], float)[[468, 473], :2]
    span = points[1, 0] - points[0, 0]
    if not np.isfinite(points).all() or span < 16:
        raise ValueError(f'Unable to register eyes in {path.name}')
    return points.mean(0), span


def tripo(d, ipd):
    """Use Studio's default +X forward frame and the registration camera from register.py."""
    origin, span = eyes(d / 'sculpt.points.json')
    with TemporaryDirectory() as tmp:
        subprocess.run(['node', str(ROOT/'scripts/unpack.mjs'), str(d/'target.glb'), tmp], check=True)
        from pathlib import Path
        v = np.fromfile(Path(tmp)/'v.bin', '<f4').reshape(-1, 3)
    y = (v[:, 1]*1860 + origin[1] - 1954) * ipd/span
    x = (1024 - v[:, 2]*1860 - origin[0]) * ipd/span
    top = float(np.percentile(y, 99.96))
    width = np.percentile(x[(y > .35*top) & (y < .58*top)], [1, 99])
    if not 1.05 < top/ipd < 2.45:
        raise ValueError('Check Tripo orientation and sculpt landmarks before grooming')
    return dict(crownMm=round(top, 3), templeSpanMm=round(float(np.diff(width)[0]), 3))


def reference(d, ipd, skull):
    origin, span = eyes(d/'concept.points.json')
    rgb = cv2.imread(str(d/'concept.png'))[:, :, ::-1]
    y = (origin[1] - np.arange(len(rgb))) * ipd/span
    x = (np.arange(rgb.shape[1]) - origin[0]) * ipd/span
    mask = d/'hairmask.png'
    if mask.is_file():
        m = cv2.imread(str(mask))
        if m is None or m.shape != rgb.shape:
            raise ValueError('Hair mask must match the concept size')
        hair = (m[:, :, 0] > 155) & (m[:, :, 2] > 155) & (m[:, :, 1] < 105)
        source = 'Nano Banana mask'
    else:
        # A low-confidence, central measurement for dark hair. A bright scalp or
        # non-frontal concept uses the anatomical prior and the chosen palette.
        luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        patch = luma[(y[:, None] > .54*ipd) & (y[:, None] < .73*ipd) & (abs(x) < .44*ipd)]
        threshold = np.clip(np.median(patch)*.51, 35, 91) if patch.size else 65
        hair = (luma < threshold) & (y[:, None] > ipd*.72) & (abs(x) < ipd*.95)
        source = 'concept contrast'
    # Suppress wisps, stray pixels and foreground curls occluding the forehead.
    solid = cv2.medianBlur(hair.astype('uint8'), 9) > 0
    edge = np.min(np.where(solid & (y[:, None] > .6*ipd), y[:, None], np.inf), axis=0)
    good = (abs(x) < ipd*.68) & (edge > .76*ipd) & (edge < 1.49*ipd)
    sample_x = np.linspace(-.68, .68, 35)*ipd
    if good.sum() < .5*span or np.ptp(x[good]) < .9*ipd:
        source = 'anatomical prior'
        line = (.696 - .042*(sample_x/ipd)**2)*skull['crownMm']
    else:
        line = np.interp(sample_x, x[good], gaussian_filter1d(edge[good], max(1, span*.022)))
    samples = rgb[solid & (y[:, None] > .82*ipd)]
    pigment = np.percentile(samples, 55, axis=0).round().astype(int).tolist() if len(samples) > 500 else None
    return dict(method=source, hairlineMm=line.round(3).tolist(), medianColor=pigment)


def polar(a, b):
    return np.stack((np.sin(a)*np.sin(b), np.cos(b), np.cos(a)*np.sin(b)), -1)


class Scalp:
    size = 1801
    pitch = 340.

    def __init__(self, d, face, cfg,load_volume=True):
        joints = joint_origins(face, ('Head', 'EyeLeft', 'EyeRight'))
        self.eye = (joints['EyeLeft'] + joints['EyeRight'])*.5
        self.head = joints['Head']
        self.ipd = span = np.linalg.norm(joints['EyeLeft'] - joints['EyeRight'])*1000
        self.cfg = dict(cfg)
        self.source = d
        self.sculpt = tripo(d, span)
        self.photo = reference(d, span, self.sculpt)
        from hair_palette import resolve
        self.rgb,self.cfg['silver']=resolve(d,cfg,self.photo)
        v, self.tri, self.normals = dict(parse(face, ('Face',), neutral=True))['Face']
        self.v = v = (v-self.eye)*1000
        # The coarse registration supplies scale priors. Skin attachment always
        # uses the final rig, including any artistic edits since reconstruction.
        self.center = np.array([0., .1*self.sculpt['crownMm'], .423*v[:, 2].min()])
        self.axes = np.array([self.sculpt['templeSpanMm']*.5, v[:, 1].max()-self.center[1],
                              self.center[2]-v[:, 2].min()])
        self.chart_mesh(face)
        angles = np.linspace(-np.pi, np.pi, 721)
        from hair_growth import boundary
        self.bound = boundary(self,d,angles,self.boundary(angles),face)
        body = ROOT/'web/public/characters'/d.name/'lod0.glb'
        self.contacts = None
        if body.is_file():
            from hair_contact import Contacts
            self.contacts = Contacts(self,body)
        self.volume = None
        if cfg['volume'] and load_volume:
            from hair_volume import Volume
            self.volume = Volume(d, self)

    def chart_mesh(self,path):
        from hair_anatomy import Ears
        from hair_segments import Surface
        self.ears=Ears(path,self.v,self.tri)
        self.collider=Surface(self.v,self.tri)
        r=(self.v-self.center)/self.axes
        self.hit,self.bary,self.depth=raster(np.c_[self.chart(unit(r)),np.linalg.norm(r,axis=1)],self.tri,self.size)
        # A smooth outer envelope bridges the folds of the pinna. Keep the
        # unfiltered depth and exact barycentrics for surface attachment.
        upper=maximum_filter(self.depth,size=15)
        self.envelope=np.maximum(self.depth,gaussian_filter(upper,4.1))
        # A loose curl beside a cheek must clear the displaced jaw too. Grow
        # the collision envelope by the local outward excursion of the actual
        # face targets. The scalp uses its own animated triangle attachment.
        _,_,targets=dict(parse(path,['Face']))['Face']
        total_shift=np.zeros(len(self.v))
        excursion=np.zeros(len(self.v))
        for field in targets.values():
            total_shift+=np.linalg.norm(field,axis=1)*1000
            shift=(field*self.normals).sum(-1)*1000
            np.maximum(excursion,shift,out=excursion)
        # Bound the sum of residual motion across all shapes in mm. Keep
        # every root link even when its triangle has zero displacement.
        self.moving=total_shift>1.e-4
        front=self.ears.at(self.v[:,0])[0]
        lower=ramp(28.,-16.,self.v[:,1])*ramp(front-19.,front+14.,self.v[:,2])
        self.excursion=(1.34*excursion+1.6*lower)*lower
        # A low-detail curl can span the pinna with a single chord. Reserve
        # a narrow moving envelope even on the otherwise quiet ear vertices.
        around=ramp(17.,3.,self.ears.distance)
        self.excursion=np.maximum(self.excursion,(.82+1.6*excursion)*around)
        # Spread neighbouring triangles over a ribbon's half-width. A UV
        # seam must not turn a single moving vertex into a spike.
        for _ in range(2):
            height=self.excursion[self.tri].max(1)*.84
            for corner in self.tri.T:np.maximum.at(self.excursion,corner,height)
        distance=np.linalg.norm(self.v-self.center,axis=1)
        limit=np.linalg.norm(r,axis=1)*(1+self.excursion/np.maximum(distance,1.))
        _,_,swept=raster(np.c_[self.chart(unit(r)),limit],self.tri,self.size)
        # A dropped or sideways jaw moves tangentially as well. Include its
        # actual displaced silhouette beyond the neutral chin and cheek.
        for key in ('jawOpen','jawForward','jawLeft','jawRight','cheekPuff'):
            if key not in targets:continue
            pose=r+targets[key]*1000/self.axes
            _,_,moved=raster(np.c_[self.chart(unit(pose)),np.linalg.norm(pose,axis=1)],self.tri,self.size)
            np.maximum(swept,moved,out=swept)
        self.envelope=np.maximum(self.envelope,gaussian_filter(maximum_filter(swept,size=15),4.1))

    def for_level(self,path):
        from copy import copy
        from hair_contact import Contacts
        level=copy(self)
        v,level.tri,level.normals=dict(parse(path,('Face',),neutral=True))['Face']
        level.v=(v-joint_origins(path,('Head',))['Head']+self.head-self.eye)*1000
        level.chart_mesh(path)
        level.contacts=Contacts(level,path)
        return level

    def chart(self, direction):
        b = np.arccos(np.clip(direction[..., 1], -1, 1))
        return unit(direction[..., [0, 2]])*(b*self.pitch)[..., None] + self.size//2

    def surface(self, direction, envelope=False):
        uv = self.chart(direction)
        coords = uv.reshape(-1, 2).T[::-1]
        radius = map_coordinates(self.envelope if envelope else self.depth, coords, order=1, mode='nearest').reshape(uv.shape[:-1])
        return self.center + direction*self.axes*radius.clip(.71, 1.52)[..., None]

    def bind(self, direction):
        a = np.arctan2(direction[:,0],direction[:,2])
        b = np.arccos(np.clip(direction[:,1],-1.,1.))
        # Reflect stray roots inward instead of concentrating them on a line.
        from scipy.spatial import cKDTree
        pixel=self.chart(direction)
        outside=sample(self.growth,pixel)<-.28
        if outside.any():
            if not hasattr(self,'border_tree'):
                self.border_tree=cKDTree(self.chart(polar(*self.edge.T)))
            near=self.border_tree.data[self.border_tree.query(pixel[outside])[1]]
            target=near+.51*(near-pixel[outside])
            # A reflected sample can overshoot a narrow sideburn. Walk
            # back along its original ray without piling every root onto
            # the same integer pixel of the outline.
            for _ in range(7):
                away=sample(self.growth,target)<.01
                if not away.any():break
                target[away]=.5*(near[away]+target[away])
            pixel[outside]=target
            q=pixel[outside]-self.size//2
            a[outside]=np.arctan2(q[:,0],q[:,1])
            b[outside]=np.linalg.norm(q,axis=1)/self.pitch
        for _ in range(32):
            # The growth map is a mask, not a grid of follicles. Project
            # each continuous ray onto a real face triangle. Neighbouring
            # strands can share a chart texel without sharing an anchor.
            ray=polar(a,b)*self.axes
            indices,fraction=self.collider.test(self.center+1.75*ray,self.center+.44*ray)
            point=self.center+(1.75-1.31*fraction[:,None])*ray
            v,w,z=np.moveaxis(self.v[self.tri[indices.clip(0)]],1,0)
            x,y=w-v,z-v
            normal=np.cross(x,y)
            norm=np.maximum((normal*normal).sum(-1),1.e-20)
            u=(np.cross(point-v,y)*normal).sum(-1)/norm
            t=(np.cross(x,point-v)*normal).sum(-1)/norm
            weights=np.c_[1.-u-t,u,t].clip(0,1)
            weights/=weights.sum(1,keepdims=True)
            blocked = ((indices<0)|self.ears.pinna[indices]|
                       (self.ears.distance_at(self.tri,indices,weights)<2.75))
            if not blocked.any():break
            b[blocked]-=.014
        else:
            raise ValueError('No valid scalp attachment near the ear')
        roots = (self.v[self.tri[indices]]*weights[:, :, None]).sum(1)
        return roots, indices, weights

    def boundary(self, a):
        # Trace from the pole to the measured forehead, temples and ear notch.
        b = np.linspace(.22, 2.48, 400)
        p = self.surface(polar(*np.broadcast_arrays(a[:, None], b)))
        x, y, z = p.transpose(2, 0, 1)
        span = self.ipd
        front = np.interp(x/span, np.linspace(-.68, .68, 35), self.photo['hairlineMm'])
        front = np.clip(.85*front+.15*.71*self.axes[1], .87*span, .87*self.axes[1]) + self.cfg['hairlineMm']
        angle = abs(a[:, None])
        # Taper the temporal points into sideburns just anterior to the helix.
        k = ramp(.65, 1.25, angle)
        line = front*(1-k) + span*(.18 - .30*np.exp(-((angle-1.265)/.091)**2)
            + .089*ramp(1.35, 1.62, angle) - 1.1*ramp(1.83, 2.4, angle))*k
        if self.cfg['style']=='curls' and not self.cfg['volume']:
            # Leave more clearance for thick locks folded behind the ear.
            line = front*(1-k) + span*(.20 - .34*np.exp(-((angle-1.278)/.098)**2)
                + .13*ramp(1.35, 1.55, angle) - 1.16*ramp(1.91, 2.39, angle))*k
        line += 1.03*np.sin(21*a[:, None]+.8) + .64*np.sin(46*a[:, None])
        return gaussian_filter1d(b[np.argmax(y < line, axis=1)], 1.4, mode='wrap')

    def limit(self, angle):
        return np.interp(angle, np.linspace(-np.pi, np.pi, len(self.bound)), self.bound)

    def normal(self, p):
        return unit((p-self.center)/(self.axes**2))

    def density(self,p):
        """Thin the lower temple into a few soft hairs instead of a uniform patch."""
        front,back,top,_=self.ears.at(p[...,0])
        temple=ramp(-10.,5.,p[...,2]-front)*ramp(40.,22.,p[...,2]-front)
        temple*=ramp(.44,.8,abs(p[...,0])/self.axes[0])
        body=1.-.77*temple*ramp(top+18.,top-18.,p[...,1])
        # Vary density across a band of roots. A full dark lock on every
        # outer follicle makes the mask boundary visible as a hard line.
        depth=sample(self.growth,self.chart(unit((p-self.center)/self.axes)))
        density=.42+.58*ramp(.05,6.6,depth)
        # Behind the ear and at the nape the outer roots point the same way.
        # At 42% density they start together on one line, a comb with skin
        # between the teeth. Feather further there. The front hairline
        # keeps its edge.
        behind=ramp(back+4.,back-8.,p[...,2])*ramp(top+12.,top-4.,p[...,1])
        density=body*((1-behind)*density+behind*(.08+.92*ramp(.05,12.,depth)))
        if self.cfg['volume']:
            from hair_forehead import density_factor
            density*=density_factor(self,p)
        return density

    def clear(self, p, margin, rooted=False):
        """Push penetrations radially out of the cranium, preserving free ends."""
        q = (p-self.center)/self.axes
        dirs = unit(q)
        outside = self.surface(dirs,True) if hasattr(self,'envelope') else self.surface(dirs)
        # A unit chart direction is not a world-space ray on an ellipsoid.
        # Move on the physical ray to avoid shifting into an adjacent ear fold.
        ray = unit(p-self.center)
        delta = np.sum((outside-p)*ray, -1) + margin
        if rooted:
            # A conservative motion envelope can stand several millimetres
            # above a temple. Blend out of the true triangle progressively
            # so the first chord does not become a visible radial spike.
            dist=np.linalg.norm(p-p[:,:1],axis=2)
            weight=ramp(0,7.,np.maximum.accumulate(dist,axis=1))
            affected=weight<1.
            skin=self.surface(dirs[affected])
            base=np.sum((skin-p[affected])*ray[affected],-1)+margin
            delta[affected]=base+(delta[affected]-base)*weight[affected]
        return p + ray*np.maximum(0, delta)[..., None]
