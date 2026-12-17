"""Keep a measured cut attached to the surface on which it was photographed.

A scalp study is an observation in the old cameras. Never label it as a
photograph of a revised head. Keep the original geometry receipt and a
small, lossless copy of its neutral registration. Only the lookup into the
photograph travels back to that surface. All roots and ear exclusions are
computed on the new face.
"""
import hashlib
import json
import os
import numpy as np
from capture_set import digest
from exported import parse
from hair_anatomy import attribute,markers
from workflow import read

PARTS=('Face','EyeLeft','EyeRight','Neck')
FILE='scalp-reference.npz'


def inputs(d):
    # Bind calibration to the identity and the exact six camera receipts.
    # An edited performance or a new comb is not a new identity.
    from hair_growth import required
    names=[d/file for file in ('concept.png','front.png','target.glb','front.points.json')]
    return {p.name:digest(p) for p in names+required(d)}


def canonical(face):
    """The unsplit HM08 samples precede the adaptive vault midpoints."""
    expected=markers(True)[0]
    uv=attribute(face,'Face','TEXCOORD_0',2)
    if len(uv)<len(expected) or not np.allclose(uv[:len(expected)],expected,rtol=0.,atol=1.e-6):
        raise ValueError('Scalp reference needs the original neutral skin correspondence')
    return uv,len(expected)


def key(arrays,labels):
    h=hashlib.sha256()
    if sorted(labels)!=sorted(PARTS):raise ValueError('Incomplete neutral scalp reference')
    for label in labels:
        h.update(label.encode())
        for part in ('','Tri'):
            a=arrays[label+part]
            if a.dtype!=np.dtype('<i4') or a.ndim!=2 or a.shape[1]!=3 or not len(a):
                raise ValueError('Malformed camera geometry')
            if part and (a.min()<0 or a.max()>=count):
                raise ValueError('Invalid scalp reference connectivity')
            if not part:count=len(a)
            h.update(a.tobytes())
    return h.hexdigest()


def preserve(d,face):
    """Save once while the original, exactly registered rig is still present."""
    from hair_growth import validate,geometry,camera,reference_geometry,required
    path=d/'hair'/FILE
    if path.exists() or not face.is_file() or not all(p.is_file() for p in required(d)):return
    validate(d,face)
    previous=face.parent/'hair/hair.json'
    if previous.is_file():
        # A previous groom also identifies the sculpt used by that head.
        used=read(previous).get('inputs',{})
        for source in [d/'target.glb',d/'concept.png',*required(d)]:
            prior=used.get(f'sources/{d.name}/{source.relative_to(d).as_posix()}')
            if prior and prior!=digest(source):
                raise ValueError('The scalp study was fitted to different inputs')
    canonical(face)
    eye,offset,width=camera(face)
    arrays={}
    labels=[]
    for label,(v,t,_) in parse(face,PARTS,neutral=True):
        labels.append(label)
        arrays[label]=np.rint((v-eye)*1.e6).astype('<i4')
        arrays[label+'Tri']=t.astype('<i4')
    actual=key(arrays,labels)
    if actual!=geometry(face):raise ValueError('Could not preserve scalp calibration')
    info=dict(format=1,parts=labels,inputs=inputs(d),geometry=actual,
              reference=reference_geometry(face,actual),offset=offset.tolist(),width=width)
    # Detect accidental changes to the fixed-budget link or receipt list
    # as well as corruption of the archived vertex and triangle arrays.
    info['receipt']=receipt(info)
    tmp=path.with_name(f'.{FILE}-{os.getpid()}')
    try:
        with tmp.open('wb') as stream:
            np.savez_compressed(stream,info=json.dumps(info,sort_keys=True),**arrays)
        # A concurrent build can never replace an existing reference.
        try:os.link(tmp,path)
        except FileExistsError:pass
    finally:
        tmp.unlink(missing_ok=True)


def receipt(info):
    return hashlib.sha256(json.dumps(info,sort_keys=True,allow_nan=False).encode()).hexdigest()


def original(d,info):
    """Re-hash every quantised part using the original micron convention."""
    from hair_volume import VIEWS
    path=d/'hair'/FILE
    if not path.is_file():
        raise ValueError('Scalp study geometry changed. Restore the registered reference from the previous build.')
    with np.load(path,allow_pickle=False) as archive:
        record=json.loads(str(archive['info']))
        actual=key(archive,record['parts'])
        v=archive['Face'].astype(float)*.001
    # The second digest is the same fixed-budget registration accepted at
    # capture time. Both are pinned to this archive's full input manifest.
    direct=actual==info.get('geometry')
    ref=info.get('referenceGeometry',info.get('geometry'))
    if (record.pop('receipt',None)!=receipt(record) or
            record.get('format')!=1 or actual!=record['geometry'] or
            not (direct or (ref and record.get('reference')==ref)) or
            record['inputs']!=inputs(d) or tuple(info['order'])!=VIEWS or
            not np.isfinite(info['widthMm']) or record['width']<=0. or
            abs(record['width']-info['widthMm'])>.001 or
            not np.allclose(record['offset'],info['offsetMm'])):
        raise ValueError('Stale scalp calibration. Restore the matching observation and neutral surface.')
    return v,record


def transport(old,v,tri,uv,count,scale):
    """Lift the change at each control vertex to newly split edges.

    Each extra UV midpoint has two adjacent original endpoints. Transferring
    their average displacement keeps the Hermite relief of the current
    refinement. It also permits different triangle allocations in the two
    exports. Distances are in the camera's millimetres.
    """
    if (len(v)!=len(uv) or len(old)<count or len(v)<count or
            not np.isfinite(scale) or scale<=0. or not np.isfinite(v).all()):
        raise ValueError('Invalid neutral scalp dimensions')
    aligned=v*scale
    delta=np.zeros_like(aligned)
    delta[:count]=old[:count]-aligned[:count]
    a,b=tri.ravel(),np.roll(tri,1,1).ravel()
    length=np.linalg.norm(aligned[a]-aligned[b],axis=1)
    pitch=np.median(length[length>0.])
    # This transfer is for small refits only. Require sub-edge agreement
    # on the majority and at most one edge in the upper tail.
    if not np.isfinite(pitch) or pitch<=0. or not np.isfinite(delta).all():
        raise ValueError('Degenerate scalp calibration')
    residual=np.linalg.norm(delta[:count],axis=1)
    if np.median(residual)>.5*pitch or np.percentile(residual,95)>pitch:
        raise ValueError('The calibrated head no longer corresponds to this scalp')
    if count==len(v):return aligned+delta
    # A bisected edge is joined to its endpoints in both windings,
    # including at a UV seam. Resolve by topology and UV, never proximity.
    a,b=np.r_[a,b],np.r_[b,a]
    use=(a>=count)&(b<count)
    links=np.unique(np.c_[a[use],b[use]],axis=0)
    children,starts,counts=np.unique(links[:,0],return_index=True,return_counts=True)
    if not np.array_equal(children,np.arange(count,len(v))) or counts.min()<2:
        raise ValueError('Missing split-edge endpoints for scalp transfer')
    for child,start,n in zip(children,starts,counts):
        ix=links[start:start+n,1]
        l,r=np.triu_indices(n,1)
        error=np.linalg.norm((uv[ix[l]]+uv[ix[r]])*.5-uv[child],axis=1)
        match=np.flatnonzero(error<1.e-6)
        if not len(match):raise ValueError('Scalp midpoint correspondence changed')
        pair=(delta[ix[l[match]]]+delta[ix[r[match]]])*.5
        if np.ptp(pair,axis=0).max()>.001:raise ValueError('Ambiguous scalp midpoint')
        delta[child]=pair[0]
    return aligned+delta


def lookup(d,face):
    """Verify both ends again at use time, including the actual new face."""
    from hair_growth import camera,geometry,registered,reference_geometry
    info=read(d/'hair/scalp-base.json')
    if registered(face,info):return None
    old,source=original(d,info)
    current=geometry(face)
    if current==source['geometry'] or not reference_geometry(face,current):
        raise ValueError('Missing current neutral registration for the scalp transfer')
    uv,count=canonical(face)
    eye,_,width=camera(face)
    v,tri,_=dict(parse(face,('Face',),neutral=True))['Face']
    target=(v-eye)*1000.
    scale=source['width']/width
    coords=transport(old,target,tri,uv,count,scale)
    residual=np.linalg.norm(coords-target*scale,axis=1)
    return coords,dict(method='HM08',source=source['geometry'],target=current,
                       reference=digest(d/'hair'/FILE),scale=float(scale),
                       displacementMm=np.percentile(residual,[50,95,100]).round(5).tolist())


def files(d,face):
    from hair_growth import validate
    paths=validate(d)
    if lookup(d,face) is None:return validate(d,face)
    return paths+[d/'hair'/FILE]
