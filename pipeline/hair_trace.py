"""Recover loose 3D locks from connected cross sections of an isolated hair scan."""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
from base import unit, ramp


def slices(v, f, axis=1, step=1.6):
    """Emit the small closed components crossing each successive cutting plane."""
    axes = [i for i in range(3) if i!=axis]
    tri = v[f,axis]
    high,low = np.ceil(tri.max(1)/step).astype(int), np.ceil(tri.min(1)/step).astype(int)
    # Bucket once. For a fine scan each face crosses very few planes.
    n = high-low
    faces = np.repeat(np.arange(len(f)),n)
    level = low[faces]+np.arange(len(faces))-np.repeat(np.cumsum(n)-n,n)
    order = np.argsort(level,kind='stable')
    levels,counts = np.unique(level,return_counts=True)
    buckets = np.split(faces[order],np.cumsum(counts)[:-1])
    center = (v[:,axes].max(0)+v[:,axes].min(0))*.5
    scale = 2.8
    half = int(np.ceil(np.max(np.ptp(v[:,axes],axis=0))*scale*.5))+5
    image = np.zeros((2*half,2*half),'uint8')
    for idx,group in zip(levels[::-1],buckets[::-1]):
        h = idx*step
        a = v[f[group]]
        b = np.roll(a,1,1)
        i,j = np.where((a[:,:,axis]<=h)!=(b[:,:,axis]<=h))
        p,q = a[i,j],b[i,j]
        w = (h-p[:,axis])/(q[:,axis]-p[:,axis])
        ends = (p+(q-p)*w[:,None])[:,axes].reshape(-1,2,2)
        image.fill(0)
        cv2.polylines(image,np.int32(np.rint((ends-center)*scale+half)),False,255,1)
        contours,_ = cv2.findContours(image,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        row=[]
        for c in contours:
            area = cv2.contourArea(c)/scale**2
            if not 1.1 < area < 245:
                continue
            if cv2.arcLength(c,True)**2 > 47*area*scale**2:
                continue
            m = cv2.moments(c)
            cent = (np.array([m['m10'],m['m01']])/m['m00']-half)/scale+center
            xyz = np.empty(4)
            xyz[axis] = h
            xyz[axes] = cent
            xyz[3] = np.sqrt(area/np.pi)
            row.append(xyz)
        yield h,np.array(row)


def trace(v,f,axis=1,step=1.6):
    """Track components with velocity prediction across short occlusions."""
    tracks = []
    for h,row in slices(v,f,axis,step):
        if not len(row):
            continue
        active = [track for track in tracks if track[-1][axis]-h <= step*4.1]
        new = np.ones(len(row),bool)
        if active:
            pos = np.array([a[-1] for a in active])
            prev = np.array([a[-min(len(a),3)] for a in active])
            lag = pos[:,axis]-h
            ahead = pos+(pos-prev)*(.74*lag/np.maximum(step,prev[:,axis]-pos[:,axis]))[:,None]
            delta = ahead[:,None]-row
            delta[:,:,axis] = 0
            delta[:,:,3] *= .76
            cost = np.linalg.norm(delta,axis=-1)+.46*lag[:,None]
            i,j = linear_sum_assignment(np.minimum(cost,7.))
            for a,b in zip(i,j):
                if cost[a,b] < 7:
                    active[a].append(row[b])
                    new[b] = False
        tracks.extend([[point] for point in row[new]])
    result = []
    for track in tracks:
        p = np.array(track)
        if len(p)<10 or np.ptp(p[:,axis])<20:
            continue
        p[1:-1] = gaussian_filter1d(p,.86,axis=0,mode='nearest')[1:-1]
        result.append(p)
    return sorted(result,key=lambda p:-np.ptp(p[:,axis]))


def arc(p):
    d = np.linalg.norm(np.diff(p,axis=0),axis=1)
    return np.r_[0,np.cumsum(np.maximum(d,.001))]


def follow(s, points, roots, fly, rng):
    """Route real rooted guides into the measured paths, leaving a soft, split tip."""
    traces = s.volume.traces
    if not traces:
        return
    n,m,_ = points.shape
    avail = np.ones(n,bool)
    assigned = 0
    count = 0
    segments = points[:,2:]
    tree = cKDTree(segments.reshape(-1,3))
    source = points.copy()
    curly = s.cfg['style']=='curls'
    for path in traces:
        a = path[0,:3]
        width = float(np.median(path[:,3]))
        if curly and path[-1,1]>83:
            continue
        if not curly and np.median(path[:,1])<24:
            continue
        d,neighbours = tree.query(a, min(n*2,2200))
        ids,first = np.unique(neighbours//(m-2),return_index=True)
        ids = ids[np.argsort(first)]
        ids = ids[avail[ids]]
        if not len(ids):
            continue
        anchor = source[ids[0]]
        at = np.argmin(np.linalg.norm(anchor-a,axis=1))
        if np.linalg.norm(anchor[at]-a)>51:
            continue
        # A family starts on adjacent scalp triangles. Join before the
        # first observed point, so no artificial kink appears at that point.
        radius = np.linalg.norm(roots[ids]-roots[ids[0]],axis=1)
        ids = ids[radius<16][:int(np.clip(width*3.1,4,22))]
        if not len(ids):
            continue
        before = anchor[:max(1,at+1)].copy()
        dist = arc(before)
        start = np.searchsorted(dist, max(0,dist[-1]-max(17,np.linalg.norm(before[-1]-a)*1.25)))
        before = before[:max(1,start)]
        head = np.concatenate((before,path[:,:3]))
        length = arc(head)
        t = np.linspace(0,1,m)
        curve = CubicSpline(length,head,bc_type='natural')(length[-1]*t)
        bound = np.max(np.linalg.norm(np.diff(curve,axis=0),axis=1))
        if bound>18 or not np.isfinite(curve).all():
            continue
        u = t[None,:,None]
        # Pull a tuft along a common backbone. Lift a few fine wisps
        # free of its surface. Each retains its own attached root.
        rough = rng.normal(0,1,(len(ids),8,3))
        variation = CubicSpline(np.linspace(0,1,8),rough,axis=1)(t)
        w = np.minimum(width*.39,2.4)*(1+1.23*fly[ids,None,None])
        offset = (roots[ids]-curve[0])[:,None]*(1-ramp(0,.44,u))
        points[ids] = curve+offset+variation*ramp(0,.26,u)*w
        avail[ids]=False
        assigned+=len(ids)
        count+=1
        if assigned>.19*n:
            break
    s.volume.stats.update(tracedLocks=count,routedGuides=assigned)
