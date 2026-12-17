"""Remove local folds introduced by expression transfer near the nostrils."""
import json
import numpy as np
from base import triangles
from conform import neighbor


def loading_controls(shapes,ids):
    """Use every public displacement that actually reaches the nasal patch."""
    singles=[(key,{key:1.}) for key,delta in shapes.items()
             if not key.startswith('__') and np.any(delta[ids])]
    pairs=[(k,{k:1.,k[:-4]+'Right':1.}) for k,_ in singles
           if k.endswith('Left') and k[:-4]+'Right' in shapes
           and np.any(shapes[k[:-4]+'Right'][ids])]
    return singles+pairs


def fair_nose(fit,mesh):
    """Fair only non-adjacent crossing faces in the resolved expression.

    Use the neutral nostrils to choose the search area. Check the real
    subdivided surface and back-substitute the correction into the private
    action or the isolated control. Never move the neutral face.
    """
    import bpy
    from mathutils.bvhtree import BVHTree
    from articulation import pose_weights
    rest=(mesh.v-[0.,fit.eye_y,fit.eye_z])*100.
    marks=np.asarray(fit.studies['neutral']['landmarks'])[[98,327,2],:2]
    reach=np.maximum(abs(marks[:,0]).max()+8.,24.)
    selected=(abs(rest[:,0])<reach)&(abs(rest[:,1]-marks[:,1].mean())<14.)&(rest[:,2]>-8.)
    t=triangles(mesh.f)
    ids,sub=np.unique(t[selected[t].all(1)],return_inverse=True)
    t=sub.reshape((-1,3))
    if not len(t):return
    facets=t.tolist()
    def collisions(v):
        tree=BVHTree.FromPolygons(v[ids].tolist(),facets,all_triangles=True)
        pairs=[(i,j) for i,j in tree.overlap(tree)
               if i<j and not set(facets[i]).intersection(facets[j])]
        if not pairs:return []
        return ids[np.unique(t[np.asarray(pairs)])]
    report={}
    W=neighbor(len(rest),mesh.f)
    # A dimple or a lip press can move the lower alar attachment even
    # with a full capture. Use the influence of the transferred motion.
    # Keep the repair on that muscle through blends. Cancelling it at
    # the endpoints with an equal and opposite private corrective allows
    # the same fold to return during nonlinear transitions. Check each
    # full gesture after its component muscles have been made safe.
    controls=loading_controls(mesh.shapes,ids)
    actions=[('__'+k,w) for k,w in pose_weights().items()]
    for channel,w in controls+actions:
        if channel not in mesh.shapes or w.get(channel,0.)<.6:continue
        pos=rest+sum(mesh.shapes[k]*(a*100.) for k,a in w.items() if k in mesh.shapes and a)
        original=pos.copy()
        for step in range(19):
            # As the previous correction reaches a clean end point, test
            # the intervening arc as well. Limit displacement to the fold.
            hit=set()
            for a in (1.,.84,.64,.4):
                hit.update(collisions(rest+a*(pos-rest)))
            if not hit:break
            field=np.zeros(len(rest))
            field[sorted(hit)]=1.
            for _ in range(3):field=np.maximum(field,.88*(W@field))
            if step<5:
                update=field[:,None]*((W@pos)-pos)
                pos+=.39*update+.19*(W@update)
            else:
                # A strong sneer can flatten the nostril itself. Ease
                # only the local motion back towards the intact resting
                # shape instead of repeatedly smoothing the same fold.
                for _ in range(8):field=np.maximum(field,.93*(W@field))
                pos+=.105*field[:,None]*(rest-pos)
        shift=pos-original
        peak=float(np.linalg.norm(shift,axis=1).max())
        if peak>0.:
            label=channel
            if not channel.startswith('__') and len(w)==2:
                # Attribute a paired correction to the muscle that owns
                # each side, with a soft transition across the midline.
                share=np.clip(.5+rest[:,0]/16.,0.,1.)[:,None]
                mesh.shapes[channel]+=.01*share*shift
                mesh.shapes[channel[:-4]+'Right']+=.01*(1.-share)*shift
                label=channel[:-4]+'Both'
            else:
                mesh.shapes[channel]+=shift*(.01/w[channel])
            report[label]=dict(maximumMm=round(peak,5),steps=step+1,
                              remainingVertices=len(collisions(pos)))
    (fit.cache/'nasal-contacts.json').write_text(json.dumps(report,indent=2))


def fair_auricle(fit,mesh):
    """Release a folded cartilage root on the subdivided ear only.

    The base cage can be clean even when the limit surface turns back on
    itself at the ear attachment. Query disjoint triangles in that patch.
    Preserve both ear position and topology outside the contacts. Surface
    validation still checks the entire exported head, including this patch.
    """
    import bpy
    from mathutils.bvhtree import BVHTree
    from conform import EAR_ROOT,mirror
    from scipy.spatial import cKDTree
    rest=(mesh.v-[0.,fit.eye_y,fit.eye_z])*100.
    roots=fit.v[np.r_[EAR_ROOT,mirror()[EAR_ROOT]]]
    near=cKDTree(roots).query(mesh.v)[0]<.29
    tris=triangles(mesh.f)
    use=near[tris].all(1)
    ids,sub=np.unique(tris[use],return_inverse=True)
    t=sub.reshape((-1,3))
    if not len(t):return
    facets=t.tolist()
    pos=rest.copy()
    W=neighbor(len(pos),mesh.f)
    counts=[]
    # A long lobule can turn the posterior attachment into a second
    # crossing after the first one opens. Recheck the accepted position.
    for step in range(81):
        tree=BVHTree.FromPolygons(pos[ids].tolist(),facets,all_triangles=True)
        cross=[(a,b) for a,b in tree.overlap(tree)
                  if a<b and not set(facets[a]).intersection(facets[b])]
        counts.append(len(cross))
        if not cross or step==80:break
        field=np.zeros(len(pos))
        field[ids[np.unique(t[np.asarray(cross)])]]=1.
        for _ in range(2):field=np.maximum(field,.56*(W@field))
        shift=.32*field[:,None]*((W@pos)-pos)
        candidate=pos+shift
        if np.max(np.linalg.norm(candidate-rest,axis=1))>1.74:break
        pos=candidate
    shift=pos-rest
    mesh.v+=shift*.01
    report=dict(initial=counts[0],remaining=counts[-1],steps=len(counts)-1,
                maximumMm=round(float(np.max(np.linalg.norm(shift,axis=1))),6))
    (fit.cache/'auricle-contacts.json').write_text(json.dumps(report,indent=2))
    return report
