"""Headless Blender simplification for skinned distance-level surfaces.

Collapse garment and extremity edges with the original UV loops and group
weights attached. Facial topology stays canonical across all 52 expressions.
"""
import numpy as np
from mesh import Mesh

def decimate(mesh,ratio):
    if mesh.shapes or mesh.colors is not None or mesh.custom_n is not None:
        raise ValueError('Only unshaped cloth and extremities are eligible')
    import bpy
    data=bpy.data.meshes.new(mesh.name)
    obj=bpy.data.objects.new(mesh.name,data)
    bpy.context.scene.collection.objects.link(obj)
    try:
        data.from_pydata(mesh.v.tolist(),[],mesh.f.tolist())
        layer=data.uv_layers.new(name='SurfaceUV')
        layer.data.foreach_set('uv',np.asarray(mesh.uv[mesh.ft.ravel()],'f').ravel())
        palette=np.nonzero(mesh.w.max(0)>1e-6)[0]
        for j in palette:
            group=obj.vertex_groups.new(name='bone_'+str(j))
            for ix in np.flatnonzero(mesh.w[:,j]>1e-6):
                group.add([int(ix)],float(mesh.w[ix,j]),'REPLACE')
        mod=obj.modifiers.new('Distance','DECIMATE')
        mod.ratio=ratio
        mod.use_collapse_triangulate=True
        dg=bpy.context.evaluated_depsgraph_get()
        reduced=obj.evaluated_get(dg).data
        reduced.calc_loop_triangles()
        coords=np.array([v.co[:] for v in reduced.vertices])
        weights=np.zeros((len(coords),mesh.w.shape[1]))
        for vertex in reduced.vertices:
            for g in vertex.groups:weights[vertex.index,palette[g.group]]=g.weight
        if np.any(weights.sum(axis=1)<1e-6):raise ValueError('Lost vertex weights on '+mesh.name)
        uv=np.array([p.uv[:] for p in reduced.uv_layers[0].data])
        faces=np.array([t.vertices[:] for t in reduced.loop_triangles])
        tex=np.array([t.loops[:] for t in reduced.loop_triangles])
        # Preserve UV seams without representing every corner as a vertex.
        uv,lookup=np.unique(uv,axis=0,return_inverse=True)
        return Mesh(mesh.name,coords,faces,uv,lookup.ravel()[tex],mesh.material,weights)
    finally:
        bpy.data.objects.remove(obj,do_unlink=True)
        bpy.data.meshes.remove(data)

def distant(meshes):
    ratios={'Canvas':.40,'Hands':.20,'Boot':.31,'Collar':.48}
    return [decimate(m,ratios[m.name]) if m.name in ratios else m for m in meshes]
