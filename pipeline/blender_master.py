"""Generate an editable, neutral CC0 rig from the unmodified HM08 asset data.

Run with the standalone bpy distribution. The pipeline uses these same OBJ,
target and joint sources directly so rebuilding a character never requires
round-tripping Edit Mode vertex numbers through an interchange format.
"""
import os
from base import *
os.environ.setdefault('BLENDER_USER_RESOURCES',str(ROOT/'.cache/blender-user'))
import bpy
from anatomy import islands
from mesh import bone_weight

def axes(a):
    return np.ascontiguousarray(np.asarray(a)[..., [0,2,1]]*[.1,-.1,.1],dtype='f')

def rig_object(joints,base):
    rig=bpy.data.armatures.new('Deformation skeleton')
    obj=bpy.data.objects.new('Deformation',rig)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active=obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    for k,(p,q,parent) in joints.items():
        bone=rig.edit_bones.new(k)
        bone.head=axes(p-base)
        bone.tail=axes(q-base)
        if bone.length<.0001:bone.tail.z+=.008
    for k,(_,_,parent) in joints.items():
        if parent:rig.edit_bones[k].parent=rig.edit_bones[parent]
    bpy.ops.object.mode_set(mode='OBJECT')
    obj.select_set(False)
    rig.display_type='STICK'
    obj.show_in_front=False
    return obj

def surface(name,v,q,uv,ft,disp,rig,w,mat):
    mesh=bpy.data.meshes.new(name)
    mesh.from_pydata(axes(v).tolist(),[],q.tolist())
    mesh.update()
    layer=mesh.uv_layers.new(name='SurfaceUV')
    layer.data.foreach_set('uv',np.asarray(uv[ft.ravel()],'f').ravel())
    mesh.materials.append(mat)
    mesh.polygons.foreach_set('use_smooth',np.ones(len(q),bool))
    obj=bpy.data.objects.new(name,mesh)
    bpy.context.collection.objects.link(obj)
    obj.parent=rig
    if disp:
        obj.shape_key_add(name='Basis',from_mix=False)
        for k,d in disp.items():
            shape=obj.shape_key_add(name=k,from_mix=False)
            shape.data.foreach_set('co',axes(v+d).ravel())
        obj.data.shape_keys.name=name+' facial targets'
    w=np.maximum(0,w)
    weights=w/np.maximum(.00001,w.sum(1,keepdims=True))
    for j,k in enumerate(rig['palette']):
        if weights[:,j].max()<=0:continue
        group=obj.vertex_groups.new(name=k)
        for ix in np.flatnonzero(weights[:,j]>0):
            group.add([int(ix)],float(weights[ix,j]),'REPLACE')
    skin=obj.modifiers.new('Deformation','ARMATURE')
    skin.object=rig
    return obj

def master():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version=0
    bpy.context.preferences.filepaths.file_preview_type='NONE'
    sc=bpy.context.scene
    sc.name='HM08 master'
    sc.unit_settings.system='METRIC'
    v,uv,f,ft,g=obj(T/'base.obj')
    B=np.array([0,v[:13380,1].min(),0.])
    bones,w=skeleton(v)
    for s,k in [('l','Left'),('r','Right')]:
        p=v[np.unique(f[g['joint-'+s+'-eye']])].mean(0)
        bones['Eye'+k]=(p,p+[0,0,.148],'Head')
    w=np.pad(w,((0,0),(0,2)))
    rig=rig_object(bones,B)
    rig['palette']=list(bones)
    data=shape_stack()
    delta={k:data[:13380,i] for i,k in enumerate(FACS)}
    # The source tongueOut target acts on the tongue helper. Show lip
    # cushioning on the body while the oral mesh carries the displacement.
    x,y,z=(v[:13380]-v[474]).T
    delta['tongueOut']=(np.exp(-(x/.122)**2-((y+.054)/.052)**2)*ramp(-.14,-.024,z))[:,None]*[0,-.0048,.0071]
    materials={}
    for name,color in [('Clay',(.54,.44,.35)),('Globe',(.73,.73,.695)),('Teeth',(.86,.81,.72)),('Tongue',(.42,.12,.105))]:
        a=materials[name]=bpy.data.materials.new(name)
        a.diffuse_color=(*color,1.)
    body=surface('Master',v[:13380]-B,f[g['body']],uv,ft[g['body']],delta,rig,w[:13380],materials['Clay'])
    body['source']='MakeHuman HM08 CC0'
    body['vertexOrder']='HM08 body indices 0 to 13379'
    body['license']='CC0-1.0'
    # Semantic selection sets do not affect the armature.
    fq,_,tags=islands()
    for zone,index in [('Head chart',0),('Inner mouth',1)]:
        body.vertex_groups.new(name=zone).add(np.unique(fq[tags==index]).tolist(),1.,'REPLACE')
    for path,name in [('teeth/teeth_base','Teeth'),('tongue/tongue01','Tongue')]:
        base=attached(path,v)
        _,uv,f,ft,_=obj(T/path/(Path(path).name+'.obj'))
        changes={}
        for i,k in enumerate(FACS):
            d=attached(path,v+data[:,i])-base
            if np.abs(d).max()>1e-5:changes[k]=d
        child=surface(name,base-B,f,uv,ft,changes,rig,bone_weight(bones,len(base)),materials[name])
        for k in changes:
            driver=child.data.shape_keys.key_blocks[k].driver_add('value').driver
            driver.type='AVERAGE'
            var=driver.variables.new()
            var.name='amount'
            var.type='SINGLE_PROP'
            var.targets[0].id_type='KEY'
            var.targets[0].id=body.data.shape_keys
            var.targets[0].data_path='key_blocks["'+k+'"].value'
    for k in ('EyeLeft','EyeRight'):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=36,ring_count=20,radius=.0121,location=axes(bones[k][0]-B))
        eye=bpy.context.active_object
        eye.name=k
        eye.data.materials.append(materials['Globe'])
        eye.parent=rig
        eye.vertex_groups.new(name=k).add(list(range(len(eye.data.vertices))),1.,'REPLACE')
        eye.modifiers.new('Deformation','ARMATURE').object=rig
        bpy.ops.object.shade_smooth()
    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active=body
    body.select_set(True)
    for area in bpy.context.screen.areas:
        if area.type=='VIEW_3D':
            space=area.spaces.active
            space.region_3d.view_distance=.57
            space.region_3d.view_location=axes(bones['EyeLeft'][0]*[0,1,1]-B)
            space.region_3d.view_rotation=(.7071068,.7071068,0,0)
            space.overlay.show_overlays=False
            space.shading.light='STUDIO'
            space.shading.color_type='MATERIAL'
            space.shading.show_cavity=True
    txt=bpy.data.texts.new('Read me')
    txt.write('CC0 master derived from MakeHuman HM08 and the Face Units asset pack.\nThe editable cage retains source vertex numbers and its UV chart.\nUse the Master shape keys for expressions. The oral attachments follow those weights.\nThe Python build fits this cage to each capture and replaces the dental placeholder.\nSee templates/LICENSE.ASSETS.md and docs/provenance.md in the project.\n')
    assert len(body.data.shape_keys.key_blocks)==53
    assert len(rig.data.bones)==54
    assert all(b.use_deform for b in rig.data.bones)
    file=T/'master.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(file),compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(file))
    assert len(bpy.data.objects['Master'].data.vertices)==13380
    print('Saved and reopened',file,flush=True)
if __name__=='__main__':master()
