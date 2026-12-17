"""Reopen the delivered GLBs, test the actual animation slots, and save packed portrait scenes.

The WebGL renderer is independent. This script recreates crease height and
closed-eyelid blending as a convenience for artists working inside Blender.
"""
import argparse,os,json
from base import ROOT, FACS
from motion import performances
os.environ.setdefault('BLENDER_USER_RESOURCES',str(ROOT/'.cache/blender-user'))
import bpy
from mathutils import Vector

def animation_blocks():
    return [*bpy.data.shape_keys,*[ob for ob in bpy.data.objects if ob.type=='ARMATURE']]

def use_take(take):
    for owner in animation_blocks():
        a=owner.animation_data
        if not a:continue
        track=a.nla_tracks.get(take)
        if track:
            strip=track.strips[0]
            a.action=strip.action
            a.action_slot=strip.action_slot
        else:
            a.action=None
            if isinstance(owner,bpy.types.Key):
                for block in owner.key_blocks[1:]:block.value=0.
    bpy.context.scene.frame_start=0
    bpy.context.scene.frame_end=round(bpy.data.actions[take].frame_range[1])-1

def check(config):
    face=bpy.data.objects['Face']
    keys=face.data.shape_keys.key_blocks
    assert {k for k in keys.keys() if not k.startswith('__')}==set(FACS)|{'Basis'}
    armature=next(o for o in bpy.data.objects if o.type=='ARMATURE')
    assert set(armature.data.bones.keys())=={'Neck','Head','EyeLeft','EyeRight'}
    assert all(im.packed_file for im in bpy.data.images if im.source=='FILE')
    clips=performances(config.get('performance','standard')!='quiet',30,tuple(config.get('gaze',[0.,.016])),tuple(config.get('pitchByPose',{}).items()))
    assert set(clips)==set(bpy.data.actions.keys())
    measured={}
    for name,data in clips.items():
        use_take(name)
        max_err=0
        # Active Blender actions start at frame 0. Only the muted NLA
        # strips have the importer's original frame-one offset.
        samples=len(data['times'])
        count=0
        for i in sorted(set(range(0,samples,4))|{samples-1}):
            scene=bpy.context.scene
            time=data['times'][i]*scene.render.fps/scene.render.fps_base
            scene.frame_set(int(time),subframe=time-int(time))
            weights=data['channels'][i]
            for owner in animation_blocks():
                if isinstance(owner,bpy.types.Key):
                    for key in owner.key_blocks[1:]:
                        expected=weights.get(key.name,0)
                        max_err=max(max_err,abs(key.value-expected))
                        count+=1
        if max_err>.0005:raise ValueError((name,max_err))
        measured[name]={'samples':count,'maximumWeightError':max_err}
    use_take('Reel')
    return measured

def skin_preview(folder,face):
    keys=face.data.shape_keys
    mat=face.data.materials[0]
    tree=mat.node_tree
    def node(kind,label,x,y):
        n=tree.nodes.new('ShaderNode'+kind)
        n.label=label;n.location=(x,y)
        return n
    def link(src,dst):
        if isinstance(src,(int,float)):dst.default_value=src
        else:tree.links.new(src,dst)
    def math(operation,a,b,x,y):
        n=node('Math',operation.lower().replace('_',' '),x,y)
        n.operation=operation
        link(a,n.inputs[0]);link(b,n.inputs[1])
        return n.outputs[0]
    def image(name,x,y):
        n=node('TexImage',name,x,y)
        im=bpy.data.images.load(str(folder/name))
        if name=='wrinkles.png':
            im.alpha_mode='CHANNEL_PACKED'
            im.colorspace_settings.name='Non-Color'
        im.pack()
        n.image=im
        return n
    def strength(config,label,x,y):
        n=node('Value',label,x,y)
        target=n.outputs[0]
        target.default_value=0.
        driver=target.driver_add('default_value').driver
        driver.type='SCRIPTED'
        terms=[]
        for i,(name,weight) in enumerate(config.items()):
            v=driver.variables.new()
            v.type='SINGLE_PROP';v.name='a'+str(i)
            v.targets[0].id_type='KEY';v.targets[0].id=keys
            v.targets[0].data_path='key_blocks["'+name+'"].value'
            terms.append(f'{v.name}*{weight}')
        driver.expression='min(1.0,'+'+'.join(terms)+')'
        return target
    def both(key,gain):
        return {key+side:gain*.5 for side in ['Left','Right']}
    bsdf=next(n for n in tree.nodes if n.type=='BSDF_PRINCIPLED')
    bsdf.inputs['Subsurface Weight'].default_value=.126
    bsdf.inputs['Subsurface Scale'].default_value=.0026
    bsdf.inputs['Subsurface Radius'].default_value=(1.,.51,.27)
    bsdf.inputs['Specular IOR Level'].default_value=.289
    surface=bsdf.inputs['Normal']
    base=surface.links[0].from_socket
    wr=image('wrinkles.png',-2100,-1630)
    split=node('SeparateColor','Crease regions',-1770,-1640)
    link(wr.outputs[0],split.inputs[0])
    channels=[split.outputs[i] for i in range(3)]+[wr.outputs[1]]
    zones=[('Furrow',{**both('browDown',1.),**both('noseSneer',.52)}),
           ('Eyes',{**both('cheekSquint',.87),**both('eyeBlink',.31),**both('eyeSquint',.51)}),
           ('Forehead',{'browInnerUp':.64,**both('browOuterUp',.56),**both('eyeWide',.13)}),
           ('Smile',{**both('mouthSmile',1.),**both('mouthFrown',.46),**both('noseSneer',.49),'jawOpen':.29})]
    heights=[]
    for i,(name,config) in enumerate(zones):
        y=-1280-i*270
        w=strength(config,name,-1500,y-54)
        heights.append(math('MULTIPLY',channels[i],w,-1260,y))
    a=math('ADD',heights[0],heights[1],-1030,-1320)
    b=math('ADD',heights[2],heights[3],-1030,-1880)
    h=math('ADD',a,b,-805,-1560)
    bump=node('Bump','Dynamic relief',-550,-1440)
    link(h,bump.inputs['Height']);link(base,bump.inputs['Normal'])
    bump.inputs['Strength'].default_value=.66
    bump.inputs['Distance'].default_value=.00069
    link(bump.outputs[0],surface)
    # Both closed-eye patches live on one texture. The actor's left side
    # maps to U > .5. The transparent extent is padded to the skin chart.
    blink=image('blink.png',-1920,920)
    tex=node('TexCoord','Rest UV',-2090,1470)
    sep=node('SeparateXYZ','Side',-1880,1470)
    link(tex.outputs['UV'],sep.inputs[0])
    side=math('GREATER_THAN',sep.outputs[0],.5,-1670,1490)
    other=math('SUBTRACT',1.,side,-1460,1450)
    right=strength({'eyeBlinkRight':1.},'Right lid',-1450,1170)
    left=strength({'eyeBlinkLeft':1.},'Left lid',-1450,1700)
    r=math('MULTIPLY',right,other,-1260,1230)
    l=math('MULTIPLY',left,side,-1260,1630)
    eye=math('ADD',l,r,-1040,1370)
    ocular=json.loads((folder/'face.json').read_text()).get('ocular',{})
    alpha=blink.outputs[1]
    if ocular.get('contact'):
        alpha=math('MINIMUM',1.,math('MULTIPLY',alpha,1./.6,-1680,865),-1330,865)
    gate=math('MULTIPLY',eye,alpha,-820,1280)
    mix=node('MixRGB','Closed lids',-530,920)
    pigment=bsdf.inputs['Base Color']
    link(gate,mix.inputs[0]);link(pigment.links[0].from_socket,mix.inputs[1])
    link(blink.outputs[0],mix.inputs[2])
    link(mix.outputs[0],pigment)

def eye_preview():
    """Keep the cornea's clear highlight separate from the recessed pigment."""
    mat=bpy.data.materials['Iris']
    tree=mat.node_tree
    shader=next(n for n in tree.nodes if n.type=='BSDF_PRINCIPLED')
    pigment=shader.inputs['Base Color']
    shade=tree.nodes.new('ShaderNodeMixRGB')
    shade.location=(-310,420)
    shade.label='Iris under clear cornea'
    shade.blend_type='MULTIPLY'
    shade.inputs[0].default_value=1
    shade.inputs[2].default_value=(.605,.638,.683,1.)
    tree.links.new(pigment.links[0].from_socket,shade.inputs[1])
    tree.links.new(shade.outputs[0],pigment)
    shader.inputs['Coat Weight'].default_value=.31
    shader.inputs['Coat Roughness'].default_value=.065
    shader.inputs['Roughness'].default_value=.123

def setup_scene(scene,face,config):
    scene.name=config['name']+' • Facial performance'
    scene.render.engine='CYCLES'
    scene.cycles.samples=48
    scene.cycles.use_denoising=True
    scene.render.resolution_x=960;scene.render.resolution_y=1080
    scene.render.resolution_percentage=100
    scene.render.image_settings.file_format='PNG'
    scene.world=bpy.data.worlds.new('Studio grey')
    scene.world.color=(.148,.178,.194)
    corners=[face.matrix_world@Vector(b) for b in face.bound_box]
    center=Vector((0,-.061,.5*(min(p.z for p in corners)+max(p.z for p in corners))-.011))
    for name,offset,radius,watts,color in [('Key',(.29,-.40,.26),.36,5.1,(1.,.88,.78)),
            ('Fill',(-.4,-.36,.015),.43,1.9,(.71,.81,1.)),
            ('Kicker',(-.164,.292,.23),.31,3.8,(.87,.91,1.)),
            ('Catchlight',(-.189,-.458,.082),.043,.39,(1.,.981,.955))]:
        lamp=bpy.data.lights.new(name,'AREA')
        lamp.shape='DISK';lamp.size=radius;lamp.energy=watts;lamp.color=color
        o=bpy.data.objects.new(name,lamp)
        scene.collection.objects.link(o)
        o.location=center+Vector(offset)
        o.rotation_euler=(center-o.location).to_track_quat('-Z','Y').to_euler()
    data=bpy.data.cameras.new('Portrait');data.lens=125;data.clip_start=.001
    cam=bpy.data.objects.new('Portrait',data)
    scene.collection.objects.link(cam);scene.camera=cam
    cam.location=center+Vector((-.14,-1.06,.013))
    cam.rotation_euler=(center-cam.location).to_track_quat('-Z','Y').to_euler()
    for t,name in [(0,'Idle'),(1.65,'Blink'),(3.,'Smile'),(6.1,'Frown'),(9.15,'Speech'),(14.45,'Compress'),(16.8,'Stretch')]:
        scene.timeline_markers.new(name,frame=round(t*30))
    scene.frame_set(0)
    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active=face
    face.select_set(True)
    for area in bpy.context.screen.areas:
        if area.type=='VIEW_3D':
            space=area.spaces.active
            space.region_3d.view_perspective='CAMERA'
            space.region_3d.view_camera_zoom=14
            space.overlay.show_overlays=False
            space.shading.type='MATERIAL'
        if area.type=='PROPERTIES':area.spaces.active.context='DATA'

def project(subject,render=False):
    folder=ROOT/'exports'/subject
    config=json.loads((ROOT/'sources'/subject/'recipe.json').read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    camera=json.loads((folder/'face.json').read_text()).get('ocular',{})
    config['gaze']=camera.get('gaze',[0.,.016])
    config['pitchByPose']=camera.get('pitchByPose',{})
    prefs=bpy.context.preferences.filepaths
    prefs.save_version=0;prefs.file_preview_type='NONE'
    sc=bpy.context.scene
    sc.render.fps=30
    result=bpy.ops.import_scene.gltf(filepath=str(folder/'face.glb'),import_pack_images=True)
    if 'FINISHED' not in result:raise RuntimeError('GLB import failed')
    report=check(config)
    face=bpy.data.objects['Face']
    skin_preview(folder,face)
    eye_preview()
    setup_scene(sc,face,config)
    f=folder/'face.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(f),compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(f))
    sc=bpy.context.scene
    sc.frame_set(544)
    assert all(i.packed_file for i in bpy.data.images if i.source=='FILE')
    assert bpy.data.objects['Face'].data.shape_keys.key_blocks['jawOpen'].value>.37
    if render:
        sc.frame_set(0)
        sc.cycles.samples=36
        sc.render.resolution_percentage=80
        sc.render.filepath=str(folder/'preview.png')
        bpy.ops.render.render(write_still=True)
    print(subject,'Blender',bpy.app.version_string,'packed, reopened, max deviation',
          max(k['maximumWeightError'] for k in report.values()),flush=True)
    return dict(version=bpy.app.version_string,packed=True,weights=report)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('names',nargs='+')
    a.add_argument('--render',action='store_true')
    a.add_argument('--report',type=type(ROOT),default=ROOT/'.cache/animation-check.json')
    o=a.parse_args()
    o.report.parent.mkdir(parents=True,exist_ok=True)
    o.report.write_text(json.dumps({c:project(c,o.render) for c in o.names},indent=2)+'\n')
