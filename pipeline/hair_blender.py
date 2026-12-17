"""Blender authoring companion to face.glb. No startup handlers or embedded Python."""
import os
import json
import numpy as np
from base import ROOT, unit
from hair_contact import WIND_MM, MAX_DRIVE

os.environ.setdefault('BLENDER_USER_RESOURCES', str(ROOT/'.cache/blender-user'))
import bpy
from mathutils import Vector


def blender_xyz(p):
    return p[..., [0, 2, 1]]*[1, -1, 1]


def attribute(data, label, kind, domain, values):
    prop = {'FLOAT_VECTOR':'vector', 'FLOAT2':'vector', 'FLOAT':'value', 'INT':'value'}[kind]
    a = data.attributes.get(label) or data.attributes.new(label, kind, domain)
    a.data.foreach_set(prop, np.ascontiguousarray(values, 'i' if kind == 'INT' else 'f').ravel())


def pigment(s):
    """Strand-to-strand variation, darker roots and a separate silver population."""
    m = bpy.data.materials.new('Hair • Cortex')
    m.use_nodes = True
    tree = m.node_tree
    tree.nodes.clear()
    def node(kind, x, y):
        n = tree.nodes.new('ShaderNode'+kind)
        n.location = x, y
        return n
    link = tree.links.new
    info = node('HairInfo', -960, 60)
    palette = node('ValToRGB', -704, 100)
    palette.label = 'Natural variation'
    tone = node('Attribute',-960,315)
    tone.attribute_name = 'fibre_tone'
    link(tone.outputs['Fac'], palette.inputs[0])
    color = (np.array(s.rgb)/255.)**2.2
    m.diffuse_color = (*color, 1)
    silver = s.cfg['silver']
    stops = palette.color_ramp.elements
    stops[0].color = (*(color*.25), 1)
    stops[1].color = (*(color*2.35), 1)
    if silver > 0:
        stops[1].color = (.71, .68, .64, 1)
        if silver < 1:
            stops.new(1-silver).color = (.24, .216, .19, 1)
            stops.new(max(.001, .98-silver)).color = (*(color*1.72), 1)
        else:
            stops[0].color = (.21, .19, .18, 1)
    tips = node('ValToRGB', -695, -202)
    tips.label = 'Root to tip'
    link(info.outputs['Intercept'], tips.inputs[0])
    tips.color_ramp.elements[0].color = (.32, .29, .26, 1)
    tips.color_ramp.elements[1].position = .48
    mix = node('MixRGB', -352, 88)
    mix.blend_type = 'MULTIPLY'
    mix.inputs[0].default_value = 1.
    link(palette.outputs[0], mix.inputs[1])
    link(tips.outputs[0], mix.inputs[2])
    bsdf = node('BsdfHairPrincipled', -96, 74)
    bsdf.parametrization = 'COLOR'
    bsdf.inputs['Roughness'].default_value = s.cfg['roughness']
    bsdf.inputs['Radial Roughness'].default_value = .38
    bsdf.inputs['Random Roughness'].default_value = .16
    link(mix.outputs[0], bsdf.inputs['Color'])
    link(bsdf.outputs[0], node('OutputMaterial', 258, 72).inputs['Surface'])
    return m


def scalp_shade(s,face,path):
    """Project the same brushed root shadows onto the skin in Cycles.

    Store a separate vertex attribute so the facial UVs and the surface UV
    binding of both hair objects remain unchanged through re-import.
    """
    mesh = face.data
    xyz = np.empty((len(mesh.vertices),3),'f')
    mesh.vertices.foreach_get('co',xyz.ravel())
    local = (xyz[:,[0,2,1]]*[1,1,-1]-s.eye)*1000
    uv = s.chart(unit((local-s.center)/s.axes))/(s.size-1)
    uv[:,1] = 1.-uv[:,1]
    attribute(mesh,'root_chart','FLOAT_VECTOR','POINT',np.c_[uv,np.zeros(len(uv))])
    tree = mesh.materials[0].node_tree
    def node(kind,x,y):
        n = tree.nodes.new('ShaderNode'+kind)
        n.location = x,y
        return n
    link = tree.links.new
    base = next(n for n in tree.nodes if n.type=='BSDF_PRINCIPLED').inputs['Base Color']
    existing = base.links[0].from_socket
    chart = node('Attribute',-1140,-1840)
    chart.attribute_name = 'root_chart'
    tex = node('TexImage',-882,-1840)
    tex.image = bpy.data.images.load(str(path))
    tex.image.pack()
    tex.extension = 'CLIP'
    link(chart.outputs['Vector'],tex.inputs['Vector'])
    amount = node('Math',-540,-1880)
    amount.operation = 'MULTIPLY'
    amount.inputs[1].default_value = .83
    link(tex.outputs['Alpha'],amount.inputs[0])
    result = node('MixRGB',-300,-1630)
    result.label = 'Root shadow'
    link(amount.outputs[0],result.inputs[0])
    link(existing,result.inputs[1])
    link(tex.outputs['Color'],result.inputs[2])
    link(result.outputs[0],base)


def detail(sc):
    """Keep some unfiltered strand detail in the denoised Cycles image."""
    sc.render.compositor_device = 'CPU'
    sc.render.compositor_denoise_device = 'CPU'
    sc.cycles.use_denoising = True
    sc.view_layers[0].cycles.denoising_store_passes = True
    tree = bpy.data.node_groups.new('Hair • fibre detail', 'CompositorNodeTree')
    sc.compositing_node_group = tree
    tree.interface.new_socket(name='Image', in_out='OUTPUT', socket_type='NodeSocketColor')
    src = tree.nodes.new('CompositorNodeRLayers')
    src.location = -360, 80
    mix = tree.nodes.new('ShaderNodeMix')
    mix.data_type = 'RGBA'
    mix.label = 'Retain fine fibres'
    mix.inputs[0].default_value = .185
    out = tree.nodes.new('NodeGroupOutput')
    out.location = 260, 30
    tree.links.new(src.outputs['Image'], mix.inputs[6])
    tree.links.new(src.outputs['Noisy Image'], mix.inputs[7])
    tree.links.new(mix.outputs[2], out.inputs[0])


def scene(folder, s):
    from blender_faces import setup_scene, skin_preview, eye_preview, use_take
    bpy.ops.wm.read_factory_settings(use_empty=True)
    prefs = bpy.context.preferences.filepaths
    prefs.save_version = 0
    prefs.file_preview_type = 'NONE'
    sc = bpy.context.scene
    sc.render.fps = 30
    bpy.ops.import_scene.gltf(filepath=str(folder/'face.glb'), import_pack_images=True)
    use_take('Reel')
    face = bpy.data.objects['Face']
    skin_preview(folder, face)
    eye_preview()
    setup_scene(sc, face, {'name':folder.name.title()})
    # A large, dimmer rim preserves detail in broad glancing highlights.
    rim = bpy.data.lights['Kicker']
    rim.energy = 1.45
    rim.size = .48
    sc.name = folder.name.title()+' • '+s.cfg['style'].title()
    sc.world.color = (.093, .119, .15)
    sc.cycles.samples = 128
    detail(sc)
    sc.render.threads_mode = 'FIXED'
    sc.render.threads = 7
    sc.render.filter_size = .85
    sc.cycles.max_bounces = 6
    sc.cycles.transparent_max_bounces = 8
    sc.render.resolution_x, sc.render.resolution_y = 1080, 1200
    sc.render.resolution_percentage = 100
    sc.camera.data.lens = 110
    sc.view_settings.look = 'AgX - Medium High Contrast'
    arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
    return sc, arm, face


def frame(sc, s, angle=-.23, elevation=.06, distance=1.095):
    center = Vector(blender_xyz(s.eye)) + Vector((0, .064, -.004))
    cam = sc.camera
    cam.location = center + distance*Vector((np.sin(angle)*np.cos(elevation),
                                            -np.cos(angle)*np.cos(elevation), np.sin(elevation)))
    cam.rotation_euler = (center-cam.location).to_track_quat('-Z', 'Y').to_euler()


def build_curves(s, g, face, arm, collection, cloud=None):
    mesh = face.data
    mesh.calc_loop_triangles()
    uv = np.empty((len(mesh.loops), 2), 'f')
    mesh.uv_layers.active.data.foreach_get('uv', uv.ravel())
    loops = np.empty((len(mesh.loop_triangles), 3), 'i')
    mesh.loop_triangles.foreach_get('loops', loops.ravel())
    chart = uv[loops]
    # Surface UVs must refer to the same corners after glTF import.
    vertices = np.empty((len(mesh.vertices), 3), 'f')
    mesh.vertices.foreach_get('co', vertices.ravel())
    indices = np.empty(len(mesh.loops), 'i')
    mesh.loops.foreach_get('vertex_index', indices)
    imported = vertices[indices[loops[g.triangle]]]
    expected = blender_xyz(s.v[s.tri[g.triangle]]*.001+s.eye)
    if not np.allclose(imported, expected, atol=1e-6):
        raise ValueError('Blender changed the order of the scalp triangles')
    def make(label, p, radius, tri, bary, ids):
        data = bpy.data.hair_curves.new(label)
        data.add_curves([p.shape[1]]*len(p))
        data.set_types(type='CATMULL_ROM')
        xyz = blender_xyz(p*.001+s.eye)
        data.position_data.foreach_set('vector', np.ascontiguousarray(xyz, 'f').ravel())
        data.surface = face
        data.surface_uv_map = mesh.uv_layers.active.name
        data.use_sculpt_collision = True
        data.surface_collision_distance = .00035
        attribute(data, 'radius', 'FLOAT', 'POINT', radius)
        attribute(data, 'surface_uv_coordinate', 'FLOAT2', 'CURVE', (chart[tri]*bary[..., None]).sum(1))
        # Object-relative triangle samples survive UV seams and head turns.
        # Keep the original root and curve IDs so brush edits round-trip.
        for i,corner in enumerate(indices[loops[tri]].T):
            attribute(data,'root_corner_'+str(i),'INT','CURVE',corner)
        attribute(data,'root_weights','FLOAT_VECTOR','CURVE',bary)
        attribute(data,'root_rest','FLOAT_VECTOR','CURVE',xyz[:,0])
        attribute(data, 'guide_id', 'INT', 'CURVE', ids)
        attribute(data, 'observed_children', 'INT', 'CURVE', g.observed[ids])
        attribute(data, 'release_fraction', 'FLOAT', 'CURVE', g.release[ids])
        attribute(data, 'mobility', 'FLOAT', 'CURVE', g.soft[ids])
        attribute(data, 'phase', 'FLOAT', 'CURVE', g.phase[ids])
        obj = bpy.data.objects.new(label, data)
        collection.objects.link(obj)
        obj.parent = arm
        obj.parent_type = 'BONE'
        obj.parent_bone = 'Head'
        bpy.context.view_layer.update()
        obj.matrix_parent_inverse = obj.matrix_world.inverted()
        return obj
    ids = np.arange(len(g.points))
    master=getattr(s,'master',g)
    guides = make('Groom Guides', master.points, np.full(g.points.shape[:2], .00017), g.triangle, g.bary, ids)
    attribute(guides.data, 'rest_position', 'FLOAT_VECTOR', 'POINT', blender_xyz(master.points*.001+s.eye))
    guides.hide_render = True
    guides.hide_set(True)
    if cloud is None:
        from hair_strands import build
        cloud=build(s,g)
    p,ids=cloud.positions,cloud.ids
    strands=make('Render Strands',p,cloud.radius,cloud.tri,cloud.bary,ids)
    # Store only local correspondence. The evaluated face supplies the
    # motion, so changing an action or a shape key still moves the roots.
    from hair_skin import coefficients
    attribute(mesh,'scalp_neutral','FLOAT_VECTOR','POINT',vertices)
    corners=indices[loops]
    attached=np.empty_like(p)
    follow=np.empty_like(p)
    for i in range(0,len(ids),4096):
        sl = slice(i,i+4096)
        links=cloud.links[sl]
        attached[sl]=corners[links[...,0]]
        follow[sl]=coefficients(links)
    attached[~follow.any(axis=-1)]=0
    attribute(strands.data,'skin_points','FLOAT_VECTOR','POINT',attached)
    attribute(strands.data,'skin_weights','FLOAT_VECTOR','POINT',follow)
    attribute(strands.data,'wind_limit','FLOAT','POINT',cloud.limits)
    from hair_palette import pigment_samples
    samples=pigment_samples(s,cloud)
    silver=s.cfg['silver']
    value=np.where(samples<0,1.-silver-samples*silver,samples*max(0.,1.-silver-.02))
    attribute(strands.data,'fibre_tone','FLOAT','CURVE',value)
    strands.data.materials.append(pigment(s))
    return guides, strands


def render(sc, path, width=540, samples=8):
    sc.cycles.samples = samples
    sc.render.resolution_x, sc.render.resolution_y = width, int(width*10/9)
    sc.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def modifiers(obj, guide, count, cfg):
    """Live guide offsets and secondary motion. Propagate sculpt deltas by point index."""
    tree = bpy.data.node_groups.new('Thrum • Hair controls', 'GeometryNodeTree')
    ui = tree.interface
    ui.new_socket(name='Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ui.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    for label, lo, hi, value in [('Length', .1, 1, 1), ('Wind', -1, 1, cfg['wind']),
                                 ('Gust speed', .1, 4, 1), ('Sway', -1, 1, 0)]:
        socket = ui.new_socket(name=label, in_out='INPUT', socket_type='NodeSocketFloat')
        socket.min_value, socket.max_value, socket.default_value = lo, hi, value

    def node(kind, x, y):
        n = tree.nodes.new(kind)
        n.location = x, y
        return n

    def connect(value, socket):
        if isinstance(value, bpy.types.NodeSocket):
            tree.links.new(value, socket)
        else:
            socket.default_value = value

    def math(op, a, b, x, y):
        n = node('ShaderNodeMath', x, y)
        n.operation = op
        connect(a, n.inputs[0])
        if b is not None:
            connect(b, n.inputs[1])
        return n.outputs[0]

    def attr(name, data_type, x, y):
        n = node('GeometryNodeInputNamedAttribute', x, y)
        n.data_type = data_type
        n.inputs['Name'].default_value = name
        return n.outputs[0]

    group = node('NodeGroupInput', -1560, 680).outputs
    info = node('GeometryNodeObjectInfo', -1490, 400)
    info.inputs['Object'].default_value = guide
    delta = node('ShaderNodeVectorMath', -1190, 120)
    delta.operation = 'SUBTRACT'
    connect(node('GeometryNodeInputPosition', -1490, 120).outputs[0], delta.inputs[0])
    connect(attr('rest_position', 'FLOAT_VECTOR', -1490, -20), delta.inputs[1])
    index = node('GeometryNodeInputIndex', -1490, -440)
    point = node('GeometryNodeCurveOfPoint', -1170, -460)
    connect(index.outputs[0], point.inputs[0])
    start = math('MULTIPLY', attr('guide_id', 'INT', -1490, -225), count, -1200, -185)
    offset = math('ADD', start, point.outputs[1], -932, -280)
    sample = node('GeometryNodeSampleIndex', -656, 245)
    sample.data_type = 'FLOAT_VECTOR'
    sample.domain = 'POINT'
    connect(info.outputs['Geometry'], sample.inputs['Geometry'])
    connect(delta.outputs[0], sample.inputs['Value'])
    connect(offset, sample.inputs['Index'])
    sculpt = node('GeometryNodeSetPosition', -410, 560)
    connect(group['Geometry'], sculpt.inputs[0])
    connect(sample.outputs[0], sculpt.inputs['Offset'])

    # Sample the head-local face displacement at nearby strand controls.
    # A translating root alone can drag the tips through a moving temple.
    skin=node('GeometryNodeObjectInfo',-1550,1810)
    skin.transform_space='RELATIVE'
    skin.inputs['Object'].default_value=obj.data.surface
    skin.label='Moving scalp in head space'
    displacement=node('ShaderNodeVectorMath',-1410,2240)
    displacement.operation='SUBTRACT'
    connect(node('GeometryNodeInputPosition',-1690,2310).outputs[0],displacement.inputs[0])
    connect(attr('scalp_neutral','FLOAT_VECTOR',-1690,2190),displacement.inputs[1])
    corners=node('ShaderNodeSeparateXYZ',-1140,1450)
    connect(attr('skin_points','FLOAT_VECTOR',-1410,1450),corners.inputs[0])
    weights=node('ShaderNodeSeparateXYZ',-1100,1050)
    local=attr('skin_weights','FLOAT_VECTOR',-1360,1080)
    connect(local,weights.inputs[0])
    total=None
    for i in range(3):
        y=2150-320*i
        read=node('GeometryNodeSampleIndex',-925,y)
        read.data_type='FLOAT_VECTOR'
        read.domain='POINT'
        connect(skin.outputs['Geometry'],read.inputs['Geometry'])
        connect(displacement.outputs[0],read.inputs['Value'])
        connect(corners.outputs[i],read.inputs['Index'])
        part=node('ShaderNodeVectorMath',-694,y)
        part.operation='SCALE'
        connect(read.outputs[0],part.inputs[0])
        connect(weights.outputs[i],part.inputs['Scale'])
        if total is None:total=part.outputs[0]
        else:
            combine=node('ShaderNodeVectorMath',-520+180*i,y+135)
            combine.operation='ADD'
            connect(total,combine.inputs[0])
            connect(part.outputs[0],combine.inputs[1])
            total=combine.outputs[0]
    bind=node('GeometryNodeSetPosition',245,830)
    bind.label='Follow scalp expressions'
    connect(sculpt.outputs[0],bind.inputs[0])
    connect(local,bind.inputs['Selection'])
    connect(total,bind.inputs['Offset'])

    ctl = node('NodeGroupInput', -464, -380).outputs
    time = node('GeometryNodeInputSceneTime', -470, -720).outputs[0]
    t = math('MULTIPLY', time, ctl['Gust speed'], -208, -604)
    freq = math('MULTIPLY', t, 3.141593, 12, -630)
    phase = attr('phase', 'FLOAT', 12, -874)
    phase = math('MULTIPLY', phase, .21, 220, -880)
    factor = math('DIVIDE',point.outputs[1],count-1,393,-116)
    lag = math('MULTIPLY', factor, .92, 580, -280)
    theta = math('ADD', freq, phase, 451, -680)
    wave = math('SINE', math('SUBTRACT', theta, lag, 764, -590), None, 970, -610)
    breeze = math('ADD', math('MULTIPLY', wave, .44, 1170, -560), .56, 1366, -540)
    power = math('MULTIPLY', breeze, ctl['Wind'], 1554, -497)
    combined = math('ADD', power, ctl['Sway'], 1754, -405)
    strength = math('MINIMUM', math('MAXIMUM',combined,-MAX_DRIVE,1980,-541),MAX_DRIVE,2230,-545)
    free = math('POWER', factor, 2.15, 987, -148)
    mobile = math('MULTIPLY', free, attr('mobility', 'FLOAT', 966, -366), 1212, -143)
    limited = math('MULTIPLY',mobile,attr('wind_limit','FLOAT',1212,112),1542,-114)
    distance = math('MULTIPLY', limited, strength, 1960, -159)
    flow = node('ShaderNodeVectorMath', 2168, -20)
    flow.operation = 'SCALE'
    flow.inputs[0].default_value = blender_xyz(WIND_MM*.001)
    connect(distance, flow.inputs['Scale'])
    move = node('GeometryNodeSetPosition', 2410, 557)
    connect(bind.outputs[0], move.inputs[0])
    connect(flow.outputs[0], move.inputs['Offset'])
    # Bypass trimming at full length so the authored curve topology survives.
    cut = node('GeometryNodeTrimCurve', 2670, 290)
    connect(move.outputs[0], cut.inputs[0])
    connect(group['Length'], cut.inputs['End'])
    switch = node('GeometryNodeSwitch', 2960, 580)
    switch.input_type = 'GEOMETRY'
    connect(math('LESS_THAN', group['Length'], .99999, 2610, 854), switch.inputs[0])
    connect(move.outputs[0], switch.inputs[1])
    connect(cut.outputs[0], switch.inputs[2])
    connect(switch.outputs[0], node('NodeGroupOutput', 3190, 581).inputs[0])
    mod = obj.modifiers.new('Groom • cut and motion', 'NODES')
    mod.node_group = tree
    return mod


def inspect(s, g):
    """Inspect actual evaluated positions after save/reopen, including bone motion."""
    sc = bpy.context.scene
    o = bpy.data.objects['Render Strands']
    guide = bpy.data.objects['Groom Guides']
    mod = o.modifiers[0]
    if o.parent_bone != 'Head' or guide.parent_bone != 'Head' or len(guide.data.curves) != len(g.points):
        raise ValueError('Lost guide or armature binding')
    if not all(im.packed_file for im in bpy.data.images if im.source == 'FILE'):
        raise ValueError('Unpacked portrait texture')
    if len(bpy.data.actions) != 12:
        raise ValueError('Missing performance actions')
    def control(name,value):
        key = mod.node_group.interface.items_tree[name].identifier
        inputs = getattr(getattr(mod,'properties',None),'inputs',None)
        if inputs is not None:
            getattr(inputs,key).value = float(value)
        else:
            mod[key] = float(value)
        o.update_tag()

    def positions(value, frame):
        control('Wind',value)
        sc.frame_set(frame)
        deps = bpy.context.evaluated_depsgraph_get()
        evaluated = o.evaluated_get(deps)
        data = evaluated.data
        xyz = np.empty((len(data.points), 3), 'f')
        data.position_data.foreach_get('vector', xyz.ravel())
        return xyz.reshape(len(data.curves), -1, 3), np.array(evaluated.matrix_world)
    still, base = positions(0, 0)
    windy, _ = positions(1, 0)
    move = np.linalg.norm(windy-still, axis=-1)*1000
    del windy
    if not np.isfinite(move).all() or move[:, 0].max() > .001 or move[:, -1].max() <= 0.:
        raise ValueError('Invalid wind response')
    # Verify a real brush edit on the reopened scene. Restore it before
    # evaluating the cut or rendering the portrait. Nothing is re-saved.
    point = guide.data.curves[0].points[-1]
    original = point.position.copy()
    point.position.x += .003
    guide.data.update_tag()
    combed, _ = positions(0, 0)
    point.position = original
    guide.data.update_tag()
    ids = np.empty(len(still),'i')
    o.data.attributes['guide_id'].data.foreach_get('value',ids)
    delta = (combed[:,-1]-still[:,-1])*1000
    if (not np.allclose(delta,(ids==0)[:,None]*[3,0,0],atol=.001) or
            not np.allclose(combed[:,0],still[:,0],atol=1e-6)):
        raise ValueError('Guide edit failed to carry only its bound strands')
    del combed
    control('Length',.5)
    sc.frame_set(0)
    cut = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    remaining = len(cut.points)/still.shape[0]/still.shape[1]
    if len(cut.curves)!=len(still) or not .1<remaining<.95:
        raise ValueError('Length control did not trim the groom')
    control('Length',1)
    _, posed = positions(s.cfg['wind'], 121)
    if np.max(abs(base-np.eye(4))) > .0001 or np.allclose(base, posed):
        raise ValueError('Head bone does not carry the strands')
    # Evaluate skin attachment independently of the Geometry Nodes graph,
    # on a brow-heavy Reel frame where a bone-only link has visible drift.
    animated,local=positions(s.cfg['wind'],457)
    deps=bpy.context.evaluated_depsgraph_get()
    face=o.data.surface.evaluated_get(deps)
    rel=np.linalg.inv(local)@np.asarray(face.matrix_world)
    xyz=np.empty((len(face.data.vertices),3),'f')
    face.data.vertices.foreach_get('co',xyz.ravel())
    xyz=xyz@rel[:3,:3].T+rel[:3,3]
    weights=np.empty((len(still),3),'f')
    o.data.attributes['root_weights'].data.foreach_get('vector',weights.ravel())
    corners=np.empty((3,len(still)),'i')
    for i,arr in enumerate(corners):
        o.data.attributes['root_corner_'+str(i)].data.foreach_get('value',arr)
    exact=(xyz[corners.T]*weights[...,None]).sum(1)
    error=float(np.linalg.norm(animated[:,0]-exact,axis=-1).max()*1000)
    if not np.isfinite(error) or error>.002:
        raise ValueError('Strands do not follow the animated scalp')
    sc.frame_set(0)
    return dict(blender=bpy.app.version_string, strands=len(still), samples=still.shape[1], clips=len(bpy.data.actions),
                brushChildren=int((ids==0).sum()), halfTrimPointRatio=round(remaining,4),
                posedRootDriftMm=round(error,6),
                windRootDriftMm=float(move[:, 0].max()), windMaxTipMm=float(move[:, -1].max()))


def project(folder, dest, s, g, preview, cloud=None):
    sc, arm, face = scene(folder, s)
    scalp_shade(s,face,dest/'roots.png')
    frame(sc, s)
    collection = bpy.data.collections.new('Hair • '+s.cfg['style'])
    sc.collection.children.link(collection)
    guides, strands = build_curves(s, g, face, arm, collection, cloud)
    modifiers(strands, guides, g.points.shape[1], s.cfg)
    guides['headDigest'] = s.face_hash
    guides['seed'] = s.cfg['seed']
    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active = strands
    strands.select_set(True)
    for area in bpy.context.screen.areas:
        if area.type == 'PROPERTIES':
            area.spaces.active.context = 'MODIFIER'
    notes = bpy.data.texts.new('Hair • artist notes')
    notes.write('Render Strands → modifiers for Length, Wind, Gust speed and Sway. Keyframe any control.\n'
                'Scalp binding follows the animated Face. Use the neutral first frame for rest grooming.\n'
                'Unhide Groom Guides in the Outliner and sculpt with Comb or Snake Hook. Keep roots and point counts fixed.\n'
                'Save your edits as a separate .blend and pass --from-blend to rebuild all three realtime levels.\n'
                'Cycles uses the Hair • Cortex material. The Reel drives the head. All distances are metres.\n\n'
                +json.dumps(s.cfg, indent=2))
    file = dest/'hair.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(file),use_scripts=False)
    report = inspect(s, g)
    if preview:
        render(bpy.context.scene, dest/'portrait.png', 1280, 160)
    return report
