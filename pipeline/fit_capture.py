"""Additional camera, performance and mouth studies for character fitting.
All remote steps are explicit and resumable. Rebuild uses stored observations only.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse, json, re
import numpy as np
from PIL import Image
from banana import ROOT, generate, perception
from extract import NORMAL, DEPTH, MASK
from cameras import camera_matrix, project
from restraint import study
from capture_set import FRONT, SPEECH, OBLIQUE, PROFILE, EXTRA, CAMERAS, MATERIAL, NEW_SCAN

STUDIES = {
    'closedSmile': 'A small warm CLOSED mouth smile of recognition. Corners curving upwards and slightly to one side. Both lips in full contact. No visible teeth.',
    'gentle': 'A genuinely friendly soft social smile with lips parted just enough to see the lower portion of the upper incisors. Mouth corners lift gently, jaw almost closed, soft cheeks, attentive eyes. A quiet smile, no laugh.',
    'full': 'A relaxed, radiantly happy natural broad tooth smile in the middle of a conversation. Cheeks lift, eyes narrow just a bit. Upper teeth clearly visible. Relaxed jaw barely open, lower teeth covered by the lower lip. Lips are soft, keep a sense of thickness. No open laugh or raised brows.',
    'laugh': 'Unrestrained spontaneous laughter, corners up, jaw open, eyes crinkle and slightly close, cheeks bunch, show both rows of teeth. Keep the head still and level.',
    'parted': 'Completely at rest with the lips relaxed and very slightly parted, as if just about to speak. A thin opening with a hint of incisor edge. No smile.',
    'jaw': 'Drop the jaw straight down quite far, as if at the dentist, lips slack, parted, softer corners, relaxed cheeks and eyes. No smile.',
    'surprise': 'Genuine surprise, brows and upper lids lift, wide eyes and relaxed lips in a loose open O.',
    'anger': 'Anger, brows knitting down and inward, creases at the bridge of the nose, lids tense, lips pressed tight and corners slightly lowered.',
    'pucker': 'Purse the lips firmly forward together, gathered to the centre, as for a kiss. No smile.',
    'A': 'The speaking vowel AH, a relaxed tall open mouth as in father.',
    'E': 'The speaking vowel EEE as in cheese, horizontally stretched lips exposing front teeth, without smiling.',
    'O': 'The speaking vowel OH as in boat, a round open lip shape.',
    'U': 'The speaking vowel OO as in blue, narrow hole, lips pushed forward.',
    'F': 'Mid consonant F as in fire, upper front teeth just touching the soft inner edge of the lower lip.',
    'M': 'Mid consonant MMM, both lips fully pressed together with a slight roll inward.',
}
SINGLE = """Create ONE high resolution action capture photograph of the EXACT SAME adult digital double as image 1. Match the first image as precisely as possible in head size, identity, head position, angle, crop, baldness, width of face, features, ears, brow shape, eye spacing, complexion, pores, age and marks, and plain background. Flat cross-polarized light, sharp fine realistic skin folds, natural moist eyes, lips and enamel. Locked long-lens camera. Only facial muscles move. No tilt, no change of viewpoint. Image 2 is the SAME person's mouth study and only defines the precise individual teeth, relative sizes, shapes, irregularities and colour. Do not copy its pose or crop. No writing or dividers. """
DENTAL = """Character continuity photography. Make a square 2 by 2 orthogonal contact sheet of exactly FOUR distinct close up dental study photographs, each fills one quadrant edge to edge, no text, no borders. These are additional camera angles for the same fictional adult digital double in all the references. Preserve the SPECIFIC imperfect teeth, tooth shapes, spacing, wear and shade of the first image, and individual gum pigmentation. In all four, realistic intraoral photographic lighting and no fingers or instruments in frame. Upper left, front close-up of both dental arches with lips drawn aside, contacting in a relaxed natural bite and gum margins visible. Upper right, same pose in a three-quarter side view revealing the relationship of the upper and lower teeth. Lower left, occlusal view looking upward into the upper dental arch, complete U shape with the two upper front teeth at the top centre of that panel, back molars on both sides, palate visible. Lower right, occlusal view looking down at the full lower arch, lower incisors at bottom center, with tongue held back. Faithful natural proportions for this specific adult. No disease or blood. No retouching or veneers. """

def calibration(fit, key, size=2048):
    yaw,pitch=(CAMERAS if key in CAMERAS else MATERIAL)[key]
    r,o,s=camera_matrix(fit,yaw,size)
    a=np.deg2rad(pitch)
    return np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]])@r,o,s

def guides(name,keys=EXTRA):
    from views import tripo,conform,raster,sample,interp
    # Preserve the acquisition frame when upgrading an existing compact rig.
    # Extra cameras use the original sculpt, independent of the motion prior.
    fit=conform(name,prior=True)
    v,uv,f,rgb=tripo(fit)
    for k in keys:
        dest=fit.d/'scan'/('target-'+k+'.jpg')
        if dest.exists():continue
        coords=project(v,calibration(fit,k))
        q,b,z=raster(coords,f,2048)
        valid=q>=0
        frame=np.full((2048,2048,3),255,'uint8')
        frame[valid]=sample(rgb,interp(uv,f,q[valid],b[valid])*[rgb.shape[1],rgb.shape[0]]-.5)
        Image.fromarray(frame).save(dest,quality=97,subsampling=0)
        print(name,k,flush=True)
    if keys==MATERIAL:return
    from cameras import save_cameras
    save_cameras(fit,'guide calibration')

def capture(d,stage,k):
    folder=d/'performance'
    scan=d/'scan'
    if stage=='neutral':
        from views import CAPTURE
        from portrait_capture import camera_prompt
        yaw,pitch=CAMERAS[k]
        direction=('Head seen from ABOVE, show the top of the head.' if pitch>0 else 'Viewed from below the chin, show the underside of nose and jaw.' if pitch<0 else
                   f'Face turned {abs(yaw)} degrees from frontal with nose to the '+('LEFT.' if yaw>0 else 'RIGHT.'))
        generate(scan/(k+'.png'), camera_prompt(d,CAPTURE)+direction, [scan/('target-'+k+'.jpg'),d/'front.png'])
    elif stage=='maps':
        key,kind=k
        perception(scan/(key+'-'+kind+'.png'),dict(normal=NORMAL,depth=DEPTH,mask=MASK)[kind],scan/(key+'.png'))
    elif stage=='teeth':
        generate(folder/'arches.png',DENTAL+json.loads((d/'recipe.json').read_text()).get('dentition',{}).get('notes',''),
                 [d/'mouth-study.png',d/'stretch.png',folder/'full.png'],size='4K')
        perception(folder/'arches-mask.png',"""An exact pixel-aligned semantic map of the four photographs of teeth. In EACH jaw of ALL four photos, mark only the two front central incisors RED. The very next two teeth (lateral incisors) GREEN. Mark the next pair of pointed canines BLUE. The premolars YELLOW. The back molars MAGENTA. All pink gums at the roots CYAN. Everything else BLACK. The enamel crowns only receive the tooth colors, separated at the boundaries between individual teeth by a one pixel black line. No letters, no borders, no shading. Keep the four images perfectly aligned.""",folder/'arches.png')
    elif stage in ('front','oblique','profile'):
        camera={'front':d/'front.png','oblique':scan/'obliqueLeft.png','profile':scan/'west.png'}[stage]
        text=SINGLE
        refs=[camera,d/'mouth-study.png']
        if stage!='front':
            refs.append(folder/(k+'.png'))
            text+='Image 3 shows the exact expression to reproduce, viewed from the front. Rotate that expression to match the first image. Remain in the EXACT '+('pure left profile, with one eye visible.' if stage=='profile' else 'three quarter view with nose to the LEFT.')+' '
        generate(folder/((k if stage=='front' else k+'-'+stage)+'.png'),text+study(d,k,STUDIES[k]),refs)
    elif stage=='speech':
        names=SPEECH[:3] if k==0 else SPEECH[3:]
        desc=' '.join(when+' '+study(d,key,STUDIES[key]) for when,key in zip(('LEFT COLUMN.','MIDDLE COLUMN.','RIGHT COLUMN.'),names))
        generate(folder/f'speech{k}.png',"""A wide contact sheet with exactly THREE equal-width photos side-by-side in one row. Three close front facing photographic frames of exactly the same bald digital double as the first image. Same scale, angle, head position, sharpness, colour, background, natural pores, evenly lit skin and eyes, full face in all three. No borders or letters. The second image is reference for the individual teeth only. Freeze three different phonemes in mid-speech, articulate each sound distinctly with cheeks relaxed and no brow movement. """+desc,[d/'front.png',d/'mouth-study.png'],ratio='21:9',size='4K')
    else: raise KeyError(stage)

def split_speech(d,sheets=range(2)):
    folder=d/'performance'
    for k in sheets:
        with Image.open(folder/f'speech{k}.png') as source:
            im=source.convert('RGB')
        for i,key in enumerate(SPEECH[k*3:k*3+3]):
            dest=folder/(key+'.png')
            # Retain an artist-supplied speech frame on resume.
            if dest.exists():continue
            im.crop((round(i*im.width/3),0,round((i+1)*im.width/3),im.height)).save(dest)

def collect(d,stage):
    from landmarks import measure
    folder=d/'performance'
    if stage=='neutral':
        files=[d/'scan'/(k+'.png') for k in CAMERAS if k!='back']
    else:
        files=[folder/(k+'.png') for k in (*FRONT,*SPEECH)]+[folder/(k+'-oblique.png') for k in OBLIQUE]+[folder/(k+'-profile.png') for k in PROFILE]
    required=[folder/(k+'.png') for k in (*FRONT,*SPEECH)]
    required.append(d/'scan/face.png')
    measure([p for p in files if p.exists() and p in required])
    measure([p for p in files if p.exists() and p not in required],optional=True)

def run(name,stages,workers=3,keys=None):
    if not re.fullmatch('[a-z][a-z0-9_-]*',name):raise ValueError(name)
    d=ROOT/'sources'/name
    for stage in stages:
        if stage=='neutral':guides(name)
        if stage=='measure':
            collect(d,'neutral')
            collect(d,'measure')
            continue
        queue={'neutral':list(EXTRA),'front':FRONT,'oblique':OBLIQUE,'profile':PROFILE,'speech':range(2),'teeth':['arches'],
               'maps':[(a,b) for a in CAMERAS for b in ('normal','depth','mask') if a+'-'+b in NEW_SCAN]}[stage]
        if keys:queue=[k for k in queue if (k[0] if stage=='maps' else str(k)) in keys]
        if stage=='speech':
            # Avoid requesting a paid contact sheet for three existing frames.
            queue=[k for k in queue if any(not (d/'performance'/(f+'.png')).exists() for f in SPEECH[k*3:k*3+3])]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda key:capture(d,stage,key),queue))
        if stage=='speech':split_speech(d,queue)
        if stage not in ('maps','teeth'):collect(d,stage)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('name')
    a.add_argument('stages',nargs='+',choices=['neutral','maps','front','speech','oblique','profile','teeth','measure'])
    a.add_argument('--keys',nargs='+')
    a.add_argument('--workers',type=int,default=3)
    args=a.parse_args()
    run(args.name,args.stages,args.workers,args.keys)
