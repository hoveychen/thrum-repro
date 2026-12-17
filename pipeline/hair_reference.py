"""One independently cached hair turnaround. A local split supplies the four Studio views."""
import argparse
import json
import cv2
import numpy as np
from banana import generate, perception, sha, ROOT
from PIL import Image
from capture_set import roster
from hair_config import settings

BRIEF = {
    'reference': 'Keep the exact visible shape, part, colour, density, hairline, length, flyaways and distinct locks of the source. Infer only hidden surfaces. Preserve asymmetry. Do not invent a different hairstyle or add ornaments.',
    'curls': 'Preserve the exact asymmetrical part, mix of soft irregular S waves, open ringlets, small secondary curls, tapered ends, imperfect crown and the original length.',
    'swept': 'Preserve the exact receding hairline, length, part, short temples, tapered nape, the naturally feathered swept direction and color variation from roots to ends.',
    'knot': 'Preserve the imperfect brushed-back flow, the part, temple hairs, exposed ear openings and natural wispy tendrils. Show the hair gathered in a small low looped knot at the nape, including the knot from both profiles and the back.',
    'crop': 'Preserve a close feathered crop, exact hairline, short temples, short nape, irregular growth direction and color variation.'
}
PROMPT = """Produce ONE photorealistic hair asset turnaround contact sheet with precisely FOUR square photos in a perfectly aligned 2 by 2 grid. Extract ONLY the scalp hairstyle of this reference character, floating alone in its worn three dimensional shape, like hair on an INVISIBLE head. {detail}
Leave out facial hair including any beard, moustache and sideburns below the top of the ears. Keep the natural temple hairline.
TOP LEFT is a straight FRONT view exactly as seen in the input, same left/right placement of part and locks.
TOP RIGHT is a true 90 degree profile with the absent nose pointing toward the LEFT edge of the page and the nape on the right.
BOTTOM LEFT is a straight BACK view, showing the rear and nape.
BOTTOM RIGHT is the opposite 90 degree profile with the absent nose pointing RIGHT and the nape on the left.
A single, identical frozen hair asset rotated in 90 degree steps. No movement, restyling or change in size. Life-size natural hair, photographic strand detail, the same base pigmentation and realistic variations as the source, diffuse soft light, soft occlusion between fine locks, minimum specular. No solid sculpted ribbons. Crisp fine individual flyaways. Accurate thin natural forehead hairline. Matching cut, density, volume and asymmetry across all four angles. A true orthographic camera at eye level. Each photo is centered in its own quarter with exactly the same scale, hair occupies roughly 83 percent of each tile, white margins on all sides. All of the hair visible, tip to tip. Everywhere outside the hair including the space left by the missing face is seamless pure white. No mannequin, no head, no skin, no cap or lining, no shadows on background, no ears, no neck, no shoulders, no clothes, no words, no numbers, no panel dividers, no labels. Four views only."""

VIEWS = ('face','west','back','east')
STUDIO_KEYS = ('front','left','back','right')


def required(d, maps):
    root = d/'hair'
    paths = [root/f for f in ('views.png', 'views.json', 'volume.glb', 'volume.json')]
    for view in VIEWS:
        paths.append(root/(view+'.jpg'))
        if maps:
            paths.append(root/(view+'.png'))
            for kind in ('normal','depth'):
                target = root/(view+'-'+kind+'.png')
                paths.extend([target,target.with_suffix('.json')])
    return paths


def adopt_volume(d):
    """Record a manual Studio handoff against the reviewed local views."""
    from capture_set import validate_glb
    from workflow import write
    root = d/'hair'
    path = root/'volume.glb'
    receipt = path.with_suffix('.json')
    validate_glb(path)
    if not receipt.exists():
        inspect_views(d)
        images = {k:'hair/'+v+'.jpg' for k,v in zip(STUDIO_KEYS,VIEWS)}
        write(receipt,dict(provider='Manual Studio handoff',images=images,sha256=sha(path),
                           hashes={k:sha(d/f) for k,f in images.items()}))
    validate(d)

# The face study instructs the model to infer skin *through* hair.
# This stage needs first-surface detail from the visible locks themselves.
NORMAL = """Generate a camera-space 3D surface normal map aligned 1:1 with every pixel of this floating hair asset. Reconstruct the visible outer surfaces of the HAIR LOCKS themselves, including the finer flyaways and the grooves between individual smaller bundles. Coordinate system X right, Y up, Z toward the camera. Encode RGB as 127.5 times (1-nx,1+ny,1+nz), flat facing camera is (128,128,255), left-facing surfaces red, right-facing teal, upward green, downward purple. Preserve fine overlapping curls. Remove all lighting, pigmentation and shadows. Every empty white background pixel, including gaps between locks, must be black (0,0,0). There is no head inside."""
DEPTH = """Generate a pixel-aligned monocular metric depth map of the first opaque surface of each visible lock of HAIR. Measure the hair itself including all curls and flyaways. No head inside. Use a continuous rainbow depth gradient: black at 0m, dark red at 0.38m, red at 0.80m, orange at 1.28m, yellow at 1.83m, yellow-green at 2.47m, green at 3.23m, aquamarine at 4.14m, cyan at 5.28m, sky blue at 6.73m, blue at 8.71m, violet at 11.6m, magenta at 16.5m, pink at 27.4m, pale pink at 50m, and white at infinity. Treat the white background, including all gaps in the hair, as infinitely far. Preserve local depth relief between adjacent locks without lighting, color or texture. Exact 1:1 alignment."""


def perception_maps(d, views, request):
    from concurrent.futures import ThreadPoolExecutor
    root = d/'hair'
    jobs = []
    with Image.open(root/'views.png') as sheet:
        w,h = sheet.width//2, sheet.height//2
        if (w,h) != (2048,2048):
            raise ValueError('Perception requires 2048 × 2048 views')
        for view in dict.fromkeys(views):
            y,x = divmod(VIEWS.index(view),2)
            path = root/(view+'.png')
            tile = sheet.crop((x*w,y*h,(x+1)*w,(y+1)*h))
            if not path.exists():
                tile.save(path,compress_level=2)
            elif not np.array_equal(np.asarray(tile),np.asarray(Image.open(path))):
                raise ValueError('Stale lossless tile '+path.name)
            for kind,prompt in [('normal',NORMAL),('depth',DEPTH)]:
                target = root/(view+'-'+kind+'.png')
                if not target.exists():
                    jobs.append((target,prompt,path))
                else:
                    check_map(target,path)
    print(d.name, len(jobs), 'missing Nano Banana 2K hair maps', flush=True)
    if request:
        def run(job):
            perception(*job)
            check_map(job[0],job[2])
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(run,jobs))


def check_map(path,source):
    meta = json.loads(path.with_suffix('.json').read_text())
    if meta['inputs'].get(source.name)!=sha(source) or meta['sha256']!=sha(path):
        raise ValueError('Hair map receipt mismatch in '+path.name)
    with Image.open(path) as im:
        if im.size != (2048,2048):
            raise ValueError('Unexpected hair map dimensions in '+path.name)


def inspect_views(d, maps=False):
    root = d/'hair'
    ref = json.loads((root/'views.json').read_text())
    if ref['inputs'].get('concept.png') != sha(d/'concept.png') or ref['sha256'] != sha(root/'views.png'):
        raise ValueError('Changed concept or hair turnaround')
    split(root/'views.png',write=False)
    if maps:
        with Image.open(root/'views.png') as sheet:
            if sheet.size!=(4096,4096):
                raise ValueError('Expected a 4K square hair sheet')
            for i,view in enumerate(VIEWS):
                y,x = divmod(i,2)
                tile = sheet.crop((2048*x,2048*y,2048*(x+1),2048*(y+1)))
                with Image.open(root/(view+'.png')) as saved:
                    if not np.array_equal(np.asarray(tile),np.asarray(saved)):
                        raise ValueError('Stale hair tile '+view)


def validate(d, maps=False):
    """Verify the complete chain from concept to the separate, unrigged scan."""
    root = d/'hair'
    inspect_views(d,maps)
    scan = json.loads((root/'volume.json').read_text())
    if scan['sha256'] != sha(root/'volume.glb'):
        raise ValueError('Changed Studio hair volume')
    for key,view in zip(STUDIO_KEYS,VIEWS):
        image = root/(view+'.jpg')
        if scan['hashes'].get(key) != sha(image):
            raise ValueError('Unexpected Studio input '+image.name)
        if maps:
            tile = root/(view+'.png')
            for kind in ('normal','depth'):
                target = root/(view+'-'+kind+'.png')
                check_map(target,tile)
    return required(d,maps)


def split(path,write=True):
    img = cv2.imread(str(path))
    if img is None or min(img.shape[:2]) < 1024 or abs(img.shape[1]/img.shape[0]-1) > .02:
        raise ValueError('Expected a square turnaround, at least 1K')
    h,w = np.array(img.shape[:2])//2
    for i, view in enumerate(VIEWS):
        y,x = divmod(i,2)
        tile = img[y*h:(y+1)*h,x*w:(x+1)*w]
        ink = tile.max(2) < 225
        if not .024 < ink.mean() < .75:
            raise ValueError('Check white background and coverage in '+view)
        out = path.with_name(view+'.jpg')
        if out.exists() or not write:
            existing = cv2.imread(str(out))
            if existing is None or existing.shape!=tile.shape or cv2.PSNR(existing,tile)<27:
                raise ValueError('Stale Studio tile '+out.name)
            continue
        if not cv2.imwrite(str(out),tile,[cv2.IMWRITE_JPEG_QUALITY,97]):
            raise OSError('Could not write '+str(out))
    if write:
        print('Studio images in',path.parent)


def capture(name, request=False):
    d = ROOT/'sources'/name
    path = d/'hair'/'views.png'
    cfg = settings(json.loads((d/'hair.json').read_text()) if (d/'hair.json').exists() else dict(style='reference',volume=True))
    prompt = PROMPT.format(detail=BRIEF[cfg['style']])
    if not path.is_file() and not request:
        print(name, 'Missing 1 Nano Banana 4K turnaround. Add --capture to submit.')
        return
    if request:
        generate(path,prompt,[d/'concept.png'],size='4K')
    receipt = json.loads(path.with_suffix('.json').read_text())
    if receipt['inputs'].get('concept.png') != sha(d/'concept.png') or receipt['sha256'] != sha(path):
        raise ValueError('Stale hair reference. Check its receipt and concept.')
    split(path)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--capture',action='store_true',help='Submit missing Nano Banana requests')
    a.add_argument('--adopt-volume',action='store_true',help='Record the local manual Studio export')
    a.add_argument('--maps',nargs='+',choices=VIEWS,help='Add a normal and depth observation per listed tile')
    args = a.parse_args()
    for name in roster(args.names):
        capture(name,args.capture)
        if args.maps and (ROOT/'sources'/name/'hair/views.png').is_file():
            perception_maps(ROOT/'sources'/name,args.maps,args.capture)
        if args.adopt_volume:
            adopt_volume(ROOT/'sources'/name)
