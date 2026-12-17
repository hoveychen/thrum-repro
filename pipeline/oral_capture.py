"""Calibrated contact sheets for measurement of the outer and inner wet line."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import numpy as np
from capture_set import local_plate_ready,save_plate
from banana import ROOT,perception
from extract import NORMAL,DEPTH
from capture_set import FIELDS,LIPS as SETS
SEGMENT = """Produce one EXACT pixel aligned semantic segmentation map of ALL SIX close-up mouth photographs in this input sheet. Retain the grid, pixel locations, crop and shapes precisely. In each photograph label upper lip vermilion pure RED, lower lip vermilion pure GREEN, all upper teeth pure WHITE, all lower teeth pure YELLOW, visible gums pure MAGENTA, tongue pure CYAN, all remaining visible inner mouth space, cheek lining and shadows between the lips pure BLUE. For a closed mouth the upper lip should touch the lower lip with nothing between them. Skin of the face outside the lips and background solid BLACK. Flat hard-edged pure colours. No writing or dividers."""
def reference(d,k):
    return {'neutral':d/'front.png','stretch':d/'stretch.png','compress':d/'compress.png','blink':d/'closed.png'}.get(k,d/'performance'/(k+'.png'))

def prepare(d,n):
    out=d/'performance'
    sheet=Image.new('RGB',(2048,2048))
    data={}
    for i,k in enumerate(SETS[n]):
        file=reference(d,k)
        p=np.array(json.loads(file.with_suffix('.points.json').read_text())['points'])[:,:2]
        mid=(p[13]+p[14])/2
        w=max(np.linalg.norm(p[468]-p[473])*1.46, 1.24*(p[291,0]-p[61,0]), 1.95*(p[17,1]-p[0,1]))
        rect=np.rint([*(mid-[w*.5,w/3]),*(mid+[w*.5,w/3])]).astype(int)
        x,y=i%2*1024,i//2*2048//3
        cell=(x,y,x+1024,(i//2+1)*2048//3)
        data[k]={'box':rect.tolist(),'cell':cell}
        with Image.open(file) as im:sheet.paste(im.crop(rect).resize((1024,cell[3]-y),Image.Resampling.LANCZOS),(x,y))
    p=out/f'lips-{n}.png'
    save_plate(p,sheet,data)
    return p

def run(name,indices=range(len(SETS))):
    d=ROOT/'sources'/name
    def job(n):
        target=d/'performance'/f'lips-{n}-mask.png'
        plate=d/'performance'/f'lips-{n}.png'
        if not local_plate_ready(plate):prepare(d,n)
        if not target.is_file():perception(target,SEGMENT,plate)
    with ThreadPoolExecutor(3) as pool:list(pool.map(job,indices))

def macro(name):
    """High frequency appearance only. Retain the original masks as the boundary."""
    from banana import generate
    folder=ROOT/'sources'/name/'performance'
    plate=folder/'lips-0.png'
    if not plate.exists():plate=prepare(folder.parent,0)
    prompt="""This exact contact sheet is the reference for a digital double of one fictional adult. Restore to ultra high resolution 4K. Preserve every panel precisely, the same exact grid of two columns by three rows covering the entire image. Keep the six distinct mouth expressions, shape of every lip, corners, gums, teeth, proportions, identity, pose, crop, framing and colour identical in each panel. Do not change any mouth opening. Reveal fine individual lip furrows crosswise over the vermilion, tiny dry and moist areas, realistic skin pores, the fine wrinkles where the lips meet the cheek and the creases from the nose. Diffuse even cross-polarised studio light. A photographic skin study, no retouching, smoothing, cosmetics, labels, borders or text."""
    return generate(folder/'lip-detail.png',prompt,[plate],size='4K')

def fields(name):
    """Local lip texture sheets supplement the whole-head pose depth passes.
    Never compare absolute depth values between individual predictions.
    """
    d=ROOT/'sources'/name
    folder=d/'performance'
    keys=FIELDS
    def job(task):
        k,kind=task
        image=reference(d,k) if k!='mouth-study' else d/'mouth-study.png'
        if not image.exists():raise ValueError('Missing source '+str(image))
        target=folder/(k+'-'+kind+'.png')
        extra=''
        if k.startswith('lips-') or k=='arches':
            extra=' Same grid of separate photographs, register each panel independently, preserve the actual lips, gums, individual enamel crowns, teeth and tongue surface in each view.'
        return perception(target,(NORMAL if kind=='normal' else DEPTH)+extra,image)
    tasks=[(k,kind) for k in keys for kind in ('normal','depth') if not (k=='stretch' and kind=='normal')]
    with ThreadPoolExecutor(3) as pool:list(pool.map(job,tasks))

if __name__=='__main__':
    if '--macro' in sys.argv:macro(sys.argv[1])
    elif '--fields' in sys.argv:fields(sys.argv[1])
    else:run(sys.argv[1],list(map(int,sys.argv[2:])) or range(len(SETS)))
