"""Publish small presentation plates only, without private captures or provider receipts."""
import json
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]

def relief_plates(src,save):
    """Display decoded scalar fields, including data stored in alpha."""
    file=src/'maps/strain.png'
    if not file.exists():return False
    from strain import manifest
    desc=manifest()
    with Image.open(file) as im:
        if im.mode!='RGBA' or im.size!=(desc['width'],desc['height']):return False
        raw=np.asarray(im,dtype='f')-desc['neutral']
    row=desc['upper']['row']
    pitch=desc['rect'][2]/desc['width']
    top=desc['upper']['rect'][1]
    inset=round((desc['rect'][1]-top)/pitch)
    third=desc['hold']
    hold_inset=round((third['rect'][1]-top)/pitch)
    layers=((desc['actions'],raw[:row],inset),(desc['upper']['actions'],raw[row:third['row']],0),
            (third['actions'],raw[third['row']:third['row']+third['height']],hold_inset))
    for k in dict.fromkeys(desc['actions']+desc['upper']['actions']+third['actions']):
        path=(src if k in ('compress','stretch','neutral') else src/'performance')/(('front' if k=='neutral' else k)+'.png')
        if not path.is_file():continue
        z=np.zeros((row+inset,desc['width']),'f')
        for keys,v,start in layers:
            if k in keys:z[start:start+len(v)]+=v[:,:,keys.index(k)]
        # Keep identical framing and scale for all studies. This is the
        # texture chart of the moving skin, with the unused margins cut off.
        z=z[round(.026/pitch):round(.484/pitch),round(.019/pitch):-round(.019/pitch)]
        weight=np.minimum(1,np.abs(z)/65.)**.74
        pigment=np.where(z[:,:,None]<0,np.float32([247,153,95]),np.float32([115,222,190]))
        back=np.float32([17,24,28])
        rgb=back+(pigment-back)*weight[:,:,None]
        save('relief-'+k,Image.fromarray(np.uint8(rgb)))
        with Image.open(path) as im:save('study-'+k,im)
    return True


def publish_process(who,metadata=None):
    src=ROOT/'sources'/who
    cache=ROOT/'.cache'/who
    dst=ROOT/'web/public/characters'/who/'process'
    dst.mkdir(parents=True,exist_ok=True)
    plates={key:src/(key+'.png') for key in
            ('depth','normal','mask','compress-normal','stretch-normal','mouth-study','mouth-mask','views')}
    plates.update(sculpt=cache/'sculpt.png',fit=cache/'fit.jpg',angular=cache/'aligned-obliqueLeft.jpg',
                  tangent=src/'maps/normal.jpg',orm=src/'maps/orm.png',uv=src/'maps/skin.jpg')
    coverage=src/'scan/coverage'
    if all((coverage/(key+'.jpg')).exists() for key in ('front','angle','side','rear')):
        for key in ('front','angle','side','rear'):
            plates['coverage-'+key]=coverage/(key+'.jpg')
        for key in ('face','obliqueLeft','west','back'):
            plates['camera-'+key]=src/'scan'/(key+'.png')
        plates['camera-atlas']=src/'scan/directUV.png'
        if (src/'scan/crown.png').is_file():
            plates['camera-crown']=src/'scan/crown.png'
    names=[]
    def save(key,img):
        picture=img.convert('RGB')
        size=1800 if key=='views' else 1280
        picture.thumbnail((size,size),Image.Resampling.LANCZOS)
        picture.info.clear()
        picture.save(dst/(key+'.jpg'),quality=92,subsampling=0)
        names.append(key)
    for key,path in plates.items():
        if path.is_file():
            with Image.open(path) as im:save(key,im)
    # The alpha channel is a fourth height signal. A regular PNG viewer would
    # incorrectly use it to blend the first three signals against the background.
    from tissue_plate import plate
    views=plate(dst.parent/'lod0.glb',save)
    if metadata is not None:metadata['skinStudies']=views
    packed=relief_plates(src,save)
    wrinkle=src/'maps/wrinkles.png'
    if wrinkle.is_file():
        with Image.open(wrinkle) as im:
            levels=np.abs(np.asarray(im,dtype=np.float32)-128.)
        if packed:
            from strain import manifest
            levels[int(np.ceil(len(levels)*manifest()['filament']['minV'])):,:,0]=0
        palette=np.array([[250,144,110],[115,222,190],[112,180,255],[214,153,245]],'f')
        signal=np.minimum(1,levels/44)
        rgb=np.array([17,24,28],'f')+signal@palette
        save('zones',Image.fromarray(np.uint8(rgb.clip(0,255))))
    (dst/'index.json').write_text(json.dumps(names)+'\n')
    return names

if __name__=='__main__':
    import sys
    for name in sys.argv[1:]:
        print(name,publish_process(name))
