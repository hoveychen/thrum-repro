"""Measure background transmission through the rendered groom in the intended silhouette.

Each reference pixel in the target mask, clear of the actual head and away
from the silhouette border, is a sample. Missing locks also count. Save
small composite views on light and dark backgrounds for review. A secondary
hole score tests gaps within the rendered contour in other camera angles.
"""
import argparse,base64,json,os
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from hair_similarity import ROOT,roster,digest,reference,matrix,warp,measure,SIZE,PUPIL,SPAN
from hair_gallery import board
from workflow import write
from served_mesh import observe


def inset(mask,radius):
    return cv2.erode(mask.astype('B'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2),
                     borderValue=0)>0


def statistics(opacity,inside):
    if inside.sum()<250:return None
    samples=opacity[inside]
    return dict(pixels=int(len(samples)),transmission=round(float(1.-samples.mean()),5),
                thin=round(float((samples<.7).mean()),5),empty=round(float((samples<.1).mean()),5))


def pocket(visible,bare):
    """Find a locally transparent patch surrounded by dense hair.

    Compare like framings, not model distances. The core radius is 0.54%
    of frame width and the annulus extends from 2% to 3.35%. Ignore the
    head, canvas edges and open silhouette. This is a review location.
    A real loop of hair can have a central opening.
    """
    scale=448./visible.shape[1]
    h=round(scale*visible.shape[0])
    if h<33:return
    def reduced(a):
        return cv2.resize(a.astype('f'),(448,h),interpolation=cv2.INTER_AREA)
    alpha=reduced(visible)
    solid=reduced(bare)
    blur=cv2.GaussianBlur(alpha,(0,0),2.4)
    y,x=np.ogrid[-15:16,-15:16]
    r=x*x+y*y
    annulus=np.float32((r>=9**2)&(r<=15**2))
    annulus/=annulus.sum()
    def ring(a):return cv2.filter2D(a,-1,annulus,borderType=cv2.BORDER_CONSTANT)
    rim=ring(alpha)
    eligible=(rim>.80)&(ring(solid)<.08)&(solid<.01)
    eligible[:16]=eligible[-16:]=False
    eligible[:,:16]=eligible[:,-16:]=False
    contrast=np.where(eligible,rim-blur,0.)
    y,x=np.unravel_index(contrast.argmax(),contrast.shape)
    if contrast[y,x]<.01:return
    return dict(transmission=round(1.-float(blur[y,x]),5),
                surrounding=round(1.-float(rim[y,x]),5),
                difference=round(float(contrast[y,x]),5),
                centerPx=[round((int(c)+.5)/scale-.5) for c in (x,y)])


def scores(visible,bare,alignment=None,reference_mask=None,scope=None):
    """Opacity comes from the WebGL framebuffer, independent of hair colour."""
    if visible.shape!=bare.shape:raise ValueError('Camera sizes must agree')
    radius=max(4,round(visible.shape[1]*.031))
    brush=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(radius*2+1,)*2)
    hull=cv2.morphologyEx((visible>.45).astype('B'),cv2.MORPH_CLOSE,brush)
    sample=inset(hull,radius//2)&inset(bare<.025,2)
    data={'interior':statistics(visible,sample),'pocket':pocket(visible,bare)}
    if alignment is not None:
        beyond=warp(bare,alignment)<.025
        common=(scope&inset(reference_mask,round(SPAN*6./PUPIL))&inset(beyond,3)
                &(warp(np.ones_like(bare),alignment)>.99))
        alpha=warp(visible,alignment)
        data['portrait']=statistics(alpha,common)
        y,x=np.ogrid[:SIZE,:SIZE]
        side=(y>SIZE*.5-SPAN*.48)&(y<SIZE*.5+SPAN*1.35)
        for label,sign in [('left',-1),('right',1)]:
            data[label]=statistics(alpha,common&side&((x-SIZE*.5)*sign>.87*SPAN))
    return data


SETUP="""({lighting,wind})=>{
  const hair=studio.active.hair, mesh=studio.active.obj.getObjectByName('Hair')
  studio.light(lighting,0)
  studio.apply({},null,1,0)
  hair.update(0,wind,1,false)
  const src=studio.canvas
  const lines=mesh.getObjectByName('Render Strands')
  if(!lines&&!studio.active.level&&hair.profile.strands)throw Error('Missing strand buffer')
  window.transmission=({angle,mode})=>{
    mesh.visible=true
    studio.preset(angle===0?'Portrait':'Turn',false)
    studio.orbitAt(angle)
    hair.fibres=mode!=='cards'
    mesh.visible=mode!=='bare'
    if(window.trial)window.trial(mode,mesh,lines)
    studio.render()
    return src.toDataURL('image/png').split(',')[1]
  }
}"""


def composite(path):
    frame=Image.open(path).convert('RGBA')
    for colour,label in [('#edebe6','light'),('#273036','dark')]:
        bg=Image.new('RGBA',frame.size,colour)
        bg.alpha_composite(frame)
        bg.convert('RGB').save(path.with_name(path.stem+'-'+label+'.png'))
    return np.asarray(frame)[:,:,3].astype('f')/255.


def run(browser,opt,name,trial=None):
    lod=getattr(opt,'lod',0)
    lens=getattr(opt,'lens',110)
    modes=['cards'] if lod else opt.modes
    folder=opt.out/name
    folder.mkdir(parents=True,exist_ok=True)
    records,errors,rows=[],[],[]
    page=browser.new_page(viewport=dict(width=opt.size,height=opt.size))
    page.route('**/@vite/client',lambda req:req.fulfill(status=200,content_type='application/javascript',body=''))
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.on('console',lambda e:errors.append(e.text[:600]) if e.type=='error' else None)
    if getattr(opt,'characters',None):
        from local_assets import mount
        mount(page,opt.characters)
    gethash=observe(page,name,lod)
    page.goto(opt.url+f'?test=1&hair=1&lod={lod}&lens={lens}&c='+name)
    page.wait_for_function('window.ready===true',timeout=65000)
    if page.evaluate('[studio.active.id,studio.active.level]')!=[name,lod]:raise ValueError((name,lod))
    page.evaluate(SETUP,dict(lighting=opt.light,wind=opt.wind))
    if trial is not None:page.evaluate(trial)
    expected=page.evaluate('studio.active.hair.profile')
    mesh=gethash()
    if mesh!=(expected['heads'][lod] if lod else expected['head']):raise ValueError('Head and groom mismatch')
    revision=getattr(opt,'expected',None)
    if revision and (revision['heads']!=expected['heads'] or revision['resources']!=expected['resources']):
        raise ValueError('Different groom revision for '+name)
    source=getattr(opt,'work',ROOT)/'sources'/name
    try:
        _,target,method,scope=reference(source)
    except ValueError:
        target=scope=None
        method='No reliable reference mask'
    for i,angle in enumerate(opt.angles):
        frames={}
        row=[]
        alignment=None
        for mode in ['bare',*modes]:
            path=folder/f'{i}-{mode}.png'
            encoded=page.evaluate('q=>transmission(q)',dict(angle=angle,mode=mode))
            path.write_bytes(base64.b64decode(encoded))
            frames[mode]=composite(path)
            light=path.with_name(path.stem+'-light.png')
            if mode=='bare':
                if angle==0. and method in ('mask','cropped mask') and (ROOT/'.cache/face_landmarker.task').is_file():
                    measure([light])
                    alignment=matrix(light)
                continue
            row.append(light)
            data=scores(frames[mode],frames['bare'],alignment,target,scope)
            if alignment is not None:
                from hair_edge import compare
                diagnostics=compare(source,light,folder/f'{i}-bare-light.png')
                if diagnostics:data['edge']=diagnostics
            records.append(dict(angle=angle,mode=mode,sha256=digest(path),
                                bare=digest(folder/f'{i}-bare.png'),**data))
            print(name,mode,angle,{key:val['transmission'] if val else None
                                  for key,val in data.items() if key!='edge'},flush=True)
        rows.append(row)
        if errors:raise ValueError(errors[0])
    board(rows,modes,folder/'views.jpg',min(opt.size,500))
    report=dict(subject=name,size=opt.size,wind=opt.wind,light=opt.light,head=mesh,lod=lod,lensMm=lens,
                cards=expected['resources'][f'lod{lod}.glb'],
                strands=expected['resources'].get('strands.bin') if not lod else None,mask=method,
                method='Mean transmitted background from canvas alpha. Portrait mask eroded by 6 mm at canonical 67 mm IPD, excluding bare head. Left and right refer to image. Interior uses a closed rendered silhouette and can miss whole locks. Pocket locates the largest local increase in transmission relative to a dense surrounding ring. Compare at the same framing.',
                views=records)
    write(folder/'transmission.json',report)
    page.close()
    return report


def command(opt,trial=None):
    os.environ['THRUM_OFFLINE']='1'
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/mpl'))
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        for name in roster(opt.names):run(browser,opt,name,trial)
        browser.close()


def review(name,url,out,work,expected,staged):
    """Keep alpha evidence for every detail level as part of hair-review."""
    from types import SimpleNamespace
    results=[]
    sources=work/'web/public/characters' if staged else None
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        for lod in range(len(expected['levels'])):
            dest=out/'transmission'/f'lod{lod}'
            options=SimpleNamespace(work=work,url=url,characters=sources,expected=expected,
                                    out=dest,size=950,light='Capture',wind=0.,lens=110,
                                    angles=[0.,.5,-.5,1.15,-1.15],modes=['all','cards'],lod=lod)
            data=run(browser,options,name)
            path=dest/name
            front=data['views'][0]
            row={k:front.get(k) for k in ('mode','portrait','left','right','interior')}
            if front.get('edge'):row['edge']=front['edge']
            pockets=[dict(v['pocket'],angle=v['angle']) for v in data['views']
                     if v['mode']==front['mode'] and v.get('pocket')]
            row['largestPocket']=max(pockets,key=lambda v:v['difference'],default=None)
            row.update(lod=lod,head=data['head'],mask=data['mask'],
                       file=(path/'transmission.json').relative_to(out).as_posix())
            results.append(row)
        browser.close()
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='+')
    p.add_argument('--url',default='http://127.0.0.1:5189/')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--size',type=int,default=950)
    p.add_argument('--lens',type=int,default=110)
    p.add_argument('--lod',type=int,choices=(0,1,2),default=0)
    p.add_argument('--wind',type=float,default=0.)
    p.add_argument('--light',default='Capture')
    p.add_argument('--angles',type=float,nargs='+',default=[0.,.77,1.52,3.14159,-1.52,-.77])
    p.add_argument('--modes',nargs='+',choices=['all','cards'],default=['all','cards'])
    p.add_argument('--characters',type=Path)
    command(p.parse_args())
