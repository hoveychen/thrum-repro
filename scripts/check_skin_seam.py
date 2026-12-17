"""Measure discontinuities where two independently shaded skin charts meet.

Isolate the actual visible material boundary in the renderer. Compare the
luminance step on either side under three directions of light. Extrapolate
both slopes to the seam to exclude smooth shading. A fold, hair or a strong
pigment change can also produce a step, so inspect the marked frame.
"""
import argparse,base64,json,sys
from pathlib import Path
import cv2,numpy as np
from playwright.sync_api import sync_playwright
from plate import ROOT
from served_mesh import observe
sys.path.insert(0,str(ROOT/'pipeline'))
from capture_set import bundled_roster,roster

CAPTURE="""(yaw)=>{
  const a=studio.active,eye=a.eyes,unit=a.info.ipd/62.5
  const origin=eye.clone()
  origin.y-=108*unit
  origin.z-=62*unit
  studio.registerView(origin,Math.PI*yaw/180,119*unit)
  studio.apply({},null,1,0)
  function read(black){
    const changed=[]
    if(black) a.obj.traverse(x=>{
      if(x.material?.name===black){
        changed.push([x.material,x.material.color.clone()])
        x.material.color.setRGB(0,0,0)
      }
    })
    studio.render()
    const result=studio.canvas.toDataURL('image/png').split(',')[1]
    for(const [m,c] of changed.reverse())m.color.copy(c)
    return result
  }
  studio.debug('Albedo')
  const frames=[read(),read('Skin'),read('Neck')]
  studio.debug('Beauty')
  for(const delta of [-55,0,55]){
    studio.light('Capture',yaw+delta)
    frames.push(read())
  }
  return frames
}"""


def luma(bgr):
    return bgr.astype('f')@np.float32([.0722,.7152,.2126])


def boundary(skin,neck):
    # Discard shoulder, jaw and garment silhouettes. Keep only adjacent
    # sides of the actual two-material interface, allowing antialiasing.
    inside=skin|neck
    kernel=np.ones((5,5),'B')
    near=cv2.dilate(neck.astype('B'),kernel)>0
    far=cv2.dilate(skin.astype('B'),kernel)>0
    signed=cv2.GaussianBlur(skin.astype('f')-neck.astype('f'),(0,0),2.3)
    y,x=np.nonzero(near&far&(abs(signed)<.205))
    dy,dx=np.gradient(signed)
    gx,gy=dx[y,x],dy[y,x]
    length=np.maximum(.001,np.hypot(gx,gy))
    nx,ny=gx/length,gy/length
    t=-signed[y,x]/length
    offsets=np.float32([-4.,-1.6,1.6,4.])
    xs=x[:,None]+(t[:,None]+offsets)*nx[:,None]
    ys=y[:,None]+(t[:,None]+offsets)*ny[:,None]
    def tap(mask):
        return cv2.remap(mask.astype('f'),xs.astype('f'),ys.astype('f'),cv2.INTER_LINEAR)
    if not len(x):raise ValueError('No skin and neck interface')
    use=(length>.18)&(tap(neck)[:,:2].min(1)>.55)&(tap(skin)[:,2:].min(1)>.55)
    use&=(tap(inside).min(1)>.55)
    coords=xs[use].astype('f'),ys[use].astype('f')
    if len(coords[0])<50:raise ValueError('Insufficient seam coverage')
    return coords


def measure(image,coords):
    a,b,c,d=cv2.remap(luma(image),*coords,cv2.INTER_LINEAR).T
    # Linear extrapolation from ±1.6 and ±4 px to the intercept at 0.
    step=(c-b)+(2./3.)*((c-d)-(b-a))
    # A persistent shift over one centimetre is more conspicuous than
    # isolated high-frequency pore or stubble contrast.
    x,y=[np.rint(v.mean(1)).astype(int) for v in coords]
    h,w=image.shape[:2]
    values=np.zeros((h,w,2),'f')
    np.add.at(values[:,:,0],(y,x),step)
    np.add.at(values[:,:,1],(y,x),1.)
    total,n=cv2.boxFilter(values,-1,(41,41),normalize=False)[y,x].T
    local=np.abs(total/np.maximum(n,1))
    return dict(samples=len(step),signedMedian=round(float(np.median(step)),3),
                patch90=round(float(np.percentile(local,90)),3),
                peak=round(float(local.max()),3))


def test(browser,name,lod,opt):
    page=browser.new_page(viewport=dict(width=736,height=480))
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.on('console',lambda msg:errors.append(msg.text[:1000]) if msg.type=='error' else None)
    page.route('**/@vite/client',lambda req:req.fulfill(status=200,content_type='application/javascript',body=''))
    digest=observe(page,name,lod)
    page.goto(opt.url+f'?test=1&c={name}&lod={lod}')
    page.wait_for_function('window.ready===true',timeout=45000)
    if page.evaluate('studio.active.id')!=name:raise ValueError('Missing '+name)
    rows=[]
    for yaw in opt.angles:
        frames=[cv2.imdecode(np.frombuffer(base64.b64decode(raw),'B'),cv2.IMREAD_COLOR)
                for raw in page.evaluate(CAPTURE,yaw)]
        unlit=luma(frames[0])
        coords=boundary(*[(unlit>20)&(luma(f)<.28*unlit) for f in frames[1:3]])
        for frame,delta in zip([frames[0],*frames[3:]],[None,-55,0,55]):
            result=measure(frame,coords)
            rows.append(dict(yaw=yaw,keyOffset=delta,**result))
            if opt.save and delta==0:
                stamp=frame.copy()
                x,y=[np.rint(v.mean(1)).astype(int) for v in coords]
                stamp[y,x]=[114,220,248]
                cv2.imwrite(str(opt.save/f'{name}-lod{lod}-{yaw}.jpg'),np.hstack([frame,stamp]))
    if errors:raise ValueError(errors)
    data=dict(glb=digest(),lod=lod,frames=rows)
    page.close()
    return data


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    a.add_argument('--names',nargs='+',default=bundled_roster(ROOT))
    a.add_argument('--levels',type=int,nargs='+',default=[0,1,2])
    a.add_argument('--angles',type=float,nargs='+',default=[-126,-90,90,126])
    a.add_argument('--save',type=Path)
    a.add_argument('--out',type=Path,default=ROOT/'exports/checks/skin-seam.json')
    opt=a.parse_args()
    if opt.save:opt.save.mkdir(parents=True,exist_ok=True)
    data={}
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        for name in roster(opt.names):
            for level in opt.levels:
                key=f'{name}-lod{level}'
                d=data[key]=test(browser,name,level,opt)
                groups=[[r['patch90'] for r in d['frames'] if (r['keyOffset'] is None)==unlit] for unlit in [True,False]]
                print(key,'max local p90, unlit and lit',*(max(g) for g in groups),flush=True)
        browser.close()
    opt.out.parent.mkdir(parents=True,exist_ok=True)
    opt.out.write_text(json.dumps(dict(units='8-bit sRGB luminance levels',samples=data),indent=2)+'\n')

if __name__=='__main__':main()
