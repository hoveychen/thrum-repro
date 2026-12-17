"""Frame-accurate pose and relighting close-ups in the WebGL renderer."""
import argparse,sys,base64,json
from pathlib import Path
from playwright.sync_api import sync_playwright
from plate import plate,ROOT
from PIL import Image
def frames(page,subject,o):
    dst=Path(o.out)
    dst.mkdir(parents=True,exist_ok=True)
    page.goto(o.url+'?test=1&c='+subject)
    page.wait_for_function('window.ready===true',timeout=45000)
    page.evaluate("""() => {
      const cc=document.createElement('canvas'),w=cc.width=studio.canvas.width,h=cc.height=studio.canvas.height
      const ctx=cc.getContext('2d',{alpha:false})
      window.shot=([preset,expression,t,angle,detail,light,rot,debug])=>{
        const detailEye=preset==='Socket'
        studio.preset(detailEye?'Eyes':preset,false)
        if(detailEye){
          const a=studio.active
          const t=studio.controls.target
          t.x+=(angle<0?-1:1)*a.info.ipd*.5
          t.z-=.003
          studio.camera.position.copy(t)
          studio.camera.position.z+=.122
          studio.controls.update()
        }
        studio.controls.setAzimuthalAngle?.(angle)
        if(angle){
           const p=studio.camera.position,target=studio.controls.target
           const d=p.distanceTo(target)
           p.set(target.x+d*Math.sin(angle),target.y,target.z+d*Math.cos(angle))
           studio.controls.update()
        }
        studio.light(light,rot)
        studio.debug(debug)
        if(typeof expression==='string')studio.drive(expression,t,detail,0)
        else studio.apply(expression,null,detail,0)
        studio.render()
        if(detailEye){
          // Recover the rendered surface alpha before compositing the UI backdrop.
          const region=document.createElement('canvas')
          region.width=w;region.height=h
          const a=region.getContext('2d')
          a.drawImage(studio.canvas,0,0)
          window.transparency=region.toDataURL('image/png').split(',')[1]
        }
        ctx.fillStyle='#252f33';ctx.fillRect(0,0,w,h)
        ctx.drawImage(studio.canvas,0,0)
        return cc.toDataURL('image/png').split(',')[1]
      }
    }""")
    def shot(name,p='Eyes',key='Idle',u=0,a=0,w=1,l='Studio',r=0,mode='Beauty'):
        data=page.evaluate('v=>shot(v)',[p,key,u,a,w,l,r,mode])
        path=dst/(subject+'-'+name+'.png')
        path.write_bytes(base64.b64decode(data))
        if p=='Socket':
            raw=dst/(subject+'-'+name+'-rgba.png')
            raw.write_bytes(base64.b64decode(page.evaluate('window.transparency')))
    if o.group in ('fit','all'):
        import subprocess
        poses=json.loads(subprocess.check_output(['node','--input-type=module','-e',
            "import {studyPoses} from './web/poses.js';console.log(JSON.stringify(studyPoses))"],cwd=ROOT))
        for name,pose in poses.items():
            shot('p-'+name,'Mouth',pose)
            shot('head-'+name,'Face',pose,a=0.00001)
            if name in ('neutral','closedSmile','gentle','full','laugh','stretch','pucker','jaw','anger','A','O'):
                shot('clay-'+name,'Face',pose,a=.00001,mode='Clay')
                shot('angle-'+name,'Mouth',pose,a=.79)
                shot('side-'+name,'Mouth',pose,a=1.45)
                shot('claylip-'+name,'Mouth',pose,mode='Clay')
                shot('bare-'+name,'Mouth',pose,mode='Albedo')
    if o.group in ('manual','all'):
        for label in ('mouthLeft','mouthRight','mouthRollUpper','mouthRollLower','jawLeft','jawRight','mouthSmileLeft','mouthSmileRight',
                      'mouthPucker','mouthFunnel','mouthClose','mouthPressLeft','mouthUpperUpLeft'):
            shot(label+'-clay','Mouth',{label:1},mode='Clay')
            shot(label,'Mouth',{label:1})
        for view in ['Beauty','Albedo','Normals']:
            shot('interior'+view,'Mouth',{'jawOpen':1},a=.55,mode=view)
            shot('open'+view,'Mouth','Stretch',.51,mode=view)
    if o.group in ('lids','all'):
        shot('eyes')
        shot('half',key={'eyeBlinkLeft':.52,'eyeBlinkRight':.52})
        shot('closed',key='Blink',u=.247)
        shot('wink',key={'eyeBlinkLeft':1})
        shot('look',key={'eyeLookUpLeft':1,'eyeLookUpRight':1})
        shot('sidelong',key={'eyeLookOutRight':1,'eyeLookInLeft':1})
        shot('three',a=.73)
        shot('angleclosed',key='Blink',u=.247,a=.73)
        shot('laugh',key='Smile',u=.49)
        shot('broad',key='Stretch',u=.5)
    if o.group in ('sockets','all'):
        for deg in (0,45,65,84,90,-90):
            shot('orb'+str(deg),'Socket',{},a=deg*.0174533)
        for name,w in [('half',.5),('shut',1)]:
            shot('orb'+name,'Socket',{'eyeBlinkLeft':w,'eyeBlinkRight':w},a=1.38)
        shot('orbside','Socket',{'eyeLookOutLeft':1},a=1.38)
        shot('orbin','Socket',{'eyeLookInLeft':1},a=1.38)
    if o.group in ('all','light'):
        for rot in [-95,-35,27]:
            shot('key'+str(rot),'Face','Compress',.50,-.135,1,'Raking',rot)
        for key in ['Compress','Stretch','Smile','Frown']:
            for state in [0,1]:
                preset={'Compress':'Eyes','Stretch':'Brow','Smile':'Mouth','Frown':'Eyes'}[key]
                shot(key+str(state),preset,key,.47,-.28,state,'Raking',20)
    if o.group in ('mouth','all'):
        for rot in [-84,-34,24]:
            shot('enamel'+str(rot),'Mouth','Stretch',.51,0,1,'Studio',rot)
        for name,key,u in [('neutral','Idle',0),('smile','Smile',.42),('open','Stretch',.51),('press','Compress',.42),('jaw',{'jawOpen':1},0)]:
            shot(name,'Mouth',key,u)
        for i,u in enumerate([.27,.44,.62,.8,.97,1.11,1.50,1.74,2.24]):
            shot('v'+str(i),'Mouth','Speech',u/5.8)
        for suffix,angle in [('3q',.55),('side',1.14)]:
            for name,key,u in [('stretch','Stretch',.51),('jaw',{'jawOpen':1},0),('ah','Speech',.44/5.8),('oh','Speech',1.5/5.8)]:
                shot(name+suffix,'Mouth',key,u,angle)
        shot('tongue','Mouth',{'jawOpen':.57,'tongueOut':1},0)
        shot('tongue3q','Mouth',{'jawOpen':.57,'tongueOut':1},0,a=.86)
    print(subject,'rendered',flush=True)

def combine(o):
    d=Path(o.out)
    def grid(name,keys,titles,width=464,aspect=1.1):
        plate(d/(name+'.jpg'),[[d/(c+'-'+k+'.png') for k in keys] for c in o.names],titles,width=width,aspect=aspect)
    if o.group in ['all','manual']:
        grid('manual',['mouthLeft','mouthRight','mouthRollUpper','mouthRollLower'],['SHIFT LEFT','SHIFT RIGHT','ROLL UPPER','ROLL LOWER'],450,1.88)
    if o.group in ['all','lids']:
        grid('blink',['eyes','half','closed'],['REST','52% BLINK','CLOSED'],560,2.65)
        grid('eye-tests',['wink','look','sidelong'],['LEFT BLINK','LOOK UP','LOOK RIGHT'],500,2.65)
        grid('aperture',['eyes','laugh','broad'],['REST','SMILE','STRETCH'],510,2.65)
    if o.group in ['all','sockets']:
        grid('sockets',['orb0','orb45','orb65','orb90'],['0°','45°','65°','90°'],445,1.52)
        grid('socket-poses',['orbhalf','orbshut','orbside','orbin'],['50% BLINK','CLOSED','GAZE OUT','GAZE IN'],445,1.52)
    if o.group in ['all','light']:
        grid('relight',['key-95','key-35','key27'],['KEY LEFT','KEY FRONT','KEY RIGHT'],440,.88)
        for key in ['Compress','Stretch','Frown','Smile']:
            grid(key,[key+'0',key+'1'],['DYNAMIC RELIEF OFF','DYNAMIC RELIEF ON'],640,1.98)
    if o.group in ['mouth','all']:
        grid('enamel',['enamel-84','enamel-34','enamel24'],['LEFT','FRONT','RIGHT'],560,1.76)
        grid('lips',['neutral','smile','open','press'],['REST','SMILE','STRETCH','COMPRESS'],420,1.8)
        grid('visemes',['v0','v1','v3','v5','v7'],['M','A','E','U','F'],360,1.61)
        grid('oblique',['stretch3q','ah3q','jaw3q','oh3q'],['STRETCH','A','JAW 100%','O'],435,1.51)
if __name__=='__main__':
    import sys
    sys.path.insert(0,str(ROOT/'pipeline'))
    from capture_set import bundled_roster
    a=argparse.ArgumentParser()
    a.add_argument('--out',default='.cache/inspection')
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    a.add_argument('--group',choices=['all','mouth','manual','lids','sockets','light','fit'],default='all')
    a.add_argument('--width',type=int,default=1280);a.add_argument('--height',type=int,default=870)
    a.add_argument('--names',nargs='+',default=bundled_roster(ROOT))
    o=a.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        page=browser.new_page(viewport=dict(width=o.width,height=o.height))
        page.on('pageerror',lambda e: print(e,flush=True))
        page.on('console',lambda m:print(m.type,m.text[:1400],flush=True) if m.type in ['error'] else None)
        page.route('**/@vite/client',lambda req:req.fulfill(status=200,content_type='application/javascript',body=''))
        for name in o.names:frames(page,name,o)
        browser.close()
    combine(o)
