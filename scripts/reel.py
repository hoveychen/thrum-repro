"""Frame-step the real WebGL app. Video sample rate is independent of GPU throughput."""
import argparse,base64,hashlib,subprocess,sys,time,json
from pathlib import Path
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from capture_set import bundled_roster,roster
from served_mesh import observe

def poster(movie,second):
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-ss',str(second),'-i',str(movie),
                    '-frames:v','1','-q:v','2',str(movie.with_suffix('.jpg'))],check=True)

def capture(o):
    names=roster(o.names)
    tracks={}
    meshes={}
    errors=[]
    out=Path(o.out)
    out.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        for c in names:
            page=browser.new_page(viewport={'width':o.width,'height':o.height})
            page.route('**/@vite/client',lambda req:req.fulfill(status=200,content_type='application/javascript',body=''))
            page.on('pageerror',lambda e: errors.append(str(e)))
            page.on('console',lambda m:errors.append(m.text[:1400]) if m.type=='error' else None)
            if o.same_input:digest=observe(page,c,0)
            page.goto(o.url+'?test=1&c='+c+'&lens='+str(o.lens)+('&hair=1' if o.hair else ''))
            page.wait_for_function('window.ready===true',timeout=45000)
            if page.evaluate('studio.active.id')!=c:raise ValueError('Subject absent from viewer: '+c)
            n=round(o.seconds*o.fps)
            start=time.monotonic()
            name=c+'-'+('orbit' if o.turntable else o.mode.lower())
            target=out/(name+'.mp4')
            encoder=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','image2pipe','-c:v','mjpeg','-framerate',str(o.fps),'-i','-','-an','-vcodec','libx264','-threads','4','-pix_fmt','yuv420p','-preset','fast','-crf','15','-movflags','+faststart',str(target)],stdin=subprocess.PIPE)
            page.evaluate("""async ({zoom,mode,relight,angle,detail,move,turntable,surface,debug,same_input,lighting,hair,wind,fps,shot})=>{
              const src=studio.canvas
              const aux=document.createElement('canvas'), w=aux.width=src.width,h=aux.height=src.height
              const ctx=aux.getContext('2d',{alpha:false})
              const bg=ctx.createRadialGradient(w*.52,h*.47,0,w*.5,h*.46,h*.76)
              bg.addColorStop(0,'#4a565b');bg.addColorStop(1,'#0c1114')
              await studio.active.appearance(surface,hair)
              // Use the identical control trajectory for every subject. The
              // per-rig morphs, gaze and measured excursion remain individual.
              window.controlsUsed=[]
              if(same_input)studio.active.expressive=true
              studio.light(lighting,0)
              studio.debug(debug)
              if(shot)studio.preset(shot,false)
              else if(turntable)studio.preset('Turn',false)
              else if(zoom)studio.turn(angle,zoom*Math.tan(13*Math.PI/180)/Math.tan(studio.camera.fov*Math.PI/360))
              else if(hair){
                studio.preset('Portrait',false)
                studio.orbitAt(angle)
              }else{
                studio.preset('Face',false)
                studio.orbitAt(angle)
              }
              window.snap=u=>{
                if(turntable)studio.orbitAt(angle+Math.PI*2*u)
                if(relight)studio.light('Raking',-35-75*Math.cos(2*Math.PI*u))
                const weights=studio.drive(mode,u,detail,move)
                if(hair)studio.active.hair.update(1/fps,wind??studio.active.hair.profile.wind,1,true)
                if(same_input)controlsUsed.push(weights)
                studio.render()
                ctx.fillStyle=bg;ctx.fillRect(0,0,w,h)
                ctx.drawImage(src,0,0)
                return aux.toDataURL('image/jpeg',.974).split(',')[1]
              }
            }""",vars(o))
            try:
                for i in range(n):
                    frame=base64.b64decode(page.evaluate('u=>snap(u)',i/n))
                    encoder.stdin.write(frame)
                    if i==round(.236*n): (out/(name+'.jpg')).write_bytes(frame)
                    if i%o.fps==0:print(c,i,n,round(time.monotonic()-start,1),flush=True)
            finally:
                encoder.stdin.close()
                if encoder.wait():raise ValueError('ffmpeg failed')
            if errors:raise ValueError(errors[0])
            if o.same_input:
                meshes[c]=digest()
                frames=page.evaluate('controlsUsed')
                if len(frames)!=n:raise ValueError('Missing control data')
                raw=json.dumps(frames,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
                tracks[c]=hashlib.sha256(raw).hexdigest()
            page.close()
        browser.close()
    if o.same_input:
        if len(set(tracks.values()))!=1:raise ValueError('Control weights differ between subjects')
        (out/'controls.json').write_text(json.dumps(dict(mode=o.mode,fps=o.fps,frames=n,
            debug=o.debug,lighting=o.lighting,weightSHA256=tracks,meshSHA256=meshes),indent=2)+'\n')
    if len(o.names)>1:
        name='orbit' if o.turntable else o.mode.lower()
        files=[arg for c in o.names for arg in ('-i',str(out/(c+'-'+name+'.mp4')))]
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y',*files,'-filter_complex',f'hstack=inputs={len(o.names)}','-pix_fmt','yuv420p','-c:v','libx264','-preset','fast','-crf','15','-movflags','+faststart',str(out/(name+'.mp4'))],check=True)
        poster(out/(name+'.mp4'),o.seconds*.236)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    a.add_argument('--names',nargs='+',default=bundled_roster(ROOT))
    a.add_argument('--out',required=True)
    a.add_argument('--mode',default='Reel')
    a.add_argument('--width',type=int,default=760)
    a.add_argument('--height',type=int,default=960)
    a.add_argument('--fps',type=int,default=30)
    a.add_argument('--seconds',type=float,default=19.2)
    a.add_argument('--same-input',action='store_true',help='Use one expression trajectory for all subjects, ignoring performance style')
    a.add_argument('--lighting',default='Studio',choices=['Studio','Capture','Raking'])
    a.add_argument('--relight',action='store_true')
    a.add_argument('--lens',type=float,default=110)
    framing=a.add_mutually_exclusive_group()
    framing.add_argument('--turntable',action='store_true')
    framing.add_argument('--shot',choices=['Portrait','Face','Profile','Rear','LeftEar','RightEar','Crown','Hairline'],
                         help='Use a fixed camera from the viewer, including the fitted ear and crown views')
    a.add_argument('--hair',action='store_true',help='Include the head-local groom, travelling gusts and inertial sway')
    a.add_argument('--wind',type=float,help='Optional signed wind strength from -1 to 1')
    a.add_argument('--surface',default='combined')
    a.add_argument('--debug',default='Beauty')
    a.add_argument('--zoom',type=float,default=0)
    a.add_argument('--angle',type=float,default=-.056)
    a.add_argument('--detail',type=float,default=1)
    a.add_argument('--move',type=float,default=1)
    options=a.parse_args()
    if options.shot and options.zoom:a.error('Choose a fixed shot or a zoom')
    if options.wind is not None and not -1<=options.wind<=1:a.error('Wind must be between -1 and 1')
    capture(options)
