"""Check the self-contained comparison against the delivered PNGs and viewer files."""
import argparse,json,sys
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ('scripts','pipeline')]
from compare_rebuild import paired_hair,paired_mouth,study_crop,transmission
from capture_set import digest,roster
from workflow import read,write


def verify(home,subject):
    data=home/'pairs'/subject['name']
    both=[data/k for k in ('earlier','rebuilt')]
    body=[read(d/'mouth.json') for d in both]
    head=[read(d/'hair.json') for d in both]
    paired_mouth(body)
    views=paired_hair(head)
    front=[r['views'][views.index(('all',0.))] for r in head]
    for key,value in transmission(front).items():
        if value!=subject[key]:raise ValueError('Stale hair data for '+key)
    if subject['source'] and digest(data/'concept.png')!=subject['source']:
        raise ValueError('Casting reference changed')
    count=0
    table=read(data/'studies.json')
    index={k:{a:v['file'] for a,v in angles.items()} for k,angles in table.items()}
    if index!=subject['studies']:raise ValueError('Inconsistent capture table')
    for label,pose in body[1]['poses'].items():
        for frame in pose['frames']:
            angle=frame['yaw']
            crop=study_crop(ROOT/'sources'/subject['name'],label,angle,body[1])
            row=table.get(label,{}).get(str(angle))
            if bool(crop)!=bool(row):raise ValueError('Missing or spurious capture crop')
            if not row:continue
            src,receipt=crop
            path=data/row['file']
            if digest(path)!=row['sha256'] or any(row[k]!=v for k,v in receipt.items()):
                raise ValueError('Study input changed')
            with Image.open(path) as im:
                if im.size!=src.size or im.mode!=src.mode or im.tobytes()!=src.tobytes():
                    raise ValueError('Altered study pixels')
            count+=1
    for i,base in enumerate(both):
        if body[i]['mesh']!=head[i]['head'] or head[i]['head']!=subject['builds'][i]:
            raise ValueError('Inconsistent comparison head')
        for k,r in enumerate(head[i]['views']):
            if digest(base/f'{k}-all.png')!=r['sha256'] or digest(base/f'{k}-bare.png')!=r['bare']:
                raise ValueError('Portrait changed')
            count+=2
        for pose in body[i]['poses'].values():
            for record in pose['frames']:
                if digest(base/record['file'])!=record['sha256']:raise ValueError('Mouth render changed')
                count+=1
    current=ROOT/'web/public/characters'/subject['name']
    for asset,field in [('lod0.glb','head'),('hair/lod0.glb','cards'),('hair/strands.bin','strands')]:
        if digest(current/asset)!=head[1][field]:raise ValueError('Rebuild needed for '+asset)
    return count


def browser_test(home,data,out):
    errors=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True)
        page=browser.new_page(viewport=dict(width=1480,height=940),service_workers='block')
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('request',lambda r:errors.append(r.url) if not r.url.startswith('file:') else None)
        page.set_default_timeout(10000)
        page.goto((home/'index.html').as_uri())
        if page.evaluate('people')!=data:raise ValueError('Page data differs')
        def check(mode,expected,width=1480):
            if page.locator('#photos img').count()!=expected:raise ValueError('Wrong number of images')
            page.eval_on_selector_all('#photos img','els=>Promise.all(els.map(e=>e.decode()))')
            bounds=page.evaluate("""()=>[document.documentElement.scrollWidth,
                 ...[...document.querySelectorAll('img,header,footer,.controls,select')].
                 map(el=>Math.ceil(el.getBoundingClientRect().right))]""")
            if max(bounds)>width+1:raise ValueError((mode,width,bounds))
            if mode=='Split':
                frames=page.eval_on_selector_all('img','els=>els.map(e=>e.getBoundingClientRect().toJSON())')
                if any(abs(frames[0][k]-frames[1][k])>.1 for k in ('x','y','width','height')):
                    raise ValueError('Mismatched split '+str(frames))
        for index,person in enumerate(data):
            page.locator('#cast button').nth(index).click()
            page.get_by_role('button',name='Portrait',exact=True).click()
            page.get_by_role('button',name='Pair',exact=True).click()
            for a in person['angles']:
                page.select_option('#yaw',str(a))
                check('Pair',2)
            page.select_option('#yaw','0')
            for side in person['sides']:
                if 'Image '+side not in page.locator('#stat').inner_text():
                    raise ValueError('Missing side transmission for '+person['name'])
            if person['source']:
                page.get_by_role('button',name='Casting',exact=True).click()
                check('Casting',3)
            if index==0:page.screenshot(path=out/'portrait.jpg',quality=95)
            page.get_by_role('button',name='Bare head',exact=True).click()
            check('Pair',2)
            page.select_option('#bg','#273036')
            page.get_by_role('button',name='Mouth',exact=True).click()
            study=page.get_by_role('button',name='Study',exact=True)
            for pose in person['poses']:
                page.select_option('#pose',pose['label'])
                for a in pose['angles']:
                    page.select_option('#yaw',str(a))
                    check('Pair',2)
                    expected=person['studies'].get(pose['label'],{}).get(str(a))
                    if bool(study.count())!=bool(expected):raise ValueError('Wrong study option')
                    if expected:
                        study.click()
                        check('Study',3)
                        if page.locator('#photos img').first.get_attribute('src')!='pairs/'+person['name']+'/'+expected:
                            raise ValueError('Wrong study on screen')
                        if pose['label']=='full' and a==90:
                            page.reload()
                            check('Study',3)
                            page.screenshot(path=out/(person['name']+'-study.jpg'),quality=95)
                        page.get_by_role('button',name='Pair',exact=True).click()
            if 'stretch' in person['studies']:
                page.select_option('#pose','stretch')
                page.select_option('#yaw','0')
                study.click()
                page.select_option('#yaw','-90')
                check('Pair',2)
            page.get_by_role('button',name='Split',exact=True).click()
            page.locator('#divider').fill('37')
            check('Split',2)
            if index==0:
                page.select_option('#pose',person['poses'][min(1,len(person['poses'])-1)]['label'])
                page.reload()
                check('Split',2)
                page.screenshot(path=out/'mouth.jpg',quality=94)
        for width in (1140,840,640,390,320):
            page.set_viewport_size(dict(width=width,height=820))
            for mode in ('Portrait','Mouth'):
                page.get_by_role('button',name=mode,exact=True).click()
                if mode=='Mouth':
                    page.select_option('#pose','neutral')
                    page.select_option('#yaw','0')
                for kind in ('Split','Pair','Casting','Study'):
                    b=page.get_by_role('button',name=kind,exact=True)
                    if b.count():
                        b.click()
                        check(kind,3 if kind in ('Casting','Study') else 2,width)
            if width==390:page.screenshot(path=out/'phone.jpg',full_page=True,quality=94)
        browser.close()
    if errors:raise ValueError(errors[:4])


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--home',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    opt=a.parse_args()
    home=opt.home.resolve()
    data=read(home/'comparison.json')
    names=roster([item['name'] for item in data])
    opt.out.mkdir(exist_ok=True,parents=True)
    counts={person['name']:verify(home,person) for person in data}
    browser_test(home,data,opt.out)
    write(opt.out/'report.json',dict(page=digest(home/'index.html'),renders=counts,errors=[]))
    print('Checked',sum(counts.values()),'PNGs across',len(names),'actors at 6 display widths')
