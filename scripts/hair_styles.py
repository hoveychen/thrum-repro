"""Frame matched private style trials on an existing head without changing its published groom."""
import argparse
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
from PIL import Image,ImageDraw,ImageFont
from hair_compare import run, roster, ROOT
from hair_config import STYLES,OPTIONS
from workflow import private_tree, run_private, write, read
from hair import config


def sheet(items,path,size):
    margin=12
    title=53
    h=2*size+title+margin*2
    dest=Image.new('RGB',(margin+len(items)*(size+margin),h),'#131b1f')
    pen=ImageDraw.Draw(dest)
    font=ImageFont.load_default(size=20)
    for i,(label,folder,name) in enumerate(items):
        x=margin+(size+margin)*i
        pen.text((x+4,15),label,fill='#ead7ba',font=font)
        for k in (0,1):
            with Image.open(folder/f'{name}-{k}-all.png') as frame:
                dest.paste(frame.resize((size,size),Image.Resampling.LANCZOS),(x,title+k*(size+margin)))
    dest.save(path,quality=95,subsampling=0)


def study(o):
    name=roster([o.name])[0]
    source=ROOT/'sources'/name
    profile=config(source)
    if not o.styles:
        o.styles=['crop','swept','curls','knot']
        if profile['style']=='reference':o.styles.insert(0,'reference')
    if 'reference' in o.styles and profile['style']!='reference':
        raise ValueError('Choose the primary style for this reference')
    o.out.mkdir(exist_ok=True,parents=True)
    items=[]
    if o.published:
        if 'trim' in o.styles:raise ValueError('A custom trim needs a private build')
        folder=ROOT/'exports'/name
        primary=read(folder/'hair/hair.json')['recipe']['style']
        for variant in o.styles:
            target=o.out/variant
            result=read((folder/'hair' if variant==primary else folder/'hair-styles'/variant)/'hair.json')
            run(SimpleNamespace(names=[name],size=o.size,out=target,angles=[0.,1.38],
                                modes=['all'],url=o.url,style=variant))
            write(target/'recipe.json',result['recipe'])
            write(target/'stats.json',dict(usedStudy=result['recipe']['volume'],checks=result['checks'],runtime=result['runtime']))
            items.append((variant.title(),target,name))
        return sheet(items,o.out/'styles.jpg',o.tile)
    with tempfile.TemporaryDirectory(dir=ROOT/'.cache',prefix='try-hair-') as tmp:
        work=Path(tmp)
        private_tree(ROOT,work,name)
        for rel,files in [('exports/'+name,['face.json','face.glb']),('web/public/characters/'+name,['asset.json','lod0.glb','lod1.glb','lod2.glb'])]:
            (work/rel).mkdir(parents=True,exist_ok=True)
            for file in files:shutil.copyfile(ROOT/rel/file,work/rel/file)
        for variant in o.styles:
            if variant=='trim':
                cfg={**profile,'cut':o.cut}
                label=f"{profile['style'].title()}  /  {o.cut:.0%} length"
            else:
                cfg=config(source,variant)
                label=variant.title()
            target=o.out/variant
            target.mkdir(exist_ok=True)
            recipe=target/'recipe.json'
            write(recipe,cfg)
            run_private(work,'hair',name,'--config',str(recipe.resolve()),'--no-blend')
            assets=work/'web/public/characters'
            result=read(work/'exports'/name/'hair/hair.json')
            write(target/'stats.json',dict(usedStudy=cfg['volume'],checks=result['checks'],runtime=result['runtime']))
            run(SimpleNamespace(names=[name],size=o.size,out=target,angles=[0.,1.38],modes=['all'],url=o.url),assets)
            items.append((label,target,name))
        sheet(items,o.out/'styles.jpg',o.tile)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('name')
    a.add_argument('--published',action='store_true',help='Photograph the menu choices in the live viewer without rebuilding')
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    a.add_argument('--styles',nargs='+',choices=(*OPTIONS,'trim'))
    a.add_argument('--cut',type=float,default=.72)
    a.add_argument('--size',type=int,default=950)
    a.add_argument('--tile',type=int,default=458)
    a.add_argument('--out',type=Path)
    args=a.parse_args()
    args.out=args.out or ROOT/'proof/58-hair/styles'/args.name
    study(args)
