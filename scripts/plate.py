"""Small labelled contact sheets. All images are actual inputs or viewer screenshots."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageOps
import sys
ROOT=Path(__file__).resolve().parents[1]
def plate(path,rows,labels,aspect=1,width=610):
    h=int(width/aspect)
    margin=22;gap=10;header=44
    img=Image.new('RGB',(width*len(labels)+margin*2+gap*(len(labels)-1),len(rows)*h+(len(rows)-1)*gap+margin+header),'#171b1e')
    ctx=ImageDraw.Draw(img)
    try: font=ImageFont.truetype('/System/Library/Fonts/Menlo.ttc',16)
    except OSError:font=ImageFont.load_default(size=16)
    for i,txt in enumerate(labels):
        x=margin+(width+gap)*i
        ctx.text((x,13),txt,font=font,fill='#dce2e6')
        for j,row in enumerate(rows):
            shot=Image.open(ROOT/row[i]).convert('RGB')
            img.paste(ImageOps.fit(shot,(width,h),method=Image.Resampling.LANCZOS),(x,header+j*(h+gap)))
    img.save(ROOT/path,quality=95,subsampling=0)
def selection(names=None,root=ROOT):
    """Select local review subjects. Distribution always uses its own explicit list."""
    import json
    if str(ROOT/'pipeline') not in sys.path:sys.path.insert(0,str(ROOT/'pipeline'))
    from capture_set import bundled_roster,roster
    if names is not None:return roster(names)
    catalog=root/'web/public/characters/catalog.json'
    if (root/'subjects.json').exists() or not catalog.is_file():return bundled_roster(root)
    return roster([entry['id'] for entry in json.loads(catalog.read_text())])


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--names',nargs='+')
    parser.add_argument('--out',type=Path,default=Path('proof/01-captures'))
    args=parser.parse_args()
    cast=selection(args.names)
    out=ROOT/args.out
    out.mkdir(exist_ok=True,parents=True)
    plate(out/'reference.jpg',[[f'sources/{c}/{k}.png' for k in ('concept','front','normal')] for c in cast],['01  /  CONCEPT','02  /  NEUTRAL','03  /  CAMERA NORMALS'],width=495)
    plate(out/'turnarounds.jpg',[[f'sources/{c}/views.png'] for c in cast],['TURNAROUNDS     /     '+'  +  '.join(c.upper() for c in cast)],aspect=6122/2624,width=1480)
