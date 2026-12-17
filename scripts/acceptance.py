"""Lay out actual captures for a validated subject roster without retouching."""
import argparse,sys,shutil
from pathlib import Path
from plate import plate,ROOT,selection
sys.path.insert(0,str(ROOT/'pipeline'))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shots',default='.cache/angles')
    parser.add_argument('--inspection',type=Path,help='Output directory from inspect_facial.py')
    parser.add_argument('--matched',type=Path,help='Front face captures from matched.py')
    parser.add_argument('--names',nargs='+')
    parser.add_argument('--out',default='proof/50-acceptance')
    opts=parser.parse_args()
    base=ROOT/opts.shots
    out=ROOT/opts.out
    cast=selection(opts.names)
    out.mkdir(exist_ok=True,parents=True)
    def rows(maps,d=90):
        return [[base/f'{c}-{k}{d}.jpg' for k in maps] for c in cast]
    plate(out/'texture.jpg',rows(('Original','DirectUV','Projection','FirstTripo','Tripo','Bare')),
          ['ORIGINAL','NANO   /   FULL UV','NANO   /   SIX VIEWS','TRIPO   /   FIRST','TRIPO   /   NEW VIEWS','COMBINED'],width=544,aspect=.895)
    plate(out/'tripo.jpg',rows(('FirstTripo','Tripo','Bare')),
          ['TRIPO   /   FIRST','TRIPO   /   NEW VIEWS','COMBINED'],width=664,aspect=.895)
    plate(out/'turn.jpg',[[base/f'{c}-Bare{d}.jpg' for d in (0,-45,90,138,180)] for c in cast],
          ['FRONT','THREE QUARTER','PROFILE','REAR QUARTER','BACK'],width=532,aspect=.895)
    previews=[ROOT/f'exports/{c}/preview.png' for c in cast]
    if all(img.is_file() for img in previews):
        plate(out/'blender.jpg',[previews],[name.upper()+'    /    CYCLES' for name in cast],width=728,aspect=.87)
    if opts.matched:
        studio=ROOT/opts.matched
        def frame(c,k,mode):
            return studio/f"{c}-face-{k}-{mode}.{'jpg' if mode=='ref' else 'png'}"
        plate(out/'source.jpg',[[ROOT/'sources'/c/'concept.png',frame(c,'neutral','ref'),
            frame(c,'neutral','Beauty'),frame(c,'full','ref'),frame(c,'full','Beauty')] for c in cast],
            ['CONCEPT','REST   /   REFERENCE','REST   /   WEBGL','SMILE   /   REFERENCE','SMILE   /   WEBGL'],width=442,aspect=.8)
        for c in cast:
            plate(out/(c+'-identity.jpg'),[[ROOT/'sources'/c/'concept.png',frame(c,'neutral','ref'),
                  frame(c,'neutral','Clay'),frame(c,'neutral','Beauty'),frame(c,'full','Beauty')]],
                  ['CONCEPT','BAKE REFERENCE','FITTED GEOMETRY','WEBGL   /   REST','WEBGL   /   SMILE'],width=524,aspect=.8)
        plate(out/'clay.jpg',[[frame(c,k,mode) for k in ('neutral','full','jaw') for mode in ('ref','Clay')] for c in cast],
            [k+'   /   '+mode for k in ('REST','SMILE','JAW') for mode in ('REFERENCE','CLAY')],width=430,aspect=.8)
    if opts.inspection:
        for key in ('blink','eye-tests','visemes','lips','oblique','relight','enamel','Smile','Compress','Stretch','Frown'):
            file=key+'.jpg'
            shutil.copyfile(ROOT/opts.inspection/file,out/file)
    print(out,', '.join(cast),flush=True)

if __name__=='__main__':
    main()
