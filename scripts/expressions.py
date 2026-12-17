from plate import *
import numpy as np
def compare(name,mode,region,path):
    a=Image.open(ROOT/f'.cache/{name}-{mode}_off.png').convert('RGB').crop(region)
    b=Image.open(ROOT/f'.cache/{name}-{mode}.png').convert('RGB').crop(region)
    diff=np.abs(np.array(a,dtype='f')-np.array(b,dtype='f'))
    print(name,mode,'mean abs diff',diff.mean().round(4),'p95',np.percentile(diff,95),'max',diff.max(),'pixels > 3',(diff.max(2)>3).sum())
    a.save(ROOT/'.cache/a.png');b.save(ROOT/'.cache/b.png')
    plate(path,[['.cache/a.png','.cache/b.png']],['DETAIL OFF','DETAIL ON'],a.width/a.height,width=674)
if __name__=='__main__':
    dest=Path(sys.argv[1]) if len(sys.argv)>1 else Path('proof/04-motion')
    dest.mkdir(exist_ok=True,parents=True)
    for ks,label in [(['Idle','Blink','Smile','Frown'],'expressions'),(['Compress','Stretch','Speech'],'stress')]:
        plate(dest/(label+'.jpg'),[[f'.cache/{c}-{k}.png' for k in ks] for c in ('ivar','mara')],[k.upper() for k in ks],aspect=.807,width=420)
    compare('ivar','Frown',(205,207,745,503),dest/'frown.jpg')
    compare('ivar','Stretch',(215,155,735,430),dest/'brow.jpg')
    compare('ivar','Compress',(163,241,787,517),dest/'squeeze.jpg')
