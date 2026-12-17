"""Camera-specific source versus WebGL checks. Each region is a straight crop."""
from plate import plate,Image,ROOT
from pathlib import Path
import sys
d=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
for who,coords in [('ivar',(380,849)),('mara',(536,881))]:
    src=Image.open(ROOT/'sources'/who/'scan/west.png')
    x,y=coords
    src.crop((x-172,y-151,x+313,y+124)).save(out/(who+'-ref.png'))
    for i,test in enumerate([Path('.cache/orbs0'),d]):
        for key in ['orb90','orbin','orbshut','orb0','orb65','orb45']:
            file=test/(who+'-'+key+'.png')
            frame=Image.open(file)
            frame.crop((105,133,1175,740)).save(out/(who+str(i)+'-'+key+'.png'))
cast=['ivar','mara']
plate(out/'eye-profile.jpg',[[out/(c+'0-orb90.png'),out/(c+'-ref.png'),out/(c+'1-orb90.png')] for c in cast],['EARLIER GLB','PROFILE REFERENCE','UPDATED GLB'],width=495,aspect=1.77)
plate(out/'gaze.jpg',[[out/(c+'0-orbin.png'),out/(c+'1-orbin.png'),out/(c+'1-orbshut.png')] for c in cast],['EARLIER   /   GAZE IN','UPDATED   /   GAZE IN','UPDATED   /   BLINK'],width=495,aspect=1.77)
