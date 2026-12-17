"""Generate the side and rear camera-space normals for a consistent multi-angle bake."""
from concurrent.futures import ThreadPoolExecutor
from extract import NORMAL
from banana import perception,ROOT
import sys
def predict(task):
    name,angle=task
    d=ROOT/'sources'/name/'scan'
    return perception(d/(angle+'-normal.png'),NORMAL,d/(angle+'.png'))
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(predict,[(c,a) for c in sys.argv[1:] for a in ('west','east','obliqueLeft','obliqueRight','back')]))
