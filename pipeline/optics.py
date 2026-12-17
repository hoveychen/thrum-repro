"""Generate a neutral polar source for the iris material from the original single image."""
from banana import *
import sys
prompt="""Create a single square macro diffuse texture for a 3D iris matching the subject's eye, isolated iris only, on pure white. Scientific, ultra detailed cross-polarized iris scan. One exact round iris disk perfectly centered, front facing, radius 45 percent of image width. Centered circular solid black pupil with diameter one third the iris diameter. Include a distinct dark limbal ring around the iris, complex radial stromal fibers, fine pigment striations, delicate irregular darker crypts and subtle flecks. Flat unlit albedo color. No glints, NO catchlights, no reflections, no eyelids, no eyelashes, no surrounding face, no shadows, text or frame."""
for name in sys.argv[1:]:
    d=ROOT/'sources'/name
    generate(d/'stroma.png',prompt,[d/'concept.png'],size='1K')
