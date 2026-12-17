"""Two synchronised turns for side-by-side evaluation of the same head under five colour passes."""
import argparse, subprocess, tempfile
from pathlib import Path
from types import SimpleNamespace
from reel import ROOT,capture,poster,roster,bundled_roster

ACTS=((('first','TRIPO   /   FIRST'),('tripo','TRIPO   /   NEW VIEWS')),
      (('direct','NANO   /   FULL UV'),('views','NANO   /   SIX VIEWS')))
RESULT=('combined','COMBINED')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',default='http://127.0.0.1:5190/')
    parser.add_argument('--out',type=Path,default=ROOT/'proof/51-films/study.mp4')
    parser.add_argument('--seconds',type=int,default=12,help='Seconds per revolution')
    parser.add_argument('--names',nargs='+',default=bundled_roster(ROOT))
    args=parser.parse_args()
    names=roster(args.names)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    (ROOT/'.cache').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='study-',dir=ROOT/'.cache') as temp:
        sources=['ffmpeg','-hide_banner','-v','error','-y']
        cols={}
        for surface,title in (*ACTS[0],*ACTS[1],RESULT):
            cols[surface]=len(cols)
            for name in names:
                dest=Path(temp)/surface
                capture(SimpleNamespace(url=args.url,out=str(dest),width=640,height=716,names=[name],
                    seconds=args.seconds,mode='Idle',move=0,relight=False,lens=110,angle=0,detail=1,
                    turntable=True,zoom=0,debug='Beauty',surface=surface,fps=30,same_input=True,lighting='Studio'))
                sources.extend(['-i',str(dest/(name+'-orbit.mp4'))])
        # Each pair in the stack was recorded at the same camera angle and expression time.
        # The right column is a repeated reference. The second revolution changes the two candidates.
        fonts=Path('/System/Library/Fonts/Menlo.ttc')
        font=f'fontfile={fonts}' if fonts.exists() else 'font=monospace'
        filters=[]
        for key,title in (*ACTS[0],*ACTS[1],RESULT):
            start=len(names)*cols[key]
            images=''.join(f'[{i}:v]' for i in range(start,start+len(names)))
            stack=f'vstack={len(names)},' if len(names)>1 else ''
            ink='0xffc987' if key=='combined' else '0xedf2f4'
            filters.append(f"{images}{stack}pad=640:{716*len(names)+60}:0:60:color=0x14191c,"
                           f"drawtext={font}:text='{title}':fontsize=21:fontcolor={ink}:x=24:y=20[{key}]")
        filters.append('[combined]split[r0][r1]')
        for i,pair in enumerate(ACTS):
            filters.append(f'[{pair[0][0]}][{pair[1][0]}][r{i}]hstack=3[act{i}]')
        filters.append('[act0][act1]concat=n=2:v=1:a=0[film]')
        subprocess.run(sources+['-filter_complex',';'.join(filters),'-map','[film]','-c:v','libx264',
                        '-pix_fmt','yuv420p','-preset','fast','-crf','15','-movflags','+faststart',str(args.out)],check=True)

    poster(args.out,.19*args.seconds)

if __name__=='__main__':
    main()
