"""Replay foundation-only observations with new IDs and the stock face recipe.

Uses the calibration template produced by scripts/motion_prior.py. These are
regression checks, including in-sample fits when used on the template cast.
An unavailable concept mask disables pigment for that subject, explicitly.
"""
import argparse,json,os,shutil,subprocess,sys
from pathlib import Path
from clean_room import ROOT,setup,observations,run,BASE_ANGLES,roster
from workflow import write,read


def minimal(work,ref,name):
    d=observations(work,ref,name,True)
    # Discard both the original proposal and its receipt in the private
    # fixture. No earlier fitted geometry or performance can cross over.
    for file in ('directUV.json','directUV.png'):
        (d/'scan'/file).unlink(missing_ok=True)
    for k in BASE_ANGLES:
        path=ref/'scan'/(k+'.points.json')
        if path.is_file():(d/'scan'/path.name).write_bytes(path.read_bytes())
    for k in ('hairmask.png','hairmask.json','retexture.glb'):
        if (ref/k).is_file():shutil.copyfile(ref/k,d/k)
    cfg=read(d/'recipe.json')
    cfg['captureProfile']='photographic'
    if not (d/'hairmask.png').is_file():cfg['portraitPigment']=False
    write(d/'recipe.json',cfg)
    if any((d/f).exists() for f in ('performance','identity.json','neutral-fit.json','compact-fit.json','maps','overrides.json')):
        raise ValueError('Derived inputs in fixture')
    run(work,'pipeline/registered_atlas.py',name,'--install')
    return d


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names',nargs='+')
    parser.add_argument('--work',type=Path,required=True,help='New folder for private outputs')
    parser.add_argument('--jobs',type=int,default=2)
    opt=parser.parse_args()
    pairs={name:f'replay{i+1}' for i,name in enumerate(roster(opt.names))}
    work=opt.work.resolve()
    work.mkdir(parents=True,exist_ok=False)
    setup(work)
    write(work/'subjects.json',{'subjects':list(pairs.values())})
    result={}
    issues={}
    for source,name in pairs.items():
        print('Replaying',source,'as',name,flush=True)
        try:
            d=minimal(work,ROOT/'sources'/source,name)
            flags=[] if (d/'retexture.glb').is_file() else ['--skip-retexture']
            run(work,'thrum.py','create',name,'--offline','--basic','--no-blend','--jobs',opt.jobs,*flags)
            folder=work/'exports'/name
            rec=read(folder/'published.json')
            rev=read(folder/'review/review.json')
            if rec['expressions']!=4 or rec['channels']!=52:raise ValueError('Incomplete compact solve')
            if len(rev['geometry'])!=18 or not all(c['state']=='pass' for c in rev['geometry'].values()):
                raise ValueError('No matching geometry reports')
            if len(rev['motionPrior']['inferred'])!=15:raise ValueError('Motion prior not reported')
            relief=read(folder/'face.json')['strainAtlas']['compact']
            if sorted(relief['observed'])!=sorted(rev['motionPrior']['observed']):
                raise ValueError('Wrong motion sources for pressure atlas')
            if (d/'performance').exists():raise ValueError('Unexpected performance capture')
            result[source]=dict(id=name,channels=rec['channels'],observed=rec['expressions'],
                inferred=len(rev['motionPrior']['inferred']),geometry=rev['geometry'],models=rec['models'],
                crosscheck=rev['projection']['crosscheck'],pigment=rev.get('pigment',{}).get('state','disabled'),
                relief=relief,skull=read(d/'compact-fit.json')['registration']['skullSupport'])
        except (subprocess.CalledProcessError,ValueError) as err:
            print('Failed',source,err,flush=True)
            issues[source]=type(err).__name__
        write(work/'summary.json',dict(results=result,failures=issues))
    if issues:raise SystemExit(1)


if __name__=='__main__':main()
