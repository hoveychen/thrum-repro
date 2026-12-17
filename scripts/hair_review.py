"""One local visual review of a published or staged groom and its source.

Run through thrum.py hair-review. Matching hashes are required for every
capture. A measured match is evidence for art review, never an approval.
"""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse
import numpy as np
from hair_compare import ROOT,roster,run
from hair_gallery import board
from hair_reprojection import study
from hair_similarity import evaluate
from capture_set import digest,input_digest
from hair import verify_assets
from studies import hair_card
from workflow import read,write


def framing(data):
    """Expand the comparison camera for long hair, equally for all four views."""
    center=np.asarray(data['volume']['originMm'])
    extent=abs(np.asarray(data['checks']['boundsMm'])-center).max()
    return float(max(354,np.ceil(2.16*extent)))


def priorities(views):
    metrics={k:v['renders'][0] for k,v in views.items()}
    edge=max(metrics,key=lambda k:metrics[k]['edgeMm'][1])
    angle=max(metrics,key=lambda k:metrics[k]['medianAngleDeg'])
    missing=[k for k,v in metrics.items() if v['fineHair']['recall'] is not None]
    fringe=min(missing,key=lambda k:metrics[k]['fineHair']['recall']) if missing else None
    return dict(largestContourGap=edge,largestFlowError=angle,lowestFineHairRecall=fringe)


def inspect(name,url,out,work,staged=False):
    public=work/'web/public/characters'
    body=public/name
    source=work/'sources'/name
    folder=work/'exports'/name/'hair'
    record=verify_assets(folder,body/'hair',body)
    profile=hair_card(record['runtime'])
    evidence=record['inputs']
    if record['subject']!=name or record['runtime']['lod0']!=digest(body/'lod0.glb'):
        raise ValueError('Mismatched head or groom for '+name)
    for path,sha in evidence.items():
        # Receipts and derived input descriptors can be canonical JSON.
        file=(work/path).resolve()
        if not file.is_relative_to(work) or not file.is_file() or input_digest(file)!=sha:
            raise ValueError('Changed groom observation '+path)
    out.mkdir(exist_ok=True,parents=True)
    label='Published groom' if not staged else 'Staged groom'
    report=dict(subject=name,style=profile['style'],method=profile.get('method','preset'),
                review='inspect',head=profile['head'],resources=profile['resources'],
                anchors=profile.get('anchors'),guideChecks=record['checks'],
                source=digest(source/'concept.png'),
                scope='Neutral pose at full detail. Compare silhouette, curl, hairline and loose ends by eye. '
                      'The reference pictures also guide the solve. Motion and contacts need separate checks.')
    def capture(kind,**opts):
        frame=out/kind
        run(SimpleNamespace(names=[name],size=1220,out=frame,light='Capture',url=url,
                            characters=public if staged else None,expected=profile,**opts))
        return frame
    front=capture('actor',angles=[0.,1.52,np.pi,-1.52],modes=['all','bare'])
    paths=[front/f'{name}-{i}-all.png' for i in range(4)]
    board([[source/'concept.png',*paths]],['Original concept','Front','Profile','Back','Reverse'],
          out/'actor.jpg',398)
    # A missing detector cache or an ambiguous portrait must not silently
    # produce a zero error. Other views remain useful to a reviewer.
    if (ROOT/'.cache/face_landmarker.task').is_file():
        try:
            rows=evaluate(name,paths[:1],[label],front/f'{name}-0-bare.png',out,work)
        except ValueError as exc:
            report['portraitUnavailable']=str(exc)
        else:
            fit=read(out/'fit.json')
            report['portrait']=dict(**rows[0],method=fit['method'],scope=fit['scope'])
    else:
        report['portraitUnavailable']='Local landmark detector unavailable'
    if 'volume' in record:
        gate=framing(record)
        views=capture('isolated',angles=[],modes=['all'],isolated=True,gate=gate)
        data=study(name,[views],[label],out,root=work)
        report['inspectFirst']=priorities(data['views'])
        report['referenceViews']=data['views']
    else:
        report['referenceUnavailable']='Local style. No registered multiview references.'
    from hair_transmission import review as coverage
    report['transmission']=coverage(name,url,out,work,profile,staged)
    if record!=read(folder/'hair.json') or profile!=hair_card(read(body/'hair/manifest.json')):
        raise ValueError('The groom changed during review. Capture it again.')
    files=['actor.jpg']
    files.extend(row['file'] for row in report['transmission'])
    if 'portrait' in report:files+=['registered.jpg','difference.jpg','fit.json']
    if 'referenceViews' in report:files+=['turnaround.jpg','comparison.json']
    report['files']={part:digest(out/part) for part in files}
    write(out/'review.json',report)
    print(name,report.get('inspectFirst',report.get('referenceUnavailable')),out,flush=True)
    return report


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    a.add_argument('--work',type=Path,help='Serve an isolated build in this browser session only')
    a.add_argument('--out',type=Path,default=ROOT/'.cache/hair-review')
    opt=a.parse_args()
    base=urlparse(opt.url)
    if base.scheme!='http' or base.hostname not in ('127.0.0.1','localhost','::1') or base.query or base.fragment:
        a.error('Use the root of a running local viewer')
    os.environ['THRUM_OFFLINE']='1'
    for name in roster(opt.names):
        inspect(name,opt.url.rstrip('/')+'/',opt.out/name,(opt.work or ROOT).resolve(),bool(opt.work))
