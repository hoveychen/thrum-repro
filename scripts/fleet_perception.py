"""Fulfil queued perception requests with local GPU models instead of an image model.

    python scripts/fleet_perception.py --subject vesa            # render + fulfil all it can
    python scripts/fleet_perception.py --subject vesa --dry-run  # only show the dispatch
    python scripts/fleet_perception.py --selftest sources/vesa/concept.png --out /tmp/x

Reads `.bridge/requests` (pipeline/banana.py pending), uploads the references to the
GPU host, runs scripts/fleet_perception_remote.py there, pulls
the PNGs back and commits each one with `banana.py fulfil --raw-png`.

Models (GPU host only): Sapiens-2B normal (normals), Depth Pro (depth),
SegFormer face-parsing / CelebAMask-HQ (MASK and PORTRAIT_MASK).
Requests whose label set these models cannot produce (oral SEGMENT, mouth-mask,
arches-mask) are skipped and listed.
"""
import argparse, json, os, shlex, subprocess, sys, time, uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'pipeline'))
REMOTE_DIR = '/root/thrum-perception'
PY = f'{REMOTE_DIR}/.venv/bin/python'
MODELS = {'normal': ('local-sapiens-normal-2b', 'facebook/sapiens-normal-2b-torchscript'),
          'depth': ('local-depth-pro', 'apple/DepthPro-hf'),
          'mask': ('local-face-parsing', 'jonathandinu/face-parsing')}
NOTES = {'normal': 'Sapiens-2B camera normals, encoded 127.5*(1-nx,1+ny,1+nz); background black (invalid).',
         'depth': 'Depth Pro metric depth; subject median shifted to 0.70 m (relief kept in metres); '
                  'background extended outward from the subject edge (nearest-edge depth, not white); palette = multifit.depth_axis stops.',
         'mask': 'CelebAMask-HQ face parsing mapped to prompt colours (skin/nose/ears/neck red, lips green, '
                 'eyes blue, brows yellow, hair magenta, rest black). Facial hair is not a separate class.'}
HAIR_NORMAL = 'Generate a camera-space 3D surface normal map aligned 1:1 with every pixel of this floating hair asset'
HAIR_DEPTH = 'Generate a pixel-aligned monocular metric depth map of the first opaque surface of each visible lock of HAIR'


def classify(req):
    """-> (kind, variant) or (None, reason)."""
    from extract import NORMAL, DEPTH, MASK, PORTRAIT_MASK
    role, prompt = req['role'], req['prompt']
    if role == 'normal':
        if prompt.startswith(NORMAL): return 'normal', 'face'
        if prompt.startswith(HAIR_NORMAL): return 'normal', 'hair'
    if role == 'depth':
        if prompt.startswith(DEPTH): return 'depth', 'face'
        if prompt.startswith(HAIR_DEPTH): return 'depth', 'hair'
    if role == 'mask':
        if prompt == MASK: return 'mask', 'face'
        if prompt == PORTRAIT_MASK:
            return 'mask', 'portrait'
        return None, ('oral/dental label set (teeth, gums, tongue, per-tooth classes) has no '
                      'local model; face parsing only knows skin/lips/eyes/brows/hair/mouth')
    return None, f'unrecognised {role!r} prompt'


def cells(ref, dest):
    """Contact sheets are processed panel by panel, as the prompts ask."""
    from PIL import Image
    side = ref.with_suffix('.json')
    if side.is_file():
        meta = json.loads(side.read_text())
        if isinstance(meta, dict) and meta and all(isinstance(v, dict) and 'cell' in v for v in meta.values()):
            return [list(map(int, v['cell'])) for v in meta.values()]
    if Path(dest).stem.split('-')[0] in ('ears', 'arches'):
        w, h = Image.open(ref).size
        return [[x, y, x+w//2, y+h//2] for y in (0, h//2) for x in (0, w//2)]
    return None


def sh(cmd, **kw):
    print('+', cmd if isinstance(cmd, str) else ' '.join(map(str, cmd)), flush=True)
    for attempt in range(3):
        p = subprocess.run(cmd, **kw)
        # 255 is an ssh transport failure (e.g. a dropped control master); retry those only.
        if p.returncode != 255 or cmd[0] not in ('ssh', 'scp') or attempt == 2:
            break
        time.sleep(3)
    p.check_returncode()
    return p


def render(host, jobs, files, vram, workdir, runner):
    """Upload refs, run the remote script, download outputs."""
    run = 'run-' + time.strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:6]
    rdir = f'{REMOTE_DIR}/runs/{run}'
    local_jobs = Path(workdir)/'jobs.json'
    local_jobs.write_text(json.dumps(jobs, indent=1))
    sh(['ssh', host, f'mkdir -p {rdir}/in {rdir}/out'])
    sh(['scp', '-q', str(ROOT/'scripts/fleet_perception_remote.py'), f'{host}:{REMOTE_DIR}/'])
    sh(['scp', '-q', str(local_jobs), *map(str, files), f'{host}:{rdir}/in/'])
    t = time.time()
    sh([*shlex.split(runner.format(host=host, vram=vram)),
        f'cd {rdir} && HF_HUB_OFFLINE=1 {PY} {REMOTE_DIR}/fleet_perception_remote.py in/jobs.json 2>&1 | grep -v Warning'])
    print(f'remote wall {time.time()-t:.1f}s', flush=True)
    sh(['scp', '-q', '-r', f'{host}:{rdir}/out', str(workdir)])
    return Path(workdir)/'out'


def job(i, kind, variant, ref, cellset):
    return {'id': i, 'kind': kind, 'variant': variant, 'image': f'in/{i}{ref.suffix}',
            'out': f'out/{i}.png', 'cells': cellset}


def fulfil_all(args):
    # One renderer at a time per checkout: concurrent sessions would render the same
    # requests twice and the second fulfil is refused anyway.
    import fcntl
    (ROOT/'.bridge').mkdir(exist_ok=True)
    lock = open(ROOT/'.bridge'/'perception.lock', 'w')
    print('waiting for .bridge/perception.lock' , flush=True) if not _try(lock) else None
    fcntl.flock(lock, fcntl.LOCK_EX)
    import banana
    reqs = [r for r in banana.pending() if r['kind'] == 'perception'
            and (not args.subject or r['dest'].startswith(f'sources/{args.subject}/'))]
    todo, skipped = [], []
    for r in reqs:
        kind, why = classify(r)
        if kind is None:
            skipped.append((r['dest'], why)); continue
        if len(r['refs']) != 1:
            skipped.append((r['dest'], f"{len(r['refs'])} references")); continue
        ref = Path(r['refs'][0]['path'])
        todo.append((r, kind, why, ref, cells(ref, r['dest'])))
    for r, kind, variant, ref, c in todo:
        print(f"{kind:6} {variant:8} {r['dest']}  <- {ref.relative_to(ROOT)}"
              + (f'  [{len(c)} panels]' if c else ''))
    for d, why in skipped:
        print(f'SKIP   {d}: {why}')
    if args.dry_run or not todo:
        return skipped
    work = Path(args.workdir or ROOT/'.bridge'/'perception-work')/time.strftime('%Y%m%d-%H%M%S')
    (work).mkdir(parents=True, exist_ok=True)
    jobs, files = [], []
    for i, (r, kind, variant, ref, c) in enumerate(todo):
        link = work/f'{i}{ref.suffix}'
        link.write_bytes(ref.read_bytes())
        files.append(link)
        jobs.append(job(i, kind, variant, ref, c))
    out = render(args.host, jobs, files, args.vram, work, args.runner)
    failed = []
    for i, (r, kind, variant, ref, c) in enumerate(todo):
        png, info = out/f'{i}.png', out/f'{i}.png.info.json'
        if not png.is_file():
            failed.append(r['dest']); continue
        if (ROOT/r['dest']).exists():
            print('already captured, skipped:', r['dest']); continue
        meta = json.loads(info.read_text())
        source, model = MODELS[kind]
        note = NOTES[kind] + f" variant={variant}; {meta['seconds']}s"
        if kind == 'mask' and variant == 'portrait':
            note += '; beard/moustache cannot be excluded from skin by this model'
        try:
            sh([sys.executable, str(ROOT/'pipeline/banana.py'), 'fulfil', r['dest'], str(png),
                '--source', source, '--model', model, '--raw-png', '--note', note])
        except subprocess.CalledProcessError:
            failed.append(r['dest'])
    if failed:
        print('FAILED:', *failed, sep='\n  ')
    return skipped


def _try(lock):
    import fcntl
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def selftest(args):
    """Run all three encoders on one image and write decoded checks + a contact sheet."""
    import numpy as np
    from PIL import Image
    img = Path(args.selftest).resolve()
    work = Path(args.out).resolve(); work.mkdir(parents=True, exist_ok=True)
    src = work/f'0{img.suffix}'
    src.write_bytes(img.read_bytes())
    jobs = [dict(job(0, 'normal', 'face', img, None), out='out/normal.png'),
            dict(job(0, 'depth', 'face', img, None), out='out/depth.png'),
            dict(job(0, 'mask', 'face', img, None), out='out/mask.png')]
    out = render(args.host, jobs, [src], args.vram, work, args.runner)
    from multifit import depth_axis
    rgb = np.asarray(Image.open(img).convert('RGB'))
    N = np.asarray(Image.open(out/'normal.png').convert('RGB')).astype('f')/127.5-1
    N = N*np.float32([-1, 1, 1])  # exactly as pipeline/multifit.py:120-121 decodes
    D = depth_axis(np.asarray(Image.open(out/'depth.png').convert('RGB')))
    M = np.asarray(Image.open(out/'mask.png').convert('RGB'))
    skin = (M[..., 0] > 170) & (M[..., 1] < 85) & (M[..., 2] < 85)  # portrait_pigment.skin
    ys, xs = np.nonzero(skin)
    cx = np.median(xs)
    top, bot = np.percentile(ys, [2, 98])
    face = skin & (np.arange(len(skin))[:, None] < top+.55*(bot-top))
    left = face & (np.arange(skin.shape[1])[None] < cx-.6*(xs.max()-cx))
    right = face & (np.arange(skin.shape[1])[None] > cx+.6*(xs.max()-cx))
    upper = skin & (np.arange(len(skin))[:, None] < top+.12*(bot-top))
    lower = skin & (np.arange(len(skin))[:, None] > top+.45*(bot-top)) & (np.arange(len(skin))[:, None] < top+.6*(bot-top))
    r = {
        'normal_mean_nx_image_left_skin': float(N[left][:, 0].mean()),
        'normal_mean_nx_image_right_skin': float(N[right][:, 0].mean()),
        'normal_mean_ny_forehead_top': float(N[upper][:, 1].mean()),
        'normal_mean_R_byte_image_left_skin': float((np.asarray(Image.open(out/'normal.png'))[left][:, 0]).mean()),
        'normal_mean_G_byte_forehead_top': float((np.asarray(Image.open(out/'normal.png'))[upper][:, 1]).mean()),
        'normal_mean_nz_face': float(N[face][:, 2].mean()),
        'depth_axis_nose_vs_cheek_m': None,
        'mask_label_fractions': {k: float(np.mean(np.all(M == v, -1))) for k, v in
            dict(red=(255,0,0), green=(0,255,0), blue=(0,0,255), yellow=(255,255,0), magenta=(255,0,255), black=(0,0,0)).items()},
        'mask_other_colours_fraction': None,
    }
    r['mask_other_colours_fraction'] = 1-sum(r['mask_label_fractions'].values())
    # depth_axis returns -metres: nearer = larger. Nose (centre, mid face) should be nearer than cheeks.
    yy = int(top+.5*(bot-top)); w = int(.04*skin.shape[1])
    nose = np.median(D[yy-w:yy+w, int(cx)-w//2:int(cx)+w//2])
    cheek = np.median(D[left]) if left.any() else np.nan
    r['depth_axis_nose_vs_cheek_m'] = float(nose-cheek)
    r['depth_axis_face_range_m'] = [float(np.percentile(D[skin], 1)), float(np.percentile(D[skin], 99))]
    for f in ('normal', 'depth', 'mask'):
        r[f+'_info'] = json.loads((out/f'{f}.png.info.json').read_text())
    (work/'selftest.json').write_text(json.dumps(r, indent=1))
    tiles = [Image.fromarray(rgb)] + [Image.open(out/f'{f}.png').convert('RGB') for f in ('normal', 'depth', 'mask')]
    sheet = Image.new('RGB', (4*768, 768))
    for k, t in enumerate(tiles):
        sheet.paste(t.resize((768, 768)), (k*768, 0))
    sheet.save(work/'selftest-sheet.png')
    print(json.dumps(r, indent=1))
    print('sheet', work/'selftest-sheet.png')


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--subject')
    a.add_argument('--host', default=os.getenv('THRUM_GPU_HOST'), help='ssh name of the GPU host (default: $THRUM_GPU_HOST)')
    a.add_argument('--vram', default='20G', help='value for {vram} in --runner')
    a.add_argument('--runner', default=os.getenv('THRUM_GPU_RUN', 'ssh {host}'),
                   help='command prefix that runs a shell line on the host, e.g. a GPU scheduler (default: $THRUM_GPU_RUN or "ssh {host}")')
    a.add_argument('--dry-run', action='store_true')
    a.add_argument('--workdir')
    a.add_argument('--selftest', metavar='IMAGE')
    a.add_argument('--out', default=str(ROOT/'.bridge'/'perception-selftest'))
    args = a.parse_args()
    if not args.host and not args.dry_run:
        a.error('set --host or THRUM_GPU_HOST')
    if args.selftest:
        selftest(args)
    else:
        skipped = fulfil_all(args)
