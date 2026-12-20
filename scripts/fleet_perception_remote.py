"""GPU-side half of scripts/fleet_perception.py. Runs on the GPU host, never imported locally.

Usage: python fleet_perception_remote.py JOBS.json
JOBS.json: [{"id", "kind": normal|depth|mask, "variant": face|hair|portrait,
             "image": in.png, "out": out.png, "cells": [[x0,y0,x1,y1],...] | null}]
Each output PNG has exactly the input's pixel size. A timing/diagnostic record
per job is written next to the output as <out>.info.json.

Encodings follow the pipeline prompts (pipeline/extract.py) and, more importantly,
the decoders: multifit.depth_axis for depth and x/127.5-1 with X flipped for normals.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

DEV = 'cuda'
# Weights live only on the GPU host. Sapiens and Depth Pro come from the ModelScope
# mirrors of the same HF repos (HF throughput from the GPU hosts is ~0.5 MB/s).
WEIGHTS = Path(__file__).resolve().parent/'weights'
SAPIENS = WEIGHTS/'facebook/sapiens-normal-2b-torchscript/sapiens_2b_normal_render_people_epoch_70_torchscript.pt2'
DEPTH_MODEL = str(WEIGHTS/'apple/DepthPro-hf')
FACE_MODEL = 'jonathandinu/face-parsing'  # HF cache

# Exactly the palette inverted by pipeline/multifit.py depth_axis.
STOPS = np.float32([[0,0,0],[128,0,0],[255,0,0],[255,128,0],[255,255,0],
    [128,255,0],[0,255,0],[0,255,128],[0,255,255],[0,128,255],
    [0,0,255],[128,0,255],[255,0,255],[255,128,204],[255,192,218]])
AXIS = np.float32([0,.38,.8,1.28,1.83,2.47,3.23,4.14,5.28,6.73,8.71,11.6,16.5,27.4,50])
# Subject median is shifted (not scaled) to this distance: metric relief is kept,
# and faces land in the dark-red/red band that oral_labels.lower_rim expects (R>=190 far).
CANONICAL_M = 0.70

_models = {}


def model(name):
    if name in _models:
        return _models[name]
    if name == 'normal':
        out = torch.jit.load(str(SAPIENS), map_location=DEV).eval()
    elif name == 'depth':
        from transformers import DepthProImageProcessor, DepthProForDepthEstimation
        out = (DepthProImageProcessor.from_pretrained(DEPTH_MODEL),
               DepthProForDepthEstimation.from_pretrained(DEPTH_MODEL, torch_dtype=torch.float16).to(DEV).eval())
    elif name == 'face':
        from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
        out = (SegformerImageProcessor.from_pretrained(FACE_MODEL),
               SegformerForSemanticSegmentation.from_pretrained(FACE_MODEL).to(DEV).eval())
    _models[name] = out
    return out


def matte(rgb):
    """Foreground by backdrop difference, as pipeline/skincam.silhouette does.

    Returns None when the corners do not show a uniform studio backdrop (close-up
    crops, contact-sheet cells): then every pixel is treated as subject.
    """
    import cv2
    h, w = rgb.shape[:2]
    r = max(1, min(h, w)//17)
    # Top band plus the upper half of both side bands: busts touch the bottom corners.
    c = np.concatenate([rgb[:r].reshape(-1,3), rgb[:h//2,:r].reshape(-1,3), rgb[:h//2,-r:].reshape(-1,3)]).astype('f')
    bg = np.median(c, 0)
    delta = np.max(np.abs(c-bg), 1)
    if np.percentile(delta, 90) > 24:
        return None
    thr = np.clip(7.+2.7*np.percentile(delta,75), 11., 46.)
    raw = (np.max(np.abs(rgb.astype('f')-bg), 2) > thr).astype(np.uint8)
    raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, np.ones((5,5),np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(raw, 8)
    if n < 2:
        return None
    # The subject is the largest component; interior holes are filled.
    keep = np.zeros_like(raw)
    big = 1+np.argmax(stats[1:, cv2.CC_STAT_AREA])
    cnts = cv2.findContours((lab == big).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    cv2.drawContours(keep, cnts, -1, 1, -1)
    fg = keep.astype(bool)
    if not .025 < fg.mean() < .975:
        return None
    return fg


@torch.no_grad()
def predict_normal(rgb):
    """Camera-space unit normals, X right, Y up, Z toward camera (after calibration below)."""
    m = model('normal')
    h, w = rgb.shape[:2]
    # Sapiens expects 1024x768 (HxW). Letterbox to 4:3 portrait with edge padding.
    H = max(h, int(np.ceil(w*4/3))); W = max(w, int(np.ceil(H*3/4))); H = max(H, int(np.ceil(W*4/3)))
    top, left = (H-h)//2, (W-w)//2
    pad = np.pad(rgb, ((top,H-h-top),(left,W-w-left),(0,0)), mode='edge')
    x = torch.from_numpy(pad).to(DEV).permute(2,0,1)[None].float()
    x = F.interpolate(x, (1024,768), mode='bilinear', align_corners=False)
    x = (x-torch.tensor([123.675,116.28,103.53],device=DEV)[:,None,None])/torch.tensor([58.395,57.12,57.375],device=DEV)[:,None,None]
    with torch.autocast('cuda', dtype=torch.bfloat16):
        y = m(x)
    y = F.interpolate(y.float(), (H,W), mode='bilinear', align_corners=False)[0, :, top:top+h, left:left+w]
    n = y.permute(1,2,0).cpu().numpy()
    n /= np.linalg.norm(n, axis=-1, keepdims=True)+1e-8
    # Sapiens already predicts X right, Y up, Z toward the camera. Verified with
    # scripts/fleet_perception.py --selftest: image-left cheek nx<0, forehead ny>0, face nz>0.
    return n


def encode_normal(n):
    rgb = 127.5*np.stack([1-n[...,0], 1+n[...,1], 1+n[...,2]], -1)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


@torch.no_grad()
def predict_depth(rgb):
    proc, m = model('depth')
    h, w = rgb.shape[:2]
    inputs = proc(images=Image.fromarray(rgb), return_tensors='pt').to(DEV)
    inputs['pixel_values'] = inputs['pixel_values'].half()
    out = m(**inputs)
    post = proc.post_process_depth_estimation(out, target_sizes=[(h,w)])[0]
    return post['predicted_depth'].float().cpu().numpy(), float(post.get('field_of_view', torch.tensor(float('nan'))))


def encode_depth(d):
    t = np.interp(d, AXIS, np.arange(len(AXIS)))
    rgb = np.stack([np.interp(t, np.arange(len(AXIS)), STOPS[:,c]) for c in range(3)], -1)
    rgb[~np.isfinite(d) | (d >= AXIS[-1])] = 255
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


# CelebAMask-HQ labels of jonathandinu/face-parsing -> prompt colours.
RED, GREEN, BLUE, YELLOW, MAGENTA = (255,0,0), (0,255,0), (0,0,255), (255,255,0), (255,0,255)
FACE_COLORS = {'skin':RED, 'nose':RED, 'l_ear':RED, 'r_ear':RED, 'neck':RED,
               'u_lip':GREEN, 'l_lip':GREEN, 'l_eye':BLUE, 'r_eye':BLUE,
               'l_brow':YELLOW, 'r_brow':YELLOW, 'hair':MAGENTA}


@torch.no_grad()
def predict_labels(rgb):
    proc, m = model('face')
    h, w = rgb.shape[:2]
    inputs = proc(images=Image.fromarray(rgb), return_tensors='pt').to(DEV)
    logits = m(**inputs).logits
    logits = F.interpolate(logits, (h,w), mode='bilinear', align_corners=False)
    return logits.argmax(1)[0].cpu().numpy(), m.config.id2label


def encode_mask(lab, id2label):
    out = np.zeros(lab.shape+(3,), np.uint8)
    for i, name in id2label.items():
        if name in FACE_COLORS:
            out[lab == int(i)] = FACE_COLORS[name]
    return out


def run_cell(kind, variant, rgb, info):
    if kind == 'mask':
        lab, names = predict_labels(rgb)
        info['labels'] = {names[int(i)]: int((lab == i).sum()) for i in np.unique(lab)}
        return encode_mask(lab, names)
    fg = matte(rgb)
    info.setdefault('matte', []).append(None if fg is None else round(float(fg.mean()), 4))
    matte_used = fg is not None
    if fg is None:
        fg = np.ones(rgb.shape[:2], bool)
    if kind == 'normal':
        out = encode_normal(predict_normal(rgb))
        out[~fg] = 0  # invalid everywhere downstream (|n|=1.73); the hair prompt requires black
        return out
    d, fov = predict_depth(rgb)
    sel = fg if fg.sum() > 100 else np.ones_like(fg)
    med = float(np.median(d[sel]))
    d = d-med+CANONICAL_M
    # Thin strands inside the matte that the depth model put on the backdrop.
    stray = fg & (d > CANONICAL_M+.6) if matte_used else np.zeros_like(fg)
    d[~fg | stray] = np.inf
    info.setdefault('depth', []).append(dict(predicted_median_m=med, fov_deg=fov,
        fg_range_m=[float(np.percentile(d[sel & np.isfinite(d)],1)), float(np.percentile(d[sel & np.isfinite(d)],99))]))
    # Background is extended outward from the subject edge, not painted white:
    # multifit.depth_axis decodes white as -50 m, and a single silhouette sample
    # landing there zeroes the per-view correlation (multifit.depth_scale).
    return encode_depth(np.clip(extend_background(d), .39, None))


def extend_background(d):
    """Fill non-finite pixels with the depth of the nearest finite pixel."""
    from scipy.ndimage import distance_transform_edt
    bad = ~np.isfinite(d)
    if not bad.any() or bad.all():
        return d
    idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
    return d[tuple(idx)]


def run(job):
    rgb = np.asarray(Image.open(job['image']).convert('RGB'))
    h, w = rgb.shape[:2]
    cells = job.get('cells') or [[0,0,w,h]]
    out = np.zeros_like(rgb)
    info = {'id': job['id'], 'size': [w,h], 'cells': len(cells)}
    torch.cuda.synchronize(); t0 = time.time()
    for x0,y0,x1,y1 in cells:
        out[y0:y1, x0:x1] = run_cell(job['kind'], job['variant'], rgb[y0:y1, x0:x1], info)
    torch.cuda.synchronize(); info['seconds'] = round(time.time()-t0, 3)
    Image.fromarray(out).save(job['out'], compress_level=3)
    Path(job['out']+'.info.json').write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)


if __name__ == '__main__':
    jobs = json.loads(Path(sys.argv[1]).read_text())
    # Warm each model once so per-image timings exclude loading.
    for k in sorted({j['kind'] for j in jobs}):
        t = time.time(); model({'normal':'normal','depth':'depth','mask':'face'}[k])
        print(json.dumps({'loaded': k, 'seconds': round(time.time()-t, 1)}), flush=True)
    for j in jobs:
        run(j)
