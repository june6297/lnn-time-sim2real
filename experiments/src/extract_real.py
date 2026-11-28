"""Extract MobileNetV2 features for every recorded decision frame of the 128 accepted real flights.

Same selection as real/analysis/real_replay_128/real_replay.py: per cell the first valid attempt,
encounter 1, rows with a saved frame and a raw capture stamp (scheduled-drop frames included).
"""
import glob
import json
import os
import sys

import torch
from PIL import Image

import jcommon as jc
from feature_cache import FrozenMobileNetV2, image_transform

dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else 'cuda:0')
enc = FrozenMobileNetV2(pool_width=2, pretrained=True).to(dev).eval()
tf = image_transform(224)
seqs = []
for t in sorted(glob.glob(str(jc.REAL_ROOT / 'real_*'))):
    sc, sch, flown_seed, flown = os.path.basename(t).replace('real_G1_', '').split('__')
    att = next(a for a in sorted(glob.glob(t + '/attempt_*'))
               if os.path.exists(a + '/result.json') and json.load(open(a + '/result.json'))['valid'])
    res = json.load(open(att + '/result.json'))
    rows = [json.loads(line) for line in open(att + '/trace.jsonl') if line.strip()]
    rows = [r for r in rows if r.get('encounter_index', 1) == 1]
    opps, stamps, imgs, logged = [], [], [], {}
    for r in rows:
        if r.get('status') == 'delivered':
            logged[r['opportunity_index']] = r.get('prediction')
        if r.get('frame_file') and r.get('raw_capture_stamp_sec'):
            opps.append(int(r['opportunity_index']))
            stamps.append(float(r['raw_capture_stamp_sec']))
            imgs.append(tf(Image.open(os.path.join(att, 'frames', r['frame_file'])).convert('RGB')))
    with torch.inference_mode(), torch.autocast('cuda'):
        feats = enc(torch.stack(imgs).to(dev)).float().cpu()
    meta = json.load(open(att + '/metadata.json')) if os.path.exists(att + '/metadata.json') else {}
    seqs.append(dict(trial=os.path.basename(t), attempt=os.path.basename(att), scene=sc, flown_sched=sch,
                     flown_seed=int(flown_seed.replace('seed', '')), flown_model=flown,
                     label=0 if sc == 'L' else 1, opps=opps, stamps=stamps,
                     features=feats.to(torch.float16), logged=logged,
                     success=bool(res.get('success')), date=os.path.basename(glob.glob(att + '/offboard_*.csv')[0])[9:17]
                     if glob.glob(att + '/offboard_*.csv') else None))
    print(len(seqs), seqs[-1]['trial'], len(opps), file=sys.stderr)
torch.save(dict(schema=1, sequences=seqs), jc.REAL_CACHE)
print('sequences', len(seqs), 'frames', sum(len(s['opps']) for s in seqs))
