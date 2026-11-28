"""Shared paths and helpers for the journal extension experiments (read-only use of the thesis pipeline)."""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

# Self-contained project (/ssd1/choi/drone, copied 2026-11-19 from /ssd1/choi/master_paper; that copy is now an archive):
#   <PROJ>/experiments = this experiment workspace, <PROJ>/inputs = read-only copies of the thesis pipeline inputs
PROJ = Path(__file__).resolve().parents[2]
ROOT = PROJ / 'inputs'
V2 = ROOT / 'v2'
sys.path.insert(0, str(V2 / 'src'))

J = PROJ / 'experiments'
ART = J / 'artifacts'
FEAT_DIR = ART / 'features'
# J_OUT redirects every *output* directory (checkpoints, evaluations, X-experiment results) for smoke tests;
# inputs (feature caches) always come from artifacts/features.
OUT = Path(os.environ['J_OUT']) if os.environ.get('J_OUT') else ART
CKPT_DIR = OUT / 'checkpoints'
EVAL_DIR = OUT / 'eval'
XFEAT_DIR = FEAT_DIR if OUT == ART else OUT / 'features'   # second-round derived features (AdaBN, X5 encoders)
XFEAT_DIR.mkdir(parents=True, exist_ok=True)
for _p in (ART, CKPT_DIR, FEAT_DIR, EVAL_DIR):
    _p.mkdir(parents=True, exist_ok=True)

LABELS_CSV = ROOT / 'dataset/labels.csv'
IMAGE_DIR = ROOT / 'dataset/images'
CLEAN_CACHE = V2 / 'artifacts/features/mobilenetv2_pool1x2_fp16.pt'
SPLIT = V2 / 'artifacts/manifests/split_seed42.json'
CONFIG = V2 / 'configs/experiment.json'
REAL_ROOT = ROOT / 'real_experiment'
ORIG_CKPT = V2 / 'artifacts/checkpoints/server_multiseed_v1_{m}_seed{s}/best.pt'
REAL_CACHE = FEAT_DIR / 'real128_mobilenetv2_pool1x2_fp16.pt'
AUG_CACHE = FEAT_DIR / 'train_aug8_mobilenetv2_pool1x2_fp16.pt'

TIMESTAMP_FORMAT = '%Y%m%d_%H%M%S_%f'
NEW_SEEDS = list(range(100, 110))
X_SEEDS = list(range(100, 130))          # X1/X2: 30 seeds (100-109 reused from the first round)
X4_SEEDS = list(range(110, 115))         # X4: fresh seeds
ORIG_SEEDS = [42, 43, 44, 45]
BASE_MODELS = ['single_frame', 'lstm', 'lstm_dt', 'cfc']


def stable_seed(*parts: object) -> int:
    payload = '|'.join(str(p) for p in parts).encode('utf-8')
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big')


# variant name -> (architecture, dt_mode, temporal_aug, appearance_aug)
VARIANTS = {
    'sf': ('single_frame', 'real', False, False),
    'lstm': ('lstm', 'real', False, False),
    'lstm_dt': ('lstm_dt', 'real', False, False),
    'cfc': ('cfc', 'real', False, False),
    'lstm_dtc': ('lstm_dt', 'const', False, False),
    'cfc_dtc': ('cfc', 'const', False, False),
    'lstm+TA': ('lstm', 'real', True, False),
    'lstm_dt+TA': ('lstm_dt', 'real', True, False),
    'cfc+TA': ('cfc', 'real', True, False),
    'sf+AA': ('single_frame', 'real', False, True),
    'lstm+AA': ('lstm', 'real', False, True),
    'lstm_dt+AA': ('lstm_dt', 'real', False, True),
    'cfc+AA': ('cfc', 'real', False, True),
    'lstm+AA+TA': ('lstm', 'real', True, True),
    'lstm_dt+AA+TA': ('lstm_dt', 'real', True, True),
    'cfc+AA+TA': ('cfc', 'real', True, True),
    # X2 (second pre-registered round, 03_추가실험설계_사전고정.md)
    'cfc_pure': ('cfc_pure', 'real', False, False),
    'ltc': ('ltc', 'real', False, False),
    'lstm_decay': ('lstm_decay', 'real', False, False),
    # F1 (follow-up round, 03_추가실험설계_사전고정.md §9): constant-Δt training of the X2 leaky cells
    'cfc_pure_dtc': ('cfc_pure', 'const', False, False),
    'ltc_dtc': ('ltc', 'const', False, False),
}
X1_VARIANTS = ['sf', 'lstm', 'lstm_dt', 'cfc', 'lstm_dtc', 'cfc_dtc']
X2_VARIANTS = ['cfc_pure', 'ltc', 'lstm_decay']
F1_VARIANTS = ['cfc_pure_dtc', 'ltc_dtc']


def variant_dirname(variant: str, seed: int) -> str:
    return variant.replace('+', '_') + f'_seed{seed}'


def real_frame_paths(seqs) -> list[str]:
    """Image path of every decision frame of the real sequences, in cache order (as extract_encoders.py)."""
    import json
    out = []
    for s in seqs:
        att = REAL_ROOT / s['trial'] / s['attempt']
        tr = [json.loads(line) for line in open(att / 'trace.jsonl') if line.strip()]
        tr = [r for r in tr if r.get('encounter_index', 1) == 1 and r.get('frame_file') and r.get('raw_capture_stamp_sec')]
        assert len(tr) == len(s['opps']), s['trial']
        out += [str(att / 'frames' / r['frame_file']) for r in tr]
    return out
