"""E1 (docs/10_E1설계_사전고정.md §2): train SF-MLP with exactly the train_j.py procedure.

train_j.py is imported, not modified: the variant 'sf_mlp' is registered in jcommon.VARIANTS (architecture
'sf_mlp', real Δt, no augmentation) and train_j's model constructor is replaced by models_e1.build_model_e1, which
builds SF-MLP and delegates every other name to models_j. Data, windows (the last frame of every training window),
optimiser, schedule, epochs, checkpoint selection and output layout are those of train_j.main().

Usage: python train_e1.py --variant sf_mlp --seed <s> [--threads 1]
"""
from __future__ import annotations

import jcommon as jc
import train_j
from models_e1 import build_model_e1

jc.VARIANTS.setdefault('sf_mlp', ('sf_mlp', 'real', False, False))
train_j.build_model = build_model_e1

if __name__ == '__main__':
    train_j.main()
