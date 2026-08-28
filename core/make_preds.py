import os
import torch
import argparse
import numpy as np

# === 终极黑魔法：强行把 torch.load 的 weights_only 默认设为 False ===
_original_load = torch.load
def _patched_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)
torch.load = _patched_load
# ====================================================================

import chemprop

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
base_path = os.path.join(PROJECT_ROOT, "ckpts", "chemprop_DPER0_cv5_new_6")

for i in range(5):
    folder = f"{base_path}/fold_{i}"
    print(f"🚀 正在让模型做卷子：Fold {i} ...")
    
    # 这里加上了当时训练用的特征生成器和关闭缩放的设定！
    arguments = [
        '--test_path', f'{folder}/test_full.csv',
        '--preds_path', f'{folder}/test_preds.csv',
        '--checkpoint_dir', folder,
        '--features_generator', 'rdkit_2d_normalized',
        '--no_features_scaling'
    ]
    
    args = chemprop.args.PredictArgs().parse_args(arguments)
    chemprop.train.make_predictions(args=args)

print("✅ 所有折叠的预测数据 (test_preds.csv) 生成完毕！可以去画图了！")
