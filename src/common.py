from pathlib import Path
import json, random, os, platform
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
CFG=json.loads((ROOT/'configs/project.json').read_text())
def path(p):
    p=Path(p); return p if p.is_absolute() else ROOT/p
def seed_all(seed=None):
    seed=CFG['seed'] if seed is None else int(seed)
    random.seed(seed); np.random.seed(seed); os.environ['PYTHONHASHSEED']=str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    except Exception: pass
    return seed
def log_env():
    out=path('results/logs/environment.txt'); out.parent.mkdir(parents=True,exist_ok=True)
    lines=[f'seed={CFG["seed"]}',f'python={platform.python_version()}',f'platform={platform.platform()}']
    try:
        import torch
        lines += [f'torch={torch.__version__}',f'cuda={torch.cuda.is_available()}']
        if torch.cuda.is_available(): lines.append(f'gpu={torch.cuda.get_device_name(0)}')
    except Exception as e: lines.append(f'torch_error={e}')
    out.write_text('\n'.join(lines)+'\n'); print('\n'.join(lines))
