#%% md
## Impor, konfigurasi, utilitas checkpoint
Semua saklar ada di sel ini. Semua sumber acak memakai `SEED`.
#%% code
import json, time, math, random, warnings, gc, hashlib
from typing import Callable, Optional
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage
from scipy.optimize import linprog
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
import sklearn
import joblib
import timm
from threadpoolctl import threadpool_limits

warnings.filterwarnings('ignore', category=RuntimeWarning)
warnings.filterwarnings('ignore', category=UserWarning)
cv2.setNumThreads(1)
T_START = time.time()


def log(msg: str) -> None:
    print(f'[{time.time() - T_START:7.1f}s] {msg}', flush=True)


SEED = 42
FAST_N = 300
CLASSES = ['Earthquake', 'Fire', 'Hurricane', 'Tsunami', 'Volcano', 'Explosion']
CHUNK = 256
BATCH_PAIRS = 4               # 4 pasangan x 11 view = 44 citra per forward
N_CPU = os.cpu_count() or 2
N_GPU = torch.cuda.device_count()
DEVICE = torch.device('cuda' if N_GPU > 0 else 'cpu')


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


seed_everything(SEED)
ART.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)
FENOMENA_DIR = DATA_ROOT / 'Fenomena'
SAMPLE = pd.read_csv(DATA_ROOT / 'sample_submission.csv', dtype={'Id': str})
ALL_IDS = SAMPLE['Id'].tolist()
assert len(ALL_IDS) == len(set(ALL_IDS)), 'Id duplikat di sample_submission.csv'
if FAST:
    _pick = set(np.random.default_rng(SEED).choice(len(ALL_IDS), size=min(FAST_N, len(ALL_IDS)), replace=False).tolist())
    IDS = [i for k, i in enumerate(ALL_IDS) if k in _pick]
else:
    IDS = list(ALL_IDS)
_missing = [i for i in IDS if not ((FENOMENA_DIR / i / 'pre.jpg').exists() and (FENOMENA_DIR / i / 'post.jpg').exists())]
assert not _missing, f'{len(_missing)} pasangan tanpa pre/post, contoh {_missing[:3]}'
print(f'python {sys.version.split()[0]} | numpy {np.__version__} | torch {torch.__version__} | timm {timm.__version__} | sklearn {sklearn.__version__}')
log(f'MODE={MODE} FAST={FAST} n={len(IDS)} GPU={N_GPU} CPU={N_CPU}')


def config_hash(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:10]


def run_chunked(ids: list, out_dir: Path, fn: Callable, chunk: int = CHUNK, desc: str = '', salt: str = '') -> list:
    """Hasil tiap chunk disimpan ke .npz; bila sesi putus, chunk yang sudah selesai tidak diulang."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = f'{config_hash(ids)}-{chunk}-{salt}'
    dfile = out_dir / '_digest.txt'
    if not dfile.exists() or dfile.read_text().strip() != digest:
        for old in out_dir.glob('part_*.npz'):
            old.unlink()
        dfile.write_text(digest)
    n_chunks = (len(ids) + chunk - 1) // chunk
    parts, t0, done = [], time.time(), 0
    for ci in range(n_chunks):
        part = out_dir / f'part_{ci:04d}.npz'
        parts.append(part)
        if part.exists():
            continue
        sub = ids[ci * chunk:(ci + 1) * chunk]
        res = fn(sub)
        tmp = out_dir / f'part_{ci:04d}.tmp.npz'
        np.savez(tmp, _ids=np.array(sub), **res)
        os.replace(tmp, part)
        done += 1
        rate = (time.time() - t0) / done
        log(f'{desc} chunk {ci + 1}/{n_chunks} ({rate:.0f} s/chunk, sisa ±{rate * (n_chunks - ci - 1) / 60:.1f} menit)')
    return parts


def load_chunks(parts: list, ids: list) -> dict:
    acc = {}
    for part in parts:
        with np.load(part, allow_pickle=False) as z:
            for k in z.files:
                acc.setdefault(k, []).append(z[k])
    out = {k: np.concatenate(v, axis=0) for k, v in acc.items()}
    assert out['_ids'].tolist() == list(ids), 'urutan Id chunk tidak cocok'
    return out
