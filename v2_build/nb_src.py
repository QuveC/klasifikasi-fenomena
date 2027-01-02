#%% md
# Datavidia 11.0 — Task 2: Klasifikasi Fenomena dari Pasangan Citra Pre/Post (pipeline v2)

**Masalah.** 3.180 pasang citra udara (`pre.jpg`, `post.jpg`) harus dikelompokkan ke 6 kelas
(`Earthquake`, `Fire`, `Hurricane`, `Tsunami`, `Volcano`, `Explosion`). **Tidak ada label sama sekali** → masalah
*unsupervised*. Metrik: Macro F1.

**Kenapa v1 gagal (skor 0,172 ≈ acak).** Citra lomba sengaja dirusak: rona warna acak per citra (pink, ungu, biru),
awan sintetis, scanline, noise, blur, warp perspektif. Fitur bukti v1 berbasis warna absolut (vegetasi hijau,
area gelap, abu-abu) jadi tidak bermakna setelah rona acak, sehingga penamaan klaster nyaris acak.
Selain itu Hungarian memaksa klaster kecil/aneh menjadi kelas tertentu.

**Perubahan utama v2:**
1. **Normalisasi warna per kanal (auto-levels persentil 1–99) pada piksel valid** → rona acak per kanal dihapus, warna
   alami (vegetasi hijau, air gelap, abu kelabu) kembali bisa diukur. + destripe, median denoise, mask border & awan.
2. **Embedding DINOv2-L + DINOv3-L SAT** (pure-vision, tanpa prompt) dari citra yang sudah dinormalisasi;
   peta perubahan dihitung di **ruang token** (token post di-*warp* ke grid pre memakai homografi SIFT) → tidak perlu
   forward pass ketiga.
3. **Fitur konteks-adegan** (vegetasi, kepadatan bangunan, air, lahan gundul) + fitur perubahan, dibobot sesuai
   deskripsi resmi tiap kelas. Konteks adegan jauh lebih stabil terhadap kerusakan citra daripada fitur selisih.
4. **Penamaan klaster dengan Linear Programming berimbang** (bukan Hungarian): setiap kelas mendapat 8–30% data,
   memaksimalkan total skor bukti. Cocok untuk Macro F1 (kelas yang hilang = F1 nol).
5. **Classifier pseudo-label + self-training + kNN smoothing** pada graf kemiripan adegan (sampel dari kejadian yang
   sama cenderung bertetangga) + koreksi bias agar tiap kelas ≥ 5%.

Semua langkah deterministik (`SEED=42`). Mode `infer` memuat artefak `.joblib`/`.pkl` tanpa training ulang.
#%% code[colab]
# ===================== SETUP KHUSUS GOOGLE COLAB =====================
# Runtime -> Change runtime type -> T4 GPU. Lalu Runtime -> Run all.
PLATFORM = 'colab'
MODE = 'train'          # 'train' = latih + prediksi | 'infer' = muat artefak tersimpan, tanpa training ulang
FAST = False            # True = uji cepat 300 pasang (tidak menulis submission.csv)

import os, subprocess, sys, shutil, zipfile
from pathlib import Path
from google.colab import drive
drive.mount('/content/drive')

# Path sesuai struktur Google Drive: Drive Saya / arkavidia / task 2 / {Task-2, task-2-datavidia-11-0.zip}
DRIVE_DIR = Path('/content/drive/MyDrive/arkavidia/task 2')
ZIP_PATH = DRIVE_DIR / 'task-2-datavidia-11-0.zip'
LOCAL_DATA = Path('/content/data')
WORK = DRIVE_DIR / 'work_v2'                  # checkpoint + artefak disimpan di Drive (aman bila sesi putus)
WEIGHTS_DIR = DRIVE_DIR / 'weights'           # opsional: bobot offline (dinov2_vitl14/, dinov3_vitl16_sat/)
WORK.mkdir(parents=True, exist_ok=True)


def _prepare_data() -> Path:
    """Unzip dataset ke disk lokal Colab (jauh lebih cepat daripada membaca 6.360 file dari Drive)."""
    target = LOCAL_DATA / 'Task-2'
    if (target / 'sample_submission.csv').exists() and (target / 'Fenomena').is_dir():
        return target
    if ZIP_PATH.exists():
        LOCAL_DATA.mkdir(parents=True, exist_ok=True)
        local_zip = Path('/content/task2.zip')
        if not local_zip.exists():
            print('menyalin zip dari Drive ...', flush=True)
            shutil.copy(ZIP_PATH, local_zip)
        print('unzip ...', flush=True)
        with zipfile.ZipFile(local_zip) as z:
            z.extractall(LOCAL_DATA)
        local_zip.unlink()
        for p in LOCAL_DATA.rglob('sample_submission.csv'):
            if (p.parent / 'Fenomena').is_dir():
                return p.parent
    if (DRIVE_DIR / 'Task-2' / 'sample_submission.csv').exists():
        print('PERINGATAN: membaca langsung dari folder Drive (lebih lambat).')
        return DRIVE_DIR / 'Task-2'
    raise FileNotFoundError(f'Dataset tidak ditemukan di {ZIP_PATH} maupun {DRIVE_DIR / "Task-2"}')


DATA_ROOT = _prepare_data()
ART = WORK / ('artifacts_fast' if FAST else 'artifacts')     # artefak model (dibaca ulang di mode infer)
CACHE = WORK / ('cache_fast' if FAST else 'cache')           # cache fitur per chunk
OUT_DIR = WORK
ALLOW_DOWNLOAD = True
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'timm>=1.0.20'], check=False)
print('DATA_ROOT =', DATA_ROOT)
#%% code[kaggle]
# ===================== SETUP KHUSUS KAGGLE =====================
# Accelerator: GPU T4 x2 (atau P100). Add Data -> Competition Data. Internet ON (untuk unduh bobot publik)
# atau lampirkan Dataset bobot offline (folder dinov2_vitl14/ dan dinov3_vitl16_sat/).
PLATFORM = 'kaggle'
MODE = 'train'          # 'train' | 'infer' (infer: lampirkan Dataset berisi artifacts/ hasil train)
FAST = False

import os, subprocess, sys, shutil
from pathlib import Path

INPUT_ROOT = Path('/kaggle/input')


def _find(marker: str, root: Path = INPUT_ROOT, max_depth: int = 6):
    base = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        p = Path(dirpath)
        if p.name == 'Fenomena' or len(p.parts) - base >= max_depth:
            dirnames[:] = []
        dirnames.sort()
        if (p / marker).exists():
            return p
    return None


DATA_ROOT = None
for _p in sorted(INPUT_ROOT.rglob('sample_submission.csv')) if INPUT_ROOT.exists() else []:
    if (_p.parent / 'Fenomena').is_dir():
        DATA_ROOT = _p.parent
        break
assert DATA_ROOT is not None, 'Tambahkan Competition Data (folder berisi Fenomena/ + sample_submission.csv).'
WORK = Path('/kaggle/working')
WEIGHTS_DIR = INPUT_ROOT                       # bobot offline dicari otomatis di bawah /kaggle/input
ART = WORK / ('artifacts_fast' if FAST else 'artifacts')
CACHE = Path('/kaggle/tmp_cache_fast' if FAST else '/kaggle/tmp_cache')
OUT_DIR = WORK
if MODE == 'infer':                            # artefak hasil train dilampirkan sebagai Dataset
    _a = _find('fenomena_v2_model.joblib')
    assert _a is not None, 'Mode infer: lampirkan Dataset berisi fenomena_v2_model.joblib'
    ART = _a
try:
    import socket
    socket.create_connection(('huggingface.co', 443), timeout=3).close()
    ALLOW_DOWNLOAD = True
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'timm>=1.0.20'], check=False)
except OSError:
    ALLOW_DOWNLOAD = False
print('DATA_ROOT =', DATA_ROOT, '| internet =', ALLOW_DOWNLOAD)
#%% code[local]
# ===================== SETUP LOKAL (uji pengembangan) =====================
PLATFORM = 'local'
import os, sys
from pathlib import Path
MODE = os.environ.get('FEN_MODE', 'train')
FAST = os.environ.get('FEN_FAST', '0') == '1'
DATA_ROOT = Path(os.environ['FEN_DATA'])
WORK = Path(os.environ['FEN_WORK'])
WORK.mkdir(parents=True, exist_ok=True)
WEIGHTS_DIR = WORK / 'weights'
ART = WORK / ('artifacts_fast' if FAST else 'artifacts')
CACHE = WORK / ('cache_fast' if FAST else 'cache')
OUT_DIR = WORK
ALLOW_DOWNLOAD = True
#%% md
## Impor & konfigurasi
Semua saklar ada di sel ini. Ambang dibekukan (tidak dituning dari leaderboard).
#%% code
import json, time, math, random, warnings, gc, hashlib
from typing import Callable, Optional
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy import ndimage
from scipy.optimize import linprog
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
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
PROC = 512                    # resolusi kerja (piksel) untuk preprocessing, registrasi, fitur
CHUNK = 256                   # ukuran chunk checkpoint
USE_DINOV2 = True
USE_DINOV3 = True             # otomatis dilewati bila bobot tidak tersedia
BATCH_PAIRS = 8
TTA_TRANSPOSE = True          # +1 forward pass per citra (deskriptor global tahan rotasi/flip)
K_LIST = [12, 16, 20, 24, 30] # kandidat jumlah klaster adegan/kejadian
N_SEEDS = 4
CLASS_FRAC = (0.08, 0.30)     # batas porsi tiap kelas di LP penamaan klaster
MIN_CLASS_FRAC = 0.05         # porsi minimum prediksi akhir per kelas
PSEUDO_TOP = 0.6
SELFTRAIN_ROUNDS = 2
SELFTRAIN_THR = 0.85
KNN_K = 10
KNN_ALPHA = 0.5
BLEND_CLF = 0.6
N_CPU = os.cpu_count() or 2
N_GPU = torch.cuda.device_count()
DEVICE = torch.device('cuda' if N_GPU > 0 else 'cpu')
ART.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


seed_everything(SEED)
FENOMENA_DIR = DATA_ROOT / 'Fenomena'
SAMPLE = pd.read_csv(DATA_ROOT / 'sample_submission.csv', dtype={'Id': str})
ALL_IDS = SAMPLE['Id'].tolist()
if FAST:
    _pick = set(np.random.default_rng(SEED).choice(len(ALL_IDS), size=min(FAST_N, len(ALL_IDS)), replace=False).tolist())
    IDS = [i for k, i in enumerate(ALL_IDS) if k in _pick]
else:
    IDS = list(ALL_IDS)
assert all((FENOMENA_DIR / i / 'pre.jpg').exists() and (FENOMENA_DIR / i / 'post.jpg').exists() for i in IDS[:50])
print('python', sys.version.split()[0], '| numpy', np.__version__, '| torch', torch.__version__, '| timm', timm.__version__,
      '| sklearn', sklearn.__version__, '| opencv', cv2.__version__)
log(f'PLATFORM={PLATFORM} MODE={MODE} FAST={FAST} n={len(IDS)} gpus={N_GPU} cpus={N_CPU} ART={ART}')
#%% md
## Utilitas: checkpoint per chunk
Hasil tiap chunk disimpan atomik (`part_XXXX.npz`); bila sesi Colab putus, jalankan ulang dan chunk yang sudah ada dilewati.
#%% code
def config_hash(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:10]


def run_chunked(ids: list, out_dir: Path, fn: Callable, chunk: int = CHUNK, desc: str = '', salt: str = '') -> list:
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
        log(f'{desc} chunk {ci + 1}/{n_chunks} ({rate:.0f}s/chunk, sisa ~{rate * (n_chunks - ci - 1) / 60:.1f} menit)')
    return parts


def load_chunks(parts: list, ids: list) -> dict:
    acc = {}
    for part in parts:
        with np.load(part, allow_pickle=False) as z:
            for k in z.files:
                acc.setdefault(k, []).append(z[k])
    out = {k: np.concatenate(v, axis=0) for k, v in acc.items()}
    assert out['_ids'].tolist() == list(ids), 'urutan Id chunk tidak cocok; hapus folder cache'
    return out


def parallel_map(fn: Callable, items: list) -> list:
    """Process pool (fork) di Linux; thread pool di Windows (OpenCV melepas GIL)."""
    if sys.platform.startswith('linux') and N_CPU > 1:
        with mp.get_context('fork').Pool(N_CPU) as pool:
            return pool.map(fn, items, chunksize=2)
    with ThreadPoolExecutor(max(1, N_CPU)) as ex:
        return list(ex.map(fn, items))
#%% md
## Tahap 1 — Preprocessing, registrasi, fitur piksel (CPU)

Per citra (512 px): (1) **mask border warp** = piksel hampir hitam yang terhubung ke tepi; (2) median 3×3 (noise
salt-and-pepper); (3) **destripe** (residu rata-rata per baris); (4) **auto-levels per kanal** — persentil 1 & 99
dari piksel valid non-awan dipetakan ke 0 & 255 (gain dibatasi ≤ 4×). Ini membatalkan rona warna acak per kanal
sehingga indeks warna (vegetasi, air, abu, gelap) kembali bermakna; (5) **mask awan** (terang, saturasi rendah,
halus, blob besar). Registrasi post→pre: SIFT + ratio test + RANSAC homografi (fallback ORB).
#%% code
TH_BORDER = 12
BORDER_ERODE = 4
DESTRIPE_SIGMA = 4.0
AL_PCT = (1.0, 99.0)          # auto-levels persentil
AL_MAXGAIN = 4.0
CLOUD_V, CLOUD_S, CLOUD_STD, CLOUD_MIN_AREA, CLOUD_DILATE = 0.80, 0.18, 7.0, 1500, 7
DARK_L = 22.0
GRAY_S, GRAY_L = 0.12, (30.0, 80.0)
EXG_T = 0.04
BROWN_H, BROWN_S, BROWN_L = (8, 25), (0.20, 0.70), (25.0, 75.0)
WATER_STD, WATER_L, WATER_MIN_AREA = 5.0, 50.0, 400
COAST_BAND = 30
GRID = 32
SIFT_N = 2000
FEATURE_KEYS = ['dark_pre', 'dark_post', 'veg_pre', 'veg_post', 'vari_pre', 'vari_post', 'gray_pre', 'gray_post',
                'brown_pre', 'brown_post', 'water_pre', 'water_post', 'edge_pre', 'edge_post',
                'lapvar_pre', 'lapvar_post', 'urban_pre', 'urban_post', 'bare_pre', 'bare_post', 'sat_pre', 'sat_post',
                'pixchg_mag', 'coast_change_pix', 'veg_lost_reg', 'dark_new_reg', 'gray_new_reg', 'water_new_reg',
                'brown_new_reg']
META_KEYS = ['reg_ok', 'n_inl', 'inl_ratio', 'valid_pre', 'valid_post', 'cloud_pre', 'cloud_post', 'joint_frac',
             'gray_img_pre', 'gray_img_post'] + [f'h{i}' for i in range(9)]
MAP_KEYS = ['water32', 'urban32', 'veg32']
STAGE1_HASH = config_hash({'v': 'stage1-v2.1', 'keys': FEATURE_KEYS + META_KEYS,
                           'th': [SIFT_N, TH_BORDER, BORDER_ERODE, DESTRIPE_SIGMA, AL_PCT, AL_MAXGAIN, CLOUD_V, CLOUD_S,
                                  CLOUD_STD, CLOUD_MIN_AREA, DARK_L, GRAY_S, GRAY_L, EXG_T, BROWN_H, BROWN_S,
                                  BROWN_L, WATER_STD, WATER_L, WATER_MIN_AREA, COAST_BAND, PROC]})


def load_rgb(path: Path, size: int = PROC) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f'tidak bisa membaca {path}')
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.shape[0] != size or img.shape[1] != size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img


def border_valid(img: np.ndarray) -> np.ndarray:
    dark = cv2.medianBlur(img, 5).max(axis=2) <= TH_BORDER
    lab, n = ndimage.label(dark)
    if n == 0:
        border = np.zeros(dark.shape, bool)
    else:
        edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        border = np.isin(lab, edge[edge > 0])
    valid = (~border).astype(np.uint8)
    return cv2.erode(valid, np.ones((3, 3), np.uint8), iterations=BORDER_ERODE) > 0


def destripe(img: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = img.astype(np.float32)
    v = valid.astype(np.float32)
    cnt = v.sum(1)
    ok = cnt > 10
    if ok.sum() < 10:
        return img
    idx = np.arange(img.shape[0])
    for c in range(3):
        rowmean = (out[..., c] * v).sum(1) / np.maximum(cnt, 1)
        rowmean = np.interp(idx, idx[ok], rowmean[ok])
        smooth = ndimage.gaussian_filter1d(rowmean, sigma=DESTRIPE_SIGMA, mode='nearest')
        out[..., c] -= (rowmean - smooth)[:, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _local_std(gray: np.ndarray, k: int) -> np.ndarray:
    g = gray.astype(np.float32)
    mu = cv2.blur(g, (k, k))
    mu2 = cv2.blur(g * g, (k, k))
    return np.sqrt(np.maximum(mu2 - mu * mu, 0))


def cloud_mask(img: np.ndarray, valid: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    s = hsv[..., 1].astype(np.float32) / 255.0
    v = hsv[..., 2].astype(np.float32) / 255.0
    sd = _local_std(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), 7)
    m = ((v > CLOUD_V) & (s < CLOUD_S) & (sd < CLOUD_STD) & valid).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    lab, n = ndimage.label(m)
    if n:
        sizes = ndimage.sum(m, lab, index=np.arange(1, n + 1))
        m = np.isin(lab, np.nonzero(sizes >= CLOUD_MIN_AREA)[0] + 1).astype(np.uint8)
    m = cv2.dilate(m, np.ones((CLOUD_DILATE, CLOUD_DILATE), np.uint8)) > 0
    return m & valid


def auto_levels(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-channel percentile stretch on `mask` pixels: removes per-channel gain/offset tint."""
    m = mask[::2, ::2]
    if m.sum() < 500:
        return img
    f = img.astype(np.float32)
    sub = f[::2, ::2][m]
    out = np.empty_like(f)
    for c in range(3):
        lo, hi = np.percentile(sub[:, c], AL_PCT)
        rng = max(hi - lo, 255.0 / AL_MAXGAIN)
        out[..., c] = (f[..., c] - lo) * (255.0 / rng)
    return np.clip(out, 0, 255).astype(np.uint8)


def is_grayscale(img: np.ndarray, valid: np.ndarray) -> float:
    f = img.astype(np.float32)[::4, ::4][valid[::4, ::4]]
    if len(f) < 100:
        return 0.0
    return float(np.mean(np.abs(f[:, 0] - f[:, 1]) + np.abs(f[:, 1] - f[:, 2])) < 4.0)


def prep(path: Path) -> dict:
    img = load_rgb(path)
    valid = border_valid(img)
    gray_img = is_grayscale(img, valid)
    img = cv2.medianBlur(img, 3)
    img = destripe(img, valid)
    cloud = cloud_mask(img, valid)
    img = auto_levels(img, valid & ~cloud)
    cloud = cloud | cloud_mask(img, valid)
    img[~valid] = 0
    return {'img': img, 'valid': valid, 'cloud': cloud, 'gray_img': gray_img}


def fill_invalid(img: np.ndarray, m: np.ndarray) -> np.ndarray:
    out = img.copy()
    if m.sum() > 100:
        out[~m] = img[m].mean(0).astype(np.uint8)
    else:
        out[:] = 128
    return out


# ---------------------------------------------------------------- registrasi
def _gray_clahe(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)


def _match(det, norm, g1, m1, g2, m2, ratio=0.75):
    k1, d1 = det.detectAndCompute(g1, m1)
    k2, d2 = det.detectAndCompute(g2, m2)
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        return None, None
    pairs = cv2.BFMatcher(norm).knnMatch(d2, d1, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    if len(good) < 8:
        return None, None
    src = np.float32([k2[g.queryIdx].pt for g in good]).reshape(-1, 1, 2)
    dst = np.float32([k1[g.trainIdx].pt for g in good]).reshape(-1, 1, 2)
    return src, dst


def _h_ok(H: np.ndarray, size: int) -> bool:
    if H is None or not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-8:
        return False
    H = H / H[2, 2]
    det = np.linalg.det(H[:2, :2])
    return 0.25 <= det <= 4.0 and abs(H[2, 0]) < 1.0 / size and abs(H[2, 1]) < 1.0 / size


def register(pre_img, post_img, vpre, vpost) -> tuple:
    """Homografi post -> pre (koordinat piksel PROC). Return (H|None, n_inlier, rasio)."""
    size = pre_img.shape[0]
    g1, g2 = _gray_clahe(pre_img), _gray_clahe(post_img)
    m1, m2 = vpre.astype(np.uint8) * 255, vpost.astype(np.uint8) * 255
    best = (None, 0, 0.0)
    for det, norm in ((cv2.SIFT_create(nfeatures=SIFT_N), cv2.NORM_L2),):
        src, dst = _match(det, norm, g1, m1, g2, m2)
        if src is None:
            continue
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        if H is None or inl is None:
            continue
        n_inl = int(inl.sum())
        ratio = n_inl / max(len(src), 1)
        if n_inl >= 25 and ratio >= 0.2 and _h_ok(H, size):
            return H / H[2, 2], n_inl, ratio
        if n_inl > best[1]:
            best = (None, n_inl, ratio)
    return best


def warp_post(img, valid, H, size=PROC):
    w = cv2.warpPerspective(img, H, (size, size), flags=cv2.INTER_LINEAR, borderValue=0)
    v = cv2.warpPerspective(valid.astype(np.uint8), H, (size, size), flags=cv2.INTER_NEAREST, borderValue=0) > 0
    return w, v


# ---------------------------------------------------------------- fitur piksel
def image_masks(img: np.ndarray) -> dict:
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0] * (100.0 / 255.0)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h = hsv[..., 0].astype(np.float32)
    s = hsv[..., 1].astype(np.float32) / 255.0
    f = img.astype(np.float32) + 1.0
    tot = f.sum(axis=2)
    r, g, b = f[..., 0] / tot, f[..., 1] / tot, f[..., 2] / tot
    exg = 2 * g - r - b
    R, G, B = f[..., 0], f[..., 1], f[..., 2]
    vari = np.clip((G - R) / (G + R - B + 1e-3), -1, 1)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    sd = _local_std(gray, 9)
    veg = exg > EXG_T
    water = (sd < WATER_STD) & (L < WATER_L) & (B >= R) & ~veg
    water = cv2.morphologyEx(water.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    lab_w, n = ndimage.label(water)
    if n:
        sizes = ndimage.sum(water, lab_w, index=np.arange(1, n + 1))
        water = np.isin(lab_w, np.nonzero(sizes >= WATER_MIN_AREA)[0] + 1)
    else:
        water = water > 0
    edges = cv2.Canny(gray, 50, 150) > 0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    edge_d = cv2.blur(edges.astype(np.float32), (15, 15))
    bare = (~veg) & (~water) & (edge_d < 0.06) & (s < 0.35)
    return {'L': L, 'lab': lab, 'vari': vari, 'veg': veg, 'water': water, 'edges': edges, 'sat': s,
            'dark': L < DARK_L, 'bare': bare,
            'gray': (s < GRAY_S) & (L > GRAY_L[0]) & (L < GRAY_L[1]),
            'brown': (h >= BROWN_H[0]) & (h <= BROWN_H[1]) & (s >= BROWN_S[0]) & (s <= BROWN_S[1]) &
                     (L > BROWN_L[0]) & (L < BROWN_L[1]),
            'lap': cv2.Laplacian(gray, cv2.CV_32F),
            'gmag': np.sqrt(gx * gx + gy * gy), 'gang': np.mod(np.arctan2(gy, gx), np.pi / 2)}


def block_mean(x, m, grid=GRID):
    H, W = x.shape
    bh, bw = H // grid, W // grid
    xs = (x * m).astype(np.float32)[:bh * grid, :bw * grid].reshape(grid, bh, grid, bw).sum((1, 3))
    ms = m.astype(np.float32)[:bh * grid, :bw * grid].reshape(grid, bh, grid, bw).sum((1, 3))
    out = xs / np.maximum(ms, 1)
    out[ms < 0.5 * bh * bw] = np.nan
    return out


def urban_map(mk, m, grid=GRID):
    """Kepadatan bangunan per blok: densitas tepi × keteraturan orientasi (struktur buatan ortogonal)."""
    edge_d = block_mean(mk['edges'].astype(np.float32), m, grid)
    nb = 8
    bins = np.minimum((mk['gang'] / (np.pi / 2) * nb).astype(np.int32), nb - 1)
    hist = np.stack([block_mean(mk['gmag'] * (bins == i), m, grid) for i in range(nb)], 0)
    peak = np.nanmax(hist, 0) / (np.nanmean(hist, 0) + 1e-6)
    peak_n = np.clip((peak - 1.0) / 2.0, 0, 1)
    veg_b = block_mean(mk['veg'].astype(np.float32), m, grid)
    return edge_d * peak_n * (1 - np.nan_to_num(veg_b, nan=0.0))


def _frac(mask, m):
    n = m.sum()
    return float((mask & m).sum() / n) if n >= 100 else np.nan


def _mean(x, m):
    return float(x[m].mean()) if m.sum() >= 100 else np.nan


def _nanmean_map(u):
    return float(np.nanmean(u)) if np.isfinite(u).any() else np.nan


def pixel_features(pre, post, H) -> tuple:
    """Fitur distribusi (masing-masing citra pada mask sendiri) + fitur perubahan teregistrasi."""
    vp = pre['valid'] & ~pre['cloud']
    vq = post['valid'] & ~post['cloud']
    a, b = image_masks(pre['img']), image_masks(post['img'])
    f = {}
    for key in ('dark', 'veg', 'gray', 'brown', 'water', 'edges', 'bare'):
        name = 'edge' if key == 'edges' else key
        f[f'{name}_pre'] = _frac(a[key], vp)
        f[f'{name}_post'] = _frac(b[key], vq)
    f['vari_pre'], f['vari_post'] = _mean(a['vari'], vp), _mean(b['vari'], vq)
    f['sat_pre'], f['sat_post'] = _mean(a['sat'], vp), _mean(b['sat'], vq)
    f['lapvar_pre'] = float(np.log1p(a['lap'][vp].var())) if vp.sum() >= 100 else np.nan
    f['lapvar_post'] = float(np.log1p(b['lap'][vq].var())) if vq.sum() >= 100 else np.nan
    urb_a, urb_b = urban_map(a, vp), urban_map(b, vq)
    f['urban_pre'], f['urban_post'] = _nanmean_map(urb_a), _nanmean_map(urb_b)
    maps = {'water32': block_mean(a['water'].astype(np.float32), vp), 'urban32': urb_a,
            'veg32': block_mean(a['veg'].astype(np.float32), vp)}
    for k in ('pixchg_mag', 'coast_change_pix', 'veg_lost_reg', 'dark_new_reg', 'gray_new_reg', 'water_new_reg',
              'brown_new_reg'):
        f[k] = np.nan
    joint = None
    if H is not None:
        pw, vqw = warp_post(post['img'], vq, H)
        joint = vp & vqw
        if joint.mean() >= 0.05:
            bw = image_masks(pw)
            n = joint.sum()
            la = cv2.GaussianBlur(a['lab'], (0, 0), 2.0)
            lb = cv2.GaussianBlur(bw['lab'], (0, 0), 2.0)
            chg = np.sqrt(((la - lb) ** 2).sum(axis=2))
            f['pixchg_mag'] = float(np.median(chg[joint]))
            f['veg_lost_reg'] = float((a['veg'] & ~bw['veg'] & joint).sum() / n)
            f['dark_new_reg'] = float((~a['dark'] & bw['dark'] & joint).sum() / n)
            f['gray_new_reg'] = float((~a['gray'] & bw['gray'] & joint).sum() / n)
            f['water_new_reg'] = float((~a['water'] & bw['water'] & joint).sum() / n)
            f['brown_new_reg'] = float((~a['brown'] & bw['brown'] & joint).sum() / n)
            water = a['water'] & joint
            if water.sum() >= 0.01 * n:
                dist = ndimage.distance_transform_edt(~a['water'])
                band = (dist > 0) & (dist <= COAST_BAND) & joint
                far = (dist > COAST_BAND) & joint
                if band.sum() >= 100 and far.sum() >= 100:
                    f['coast_change_pix'] = float(chg[band].mean() / (chg[far].mean() + 1e-3))
        else:
            joint = None
    maps = {k: v.astype(np.float16) for k, v in maps.items()}
    return f, maps, joint


def _nan_result():
    row = {k: np.nan for k in FEATURE_KEYS + META_KEYS}
    row['reg_ok'] = 0.0
    return row, {k: np.full((GRID, GRID), np.nan, np.float16) for k in MAP_KEYS}


def process_pair(id_: str) -> tuple:
    try:
        pre = prep(FENOMENA_DIR / id_ / 'pre.jpg')
        post = prep(FENOMENA_DIR / id_ / 'post.jpg')
        vp = pre['valid'] & ~pre['cloud']
        vq = post['valid'] & ~post['cloud']
        H, n_inl, ratio = register(pre['img'], post['img'], vp, vq)
        f, maps, joint = pixel_features(pre, post, H)
        registered = joint is not None
        Hs = H if registered else np.full((3, 3), np.nan)
        row = dict(f)
        row.update({'reg_ok': float(registered), 'n_inl': float(n_inl), 'inl_ratio': float(ratio),
                    'valid_pre': float(pre['valid'].mean()), 'valid_post': float(post['valid'].mean()),
                    'cloud_pre': float(pre['cloud'].mean()), 'cloud_post': float(post['cloud'].mean()),
                    'joint_frac': float(joint.mean()) if registered else np.nan,
                    'gray_img_pre': pre['gray_img'], 'gray_img_post': post['gray_img']})
        row.update({f'h{i}': float(v) for i, v in enumerate(np.asarray(Hs).ravel())})
        return row, maps
    except Exception as e:  # noqa: BLE001 — pasangan rusak diberi NaN (diimputasi), run tetap jalan
        print(f'stage1 error {id_}: {type(e).__name__}: {e}', flush=True)
        return _nan_result()


def _stage1_chunk(sub: list) -> dict:
    res = parallel_map(process_pair, sub)
    out = {k: np.array([r[k] for r, _ in res], dtype=np.float32) for k in FEATURE_KEYS + META_KEYS}
    for k in MAP_KEYS:
        out['map_' + k] = np.stack([m[k] for _, m in res]).astype(np.float16)
    return out


def run_stage1(ids: list) -> tuple:
    pq = CACHE / f'stage1_{STAGE1_HASH}.pkl'
    mz = CACHE / f'stage1_maps_{STAGE1_HASH}.npz'
    if pq.exists() and mz.exists():
        df = pd.read_pickle(pq)
        if df['Id'].tolist() == list(ids):
            with np.load(mz) as z:
                maps = {k: z[k] for k in MAP_KEYS}
            log(f'stage1: cache dimuat ({len(df)} baris)')
            return df, maps
    parts = run_chunked(ids, CACHE / 'stage1', _stage1_chunk, desc='stage1', salt=STAGE1_HASH)
    z = load_chunks(parts, ids)
    df = pd.DataFrame({k: z[k] for k in FEATURE_KEYS + META_KEYS})
    df.insert(0, 'Id', list(ids))
    maps = {k: z['map_' + k] for k in MAP_KEYS}
    df.to_pickle(pq)
    np.savez_compressed(mz, **maps)
    log(f'stage1 selesai: registrasi OK {100 * df["reg_ok"].mean():.1f}%, citra grayscale pre/post '
        f'{100 * df["gray_img_pre"].mean():.1f}%/{100 * df["gray_img_post"].mean():.1f}%')
    return df, maps
#%% md
## Tahap 2 — Embedding pure-vision (GPU)

| Kunci | Model timm | Sumber | Lisensi | Input |
|---|---|---|---|---|
| `dinov2` | `vit_large_patch14_reg4_dinov2.lvd142m` | https://huggingface.co/timm/vit_large_patch14_reg4_dinov2.lvd142m (asal facebookresearch/dinov2) | Apache-2.0 | 448 px, mean/std ImageNet |
| `dinov3sat` | `vit_large_patch16_dinov3.sat493m` | https://huggingface.co/timm/vit_large_patch16_dinov3.sat493m (asal facebookresearch/dinov3; SSL tanpa label pada 493 jt tile satelit) | DINOv3 License | 512 px, mean (0,430, 0,411, 0,296) std (0,213, 0,156, 0,143) |

Hanya encoder gambar, tanpa teks/prompt, tanpa fine-tuning. Input = citra yang sudah dinormalisasi (tahap 1), area
border/awan diisi warna rata-rata. Disimpan per pasangan: CLS & rata-rata token (pre, post), **peta perubahan token**
(1 − kosinus token pre vs token post yang di-*warp* ke grid pre dengan homografi tahap 1 via `grid_sample`), dan
rata-rata token berbobot perubahan (penampakan area yang berubah sebelum/sesudah).
#%% code
BACKBONES = {
    'dinov2': dict(timm_id='vit_large_patch14_reg4_dinov2.lvd142m', marker='dinov2_vitl14', size=448,
                   mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    'dinov3sat': dict(timm_id='vit_large_patch16_dinov3.sat493m', marker='dinov3_vitl16_sat', size=512,
                      mean=(0.430, 0.411, 0.296), std=(0.213, 0.156, 0.143)),
}
STAGE2_HASH = config_hash({'v': 'stage2-v2.3', 's1': STAGE1_HASH, 'bb': BACKBONES, 'tta': TTA_TRANSPOSE})


def find_weights(marker: str) -> Optional[Path]:
    root = Path(WEIGHTS_DIR)
    if not root.exists():
        return None
    for p in [root / marker] + sorted(root.glob(f'**/{marker}')):
        if (p / 'model.safetensors').exists() or (p / 'pytorch_model.bin').exists():
            return p
    return None


def load_backbone(name: str):
    spec = BACKBONES[name]
    local = find_weights(spec['marker'])
    try:
        if local is not None:
            f = local / 'model.safetensors' if (local / 'model.safetensors').exists() else local / 'pytorch_model.bin'
            m = timm.create_model(spec['timm_id'], pretrained=True, num_classes=0, img_size=spec['size'],
                                  pretrained_cfg_overlay=dict(file=str(f)))
            src = f'offline {local}'
        elif ALLOW_DOWNLOAD:
            m = timm.create_model(spec['timm_id'], pretrained=True, num_classes=0, img_size=spec['size'])
            src = f'https://huggingface.co/timm/{spec["timm_id"]}'
        else:
            return None, 'tidak ada internet & tidak ada bobot offline'
    except Exception as e:  # noqa: BLE001
        return None, f'gagal: {type(e).__name__}: {e}'
    m = m.eval().to(DEVICE)
    if DEVICE.type == 'cuda':
        m = m.half()
    return m, src


def export_weights(names: list, dst_root: Path) -> None:
    """Simpan salinan bobot publik untuk jalur offline (opsional)."""
    from huggingface_hub import snapshot_download
    for n in names:
        spec = BACKBONES[n]
        snapshot_download(repo_id=f'timm/{spec["timm_id"]}', local_dir=str(dst_root / spec['marker']),
                          allow_patterns=['config.json', 'model.safetensors', 'LICENSE*', 'README.md'])


class PairDS(Dataset):
    def __init__(self, ids: list, Hs: np.ndarray):
        self.ids, self.Hs = ids, Hs

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        id_ = self.ids[i]
        out = {}
        for w in ('pre', 'post'):
            try:
                p = prep(FENOMENA_DIR / id_ / f'{w}.jpg')
                m = p['valid'] & ~p['cloud']
                img = fill_invalid(p['img'], m)
            except Exception:  # noqa: BLE001
                img = np.full((PROC, PROC, 3), 128, np.uint8)
                m = np.zeros((PROC, PROC), bool)
            out[w] = torch.from_numpy(img).permute(2, 0, 1).contiguous()
            out[f'v_{w}'] = torch.from_numpy(m.astype(np.float32))[None]
        H = self.Hs[i]
        out['reg'] = torch.tensor(bool(np.all(np.isfinite(H))))
        out['H'] = torch.from_numpy(np.nan_to_num(H, nan=0.0).astype(np.float64))
        return out


def _pre_grid(H: torch.Tensor, reg: torch.Tensor, g: int) -> torch.Tensor:
    """Grid sampling (B,g,g,2): pusat token pre -> koordinat post (H memetakan post->pre)."""
    B = H.shape[0]
    c = (torch.arange(g, dtype=torch.float64) + 0.5) * PROC / g
    yy, xx = torch.meshgrid(c, c, indexing='ij')
    pts = torch.stack([xx.ravel(), yy.ravel(), torch.ones(g * g, dtype=torch.float64)], 0)
    grids = torch.zeros(B, g, g, 2, dtype=torch.float32)
    for b in range(B):
        if not bool(reg[b]):
            continue
        q = torch.linalg.inv(H[b]) @ pts
        q = q[:2] / q[2:3]
        grids[b] = (q / (PROC / 2) - 1).T.reshape(g, g, 2).float()
    return grids


TOKREG_MIN_INL, TOKREG_MIN_RATIO, TOKREG_SIM = 24, 0.30, 0.45


def token_register(pre_t: torch.Tensor, post_t: torch.Tensor, vpre: torch.Tensor, vpost: torch.Tensor,
                   g: int) -> Optional[np.ndarray]:
    """Registrasi cadangan: mutual nearest neighbour token DINO (pre vs post) + RANSAC homografi.
    pre_t/post_t: (g,g,D) ter-normalisasi; return H post->pre (piksel PROC) atau None."""
    a = pre_t.reshape(g * g, -1)
    b = post_t.reshape(g * g, -1)
    sim = a @ b.T
    sim[~vpre.reshape(-1)] = -2.0
    sim[:, ~vpost.reshape(-1)] = -2.0
    best_ab, ia = sim.max(1)
    ib = sim.argmax(0)
    ar = torch.arange(g * g, device=sim.device)
    keep = (ib[ia] == ar) & (best_ab > TOKREG_SIM)
    if int(keep.sum()) < TOKREG_MIN_INL:
        return None
    src_i = ia[keep].cpu().numpy()
    dst_i = ar[keep].cpu().numpy()
    cell = PROC / g
    pts = lambda idx: np.stack([(idx % g + 0.5) * cell, (idx // g + 0.5) * cell], 1).astype(np.float32)
    H, inl = cv2.findHomography(pts(src_i).reshape(-1, 1, 2), pts(dst_i).reshape(-1, 1, 2), cv2.RANSAC,
                                1.5 * cell, maxIters=2000, confidence=0.995)
    if H is None or inl is None:
        return None
    n_inl = int(inl.sum())
    if n_inl < TOKREG_MIN_INL or n_inl / len(src_i) < TOKREG_MIN_RATIO or not _h_ok(H, PROC):
        return None
    return H / H[2, 2]


@torch.no_grad()
def embed_batch(model, spec: dict, batch: dict) -> dict:
    size = spec['size']
    mean = torch.tensor(spec['mean'], device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor(spec['std'], device=DEVICE).view(1, 3, 1, 1)
    x = torch.cat([batch['pre'], batch['post']], 0).to(DEVICE).float() / 255.0
    x = F.interpolate(x, size=(size, size), mode='bilinear', antialias=True, align_corners=False)
    x = (x - mean) / std
    if DEVICE.type == 'cuda':
        x = x.half()
    tok = model.forward_features(x).float()
    npre = getattr(model, 'num_prefix_tokens', 1)
    cls = tok[:, 0]
    pt = tok[:, npre:]
    if TTA_TRANSPOSE:   # view kedua (transpose = rotasi 90° + flip): deskriptor global tahan orientasi
        tok_t = model.forward_features(x.transpose(-1, -2).contiguous()).float()
        cls_t = tok_t[:, 0]
        mean_t = tok_t[:, npre:]
    g = int(round(pt.shape[1] ** 0.5))
    B = batch['pre'].shape[0]
    pt = F.normalize(pt, dim=-1).view(2 * B, g, g, -1)
    v = torch.cat([batch['v_pre'], batch['v_post']], 0).to(DEVICE)
    vt = F.interpolate(v, size=(g, g), mode='area')[:, 0] > 0.5            # (2B,g,g)
    pre_t, post_t = pt[:B], pt[B:]
    vpre, vpost = vt[:B], vt[B:]

    def masked_mean(t, m):
        w = m.float().unsqueeze(-1)
        s = (t * w).sum((1, 2))
        n = w.sum((1, 2))
        return torch.where(n > 0, s / n.clamp(min=1), t.mean((1, 2)))

    mean_pre, mean_post = masked_mean(pre_t, vpre), masked_mean(post_t, vpost)
    if TTA_TRANSPOSE:
        gt = F.normalize(mean_t, dim=-1).view(2 * B, g, g, -1).transpose(1, 2)    # kembali ke orientasi asli
        mean_pre = 0.5 * (mean_pre + masked_mean(gt[:B], vpre))
        mean_post = 0.5 * (mean_post + masked_mean(gt[B:], vpost))
        cls = 0.5 * (cls + cls_t)
    Hb, regb = batch['H'].clone(), batch['reg'].clone()
    reg_src = regb.float().clone()                                         # 1 = SIFT, 2 = token DINO, 0 = gagal
    for b in range(B):
        if not bool(regb[b]):
            Ht = token_register(pre_t[b], post_t[b], vpre[b], vpost[b], g)
            if Ht is not None:
                Hb[b] = torch.from_numpy(Ht)
                regb[b] = True
                reg_src[b] = 2.0
    batch = dict(batch, H=Hb, reg=regb)
    grid = _pre_grid(batch['H'], batch['reg'], g).to(DEVICE)
    post_w = F.grid_sample(post_t.permute(0, 3, 1, 2), grid, mode='bilinear', padding_mode='zeros',
                           align_corners=False).permute(0, 2, 3, 1)
    vpost_w = F.grid_sample(vpost.float()[:, None], grid, mode='nearest', padding_mode='zeros',
                            align_corners=False)[:, 0] > 0.5
    cos = (pre_t * F.normalize(post_w, dim=-1)).sum(-1)
    joint = vpre & vpost_w & batch['reg'].to(DEVICE).view(B, 1, 1)
    cmap = torch.where(joint, 1.0 - cos, torch.full_like(cos, float('nan')))
    med = torch.nanmedian(cmap.view(B, -1), dim=1).values
    w = torch.nan_to_num(torch.clamp(cmap - med.view(B, 1, 1), min=0), nan=0.0)
    ws = w.sum((1, 2))
    has = ws > 1e-4
    chg_pre = torch.where(has[:, None], (pre_t * w.unsqueeze(-1)).sum((1, 2)) / ws.clamp(min=1e-4)[:, None], mean_pre)
    chg_post = torch.where(has[:, None], (post_w * w.unsqueeze(-1)).sum((1, 2)) / ws.clamp(min=1e-4)[:, None],
                           mean_post)
    if g != GRID:
        c = torch.nan_to_num(cmap, nan=-1.0)[:, None]
        cmap = F.interpolate(c, size=(GRID, GRID), mode='nearest')[:, 0]
        cmap = torch.where(cmap < 0, torch.full_like(cmap, float('nan')), cmap)
    out = {'cls_pre': cls[:B], 'cls_post': cls[B:], 'mean_pre': mean_pre, 'mean_post': mean_post,
           'chg_pre': chg_pre, 'chg_post': chg_post, 'cmap': cmap, 'reg_src': reg_src}
    return {k: v.cpu().numpy().astype(np.float16) for k, v in out.items()}


def run_stage2(ids: list, df1: pd.DataFrame) -> dict:
    names = []
    if USE_DINOV2:
        names.append('dinov2')
    if USE_DINOV3:
        names.append('dinov3sat')
    Hs = df1[[f'h{i}' for i in range(9)]].to_numpy(np.float64).reshape(-1, 3, 3)
    id2row = {i: r for r, i in enumerate(df1['Id'])}
    emb = {}
    for name in names:
        spec = BACKBONES[name]
        cdir = CACHE / f'stage2_{name}'
        n_chunks = (len(ids) + CHUNK - 1) // CHUNK
        cache_ok = ((cdir / '_digest.txt').exists()
                    and (cdir / '_digest.txt').read_text().strip() == f'{config_hash(ids)}-{CHUNK}-{STAGE2_HASH}'
                    and all((cdir / f'part_{ci:04d}.npz').exists() for ci in range(n_chunks)))
        model, src = (None, 'cache') if cache_ok else load_backbone(name)
        if model is None and not cache_ok:
            if name == 'dinov2':
                raise RuntimeError(f'dinov2 wajib tersedia: {src}')
            log(f'PERINGATAN: {name} dilewati ({src})')
            continue
        log(f'stage2 {name}: sumber bobot = {src}')

        def fn(sub, model=model, spec=spec):
            ds = PairDS(sub, Hs[[id2row[i] for i in sub]])
            nw = N_CPU if sys.platform.startswith('linux') else 0
            dl = DataLoader(ds, batch_size=BATCH_PAIRS, shuffle=False, num_workers=nw)
            acc = {}
            for batch in dl:
                for k, v in embed_batch(model, spec, batch).items():
                    acc.setdefault(k, []).append(v)
            return {k: np.concatenate(v) for k, v in acc.items()}

        parts = run_chunked(ids, cdir, fn, desc=f'stage2 {name}', salt=STAGE2_HASH)
        z = load_chunks(parts, ids)
        emb[name] = {k: v for k, v in z.items() if k != '_ids'}
        rs = emb[name]['reg_src'].astype(np.float32)
        log(f'stage2 {name}: registrasi SIFT {100 * np.mean(rs == 1):.1f}% + token DINO {100 * np.mean(rs == 2):.1f}% '
            f'(gagal {100 * np.mean(rs == 0):.1f}%)')
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return emb
#%% md
## Tahap 3 — Fitur bukti (evidence) per pasangan

Fitur mentah diskalakan robust (median/IQR seluruh data, statistik disimpan untuk `infer`). Dua kelompok:
* **Konteks adegan** (stabil walau citra dirusak): `veg_ctx` vegetasi, `urban_ctx` kepadatan bangunan, `water_ctx` air,
  `bare_ctx` lahan gundul/batuan, `sat_ctx` saturasi warna (material vulkanik akromatik), serta tampilan citra post
  (`burn_post` area gelap/hangus, `mud_post` lumpur/sedimen, `ash_post` abu kelabu).
* Catatan EDA: banyak pasangan pre/post **tidak sejajar** (diputar/di-flip/potongan berbeda dari kejadian yang sama),
  registrasi SIFT hanya berhasil ±7–11%, ditambah registrasi token DINO. Karena itu bobot terbesar pada konteks adegan
  dan tampilan post; fitur perubahan teregistrasi bernilai 0 (netral) bila registrasi gagal.
* **Perubahan** (post vs pre): `dark_gain`, `veg_loss`, `gray_gain`, `brown_gain`, `water_gain`, `smooth_gain`,
  `struct_change` (perubahan token di area bangunan), `chg_mag`, `chg_spread` (sebaran), `chg_radial` (memusat),
  `coast_change` (perubahan dekat air).
#%% code
EV_COMPOSITE = {
    'veg_ctx': ['veg_pre', 'vari_pre'],
    'urban_ctx': ['urban_pre', 'urban_post', 'edge_pre_c'],
    'water_ctx': ['water_pre', 'water_post'],
    'sat_ctx': ['sat_pre', 'sat_post'],
    'burn_post': ['dark_post'],
    'mud_post': ['brown_post'],
    'ash_post': ['gray_post'],
    'bare_ctx': ['bare_pre', 'bare_post'],
    'dark_gain': ['dark_gain_a', 'dark_new_reg'],
    'veg_loss': ['veg_loss_a', 'veg_loss_b', 'veg_lost_reg'],
    'gray_gain': ['gray_gain_a', 'gray_new_reg'],
    'brown_gain': ['brown_gain_a', 'brown_new_reg'],
    'water_gain': ['water_gain_a', 'water_new_reg'],
    'smooth_gain': ['smooth_gain_a', 'smooth_gain_b'],
    'coast_change': ['coast_change_a', 'coast_change_b'],
    'struct_change': ['struct_change'],
    'chg_mag': ['chg_mag', 'pixchg_mag', 'emb_shift'],
    'chg_spread': ['chg_spread'],
    'chg_radial': ['chg_radial'],
}


def spatial_stats(cmap: np.ndarray) -> dict:
    c = np.asarray(cmap, dtype=np.float32)
    ok = np.isfinite(c)
    if ok.sum() < 16:
        return {'chg_mag': np.nan, 'chg_spread': np.nan, 'chg_radial': np.nan}
    v = c[ok]
    mag = float(np.median(v))
    w = np.where(ok, np.clip(c - np.percentile(v, 20), 0, None), 0.0)
    tot = w.sum()
    if tot <= 1e-6:
        return {'chg_mag': mag, 'chg_spread': 1.0, 'chg_radial': 0.0}
    p = w[ok] / tot
    spread = float(-(p * np.log(p + 1e-12)).sum() / np.log(ok.sum()))
    sm = ndimage.gaussian_filter(w, 1.5)
    py, px = np.unravel_index(np.argmax(sm), sm.shape)
    yy, xx = np.indices(c.shape)
    r = np.hypot(yy - py, xx - px)
    diag = float(np.hypot(*c.shape))
    near = (r <= 0.25 * diag) & ok
    conc = w[near].sum() / tot - near.sum() / ok.sum()
    nb = 8
    rb = np.minimum((r / (0.5 * diag) * nb).astype(int), nb - 1)
    prof = np.array([vv.mean() if vv.size else np.nan for vv in (c[ok & (rb == i)] for i in range(nb))])
    good = np.isfinite(prof)
    slope = 0.0
    if good.sum() >= 3:
        slope = float(np.polyfit(np.nonzero(good)[0], prof[good] / (np.nanmean(prof) + 1e-6), 1)[0])
    m2 = (w * r ** 2).sum() / tot
    mom = 1.0 - m2 / ((r[ok] ** 2).mean() + 1e-6)
    radial = float(np.mean([np.clip(conc, -1, 1), np.clip(-slope * nb, -1, 1), np.clip(mom, -1, 1)]))
    return {'chg_mag': mag, 'chg_spread': spread, 'chg_radial': radial}


def _coast_change_tok(cmap, water):
    c = np.asarray(cmap, np.float32)
    w = np.nan_to_num(np.asarray(water, np.float32)) > 0.3
    if w.sum() < 4 or not np.isfinite(c).any():
        return np.nan
    dist = ndimage.distance_transform_edt(~w)
    band = (dist > 0) & (dist <= 2) & np.isfinite(c)
    far = (dist > 2) & np.isfinite(c)
    if band.sum() < 4 or far.sum() < 4:
        return np.nan
    return float(c[band].mean() / (c[far].mean() + 1e-3))


def _struct_change_tok(cmap, urban):
    c = np.asarray(cmap, np.float32)
    u = np.nan_to_num(np.asarray(urban, np.float32))
    ok = np.isfinite(c)
    if ok.sum() < 16 or u[ok].sum() < 0.5:
        return np.nan
    return float((c[ok] * u[ok]).sum() / u[ok].sum())


def mean_cmap(emb: dict) -> np.ndarray:
    maps = [emb[b]['cmap'].astype(np.float32) for b in emb]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.nanmean(np.stack(maps), axis=0)


def build_evidence(df1: pd.DataFrame, maps1: dict, emb: dict) -> pd.DataFrame:
    cm = mean_cmap(emb)
    rows = []
    for i in range(len(df1)):
        r = df1.iloc[i]
        st = spatial_stats(cm[i])
        rows.append({
            'veg_pre': r.veg_pre, 'vari_pre': r.vari_pre, 'urban_pre': r.urban_pre, 'edge_pre_c': r.edge_pre,
            'water_pre': r.water_pre, 'bare_pre': r.bare_pre, 'bare_post': r.bare_post,
            'sat_pre': r.sat_pre, 'sat_post': r.sat_post, 'dark_post': r.dark_post, 'brown_post': r.brown_post,
            'gray_post': r.gray_post, 'water_post': r.water_post, 'urban_post': r.urban_post,
            'dark_gain_a': r.dark_post - r.dark_pre, 'dark_new_reg': r.dark_new_reg,
            'veg_loss_a': r.veg_pre - r.veg_post, 'veg_loss_b': r.vari_pre - r.vari_post,
            'veg_lost_reg': r.veg_lost_reg,
            'gray_gain_a': r.gray_post - r.gray_pre, 'gray_new_reg': r.gray_new_reg,
            'brown_gain_a': r.brown_post - r.brown_pre, 'brown_new_reg': r.brown_new_reg,
            'water_gain_a': r.water_post - r.water_pre, 'water_new_reg': r.water_new_reg,
            'smooth_gain_a': r.edge_pre - r.edge_post, 'smooth_gain_b': r.lapvar_pre - r.lapvar_post,
            'coast_change_a': r.coast_change_pix, 'coast_change_b': _coast_change_tok(cm[i], maps1['water32'][i]),
            'struct_change': _struct_change_tok(cm[i], maps1['urban32'][i]),
            'pixchg_mag': r.pixchg_mag, **st,
        })
    ev = pd.DataFrame(rows, index=df1['Id'].values)
    shift = []
    for b in emb:
        a = emb[b]['mean_pre'].astype(np.float32)
        c = emb[b]['mean_post'].astype(np.float32)
        a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-6
        c /= np.linalg.norm(c, axis=1, keepdims=True) + 1e-6
        shift.append(1.0 - (a * c).sum(1))
    ev['emb_shift'] = np.mean(shift, axis=0)
    return ev


def robust_scale(ev_raw: pd.DataFrame, stats: Optional[dict] = None) -> tuple:
    fit = stats is None
    stats = {} if fit else stats
    out = pd.DataFrame(index=ev_raw.index)
    for c in ev_raw.columns:
        x = ev_raw[c].astype(np.float64)
        if fit:
            fin = np.isfinite(x)
            med = float(np.nanmedian(x)) if fin.any() else 0.0
            q75, q25 = np.nanpercentile(x, [75, 25]) if fin.any() else (1.0, 0.0)
            sd = float(np.nanstd(x)) if fin.any() else 1.0
            iqr = float(q75 - q25)
            stats[c] = {'median': med, 'scale': iqr if iqr > 1e-6 else (sd if sd > 1e-6 else 1.0)}
        s = stats[c]
        out[c] = ((x - s['median']) / s['scale']).fillna(0.0).clip(-4, 4)
    for name, parts in EV_COMPOSITE.items():
        out[name] = out[parts].mean(axis=1)
    return out, stats
#%% md
## Tahap 4 — Klaster adegan/kejadian & penamaan klaster (model skor bukti + LP berimbang)

**Klaster**: PCA-whiten embedding adegan (pre+post, kedua backbone) → KMeans; K dipilih dari stabilitas antar-seed
(ARI), tanpa label.

**Skor kelas** = kombinasi linear fitur bukti dengan bobot tetap yang diturunkan dari **deskripsi resmi kelas**
(dikutip di kode). Bobot ditulis sekali, tidak dituning dari leaderboard maupun dengan melihat klaster.
Skor klaster = median skor anggota → z-score antar-klaster per kelas.

**Penugasan**: *Linear Programming* (`scipy.optimize.linprog`, HiGHS) memaksimalkan Σ ukuran×skor dengan batasan
setiap kelas menerima 8–30% sampel → tidak ada kelas yang hilang dan tidak ada kelas yang menelan setengah data.
#%% code
# Bobot beku. Kutipan = deskripsi kelas resmi panitia.
CLASS_TERMS = {
    # "Guncangan akibat pelepasan energi di kerak bumi; sering meninggalkan pola kerusakan yang membentang luas"
    #  -> kerusakan struktur pada kawasan terbangun, tersebar luas, bukan kebakaran/genangan
    'Earthquake': [('urban_ctx', 1.0), ('struct_change', 0.5), ('chg_spread', 0.25), ('veg_ctx', -0.5),
                   ('water_ctx', -0.5), ('burn_post', -0.25)],
    # "Kebakaran pada vegetasi, lahan, atau bangunan; meninggalkan area terbakar yang gelap dan gersang"
    'Fire': [('dark_gain', 1.0), ('veg_loss', 1.0), ('burn_post', 0.5), ('veg_ctx', 0.5), ('water_ctx', -0.5),
             ('urban_ctx', -0.25)],
    # "Badai tropis berputar dengan angin kencang; merontokkan vegetasi dan merusak struktur secara tersebar"
    'Hurricane': [('veg_ctx', 0.5), ('veg_loss', 0.5), ('chg_spread', 0.5), ('struct_change', 0.25),
                  ('urban_ctx', 0.25), ('burn_post', -0.5), ('bare_ctx', -0.5)],
    # "Gelombang laut besar yang menggenangi daratan; mengubah garis pantai dan menyeret material"
    'Tsunami': [('water_ctx', 1.0), ('coast_change', 0.5), ('water_gain', 0.5), ('brown_gain', 0.5),
                ('mud_post', 0.5)],
    # "Aktivitas letusan gunung api; material vulkanik menutupi permukiman dan lahan sekitar"
    #  -> material vulkanik (abu/lava) akromatik, gundul, menutupi tekstur
    'Volcano': [('bare_ctx', 1.0), ('ash_post', 0.5), ('gray_gain', 0.5), ('smooth_gain', 0.5), ('sat_ctx', -0.5),
                ('veg_ctx', -0.5), ('urban_ctx', -0.5)],
    # "Ledakan besar yang merusak area di sekitar titik kejadian secara radiatif"
    'Explosion': [('urban_ctx', 1.0), ('chg_radial', 0.5), ('struct_change', 0.5), ('chg_spread', -0.5),
                  ('veg_ctx', -0.5)],
}
assert list(CLASS_TERMS) == CLASSES


def class_scores(ev: pd.DataFrame) -> np.ndarray:
    S = np.zeros((len(ev), len(CLASSES)))
    for j, cls in enumerate(CLASSES):
        terms = CLASS_TERMS[cls]
        S[:, j] = sum(w * ev[f].to_numpy() for f, w in terms) / sum(abs(w) for _, w in terms)
    return S


def _l2(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)


def scene_matrix(emb: dict) -> np.ndarray:
    blocks = []
    for b in emb:
        parts = [_l2(emb[b][k]) for k in ('mean_pre', 'mean_post', 'cls_pre', 'cls_post')]
        blocks.append(np.concatenate(parts, axis=1) / 2.0)
    return np.concatenate(blocks, axis=1) / np.sqrt(len(blocks))


def fit_pca(X: np.ndarray, n: int = 96) -> tuple:
    pca = PCA(n_components=min(n, X.shape[0] - 1, X.shape[1]), whiten=True, random_state=SEED).fit(X)
    return pca, pca_transform(pca, X)


def pca_transform(pca: PCA, X: np.ndarray) -> np.ndarray:
    return _l2(pca.transform(X))


def choose_k(Z: np.ndarray, k_list: list, n_seeds: int) -> tuple:
    rows = []
    for k in [k for k in k_list if k < len(Z) // 5]:
        labs = [KMeans(k, n_init=3, random_state=SEED + s).fit_predict(Z) for s in range(n_seeds)]
        aris = [adjusted_rand_score(labs[a], labs[b]) for a in range(n_seeds) for b in range(a + 1, n_seeds)]
        rows.append({'k': k, 'ari_mean': float(np.mean(aris)), 'ari_min': float(np.min(aris))})
        log(f'  K={k}: ARI {rows[-1]["ari_mean"]:.3f}')
    tab = pd.DataFrame(rows)
    best = tab['ari_mean'].max()
    k = int(tab.loc[tab['ari_mean'] >= best - 0.02, 'k'].max())   # mendekati terbaik -> K lebih besar (lebih murni)
    return k, tab


def membership_conf(km: KMeans, Z: np.ndarray) -> np.ndarray:
    d = np.sort(km.transform(Z), axis=1)
    margin = 1.0 - d[:, 0] / (d[:, 1] + 1e-9)
    lab = km.predict(Z)
    conf = np.zeros(len(Z))
    for c in np.unique(lab):
        idx = np.nonzero(lab == c)[0]
        conf[idx] = pd.Series(margin[idx]).rank(pct=True).to_numpy()
    return conf


def assign_clusters_lp(S: np.ndarray, labels: np.ndarray, frac=CLASS_FRAC) -> tuple:
    """Cluster -> class via LP: max sum_c n_c * sum_k x_ck * Z_ck, s.t. sum_k x_ck = 1, lo*N <= sum_c n_c x_ck <= hi*N."""
    k_cl = int(labels.max()) + 1
    C = len(CLASSES)
    sizes = np.bincount(labels, minlength=k_cl).astype(float)
    N = sizes.sum()
    Sc = np.stack([np.median(S[labels == c], axis=0) if sizes[c] else np.zeros(C) for c in range(k_cl)])
    Zc = (Sc - Sc.mean(0)) / (Sc.std(0) + 1e-9)
    cost = -(sizes[:, None] * Zc).ravel()
    A_eq = np.zeros((k_cl, k_cl * C))
    for c in range(k_cl):
        A_eq[c, c * C:(c + 1) * C] = 1
    A_ub, b_ub = [], []
    for j in range(C):
        row = np.zeros(k_cl * C)
        row[j::C] = sizes
        A_ub.append(row)
        b_ub.append(frac[1] * N)
        A_ub.append(-row)
        b_ub.append(-frac[0] * N)
    res = linprog(cost, A_ub=np.array(A_ub), b_ub=np.array(b_ub), A_eq=A_eq, b_eq=np.ones(k_cl),
                  bounds=(0, 1), method='highs')
    if res.status != 0:
        log(f'LP gagal ({res.message}); fallback argmax')
        X = np.eye(C)[Zc.argmax(1)]
    else:
        X = res.x.reshape(k_cl, C)
    cc = X.argmax(1)
    # jamin setiap kelas punya >= 1 klaster (Macro F1)
    for j in range(C):
        if not (cc == j).any():
            cand = [c for c in np.argsort(-Zc[:, j]) if np.sum(cc == cc[c]) > 1]
            if cand:
                cc[cand[0]] = j
    tab = pd.DataFrame(Zc, columns=[f'z_{c}' for c in CLASSES]).round(2)
    tab.insert(0, 'size', sizes.astype(int))
    tab.insert(1, 'class', [CLASSES[c] for c in cc])
    tab.insert(2, 'lp_share', X.max(1).round(2))
    return cc, X, tab
#%% md
## Tahap 5 — Classifier pseudo-label, self-training, kNN smoothing, koreksi bias

* Pseudo-label = kelas klaster untuk 60% anggota paling yakin per klaster (label keluaran model, bukan manusia).
* Classifier = rata-rata probabilitas `LogisticRegression` + `HistGradientBoostingClassifier` (bobot kelas seimbang)
  pada PCA embedding (adegan + perubahan + selisih post−pre) + fitur bukti. 2 putaran self-training.
* Probabilitas akhir = blend classifier & prior klaster, lalu **kNN smoothing** di ruang adegan (k=10), lalu bias per
  kelas agar setiap kelas ≥ 5% prediksi. Semua parameter disimpan untuk mode `infer`.
#%% code
class EnsembleClf:
    def __init__(self, seed: int = SEED):
        self.seed = seed

    def fit(self, X, y):
        counts = np.bincount(y, minlength=len(CLASSES)).astype(float)
        sw = len(y) / (len(np.unique(y)) * counts[y])
        self.lr = LogisticRegression(C=0.3, max_iter=3000).fit(X, y, sample_weight=sw)
        self.hgb = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_depth=4, min_samples_leaf=30,
                                                  l2_regularization=1.0, random_state=self.seed).fit(X, y, sample_weight=sw)
        return self

    def predict_proba(self, X):
        P = np.zeros((len(X), len(CLASSES)))
        for m in (self.lr, self.hgb):
            P[:, m.classes_] += m.predict_proba(X) / 2.0
        return P


def emb_matrix(emb: dict) -> np.ndarray:
    blocks = []
    for b in emb:
        e = {k: _l2(emb[b][k]) for k in ('mean_pre', 'mean_post', 'cls_pre', 'cls_post', 'chg_pre', 'chg_post')}
        blocks += list(e.values())
        blocks.append(_l2(e['mean_post'] - e['mean_pre']))
        blocks.append(_l2(e['chg_post'] - e['chg_pre'] + 1e-6))
    return np.concatenate(blocks, axis=1)


def clf_features(emb: dict, ev: pd.DataFrame, pca: Optional[PCA] = None) -> tuple:
    E = emb_matrix(emb)
    if pca is None:
        pca = PCA(n_components=min(64, E.shape[0] - 1), whiten=True, random_state=SEED).fit(E)
    X = np.concatenate([pca.transform(E), ev.to_numpy(np.float64)], axis=1).astype(np.float32)
    return X, pca


def self_train(X, y, mask):
    clf = EnsembleClf().fit(X[mask], y[mask])
    for r in range(SELFTRAIN_ROUNDS):
        P = clf.predict_proba(X)
        add = (~mask) & (P.max(1) >= SELFTRAIN_THR)
        y2 = y.copy()
        y2[add] = P[add].argmax(1)
        m2 = mask | add
        log(f'self-train putaran {r + 1}: +{int(add.sum())} pseudo-label (total {int(m2.sum())})')
        clf = EnsembleClf().fit(X[m2], y2[m2])
    return clf, clf.predict_proba(X)


def cluster_prior(labels, cluster_class, X_lp=None):
    prior = np.full((len(labels), len(CLASSES)), 0.03)
    prior[np.arange(len(labels)), cluster_class[labels]] = 0.85
    return prior / prior.sum(1, keepdims=True)


def knn_smooth(P: np.ndarray, Z: np.ndarray, Zref: Optional[np.ndarray] = None, Pref: Optional[np.ndarray] = None,
               k: int = KNN_K, alpha: float = KNN_ALPHA) -> np.ndarray:
    """P_s = (1-a) P + a * mean_{kNN} P (kemiripan kosinus di ruang adegan)."""
    Zref = Z if Zref is None else Zref
    Pref = P if Pref is None else Pref
    out = np.empty_like(P)
    for s in range(0, len(Z), 1024):
        sim = Z[s:s + 1024] @ Zref.T
        if Zref is Z:
            idx = np.arange(s, min(s + 1024, len(Z)))
            sim[np.arange(len(idx)), idx] = -np.inf
        nb = np.argpartition(-sim, k, axis=1)[:, :k]
        out[s:s + 1024] = Pref[nb].mean(1)
    return (1 - alpha) * P + alpha * out


def balance_bias(logp, min_frac, step=0.05, iters=600):
    b = np.zeros(logp.shape[1])
    n = len(logp)
    for _ in range(iters):
        share = np.bincount((logp + b).argmax(1), minlength=logp.shape[1]) / n
        low = share < min_frac
        if not low.any():
            break
        b[low] += step
    return b


def make_submission(ids, pred) -> pd.DataFrame:
    lab = pd.Series([CLASSES[i] for i in pred], index=ids)
    sub = pd.DataFrame({'Id': SAMPLE['Id'].values})
    sub['Phenomenon'] = lab.reindex(sub['Id']).values
    return sub


def validate_submission(sub, sample):
    assert list(sub.columns) == ['Id', 'Phenomenon']
    assert len(sub) == len(sample) and sub['Id'].is_unique
    assert sub['Id'].tolist() == sample['Id'].tolist()
    assert sub['Phenomenon'].notna().all() and set(sub['Phenomenon']) <= set(CLASSES)
#%% md
## Orkestrasi `train` / `infer`
`train`: semua tahap + simpan artefak ke `ART/fenomena_v2_model.joblib` (PCA, KMeans, nama klaster, statistik
skala, classifier, bias, referensi kNN). `infer`: hitung ulang fitur dari citra, **muat** artefak, prediksi — tanpa fitting.
#%% code
MODEL_FILE = 'fenomena_v2_model.joblib'


def run_train() -> dict:
    df1, maps1 = run_stage1(IDS)
    emb = run_stage2(IDS, df1)
    backbones = list(emb)
    log(f'backbone dipakai: {backbones}')
    # Cegah deadlock OpenMP/BLAS (fork pool tahap 1 + torch) di Kaggle/Colab: sisa pipeline kecil, 1 thread cukup.
    threadpool_limits(limits=1)
    torch.set_num_threads(1)
    ev_raw = build_evidence(df1, maps1, emb)
    log('bukti selesai')
    ev, scale_stats = robust_scale(ev_raw)
    S = class_scores(ev)

    pca, Z = fit_pca(scene_matrix(emb))
    log('PCA selesai; pilih K ...')
    k, ktab = choose_k(Z, K_LIST, N_SEEDS)
    print(ktab.round(3).to_string(index=False))
    km = KMeans(k, n_init=10, random_state=SEED).fit(Z)
    labels, conf = km.labels_.copy(), membership_conf(km, Z)
    log('KMeans final selesai; LP penamaan ...')
    cluster_class, X_lp, ctab = assign_clusters_lp(S, labels)
    log(f'K={k}; tabel klaster -> kelas:')
    print(ctab.to_string())

    Xc, pca_c = clf_features(emb, ev)
    log('fitur classifier siap')
    y = cluster_class[labels].astype(int)
    mask = conf >= 1.0 - PSEUDO_TOP
    log(f'pseudo-label: {int(mask.sum())}/{len(mask)}')
    clf, P_clf = self_train(Xc, y, mask)
    P0 = BLEND_CLF * P_clf + (1 - BLEND_CLF) * cluster_prior(labels, cluster_class)
    P = knn_smooth(P0, Z)
    bias = balance_bias(np.log(P + 1e-6), MIN_CLASS_FRAC)
    pred = (np.log(P + 1e-6) + bias).argmax(1)

    model = {'version': 'v2', 'classes': CLASSES, 'backbones': backbones, 'pca': pca, 'kmeans': km,
             'cluster_class': cluster_class, 'scale_stats': scale_stats, 'ev_columns': list(ev.columns),
             'pca_clf': pca_c, 'clf': clf, 'bias': bias, 'Z_ref': Z.astype(np.float32), 'P_ref': P0.astype(np.float32),
             'class_terms': CLASS_TERMS, 'config': {'K': k, 'BLEND_CLF': BLEND_CLF, 'KNN_K': KNN_K,
                                                    'KNN_ALPHA': KNN_ALPHA, 'SEED': SEED, 'STAGE1_HASH': STAGE1_HASH},
             'versions': {'torch': torch.__version__, 'timm': timm.__version__, 'sklearn': sklearn.__version__}}
    joblib.dump(model, ART / MODEL_FILE)
    np.savez(ART / 'train_outputs.npz', ids=np.array(IDS), P=P, S=S, labels=labels, pred=pred)
    log(f'artefak disimpan: {ART / MODEL_FILE}')
    return {'df1': df1, 'emb': emb, 'ev': ev, 'S': S, 'labels': labels, 'cluster_class': cluster_class, 'P': P,
            'pred': pred, 'ctab': ctab, 'ktab': ktab}


def run_infer() -> dict:
    model = joblib.load(ART / MODEL_FILE)
    assert model['classes'] == CLASSES
    global USE_DINOV3
    USE_DINOV3 = 'dinov3sat' in model['backbones']
    df1, maps1 = run_stage1(IDS)
    emb = run_stage2(IDS, df1)
    assert list(emb) == model['backbones'], f'backbone {list(emb)} != saat train {model["backbones"]}'
    threadpool_limits(limits=1)
    torch.set_num_threads(1)
    ev, _ = robust_scale(build_evidence(df1, maps1, emb), model['scale_stats'])
    ev = ev[model['ev_columns']]
    S = class_scores(ev)
    Z = pca_transform(model['pca'], scene_matrix(emb))
    labels = model['kmeans'].predict(Z)
    cluster_class = np.asarray(model['cluster_class'])
    Xc, _ = clf_features(emb, ev, model['pca_clf'])
    P_clf = model['clf'].predict_proba(Xc)
    P0 = BLEND_CLF * P_clf + (1 - BLEND_CLF) * cluster_prior(labels, cluster_class)
    P = knn_smooth(P0, Z, model['Z_ref'], model['P_ref'])
    pred = (np.log(P + 1e-6) + model['bias']).argmax(1)
    return {'df1': df1, 'emb': emb, 'ev': ev, 'S': S, 'labels': labels, 'cluster_class': cluster_class, 'P': P,
            'pred': pred, 'ctab': None, 'ktab': None}


RES = run_train() if MODE == 'train' else run_infer()
#%% md
### Tulis submission & ringkasan
#%% code
pred = RES['pred']
if FAST:
    pd.DataFrame({'Id': IDS, 'Phenomenon': [CLASSES[i] for i in pred]}).to_csv(OUT_DIR / 'fast_preds.csv', index=False)
    log('FAST: fast_preds.csv ditulis (bukan submission)')
else:
    sub = make_submission(IDS, pred)
    validate_submission(sub, SAMPLE)
    sub.to_csv(OUT_DIR / 'submission.csv', index=False)
    if PLATFORM == 'kaggle':
        sub.to_csv(ART / 'submission.csv', index=False)
    log(f'submission.csv ditulis ke {OUT_DIR}: {len(sub)} baris')
dist = pd.Series(np.bincount(pred, minlength=len(CLASSES)), index=CLASSES)
print(pd.DataFrame({'jumlah': dist, 'persen': (100 * dist / len(pred)).round(1)}).to_string())
srt = np.sort(RES['P'], axis=1)
print(f'keyakinan median p_max={np.median(srt[:, -1]):.3f}; margin top-2 < 0.1: {100 * np.mean(srt[:, -1] - srt[:, -2] < 0.1):.1f}%')
Sdf = pd.DataFrame(RES['S'], columns=CLASSES)
Sdf['pred'] = [CLASSES[i] for i in pred]
print('\nSkor bukti rata-rata per kelas prediksi:')
print(Sdf.groupby('pred').mean().reindex(CLASSES).round(2).to_string())
log(f'total waktu {(time.time() - T_START) / 60:.1f} menit')
#%% md
## Dokumentasi untuk panitia

### Bobot pretrained (publik, hanya encoder gambar, tanpa fine-tune)
| Bobot | Sumber | Versi | Lisensi | Modifikasi |
|---|---|---|---|---|
| DINOv2 ViT-L/14 + 4 register | https://huggingface.co/timm/vit_large_patch14_reg4_dinov2.lvd142m | `vit_large_patch14_reg4_dinov2.lvd142m` (timm ≥ 1.0.20) | Apache-2.0 | Tanpa training; kepala klasifikasi tidak dipakai (`num_classes=0`); positional embedding diinterpolasi timm ke 448 px |
| DINOv3 ViT-L/16 SAT-493M | https://huggingface.co/timm/vit_large_patch16_dinov3.sat493m | `vit_large_patch16_dinov3.sat493m` (timm ≥ 1.0.20) | DINOv3 License | Tanpa training; input 512 px; bila gagal dimuat pipeline jalan dengan DINOv2 saja |

Pretraining DINOv2/DINOv3 adalah *self-supervised* tanpa label. Tidak ada encoder teks / prompt.

### Artefak model (untuk inferensi tanpa training ulang)
`fenomena_v2_model.joblib` berisi: PCA adegan, KMeans, pemetaan klaster→kelas, statistik skala fitur bukti,
PCA classifier, `EnsembleClf` (LogReg + HistGradientBoosting), bias kelas, referensi kNN. Jalankan dengan `MODE='infer'`.

### Cara menjalankan
* **Colab**: Runtime → T4 GPU → Run all. Dataset dibaca dari `Drive Saya/arkavidia/task 2/task-2-datavidia-11-0.zip`
  (diekstrak ke `/content/data`). Checkpoint & artefak di `Drive Saya/arkavidia/task 2/work_v2/`. Bila sesi putus,
  Run all lagi — chunk yang sudah selesai dilewati. Estimasi ±45–70 menit (T4).
* **Kaggle**: GPU T4 x2, Competition Data, Internet ON. `MODE='infer'`: lampirkan Dataset berisi `artifacts/`.

### Sumber eksternal
Oquab et al. 2023 (DINOv2); Darcet et al. 2023 (registers); Siméoni et al. 2025 (DINOv3); Lowe 2004 (SIFT);
Fischler & Bolles 1981 (RANSAC); Woebbecke et al. 1995 (ExG); Gitelson et al. 2002 (VARI); HiGHS LP (scipy);
library PyTorch, timm, OpenCV, scikit-learn, SciPy, NumPy, pandas, joblib.

## Checklist kepatuhan aturan
| Larangan | Bukti |
|---|---|
| Label manual / hardcoding | Tidak ada daftar Id→label. Nama klaster dari skor bukti beku (`CLASS_TERMS`) + LP. Label akhir dari classifier. |
| Memakai berkas selain citra / menebak dari leaderboard | Fitur hanya dari piksel. `Id` hanya kunci gabung. Tidak ada probing leaderboard. |
| LLM / AutoML / AI generatif | Tidak dipakai. Model: KMeans, PCA, LP, LogisticRegression, HistGradientBoosting (dikonfigurasi manual). |
| Model berbasis prompt (SAM, CLIP, dll.), VLM | Tidak dipakai. Hanya encoder gambar DINOv2/DINOv3. |
| Data eksternal berlabel | Tidak ada. Bobot DINO hasil self-supervised. |
| Seed | `SEED=42` untuk numpy/torch/random/sklearn; cudnn deterministik. |
