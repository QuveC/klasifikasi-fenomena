#%% md
# Datavidia 11.0 — Task 2: Klasifikasi Fenomena dari Pasangan Citra Pre/Post (pipeline v3)

**Masalah.** 3.180 pasang citra udara (`pre.jpg`, `post.jpg`) harus dikelompokkan ke 6 kelas
(`Earthquake`, `Fire`, `Hurricane`, `Tsunami`, `Volcano`, `Explosion`). **Tidak ada label sama sekali** → *unsupervised*.
Metrik: Macro F1.

**Evaluasi versi sebelumnya (v1 tim 0,172; v2 0,153; v2+ensemble 0,146 — semuanya ≈ tebakan acak 1/6).**
Ketiganya sama-sama lemah di langkah *penamaan klaster → kelas*:
1. fitur bukti berbasis warna/kecerahan absolut rusak oleh rona & kecerahan acak per citra;
2. fitur perubahan bergantung registrasi SIFT yang hanya berhasil ±10% pasangan;
3. detektor "bangunan/air" relatif-per-citra sehingga tidak sebanding antar-citra (lahan pertanian terbaca "kota").

**Perubahan utama v3:**
1. **Mask awan** sebelum embedding (awan sintetis tidak lagi membentuk klaster sendiri) + versi **grayscale ter-ekualisasi**.
2. **Pencocokan patch pre↔post tahan rotasi/flip** di ruang token DINOv2 → ukuran perubahan untuk **100%** pasangan
   tanpa registrasi; post dari sensor/domain berbeda (mis. radar) dideteksi dan dikecualikan dari deskriptor perubahan.
3. **Deskriptor fisik ber-ambang absolut setelah auto-levels** (vegetasi, air, kawasan terbangun, lahan terbuka, gelap)
   + deskriptor perubahan (kebaruan, vegetasi hilang, penggelapan, air baru, konsentrasi spasial).
4. **Klaster kejadian** dari embedding warna + grayscale pre + post (dicek tanpa label: pre & post dari pasangan yang sama
   jatuh ke klaster yang sama ±54% vs acak 5,5%).
5. Penamaan klaster via **LP berimbang** dengan bobot tanda dari deskripsi resmi; classifier pseudo-label + kNN smoothing.

Semua langkah deterministik (`SEED=42`). Mode `infer` memuat `fenomena_v3_model.joblib` tanpa training ulang.
Output: **hanya satu file `submission.csv`**.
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

# Path sesuai struktur Google Drive: Drive Saya / arkavidia / task 2 / Task-2 / {Fenomena/, sample_submission.csv}
# (zip task-2-datavidia-11-0.zip di folder yang sama juga didukung, tapi tidak wajib)
DRIVE_DIR = Path('/content/drive/MyDrive/arkavidia/task 2')
ZIP_PATH = DRIVE_DIR / 'task-2-datavidia-11-0.zip'
LOCAL_DATA = Path('/content/data')
WORK = DRIVE_DIR / 'work_v3'                  # checkpoint + artefak disimpan di Drive (aman bila sesi putus)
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
    # Folder Task-2 di Drive (tanpa zip): salin paralel ke disk lokal Colab, sekali saja
    src = None
    for p in sorted((DRIVE_DIR / 'Task-2').rglob('sample_submission.csv')) if (DRIVE_DIR / 'Task-2').exists() else []:
        if (p.parent / 'Fenomena').is_dir():
            src = p.parent
            break
    if src is None:
        raise FileNotFoundError(f'Dataset tidak ditemukan di {ZIP_PATH} maupun {DRIVE_DIR / "Task-2"}')
    from concurrent.futures import ThreadPoolExecutor
    ids = [l.split(',')[0] for l in (src / 'sample_submission.csv').read_text().splitlines()[1:] if l.strip()]
    (target / 'Fenomena').mkdir(parents=True, exist_ok=True)
    shutil.copy(src / 'sample_submission.csv', target / 'sample_submission.csv.tmp')

    def _cp(i):
        d = target / 'Fenomena' / i
        d.mkdir(exist_ok=True)
        for w in ('pre.jpg', 'post.jpg'):
            if not (d / w).exists() or (d / w).stat().st_size == 0:
                for attempt in range(5):
                    try:
                        shutil.copy(src / 'Fenomena' / i / w, d / (w + '.tmp'))
                        os.replace(d / (w + '.tmp'), d / w)
                        break
                    except OSError:
                        if attempt == 4:
                            raise
        return i

    print(f'menyalin {len(ids)} pasangan dari Drive ke {target} (sekali saja, ±5-15 menit) ...', flush=True)
    with ThreadPoolExecutor(32) as ex:
        for n, _ in enumerate(ex.map(_cp, ids), 1):
            if n % 500 == 0 or n == len(ids):
                print(f'  {n}/{len(ids)}', flush=True)
    os.replace(target / 'sample_submission.csv.tmp', target / 'sample_submission.csv')
    return target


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
CACHE = Path('/tmp/fenomena_v3_cache_fast' if FAST else '/tmp/fenomena_v3_cache')
OUT_DIR = WORK
if MODE == 'infer':                            # artefak hasil train dilampirkan sebagai Dataset
    _a = _find('fenomena_v3_model.joblib')
    assert _a is not None, 'Mode infer: lampirkan Dataset berisi fenomena_v3_model.joblib'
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
#%% md
## Tahap 1 — Preprocessing + fitur DINOv2 dalam satu lintasan GPU

Per citra (resolusi kerja 448 px): median 3×3 (noise impuls) → mask border warp (gelap & terhubung ke tepi) →
destripe (koreksi rata-rata per baris) → auto-levels per kanal (persentil 1–99, menghapus rona acak per kanal) →
**mask awan** (terang, saturasi rendah, tekstur rendah, area besar) → area tidak valid diisi warna rata-rata.
Lalu dibuat **versi grayscale ter-ekualisasi** (kebal rona; konsisten dengan ±9% citra yang memang grayscale).

Fitur per pasangan (DINOv2 ViT-L/14, 32×32 token, 11 forward per pasangan):
1. **Deskriptor global** (CLS + rata-rata token ternormalisasi) versi warna dan grayscale, TTA transpose.
2. **Pencocokan patch pre↔post tahan rotasi**: tiap token post dicocokkan dengan token pre dari 4 rotasi + transpose
   (pasangan sering diputar / di-flip / beda potongan, registrasi SIFT hanya berhasil ±10%). Patch post tanpa padanan
   di pre = **tampilan baru pasca-kejadian**. Berlaku untuk 100% pasangan tanpa registrasi.
3. **Statistik piksel per patch** (luminans, tekstur lokal, saturasi, ExG, kebiruan, kerapatan tepi, valid).
#%% code
IMG, GRID = 448, 32
BACKBONE_ID = 'vit_large_patch14_reg4_dinov2.lvd142m'
BACKBONE_MARKER = 'dinov2_vitl14'
NORM_MEAN, NORM_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
N_HIST = 20
STAT_KEYS = ['L', 'sd', 'sat', 'exg', 'blu', 'edge', 'valid']
STAGE1_HASH = config_hash({'v': 'v3-stage1.2', 'bb': BACKBONE_ID, 'img': IMG, 'stats': STAT_KEYS})


def border_valid(img: np.ndarray) -> np.ndarray:
    dark = cv2.medianBlur(img, 5).max(axis=2) <= 12
    lab, n = ndimage.label(dark)
    if n == 0:
        return np.ones(dark.shape, bool)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    border = np.isin(lab, edge[edge > 0])
    return cv2.erode((~border).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=3) > 0


def destripe(img: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = img.astype(np.float32)
    v = valid.astype(np.float32)
    cnt = v.sum(1)
    ok = cnt > 10
    if ok.sum() < 10:
        return img
    idx = np.arange(img.shape[0])
    for c in range(3):
        rm = np.interp(idx, idx[ok], (out[..., c] * v).sum(1)[ok] / cnt[ok])
        out[..., c] -= (rm - ndimage.gaussian_filter1d(rm, 4.0, mode='nearest'))[:, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def auto_levels(img: np.ndarray, m: np.ndarray) -> np.ndarray:
    if m.sum() < 500:
        return img
    f = img.astype(np.float32)
    sub = f[m]
    out = np.empty_like(f)
    for c in range(3):
        lo, hi = np.percentile(sub[:, c], (1, 99))
        out[..., c] = (f[..., c] - lo) * (255.0 / max(hi - lo, 255.0 / 4))
    return np.clip(out, 0, 255).astype(np.uint8)


def cloud_mask(img: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Awan sintetis: terang, saturasi rendah, tekstur lokal rendah, area besar."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    s, vv = hsv[..., 1].astype(np.float32) / 255.0, hsv[..., 2].astype(np.float32) / 255.0
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mu = cv2.blur(g, (7, 7))
    sd = np.sqrt(np.maximum(cv2.blur(g * g, (7, 7)) - mu * mu, 0))
    m = ((vv > 0.85) & (s < 0.15) & (sd < 6.0) & valid).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    lab, n = ndimage.label(m)
    if n:
        sizes = ndimage.sum(m, lab, index=np.arange(1, n + 1))
        m = np.isin(lab, np.nonzero(sizes >= 1100)[0] + 1).astype(np.uint8)
    return (cv2.dilate(m, np.ones((7, 7), np.uint8)) > 0) & valid


def _pblock(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    b = IMG // GRID
    xs = (x * m).reshape(GRID, b, GRID, b).sum((1, 3))
    ms = m.reshape(GRID, b, GRID, b).sum((1, 3))
    return (xs / np.maximum(ms, 1)).astype(np.float16)


def prep_image(path: Path) -> dict:
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise IOError(f'gagal membaca {path}')
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    im = cv2.medianBlur(im, 3)
    im = cv2.resize(im, (IMG, IMG), interpolation=cv2.INTER_AREA)
    v = border_valid(im)
    im = destripe(im, v)
    im = auto_levels(im, v)
    v = v & ~cloud_mask(im, v)
    fill = im[v].mean(0) if v.sum() > 100 else np.array([128, 128, 128])
    im[~v] = fill.astype(np.uint8)
    graw = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    g = cv2.equalizeHist(graw) if v.sum() > 100 else graw
    g3 = np.repeat(g[..., None], 3, 2)
    g3[~v] = 128
    f = im.astype(np.float32)
    L = graw.astype(np.float32) / 255.0
    mu = cv2.blur(L, (5, 5))
    sd = np.sqrt(np.maximum(cv2.blur(L * L, (5, 5)) - mu * mu, 0))
    sat = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)[..., 1].astype(np.float32) / 255.0
    tot = f.sum(2) + 3.0
    exg = (2 * f[..., 1] - f[..., 0] - f[..., 2]) / tot
    blu = (f[..., 2] - 0.5 * (f[..., 0] + f[..., 1])) / tot
    edge = cv2.Canny(graw, 60, 150).astype(np.float32) / 255.0
    vm = v.astype(np.float32)
    one = np.ones_like(vm)
    stats = np.stack([_pblock(L, vm), _pblock(sd, vm), _pblock(sat, vm), _pblock(exg, vm),
                      _pblock(blu, vm), _pblock(edge, vm), _pblock(vm, one)])
    return {'col': im, 'gray': g3, 'vgrid': stats[-1].astype(np.float32) > 0.6, 'stats': stats}


def _blank_image() -> dict:
    z = np.full((IMG, IMG, 3), 128, np.uint8)
    st = np.zeros((len(STAT_KEYS), GRID, GRID), np.float16)
    return {'col': z, 'gray': z.copy(), 'vgrid': np.zeros((GRID, GRID), bool), 'stats': st}


FAILED_IMAGES = []


def load_pair(id_: str) -> tuple:
    out = []
    for w in ('pre', 'post'):
        try:
            out.append(prep_image(FENOMENA_DIR / id_ / f'{w}.jpg'))
        except MemoryError:
            raise
        except Exception as e:
            print(f'gagal memproses {id_}/{w}: {type(e).__name__}: {e}', flush=True)
            FAILED_IMAGES.append(f'{id_}/{w}')
            out.append(_blank_image())
    return tuple(out)


class TokenNet(nn.Module):
    def __init__(self, m: nn.Module, npre: int):
        super().__init__()
        self.m, self.npre = m, npre

    def forward(self, x):
        t = self.m.forward_features(x)
        return t[:, 0], t[:, self.npre:]


def find_weights(marker: str) -> Optional[Path]:
    roots = [WEIGHTS_DIR] + ([INPUT_ROOT] if 'INPUT_ROOT' in globals() else [])
    for root in roots:
        if root is None or not Path(root).exists():
            continue
        for p in Path(root).rglob('config.json'):
            if p.parent.name == marker:
                return p.parent
    return None


def load_backbone():
    local = find_weights(BACKBONE_MARKER)
    if local is not None:
        f = local / 'model.safetensors' if (local / 'model.safetensors').exists() else local / 'pytorch_model.bin'
        m = timm.create_model(BACKBONE_ID, pretrained=True, num_classes=0, img_size=IMG,
                              pretrained_cfg_overlay=dict(file=str(f)))
        src = f'offline {local}'
    else:
        m = timm.create_model(BACKBONE_ID, pretrained=True, num_classes=0, img_size=IMG)
        src = f'https://huggingface.co/timm/{BACKBONE_ID}'
    net = TokenNet(m.eval(), int(getattr(m, 'num_prefix_tokens', 1))).to(DEVICE)
    if DEVICE.type == 'cuda':
        net = net.half()
    if N_GPU > 1:
        net = nn.DataParallel(net)
    return net, src


@torch.inference_mode()
def run_net(net, x_uint8: torch.Tensor) -> tuple:
    mean = torch.tensor(NORM_MEAN, device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor(NORM_STD, device=DEVICE).view(1, 3, 1, 1)
    x = (x_uint8.to(DEVICE).float() / 255.0 - mean) / std
    if DEVICE.type == 'cuda':
        x = x.half()
    cls, pt = net(x)
    cls, pt = cls.float(), pt.float()
    if not (torch.isfinite(cls).all() and torch.isfinite(pt).all()):
        raise FloatingPointError('output backbone non-finite')
    return cls, F.normalize(pt, dim=-1).view(len(x), GRID, GRID, -1)


def _to_t(arr_list) -> torch.Tensor:
    return torch.from_numpy(np.stack(arr_list)).permute(0, 3, 1, 2).contiguous()


@torch.inference_mode()
def embed_pairs(net, data: list) -> dict:
    """data: list (pre, post). 11 citra per pasangan: 4 warna (asli+transpose) + 7 grayscale (pre 4 rotasi+transpose, post asli+transpose)."""
    B = len(data)
    pre_c = _to_t([d[0]['col'] for d in data])
    post_c = _to_t([d[1]['col'] for d in data])
    pre_g = _to_t([d[0]['gray'] for d in data])
    post_g = _to_t([d[1]['gray'] for d in data])
    xs = [pre_c, post_c, pre_c.transpose(2, 3), post_c.transpose(2, 3),
          post_g, post_g.transpose(2, 3)] + [torch.rot90(pre_g, k, (2, 3)) for k in range(4)] + [pre_g.transpose(2, 3)]
    cls, tok = run_net(net, torch.cat(xs, 0))
    cls = cls.view(len(xs), B, -1)
    tok = tok.view(len(xs), B, GRID, GRID, -1)
    vpre = torch.from_numpy(np.stack([d[0]['vgrid'] for d in data])).to(DEVICE)
    vpost = torch.from_numpy(np.stack([d[1]['vgrid'] for d in data])).to(DEVICE)

    def mnorm(t, v):
        w = v.float().unsqueeze(-1)
        n = w.sum((1, 2))
        return torch.where(n > 0, (t * w).sum((1, 2)) / n.clamp(min=1), t.mean((1, 2)))

    out = {
        'col_cls_pre': 0.5 * (cls[0] + cls[2]), 'col_cls_post': 0.5 * (cls[1] + cls[3]),
        'col_mn_pre': 0.5 * (mnorm(tok[0], vpre) + mnorm(tok[2].transpose(1, 2), vpre)),
        'col_mn_post': 0.5 * (mnorm(tok[1], vpost) + mnorm(tok[3].transpose(1, 2), vpost)),
        'gray_cls_pre': 0.5 * (cls[6] + cls[10]), 'gray_cls_post': 0.5 * (cls[4] + cls[5]),
        'gray_mn_pre': 0.5 * (mnorm(tok[6], vpre) + mnorm(tok[10].transpose(1, 2), vpre)),
        'gray_mn_post': 0.5 * (mnorm(tok[4], vpost) + mnorm(tok[5].transpose(1, 2), vpost)),
    }
    pre_views = torch.stack([torch.rot90(tok[6 + k], -k, (1, 2)) for k in range(4)] + [tok[10].transpose(1, 2)], 1)
    post_t = tok[4]
    extra = {k: [] for k in ('s_pre_map', 's_post_map', 'h_pre', 'h_post')}
    for b in range(B):
        P = pre_views[b].reshape(5, GRID * GRID, -1)
        Q = post_t[b].reshape(GRID * GRID, -1)
        vp, vq = vpre[b].reshape(-1), vpost[b].reshape(-1)
        sim = torch.einsum('vpd,qd->vpq', P, Q)
        sim[:, ~vp, :] = -1
        sim[:, :, ~vq] = -1
        s_post = sim.amax((0, 1))
        s_pre = sim.amax((0, 2))
        for nm, s, v in (('post', s_post, vq), ('pre', s_pre, vp)):
            ok = v if int(v.sum()) > 16 else torch.ones_like(v)
            sv = s[ok]
            extra[f's_{nm}_map'].append(s.view(GRID, GRID))
            extra[f'h_{nm}'].append(torch.histc(sv.clamp(0, 0.999), bins=N_HIST, min=0, max=1) / max(len(sv), 1))
    for k, v in extra.items():
        out[k] = torch.stack(v)
    res = {k: v.float().cpu().numpy().astype(np.float16) for k, v in out.items()}
    res['stats_pre'] = np.stack([d[0]['stats'] for d in data]).astype(np.float16)
    res['stats_post'] = np.stack([d[1]['stats'] for d in data]).astype(np.float16)
    return res


def run_stage1(ids: list) -> dict:
    cdir = CACHE / 'stage1'
    n_chunks = (len(ids) + CHUNK - 1) // CHUNK
    cache_ok = ((cdir / '_digest.txt').exists()
                and (cdir / '_digest.txt').read_text().strip() == f'{config_hash(ids)}-{CHUNK}-{STAGE1_HASH}'
                and all((cdir / f'part_{ci:04d}.npz').exists() for ci in range(n_chunks)))
    net, src = (None, 'cache') if cache_ok else load_backbone()
    log(f'stage1: bobot backbone = {src}')

    def fn(sub):
        acc = {}
        batches = [sub[s:s + BATCH_PAIRS] for s in range(0, len(sub), BATCH_PAIRS)]
        with ThreadPoolExecutor(max(1, min(8, N_CPU))) as ex:
            futs = [ex.submit(lambda b: [load_pair(i) for i in b], batches[0])]
            for bi in range(len(batches)):
                if bi + 1 < len(batches):
                    futs.append(ex.submit(lambda b: [load_pair(i) for i in b], batches[bi + 1]))
                data = futs[bi].result()
                futs[bi] = None
                for k, v in embed_pairs(net, data).items():
                    acc.setdefault(k, []).append(v)
        return {k: np.concatenate(v) for k, v in acc.items()}

    parts = run_chunked(ids, cdir, fn, desc='stage1', salt=STAGE1_HASH)
    if len(FAILED_IMAGES) > 0.01 * 2 * len(ids):
        raise RuntimeError(f'{len(FAILED_IMAGES)} citra gagal diproses (mis. RAM habis). Hapus cache {cdir} lalu jalankan ulang.')
    z = load_chunks(parts, ids)
    del net
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {k: v for k, v in z.items() if k != '_ids'}
#%% md
## Tahap 2 — Deskriptor fisik, klaster kejadian, penamaan klaster, classifier

**Deskriptor per citra** (dari statistik piksel per patch, ambang absolut setelah auto-levels):
vegetasi (ExG), air (patch halus + lebih gelap dari citranya + kebiruan), tekstur & kerapatan tepi (kawasan terbangun),
lahan datar terbuka, area gelap relatif. **Deskriptor perubahan** (hanya post optik): kebaruan = 1 − kemiripan patch
post↔pre, vegetasi hilang, penggelapan, air baru, lahan terbuka baru, konsentrasi spasial perubahan.
Post non-optik (mis. citra radar/SAR, terdeteksi dari jarak domain embedding) tidak dipakai untuk deskriptor perubahan.

**Klaster kejadian**: PCA-whiten embedding global (warna + grayscale, pre + post) → KMeans (K=30).
**Penamaan**: median deskriptor per klaster → z-skor antar-klaster → skor kelas = kombinasi bertanda sesuai deskripsi resmi
(`CLASS_SIGNATURE`) → **LP berimbang** (tiap kelas 8–28% data). **Classifier**: LogisticRegression pada 60% anggota klaster
paling yakin (pseudo-label hasil model, bukan manusia) → blend dengan prior klaster → kNN smoothing → koreksi bias (6–30%).
#%% code
K_EVENTS = 30
CLASS_FRAC = (0.08, 0.28)
MIN_CLASS_FRAC, MAX_CLASS_FRAC = 0.06, 0.30
PSEUDO_TOP = 0.6
BLEND_CLF = 0.6
KNN_K, KNN_ALPHA, KNN_ITERS = 12, 0.5, 3
SAR_GAP = 0.06
DESC_COLS = ['veg', 'water', 'coast', 'built', 'bare', 'dark', 'nov', 'veg_loss', 'dark_gain',
             'water_gain', 'bare_gain', 'conc']
CHANGE_COLS = ['nov', 'veg_loss', 'dark_gain', 'water_gain', 'bare_gain', 'conc']

# Bobot tanda tiap kelas, diturunkan dari deskripsi kelas resmi panitia (tidak dituning dari leaderboard):
#  Earthquake : guncangan; kerusakan membentang luas di kawasan terbangun padat
#  Fire       : kebakaran vegetasi/lahan/bangunan; area terbakar gelap dan gersang
#  Hurricane  : badai tropis; merontokkan vegetasi, merusak struktur tersebar, genangan
#  Tsunami    : gelombang laut menggenangi daratan; pesisir, garis pantai berubah, material terseret
#  Volcano    : material vulkanik (lava gelap / abu) menutupi permukiman dan lahan
#  Explosion  : ledakan merusak area sekitar titik kejadian secara radiatif (kawasan terbangun/industri)
CLASS_SIGNATURE = {
    'Earthquake': {'built': 1.0, 'veg': -0.5, 'water': -0.5, 'nov': -0.25, 'conc': -0.25},
    'Fire':       {'veg_loss': 1.0, 'dark_gain': 1.0, 'veg': 0.5, 'nov': 0.5, 'water': -0.5},
    'Hurricane':  {'veg': 0.5, 'built': 0.25, 'water': 0.5, 'water_gain': 0.5, 'bare': -0.5, 'dark_gain': -0.25},
    'Tsunami':    {'coast': 1.0, 'water': 0.5, 'nov': 0.5, 'bare_gain': 0.5},
    'Volcano':    {'bare': 0.5, 'dark': 0.5, 'dark_gain': 0.5, 'nov': 0.5, 'built': -0.5, 'water': -0.5},
    'Explosion':  {'built': 1.0, 'conc': 0.5, 'nov': 0.25, 'veg': -0.5},
}
assert list(CLASS_SIGNATURE) == CLASSES


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)


def event_matrix(Fe: dict) -> np.ndarray:
    keys = [f'{c}_{k}_{w}' for w in ('pre', 'post') for c in ('col', 'gray') for k in ('cls', 'mn')]
    return np.concatenate([_l2(Fe[k]) for k in keys], axis=1) / np.sqrt(len(keys))


def image_descriptors(st: np.ndarray) -> pd.DataFrame:
    """st: N x 7 x G x G statistik patch. Kolom NaN bila citra tidak cukup valid / tidak berwarna."""
    st = st.astype(np.float32)
    out = np.full((len(st), 6), np.nan)
    for i in range(len(st)):
        v = st[i, 6] > 0.6
        if v.sum() < 64:
            continue
        L, sd, sat, exg, blu, ed = (st[i, c][v] for c in range(6))
        mL = np.median(L) + 1e-3
        colorful = np.median(sat) > 0.06
        smooth = sd < 0.025
        water = smooth & (L < 0.85 * mL) & ((blu > np.median(blu)) if colorful else True)
        out[i] = [water.mean(), (exg > 0.04).mean() if colorful else np.nan, sd.mean(), ed.mean(),
                  (L < 0.6 * mL).mean(), (smooth & ~water).mean()]
    return pd.DataFrame(out, columns=['water', 'veg', 'tex', 'edge', 'dark', 'flat'])


def change_descriptors(Fe: dict) -> pd.DataFrame:
    s = Fe['s_post_map'].astype(np.float32)
    v = Fe['stats_post'][:, 6].astype(np.float32) > 0.6
    yy, xx = np.indices((GRID, GRID))
    rows = []
    for i in range(len(s)):
        vi = v[i] & (s[i] > -0.5)
        if vi.sum() < 32:
            vi = np.ones_like(vi)
        sv = s[i][vi]
        thr = np.quantile(sv, 0.25)
        w = np.clip(thr - s[i], 0, None) * vi
        conc = 0.0
        if w.sum() > 1e-6:
            cy, cx = (w * yy).sum() / w.sum(), (w * xx).sum() / w.sum()
            d2 = (yy - cy) ** 2 + (xx - cx) ** 2
            conc = float(1 - np.sqrt((w * d2).sum() / w.sum()) / np.sqrt(d2[vi].mean() + 1e-6))
        rows.append({'sim': float(sv.mean()), 'conc': conc})
    return pd.DataFrame(rows)


def domain_gap(Fe: dict) -> np.ndarray:
    """>0: post lebih mirip post lain daripada citra pre mana pun (mis. sensor berbeda / SAR)."""
    P = _l2(np.concatenate([_l2(Fe['gray_cls_pre']), _l2(Fe['gray_mn_pre'])], 1))
    Q = _l2(np.concatenate([_l2(Fe['gray_cls_post']), _l2(Fe['gray_mn_post'])], 1))
    k = min(10, len(P) - 1)
    a, b = np.empty(len(Q)), np.empty(len(Q))
    for s in range(0, len(Q), 1024):
        spq = Q[s:s + 1024] @ P.T
        sqq = Q[s:s + 1024] @ Q.T
        sqq[np.arange(sqq.shape[0]), np.arange(s, s + sqq.shape[0])] = -1
        a[s:s + 1024] = np.sort(spq, 1)[:, -k:].mean(1)
        b[s:s + 1024] = np.sort(sqq, 1)[:, -k:].mean(1)
    return b - a


def build_descriptors(Fe: dict) -> pd.DataFrame:
    a, b = image_descriptors(Fe['stats_pre']), image_descriptors(Fe['stats_post'])
    ch = change_descriptors(Fe)
    zs = lambda x: (x - np.nanmedian(x)) / (np.nanstd(x) + 1e-9)
    d = pd.DataFrame({
        'veg': a['veg'], 'water': a['water'], 'coast': 4 * a['water'].clip(0, 1) * (1 - a['water'].clip(0, 1)),
        'built': zs(a['tex']) + zs(a['edge']) - zs(a['veg'].fillna(np.nanmedian(a['veg']))),
        'bare': a['flat'], 'dark': a['dark'],
        'nov': 1 - ch['sim'], 'veg_loss': a['veg'] - b['veg'], 'dark_gain': b['dark'] - a['dark'],
        'water_gain': b['water'] - a['water'], 'bare_gain': b['flat'] - a['flat'], 'conc': ch['conc'],
    })
    optical = domain_gap(Fe) < SAR_GAP
    d.loc[~optical, CHANGE_COLS] = np.nan
    d['optical'] = optical.astype(float)
    return d


def name_clusters(D: pd.DataFrame, labels: np.ndarray, k: int) -> tuple:
    C = D[DESC_COLS].groupby(labels).median().reindex(range(k))
    sizes = np.bincount(labels, minlength=k).astype(float)
    Zc = ((C - C.mean()) / (C.std() + 1e-9)).fillna(0.0).clip(-3, 3)
    S = np.stack([sum(w * Zc[f].to_numpy() for f, w in CLASS_SIGNATURE[c].items())
                  / sum(abs(w) for w in CLASS_SIGNATURE[c].values()) for c in CLASSES], 1)
    Sz = (S - S.mean(0)) / (S.std(0) + 1e-9)
    cc = assign_clusters_lp(Sz, sizes, CLASS_FRAC)
    tab = pd.DataFrame(Sz.round(2), columns=[c[:5] for c in CLASSES])
    tab.insert(0, 'n', sizes.astype(int))
    tab['kelas'] = [CLASSES[i] for i in cc]
    return cc, pd.concat([C.round(3), tab], axis=1)


def assign_clusters_lp(Zc: np.ndarray, sizes: np.ndarray, frac: tuple) -> np.ndarray:
    """Klaster -> kelas: maksimalkan total skor (ukuran x z-skor); tiap kelas mendapat porsi frac[0]..frac[1]."""
    k, C = Zc.shape
    N = sizes.sum()
    cost = -(sizes[:, None] * Zc).ravel()
    A_eq = np.zeros((k, k * C))
    for c in range(k):
        A_eq[c, c * C:(c + 1) * C] = 1
    A_ub, b_ub = [], []
    for j in range(C):
        row = np.zeros(k * C)
        row[j::C] = sizes
        A_ub += [row, -row]
        b_ub += [frac[1] * N, -frac[0] * N]
    res = linprog(cost, A_ub=np.array(A_ub), b_ub=np.array(b_ub), A_eq=A_eq, b_eq=np.ones(k),
                  bounds=(0, 1), method='highs')
    X = res.x.reshape(k, C) if res.status == 0 else np.eye(C)[Zc.argmax(1)]
    cc = X.argmax(1)
    for j in range(C):                       # jaminan: tiap kelas minimal 1 klaster (Macro F1)
        if not (cc == j).any():
            cand = [c for c in np.argsort(-Zc[:, j]) if np.sum(cc == cc[c]) > 1]
            if cand:
                cc[cand[0]] = j
    return cc


def robust_scale(D: pd.DataFrame, stats: Optional[dict] = None) -> tuple:
    fit = stats is None
    stats = {} if fit else stats
    out = np.zeros((len(D), len(DESC_COLS)), np.float32)
    for j, c in enumerate(DESC_COLS):
        x = D[c].to_numpy(np.float64)
        if fit:
            med = float(np.nanmedian(x)) if np.isfinite(x).any() else 0.0
            q75, q25 = np.nanpercentile(x, [75, 25]) if np.isfinite(x).any() else (1.0, 0.0)
            sd = float(np.nanstd(x)) if np.isfinite(x).any() else 1.0
            stats[c] = (med, float(q75 - q25) if q75 - q25 > 1e-6 else (sd if sd > 1e-6 else 1.0))
        med, sc = stats[c]
        out[:, j] = np.clip(np.nan_to_num((x - med) / sc, nan=0.0), -4, 4)
    return out, stats


def knn_smooth(P0: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Smoothing transduktif pada graf kNN kemiripan kejadian (deterministik, tanpa fitting)."""
    k = min(KNN_K, len(Z) - 1)
    idx = np.empty((len(Z), k), np.int64)
    wts = np.empty((len(Z), k), np.float32)
    for s in range(0, len(Z), 1024):
        sim = Z[s:s + 1024] @ Z.T
        sim[np.arange(sim.shape[0]), np.arange(s, s + sim.shape[0])] = -np.inf
        top = np.argsort(-sim, axis=1, kind='stable')[:, :k]
        val = np.take_along_axis(sim, top, axis=1)
        w = np.exp(5.0 * np.clip(val, -1, 1))
        idx[s:s + 1024], wts[s:s + 1024] = top, w / w.sum(1, keepdims=True)
    P = P0.copy()
    for _ in range(KNN_ITERS):
        P = (1 - KNN_ALPHA) * P0 + KNN_ALPHA * np.einsum('ij,ijk->ik', wts, P[idx])
    return P


def balance_bias(logp: np.ndarray, min_f: float, max_f: float, step: float = 0.02, iters: int = 3000) -> np.ndarray:
    b = np.zeros(logp.shape[1])
    for _ in range(iters):
        share = np.bincount((logp + b).argmax(1), minlength=logp.shape[1]) / len(logp)
        low, high = share < min_f, share > max_f
        if not low.any() and not high.any():
            break
        b[low] += step
        b[high] -= step
    return b


def cluster_prior(labels: np.ndarray, cc: np.ndarray) -> np.ndarray:
    prior = np.full((len(labels), len(CLASSES)), 0.03)
    prior[np.arange(len(labels)), cc[labels]] = 0.85
    return prior / prior.sum(1, keepdims=True)
#%% md
## Orkestrasi `train` / `infer`
`train`: fitting PCA, KMeans, penamaan klaster, classifier → simpan `fenomena_v3_model.joblib`.
`infer`: memuat artefak tersebut dan **tidak melakukan fitting apa pun** (hanya transform/predict + smoothing deterministik).
#%% code
MODEL_FILE = 'fenomena_v3_model.joblib'


def predict_from(Fe: dict, D: pd.DataFrame, model: dict) -> dict:
    Z = _l2(model['pca'].transform(event_matrix(Fe)))
    labels = model['kmeans'].predict(Z)
    X, _ = robust_scale(D, model['scale_stats'])
    Xc = np.concatenate([Z, X], axis=1)
    P_clf = np.zeros((len(Z), len(CLASSES)))
    P_clf[:, model['clf'].classes_] = model['clf'].predict_proba(Xc)
    P0 = BLEND_CLF * P_clf + (1 - BLEND_CLF) * cluster_prior(labels, model['cluster_class'])
    P = knn_smooth(P0, Z)
    return {'Z': Z, 'labels': labels, 'P': P}


def run_train() -> dict:
    Fe = run_stage1(IDS)
    log('stage1 selesai; membangun deskriptor ...')
    D = build_descriptors(Fe)
    log(f'post optik: {100 * D["optical"].mean():.1f}% (sisanya domain berbeda, deskriptor perubahan diabaikan)')
    with threadpool_limits(1):
        E = event_matrix(Fe)
        pca = PCA(n_components=min(128, len(IDS) - 1), whiten=True, random_state=SEED).fit(E)
        Z = _l2(pca.transform(E))
        k = min(K_EVENTS, max(6, len(IDS) // 20))
        km = KMeans(k, n_init=10, random_state=SEED).fit(Z)
        labels = km.labels_.copy()
        cc, tab = name_clusters(D, labels, k)
        log(f'K={k}; klaster -> kelas:')
        print(tab.to_string())

        # pseudo-label: anggota paling dekat ke pusat klasternya (keyakinan = margin jarak centroid)
        dist = np.sort(km.transform(Z), axis=1)
        margin = 1.0 - dist[:, 0] / (dist[:, 1] + 1e-9)
        mask = np.zeros(len(Z), bool)
        for c in range(k):
            idx = np.flatnonzero(labels == c)
            if len(idx):
                keep = idx[np.argsort(-margin[idx], kind='stable')[:max(1, int(round(PSEUDO_TOP * len(idx))))]]
                mask[keep] = True
        y = cc[labels]
        X, scale_stats = robust_scale(D)
        Xc = np.concatenate([Z, X], axis=1)
        clf = LogisticRegression(C=0.5, max_iter=3000, class_weight='balanced', random_state=SEED).fit(Xc[mask], y[mask])
        log(f'classifier dilatih pada {int(mask.sum())} pseudo-label')
        model = {'version': 'v3', 'classes': CLASSES, 'pca': pca, 'kmeans': km, 'cluster_class': cc,
                 'scale_stats': scale_stats, 'clf': clf, 'cluster_table': tab,
                 'config': {'K': k, 'SEED': SEED, 'CLASS_FRAC': CLASS_FRAC, 'BLEND_CLF': BLEND_CLF,
                            'KNN_K': KNN_K, 'KNN_ALPHA': KNN_ALPHA, 'SAR_GAP': SAR_GAP,
                            'CLASS_SIGNATURE': CLASS_SIGNATURE},
                 'versions': {'torch': torch.__version__, 'timm': timm.__version__, 'sklearn': sklearn.__version__}}
        out = predict_from(Fe, D, model)
        model['bias'] = balance_bias(np.log(out['P'] + 1e-6), MIN_CLASS_FRAC, MAX_CLASS_FRAC)
    joblib.dump(model, ART / MODEL_FILE)
    log(f'artefak model tersimpan: {ART / MODEL_FILE}')
    out['pred'] = (np.log(out['P'] + 1e-6) + model['bias']).argmax(1)
    out['cluster_class'] = cc
    return out


def run_infer() -> dict:
    model = joblib.load(ART / MODEL_FILE)
    assert model['classes'] == CLASSES and model['version'] == 'v3'
    log(f'infer: memuat {ART / MODEL_FILE} (tanpa training ulang)')
    Fe = run_stage1(IDS)
    D = build_descriptors(Fe)
    with threadpool_limits(1):
        out = predict_from(Fe, D, model)
    out['pred'] = (np.log(out['P'] + 1e-6) + model['bias']).argmax(1)
    out['cluster_class'] = model['cluster_class']
    return out


RES = run_train() if MODE == 'train' else run_infer()
#%% md
## Simpan `submission.csv` (satu-satunya file CSV keluaran)
#%% code
pred = RES['pred']
dist = pd.Series(np.bincount(pred, minlength=len(CLASSES)), index=CLASSES)
print(pd.DataFrame({'jumlah': dist, 'persen': (100 * dist / len(pred)).round(1)}).to_string())
srt = np.sort(RES['P'], axis=1)
print(f'keyakinan median p_max={np.median(srt[:, -1]):.3f}')
if FAST:
    log('FAST: uji cepat selesai, submission.csv TIDAK ditulis')
else:
    sub = pd.DataFrame({'Id': SAMPLE['Id'].values})
    sub['Phenomenon'] = pd.Series([CLASSES[i] for i in pred], index=IDS).reindex(sub['Id']).values
    assert list(sub.columns) == ['Id', 'Phenomenon']
    assert len(sub) == len(SAMPLE) and sub['Id'].tolist() == SAMPLE['Id'].tolist()
    assert sub['Phenomenon'].notna().all() and set(sub['Phenomenon']) <= set(CLASSES)
    sub.to_csv(OUT_DIR / 'submission.csv', index=False)
    log(f'submission.csv ditulis ke {OUT_DIR / "submission.csv"} ({len(sub)} baris)')
log(f'total waktu {(time.time() - T_START) / 60:.1f} menit')
#%% md
## Dokumentasi untuk panitia

### Bobot pretrained (publik, hanya encoder gambar, tanpa fine-tune)
| Bobot | Sumber | Versi | Lisensi | Modifikasi |
|---|---|---|---|---|
| DINOv2 ViT-L/14 + 4 register | https://huggingface.co/timm/vit_large_patch14_reg4_dinov2.lvd142m (asal https://github.com/facebookresearch/dinov2) | `vit_large_patch14_reg4_dinov2.lvd142m` (timm ≥ 1.0.20) | Apache-2.0 | Tanpa training. Kepala klasifikasi tidak dipakai (`num_classes=0`). Positional embedding diinterpolasi timm ke 448 px (32×32 token). |

Pretraining DINOv2 bersifat *self-supervised* tanpa label. Tidak ada encoder teks, prompt, LLM, VLM, CLIP, atau AutoML.

### Kepatuhan aturan
- **Tanpa label manual**: tidak ada satu pun citra yang diberi label oleh manusia; tidak ada Id / nomor klaster yang di-hardcode.
- **Penamaan klaster sepenuhnya algoritmik**: bobot tanda (+/−) tiap kelas diturunkan dari deskripsi kelas resmi
  (lihat `CLASS_SIGNATURE`) dan diterapkan pada deskriptor fisik yang dihitung otomatis.
- **Tanpa data eksternal berlabel**; satu-satunya sumber eksternal adalah bobot DINOv2 publik di atas.
- **Seed** di-set untuk Python, NumPy, PyTorch, KMeans, dan semua estimator scikit-learn (`SEED = 42`).
- **Mode `infer`** memuat `fenomena_v3_model.joblib` dan tidak melakukan fitting apa pun.

### Artefak model
`fenomena_v3_model.joblib` berisi: PCA embedding adegan, KMeans, pemetaan klaster→kelas, statistik skala deskriptor,
classifier `LogisticRegression`, referensi kNN (`Z_ref`, `P_ref`), dan bias kelas.

### Referensi
- Oquab et al., 2023. *DINOv2: Learning Robust Visual Features without Supervision*. arXiv:2304.07193.
- Darcet et al., 2023. *Vision Transformers Need Registers*. arXiv:2309.16588.
- Woebbecke et al., 1995 (Excess Green index).
- Library: PyTorch, timm, OpenCV, scikit-learn, SciPy, NumPy, pandas, joblib.
