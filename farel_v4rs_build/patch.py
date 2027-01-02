"""Patch notebook Farel (parel/datavidia_fenomena.ipynb) -> versi v4-RS (Kaggle + Colab). Perubahan minimal."""
import json, copy
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
SRC = ROOT / 'parel' / 'datavidia_fenomena.ipynb'
OUT = ROOT / 'farel_v4rs'
OUT.mkdir(exist_ok=True)
nb = json.loads(SRC.read_text(encoding='utf-8'))


def src(c):
    return ''.join(c['source'])


def set_src(c, s):
    lines = s.split('\n')
    c['source'] = [l + '\n' for l in lines[:-1]] + [lines[-1]]


def md(s):
    c = {'cell_type': 'markdown', 'metadata': {}, 'source': []}
    set_src(c, s)
    return c


def code(s):
    c = {'cell_type': 'code', 'metadata': {}, 'source': [], 'execution_count': None, 'outputs': []}
    set_src(c, s)
    return c


def find(substr):
    hits = [i for i, c in enumerate(nb['cells']) if substr in src(c)]
    assert len(hits) == 1, (substr, hits)
    return hits[0]


def replace(i, old, new, count=1):
    s = src(nb['cells'][i])
    assert s.count(old) == count, (i, old[:60], s.count(old))
    set_src(nb['cells'][i], s.replace(old, new))


for c in nb['cells']:
    if c['cell_type'] == 'code':
        c['outputs'], c['execution_count'] = [], None

# 0) header: catatan v4-RS
i0 = 0
set_src(nb['cells'][i0], """# Datavidia 11.0 — Task 2 · notebook tim (Farel) + perbaikan **v4-RS**

**Perubahan v4-RS (dibanding versi Farel yang disubmit, skor publik 0,172):** hanya bagian *bukti & penamaan klaster*.
Preprocessing, embedding DINOv2/DINOv3, klasterisasi, classifier, dan mode infer tetap milik versi Farel.
1. **Bukti adegan citra satelit**: model pure-vision publik (ConvNeXt-tiny fine-tune NWPU-RESISC45, MIT) memberi
   probabilitas 45 jenis adegan untuk citra pre & post → bukti air/pesisir, permukiman padat, permukiman sedang/jarang,
   kawasan industri, vegetasi, lahan gersang, dan perubahannya (vegetasi hilang, lahan gersang baru, genangan baru,
   struktur hilang). Bukti warna piksel lama tidak andal karena rona/kecerahan acak per citra.
2. **`CLASS_TERMS` memakai bukti adegan** (bobot tanda dari deskripsi resmi tiap kelas).
3. **Penamaan klaster: LP berimbang** menggantikan Hungarian; porsi Earthquake 18–26% sesuai petunjuk resmi
   (semua-`Earthquake` ≈ 0,06 Macro F1 → Earthquake ±22%), kelas lain 6–28%. K = 30 klaster kejadian.
4. **Perbaikan dari catatan Akmal:** (a) registrasi juga mencoba post yang di-flip horizontal (SIFT tidak tahan
   cermin); (b) PCA klasterisasi tanpa whitening (diuji tanpa label: klaster lebih mengikuti kejadian);
   (c) bukti penamaan tidak lagi bergantung pada fitur yang NaN bila registrasi gagal, dan batas LP dilonggarkan;
   (d) fitur piksel Farel sudah memakai white balance gray-edge berbatas (bukan auto-levels per kanal).
5. Keluaran hanya **satu** file `submission.csv`.

---
""" + src(nb['cells'][i0]))

# 1) konfigurasi: saklar v4-RS + K
i3 = find("K_LIST = [8, 12, 16, 20, 24, 30]")
replace(i3, "K_LIST = [8, 12, 16, 20, 24, 30]   # kandidat jumlah klaster kejadian",
        "K_LIST = [8, 12, 16, 20, 24, 30]   # kandidat jumlah klaster kejadian\n"
        "USE_RS_SCENE = True                # v4-RS: bukti adegan citra satelit (RESISC45) untuk penamaan klaster\n"
        "if USE_RS_SCENE:\n"
        "    K_LIST = [30]                  # v4-RS: klaster kejadian lebih halus agar penamaan per kejadian")

# 2) sel baru setelah tahap 2 (embedding): model adegan satelit
i13 = find("def run_stage2(ids: list, df1: pd.DataFrame) -> dict:")
rs_code = (HERE / 'rs_cell.py').read_text(encoding='utf-8')
nb['cells'][i13 + 1:i13 + 1] = [
    md("## Tahap 2b (v4-RS) — Bukti adegan citra satelit\n"
       "ConvNeXt-tiny (`convnext_tiny.fb_in22k`) dengan kepala klasifikasi NWPU-RESISC45 (45 adegan), bobot publik "
       "https://huggingface.co/JorjoPM/geospotter-convnext-weights (MIT). Inferensi saja, tanpa prompt, tanpa "
       "fine-tune. Per citra: 5 view (utuh + 4 kuadran) × TTA transpose. Kelas penangkap artefak "
       "(`cloud`, `sea_ice`, `snowberg`) dibuang lalu probabilitas dinormalisasi ulang."),
    code(rs_code)]

# 3) bukti & penamaan
i15 = find("EV_RAW = ['dark_gain', 'veg_pre'")
replace(i15, "assert list(CLASS_TERMS) == CLASSES\n",
        "if USE_RS_SCENE:   # v4-RS: bukti adegan citra satelit menggantikan bukti warna piksel untuk skor kelas\n"
        "    CLASS_TERMS = {c: list(RS_CLASS_TERMS[c].items()) for c in CLASSES}\n"
        "assert list(CLASS_TERMS) == CLASSES\n")
replace(i15, "    elif USE_IMAGENET_HEAD:      # switch ON but head unavailable -> neutral evidence\n"
             "        ev['p_volcano'] = np.nan\n"
             "        ev['p_coast'] = np.nan\n"
             "    return ev\n",
        "    elif USE_IMAGENET_HEAD:      # switch ON but head unavailable -> neutral evidence\n"
        "        ev['p_volcano'] = np.nan\n"
        "        ev['p_coast'] = np.nan\n"
        "    if USE_RS_SCENE:             # v4-RS\n"
        "        ev = ev.join(rs_evidence(list(df1['Id'])))\n"
        "    return ev\n")

# 3b) fix Akmal #3: PCA klasterisasi tanpa whitening (whitening membesarkan komponen artefak)
i15b = find("def fit_pca(X: np.ndarray, n: int = 128) -> tuple:")
replace(i15b, "    pca = PCA(n_components=min(n, X.shape[0] - 1, X.shape[1]), whiten=True, random_state=SEED).fit(X)\n",
        "    # v4-RS (fix Akmal #3): tanpa whitening. Uji tanpa label (pre & post pasangan yang sama jatuh ke klaster\n"
        "    # yang sama, K=30): whiten 0,487 (acak 0,045) vs tanpa whiten 0,504 (acak 0,037).\n"
        "    pca = PCA(n_components=min(n, X.shape[0] - 1, X.shape[1]), whiten=False, random_state=SEED).fit(X)\n")

# 3c) fix Akmal #2: registrasi juga mencoba post yang di-flip horizontal (pasangan sering di-flip)
i11 = find("def register(pre_img: np.ndarray, post_img: np.ndarray, vpre: np.ndarray, vpost: np.ndarray) -> tuple:")
replace(i11, "def register(pre_img: np.ndarray, post_img: np.ndarray, vpre: np.ndarray, vpost: np.ndarray) -> tuple:\n",
        "def _register_once(pre_img: np.ndarray, post_img: np.ndarray, vpre: np.ndarray, vpost: np.ndarray) -> tuple:\n")
replace(i11, "\n\n\ndef scale_h(",
        "\n\n\ndef register(pre_img: np.ndarray, post_img: np.ndarray, vpre: np.ndarray, vpost: np.ndarray) -> tuple:\n"
        "    \"\"\"v4-RS (fix Akmal #2): SIFT/ORB tahan rotasi tapi tidak tahan cermin. Bila gagal, ulangi dengan post\n"
        "    di-flip horizontal; homografi hasilnya dikomposisi dengan matriks flip (tetap post -> pre).\"\"\"\n"
        "    H, n, r = _register_once(pre_img, post_img, vpre, vpost)\n"
        "    if H is not None:\n"
        "        return H, n, r\n"
        "    size = post_img.shape[1]\n"
        "    Hf, nf, rf = _register_once(pre_img, np.ascontiguousarray(post_img[:, ::-1]), vpre,\n"
        "                                np.ascontiguousarray(vpost[:, ::-1]))\n"
        "    if Hf is not None:\n"
        "        flip = np.array([[-1.0, 0.0, size - 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])\n"
        "        Hc = Hf @ flip\n"
        "        return Hc / Hc[2, 2], nf, rf\n"
        "    return (None, n, r) if n >= nf else (None, nf, rf)\n"
        "\n\n"
        "@self_test\n"
        "def test_register_mirror():\n"
        "    rng = np.random.default_rng(7)\n"
        "    base = cv2.GaussianBlur((rng.random((256, 256, 3)) * 255).astype(np.uint8), (0, 0), 1.2)\n"
        "    base = cv2.resize(base, (512, 512), interpolation=cv2.INTER_CUBIC)\n"
        "    m = np.ones((512, 512), bool)\n"
        "    H, n, _ = register(base, np.ascontiguousarray(base[:, ::-1]), m, m)\n"
        "    assert H is not None, n\n"
        "    p = H @ np.array([100.0, 200.0, 1.0])\n"
        "    assert abs(p[0] / p[2] - (511 - 100)) < 3 and abs(p[1] / p[2] - 200) < 3, p\n"
        "\n\n"
        "def scale_h(")

# 4) orkestrasi train / infer
i21 = find("def run_train() -> dict:")
replace(i21, "    cluster_class, ctab = assign_clusters(S, labels)\n",
        "    cluster_class, ctab = assign_clusters_rs(ev_raw, labels) if USE_RS_SCENE else assign_clusters(S, labels)\n")
replace(i21, "'use_imagenet_head': USE_IMAGENET_HEAD, 'ev_columns'",
        "'use_imagenet_head': USE_IMAGENET_HEAD, 'use_rs_scene': USE_RS_SCENE, 'ev_columns'")
replace(i21, "    assert cfg['use_imagenet_head'] == USE_IMAGENET_HEAD, 'set USE_IMAGENET_HEAD as in training'\n",
        "    assert cfg['use_imagenet_head'] == USE_IMAGENET_HEAD, 'set USE_IMAGENET_HEAD as in training'\n"
        "    assert cfg.get('use_rs_scene', False) == USE_RS_SCENE, 'set USE_RS_SCENE as in training'\n")

# 5) hanya satu CSV
i25 = find("sub.to_csv(WORK / 'submission.csv', index=False)")
replace(i25, "    out = pd.DataFrame({'Id': IDS, 'Phenomenon': [CLASSES[i] for i in pred]})\n"
             "    out.to_csv(WORK / 'fast_preds.csv', index=False)\n"
             "    log(f'FAST mode: wrote {WORK / \"fast_preds.csv\"} (no submission.csv)')\n",
        "    log('FAST mode: uji cepat selesai, tidak menulis CSV apa pun')\n")
replace(i25, "    if MODE == 'train':\n        sub.to_csv(ART / 'submission.csv', index=False)\n", "")

# 6) dokumentasi bobot tambahan
nb['cells'].append(md(
    "### Tambahan v4-RS — bobot pretrained\n"
    "| Bobot | Sumber | Versi | Lisensi | Modifikasi |\n|---|---|---|---|---|\n"
    "| ConvNeXt-tiny + kepala NWPU-RESISC45 (45 adegan) | https://huggingface.co/JorjoPM/geospotter-convnext-weights "
    "(backbone `convnext_tiny.fb_in22k`, https://huggingface.co/timm/convnext_tiny.fb_in22k) | file `convnext_weights.pth`, "
    "`class_names.json` | MIT | Tanpa training. Kepala fastai direkonstruksi (ConcatPool → BN → Linear 1536→512 → ReLU → "
    "BN → Linear 512→45). Input 224 px, 5 view + TTA transpose. |\n\n"
    "Model ini *pure-vision* (masukan hanya citra, tanpa prompt). Tidak ada data eksternal berlabel yang ditambahkan ke "
    "pelatihan; tidak ada label manual; skor leaderboard tidak dipakai untuk menyusun prediksi. Jalur offline: lampirkan "
    "Dataset berisi folder `geospotter/` dengan kedua file di atas."))

kaggle = copy.deepcopy(nb)
(OUT / 'Datavidia_Task2_Notebook_FarelV4RS_Kaggle.ipynb').write_text(json.dumps(kaggle, indent=1, ensure_ascii=False), encoding='utf-8')

# 7) versi Colab: sel setup di awal (mount Drive, salin data ke disk lokal, set env)
colab = copy.deepcopy(nb)
colab_setup = r'''# ===================== SETUP GOOGLE COLAB (khusus versi Colab) =====================
# Runtime -> Change runtime type -> T4 GPU, lalu Runtime -> Run all.
import os, sys, shutil, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from google.colab import drive
drive.mount('/content/drive')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'timm>=1.0.20'], check=False)

DRIVE_DIR = Path('/content/drive/MyDrive/arkavidia/task 2')     # Drive Saya / arkavidia / task 2 / Task-2
SRC_DIR = None
_direct = DRIVE_DIR / 'Task-2'
if (_direct / 'sample_submission.csv').exists() and (_direct / 'Fenomena').is_dir():
    SRC_DIR = _direct                                           # struktur sesuai drive.png (cepat, tanpa scan)
else:
    for _p in sorted((DRIVE_DIR / 'Task-2').glob('*/sample_submission.csv')):   # bila ada folder bersarang
        if (_p.parent / 'Fenomena').is_dir():
            SRC_DIR = _p.parent
            break
assert SRC_DIR is not None, f'Folder Task-2 (berisi Fenomena/ + sample_submission.csv) tidak ditemukan di {DRIVE_DIR}'
LOCAL = Path('/content/data/Task-2')
if not (LOCAL / 'sample_submission.csv').exists():
    ids = [l.split(',')[0] for l in (SRC_DIR / 'sample_submission.csv').read_text().splitlines()[1:] if l.strip()]
    (LOCAL / 'Fenomena').mkdir(parents=True, exist_ok=True)

    def _cp(i):
        d = LOCAL / 'Fenomena' / i
        d.mkdir(exist_ok=True)
        for w in ('pre.jpg', 'post.jpg'):
            if not (d / w).exists() or (d / w).stat().st_size == 0:
                for attempt in range(5):
                    try:
                        shutil.copy(SRC_DIR / 'Fenomena' / i / w, d / (w + '.tmp'))
                        os.replace(d / (w + '.tmp'), d / w)
                        break
                    except OSError:
                        if attempt == 4:
                            raise
        return i

    print(f'menyalin {len(ids)} pasangan dari Drive ke {LOCAL} (sekali saja, ±5-15 menit) ...', flush=True)
    with ThreadPoolExecutor(32) as ex:
        for n, _ in enumerate(ex.map(_cp, ids), 1):
            if n % 500 == 0 or n == len(ids):
                print(f'  {n}/{len(ids)}', flush=True)
    shutil.copy(SRC_DIR / 'sample_submission.csv', LOCAL / 'sample_submission.csv')
# Mode penuh (default): pipeline Farel lengkap (DINOv2 + DINOv3 + tile), ±2–3 jam di 1x T4. Bila sesi putus,
# Run all lagi: chunk yang sudah selesai tersimpan di Drive dan tidak diulang.
# Isi '1' untuk mode ringan (DINOv2 global saja, tanpa DINOv3 & tile, ±1–1,5 jam) bila waktu/GPU terbatas.
os.environ['FENOMENA_LIGHT'] = '0'
os.environ['FENOMENA_INPUT'] = '/content/data'
os.environ['FENOMENA_WORK'] = str(DRIVE_DIR / 'work_farel_v4rs')    # hasil: submission.csv + artifacts/ di Drive
Path(os.environ['FENOMENA_WORK']).mkdir(parents=True, exist_ok=True)
print('data =', LOCAL, '| output =', os.environ['FENOMENA_WORK'])'''
colab['cells'].insert(1, code(colab_setup))


def _colab_replace(substr, old, new):
    hits = [i for i, c in enumerate(colab['cells']) if substr in src(c)]
    assert len(hits) == 1, (substr, hits)
    s = src(colab['cells'][hits[0]])
    assert s.count(old) == 1, (old, s.count(old))
    set_src(colab['cells'][hits[0]], s.replace(old, new))


# Mode ringan Colab (1x T4, 2 CPU): DINOv2 global saja (tanpa DINOv3 & tile) agar selesai ±1–1,5 jam.
_colab_replace("USE_DINOV3 = True", "USE_DINOV3 = True ",
               "USE_DINOV3 = os.environ.get('FENOMENA_LIGHT', '0') != '1'  # Colab ringan: OFF. ")
_colab_replace("USE_TILES = not FAST", "USE_TILES = not FAST\n",
               "USE_TILES = not FAST and os.environ.get('FENOMENA_LIGHT', '0') != '1'   # Colab ringan: tanpa tile\n")
colab['metadata']['accelerator'] = 'GPU'
colab['metadata']['colab'] = {'provenance': [], 'gpuType': 'T4'}
(OUT / 'Datavidia_Task2_Notebook_FarelV4RS_Colab.ipynb').write_text(json.dumps(colab, indent=1, ensure_ascii=False), encoding='utf-8')
print('OK', [p.name for p in OUT.iterdir()])
