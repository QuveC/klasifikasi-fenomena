"""Ganti sel 1 (setup Colab) di semua notebook Farel Colab + buat diagnostik arah fitur tahan gambar hilang.

Penyebab error 28 Nov 14:08: Colab Secrets Kaggle tidak ada -> jatuh ke salin Drive -> satu file
(`d9083435f983/pre.jpg`) tidak terbaca di Drive -> FileNotFoundError mematikan seluruh sel.
Pipeline (fitur, model, penamaan) tidak diubah.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NBS = [
    ROOT / 'farel_v4rs' / 'Datavidia_Task2_Notebook_FarelV4RS_Colab.ipynb',
    ROOT / 'farel_v8' / 'Datavidia_Task2_Notebook_FarelV8ENS_Colab.ipynb',
    ROOT / 'farel_v9' / 'Datavidia_Task2_Notebook_FarelV9CCA_Colab.ipynb',
    ROOT / 'farel_v10' / 'Datavidia_Task2_Notebook_FarelV10RARE_Colab.ipynb',
]

CELL1 = r'''# ===================== SETUP GOOGLE COLAB (khusus versi Colab) =====================
# Runtime -> Change runtime type -> T4 GPU, lalu Runtime -> Run all.
# Sumber data dicoba berurutan (otomatis, berhenti di yang pertama lengkap):
#   1) data lokal sesi ini yang sudah lengkap (Run all ulang tidak menyalin lagi)
#   2) Kaggle via kagglehub (paling andal; butuh kredensial, lihat bawah)
#   3) file .zip kompetisi di Drive (mis. MyDrive/arkavidia/task 2/task-2-datavidia-11-0.zip)
#   4) salin folder Drive Task-2/Fenomena (ulang per file; gambar yang benar-benar tidak ada dilaporkan)
# Kredensial Kaggle (pilih salah satu):
#   a) Colab Secrets (ikon kunci di sidebar kiri), nyalakan "Notebook access" tiap secret:
#        KAGGLE_USERNAME + KAGGLE_KEY  (isi kaggle.json dari "Create Legacy API Key"), ATAU
#        KAGGLE_API_TOKEN              (token baru "KGAT_..." dari "Generate New Token")
#   b) upload kaggle.json ke Drive: MyDrive/arkavidia/kaggle.json
#   Akun Kaggle itu harus sudah "Join Competition" / terima aturan (kalau belum -> error 403).
import os, sys, json, time, shutil, zipfile, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from google.colab import drive
drive.mount('/content/drive')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'timm>=1.0.20'], check=False)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'kagglehub'], check=False)

DRIVE_DIR = Path('/content/drive/MyDrive/arkavidia/task 2')     # Drive Saya / arkavidia / task 2 (output + cadangan data)
WORK_DIR = DRIVE_DIR / 'work_farel_v4rs'                        # hasil: submission.csv + artifacts/ (cache fitur)
COMPETITION = 'task-2-datavidia-11-0'
LOCAL_ROOT = Path('/content/data')


def _check_data(root):
    """Cari folder berisi sample_submission.csv + Fenomena/ (maks. 2 level di bawah root) -> (folder, ids, hilang).
    Bila ada beberapa kandidat, yang lengkap diutamakan, lalu yang paling sedikit gambar hilang."""
    root, best = Path(root), (None, [], [])
    if not root.is_dir():
        return best
    for p in [root, *sorted(root.glob('*')), *sorted(root.glob('*/*'))]:
        if (p / 'sample_submission.csv').is_file() and (p / 'Fenomena').is_dir():
            ids = [l.split(',')[0].strip() for l in (p / 'sample_submission.csv').read_text().splitlines()[1:] if l.strip()]
            bad = [f'{i}/{w}' for i in ids for w in ('pre.jpg', 'post.jpg')
                   if not (p / 'Fenomena' / i / w).is_file() or (p / 'Fenomena' / i / w).stat().st_size == 0]
            if ids and not bad:
                return p, ids, bad
            if best[0] is None or len(bad) < len(best[2]):
                best = (p, ids, bad)
    return best


def _secret(name):
    try:
        from google.colab import userdata
        v = userdata.get(name)
        return v.strip() if v and v.strip() else None
    except Exception:        # SecretNotFoundError / NotebookAccessError -> anggap tidak ada
        return None


def _kaggle_creds():
    if os.environ.get('KAGGLE_API_TOKEN') or (os.environ.get('KAGGLE_USERNAME') and os.environ.get('KAGGLE_KEY')):
        return True
    tok, u, k = _secret('KAGGLE_API_TOKEN'), _secret('KAGGLE_USERNAME'), _secret('KAGGLE_KEY')
    if k and k.startswith('KGAT_') and not tok:
        tok = k                                                   # token baru dimasukkan ke KAGGLE_KEY
    if tok:
        os.environ['KAGGLE_API_TOKEN'] = tok
    if u and k:
        os.environ['KAGGLE_USERNAME'], os.environ['KAGGLE_KEY'] = u, k
    if tok or (u and k):
        print('kredensial Kaggle: Colab Secrets', '(KAGGLE_API_TOKEN)' if tok else '(KAGGLE_USERNAME/KAGGLE_KEY)')
        return True
    for f in (DRIVE_DIR.parent / 'kaggle.json', DRIVE_DIR / 'kaggle.json', Path.home() / '.kaggle' / 'kaggle.json'):
        if f.is_file():
            d = json.loads(f.read_text())
            os.environ['KAGGLE_USERNAME'], os.environ['KAGGLE_KEY'] = d['username'].strip(), d['key'].strip()
            print('kredensial Kaggle dari', f)
            return True
    for f in (DRIVE_DIR.parent / 'access_token', Path.home() / '.kaggle' / 'access_token'):
        if f.is_file() and f.read_text().strip():
            os.environ['KAGGLE_API_TOKEN'] = f.read_text().strip()
            print('kredensial Kaggle dari', f)
            return True
    print('!! Kredensial Kaggle tidak ada (Secrets KAGGLE_USERNAME+KAGGLE_KEY / KAGGLE_API_TOKEN, '
          'atau MyDrive/arkavidia/kaggle.json).')
    return False


def _from_kaggle():
    if not _kaggle_creds():
        return None
    try:
        import kagglehub
        for attempt in range(3):
            print(f'kagglehub: unduh {COMPETITION} (percobaan {attempt + 1}/3, ~1,6 GB) ...', flush=True)
            path = kagglehub.competition_download(COMPETITION, force_download=attempt > 0)
            root, ids, bad = _check_data(path)
            if root is not None and ids and not bad:
                return root
            print(f'  data belum lengkap di {path}: folder_ok={root is not None}, id={len(ids)}, '
                  f'gambar hilang/kosong={len(bad)} {bad[:3]} -> unduh ulang')
    except Exception as e:
        print('!! kagglehub gagal:', repr(e)[:500])
        print('   (401 = kredensial salah, 403 = belum Join Competition / terima aturan)')
    return None


def _from_drive_zip():
    zips = []
    for d in (DRIVE_DIR, DRIVE_DIR / 'Task-2', DRIVE_DIR.parent, Path('/content/drive/MyDrive')):
        if d.is_dir():
            zips += [z for z in sorted(d.glob('*.zip'))
                     if any(t in z.name.lower() for t in ('datavidia', 'task-2', 'task_2', 'fenomena'))]
    for z in zips:
        try:
            print(f'zip di Drive: {z} ({z.stat().st_size / 1e9:.2f} GB) -> salin ke lokal + ekstrak ...', flush=True)
            out = LOCAL_ROOT / 'zip'
            LOCAL_ROOT.mkdir(parents=True, exist_ok=True)
            lz = LOCAL_ROOT / 'kompetisi.zip'
            shutil.copy(z, lz)
            with zipfile.ZipFile(lz) as zf:
                zf.extractall(out)
            lz.unlink()
            root, ids, bad = _check_data(out)
            if root is not None and ids and not bad:
                return root
            print(f'  zip tidak lengkap: id={len(ids)}, hilang={len(bad)} {bad[:3]}')
        except Exception as e:
            print('!! zip gagal:', repr(e)[:300])
    return None


def _drive_copy_one(src, dst):
    """Satu file dari Drive. FUSE Drive kadang belum 'melihat' file di folder besar -> listdir, tunggu, ulang."""
    tmp = dst.with_name(dst.name + '.tmp')
    for attempt in range(6):
        try:
            shutil.copy(src, tmp)
            os.replace(tmp, dst)
            return True
        except OSError:
            try:
                os.listdir(src.parent)
            except OSError:
                pass
            time.sleep(min(2 ** attempt, 10))
    return False


def _from_drive_folder():
    src = None
    if (DRIVE_DIR / 'Task-2' / 'sample_submission.csv').exists() and (DRIVE_DIR / 'Task-2' / 'Fenomena').is_dir():
        src = DRIVE_DIR / 'Task-2'
    else:
        for p in sorted((DRIVE_DIR / 'Task-2').glob('*/sample_submission.csv')):
            if (p.parent / 'Fenomena').is_dir():
                src = p.parent
                break
    assert src is not None, f'Folder Task-2 (berisi Fenomena/ + sample_submission.csv) tidak ditemukan di {DRIVE_DIR}'
    local = LOCAL_ROOT / 'Task-2'
    ids = [l.split(',')[0].strip() for l in (src / 'sample_submission.csv').read_text().splitlines()[1:] if l.strip()]
    (local / 'Fenomena').mkdir(parents=True, exist_ok=True)

    def _cp(i):
        d = local / 'Fenomena' / i
        d.mkdir(exist_ok=True)
        fail = []
        for w in ('pre.jpg', 'post.jpg'):
            if (d / w).is_file() and (d / w).stat().st_size > 0:
                continue
            if not _drive_copy_one(src / 'Fenomena' / i / w, d / w):
                fail.append(f'{i}/{w}')
        return fail

    print(f'menyalin {len(ids)} pasangan dari Drive ke {local} (file yang sudah ada dilewati) ...', flush=True)
    failed = []
    with ThreadPoolExecutor(16) as ex:
        for n, f in enumerate(ex.map(_cp, ids), 1):
            failed += f
            if n % 500 == 0 or n == len(ids):
                print(f'  {n}/{len(ids)}  (gagal sejauh ini: {len(failed)})', flush=True)
    shutil.copy(src / 'sample_submission.csv', local / 'sample_submission.csv')
    if failed:                                                     # putaran kedua, satu per satu, lebih sabar
        print(f'ulang {len(failed)} file yang gagal ...', flush=True)
        for f in failed:
            i, w = f.split('/')
            _drive_copy_one(src / 'Fenomena' / i / w, local / 'Fenomena' / i / w)
    return local


DATA_DIR = None   # folder berisi Fenomena/ + sample_submission.csv
_root, _ids, _bad = _check_data(LOCAL_ROOT)
if _root is not None and _ids and not _bad:
    DATA_DIR = _root
    print(f'data lokal sesi ini sudah lengkap: {DATA_DIR}')
for _src in (_from_kaggle, _from_drive_zip):
    if DATA_DIR is None:
        DATA_DIR = _src()
if DATA_DIR is None:
    print('-> pakai cara lama: salin folder dari Drive')
    _local = _from_drive_folder()
    _root, _ids, _bad = _check_data(_local)
    if _bad:
        (DRIVE_DIR / 'missing_drive.txt').write_text('\n'.join(_bad) + '\n')
        _art = WORK_DIR / 'artifacts'
        _cache = all(any(_art.glob(g)) for g in ('stage1_pixel_*.parquet', 'stage1_maps_*.npz', 'stage2_*.npz'))
        _head = {i for i in _ids[:50]}
        _head_ok = not any(b.split('/')[0] in _head for b in _bad)
        print(f'!! {len(_bad)} gambar TIDAK ADA di Drive (upload belum lengkap), mis. {_bad[:5]}')
        print(f'   daftar lengkap: {DRIVE_DIR / "missing_drive.txt"}')
        if _cache and _head_ok and len(_bad) <= 200:
            print('   Cache fitur stage1/stage2 sudah ada di Drive -> gambar tidak dibaca ulang, lanjut.')
            print('   (Bila nanti muncul "cannot read ..." berarti cache tidak cocok: isi Kaggle Secrets lalu Run all.)')
        else:
            raise RuntimeError(
                f'Data Drive belum lengkap ({len(_bad)} gambar hilang) dan cache fitur belum ada. Solusi tercepat: '
                'isi Colab Secrets KAGGLE_USERNAME + KAGGLE_KEY (atau KAGGLE_API_TOKEN), nyalakan Notebook access, '
                'lalu Runtime -> Run all. Alternatif: upload task-2-datavidia-11-0.zip ke MyDrive/arkavidia/task 2/.')
    DATA_DIR = _root

# Mode penuh (default): pipeline Farel lengkap (DINOv2 + DINOv3 + tile), ±2–3 jam di 1x T4. Bila sesi putus,
# Run all lagi: chunk yang sudah selesai tersimpan di Drive dan tidak diulang.
# Isi '1' untuk mode ringan (DINOv2 global saja, tanpa DINOv3 & tile, ±1–1,5 jam) bila waktu/GPU terbatas.
os.environ['FENOMENA_LIGHT'] = '0'
os.environ['FENOMENA_INPUT'] = str(DATA_DIR.parent)
os.environ['DATA_ROOT'] = str(DATA_DIR)                          # notebook langsung pakai folder ini
os.environ['FENOMENA_WORK'] = str(WORK_DIR)
WORK_DIR.mkdir(parents=True, exist_ok=True)
print('data =', DATA_DIR, '| output =', os.environ['FENOMENA_WORK'])
'''

DIR_OLD = "        pre = prep(FENOMENA_DIR / id_ / 'pre.jpg')\n        img, m = pre['img'], pre['valid'] & ~pre['cloud']\n"
DIR_NEW = ("        try:\n"
           "            pre = prep(FENOMENA_DIR / id_ / 'pre.jpg')\n"
           "        except IOError:                       # gambar tidak tersedia -> lewati (diagnostik saja)\n"
           "            continue\n"
           "        img, m = pre['img'], pre['valid'] & ~pre['cloud']\n")


def to_source(text):
    lines = text.splitlines(keepends=True)
    return lines


for nb_path in NBS:
    nb = json.loads(nb_path.read_text(encoding='utf-8'))
    c1 = nb['cells'][1]
    assert c1['cell_type'] == 'code' and 'SETUP GOOGLE COLAB' in ''.join(c1['source']), nb_path
    c1['source'] = to_source(CELL1)
    c1['outputs'], c1['execution_count'] = [], None
    hits = 0
    for c in nb['cells']:
        s = ''.join(c['source'])
        if c['cell_type'] == 'code' and 'def feature_direction_test' in s:
            if DIR_NEW not in s:
                assert s.count(DIR_OLD) == 1, nb_path
                c['source'] = to_source(s.replace(DIR_OLD, DIR_NEW))
            hits += 1
    assert hits == 1, (nb_path, hits)
    nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print('patched', nb_path.relative_to(ROOT))
