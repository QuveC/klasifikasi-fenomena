"""v9-CCA: v8-ENS + klasterisasi kejadian di ruang CCA pre<->post (self-supervised dari struktur pasangan).

Sumber : farel_v8/Datavidia_Task2_Notebook_FarelV8ENS_{Kaggle,Colab}.ipynb  (jalankan patch8.py dulu)
Keluaran: farel_v9/Datavidia_Task2_Notebook_FarelV9CCA_{Kaggle,Colab}.ipynb
Fitur/model/bukti/bobot/LP/classifier sama dengan v8 -> run Colab tetap memakai cache work_farel_v4rs/artifacts.
"""
import json, copy
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
OUT = ROOT / 'farel_v9'
OUT.mkdir(exist_ok=True)
SRC = {k: ROOT / 'farel_v8' / f'Datavidia_Task2_Notebook_FarelV8ENS_{k}.ipynb' for k in ('Kaggle', 'Colab')}


def src(c):
    return ''.join(c['source'])


def set_src(c, s):
    lines = s.split('\n')
    c['source'] = [l + '\n' for l in lines[:-1]] + [lines[-1]]


def md(s):
    c = {'cell_type': 'markdown', 'metadata': {}, 'source': []}
    set_src(c, s)
    return c


HEADER = """# Datavidia 11.0 — Task 2 · notebook tim (Farel) + v4-RS + v8-ENS + **v9-CCA**

**Perubahan v9-CCA (di atas v8-ENS):** hanya ruang tempat klaster kejadian dibentuk.
- Setiap pasangan memberi dua pandangan dari **lokasi yang sama** (pre & post). Canonical Correlation Analysis (CCA)
  antara embedding pre dan post (DINOv2 + DINOv3, `mean` + `cls`) mencari arah yang sama-sama dimiliki pre & post dari
  lokasi yang sama — yaitu identitas lokasi/kejadian — dan menekan arah yang berbeda antar waktu (augmentasi rona,
  awan, kerusakan). Ini self-supervised dari struktur pasangan; **tidak memakai label apa pun**.
- Klasterisasi kejadian (ensemble 15 KMeans v8) dijalankan di ruang CCA 64-dimensi (rata-rata proyeksi pre & post).
- Uji tanpa label (DINOv2, CCA dilatih pada separuh pasangan, diuji pada separuh lainnya): post milik pasangan sendiri
  masuk 10 tetangga terdekat pre-nya 79–81% (ruang PCA lama 58–59%); pre & post pasangan yang sama jatuh ke klaster yang
  sama 65,5% pada K=30 (ruang PCA lama 49,6%). Artinya klaster lebih mengikuti kejadian.
- Bukti adegan, `RS_CLASS_TERMS`, LP, ensemble penamaan, dan classifier sama dengan v8. Artefak berawalan `v9_`.

---
"""

CFG_OLD = "ART_PREFIX = 'v8_' if NAMING_ENS else ''   # artefak model v8 tidak menimpa artefak v4-RS\n"
CFG_NEW = ("USE_CCA_EVENTS = True              # v9-CCA: klaster kejadian di ruang CCA pre<->post (tanpa label)\n"
           "CCA_PCA_DIM, CCA_DIM, CCA_REG = 256, 64, 0.2   # v9-CCA: PCA awal, dimensi kanonik, regularisasi kovarians\n"
           "ART_PREFIX = ('v9_' if USE_CCA_EVENTS else 'v8_') if NAMING_ENS else ''   # artefak tiap versi terpisah\n")

CCA_CODE = '''

# ===================== v9-CCA: ruang kejadian dari korelasi kanonik pre <-> post =====================
def _l2n(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)


def _cca_views(emb: dict) -> tuple:
    """(Xp, Xq): pandangan pre & post per pasangan = [mean, cls] tiap backbone (dinormalisasi L2)."""
    bs = [b for b in emb if b != 'in1k']
    P = [np.concatenate([_l2n(emb[b]['mean_pre']), _l2n(emb[b]['cls_pre'])], 1) / np.sqrt(2) for b in bs]
    Q = [np.concatenate([_l2n(emb[b]['mean_post']), _l2n(emb[b]['cls_post'])], 1) / np.sqrt(2) for b in bs]
    return np.concatenate(P, 1) / np.sqrt(len(bs)), np.concatenate(Q, 1) / np.sqrt(len(bs))


def _isqrt(C: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh(C)
    return (V / np.sqrt(np.maximum(w, 1e-8))) @ V.T


def fit_cca_space(emb: dict) -> tuple:
    """Fit PCA (pre+post bersama) -> CCA teregularisasi pre vs post. -> (model dict, Z ruang kejadian)."""
    Xp, Xq = _cca_views(emb)
    n_comp = min(CCA_PCA_DIM, 2 * len(Xp) - 1, Xp.shape[1])
    pca = PCA(n_components=n_comp, random_state=SEED).fit(np.concatenate([Xp, Xq]))
    Ap, Aq = pca.transform(Xp), pca.transform(Xq)
    mp, mq = Ap.mean(0), Aq.mean(0)
    A, B = Ap - mp, Aq - mq
    n = len(A)
    Cpp, Cqq, Cpq = A.T @ A / n, B.T @ B / n, A.T @ B / n
    Cpp += CCA_REG * np.trace(Cpp) / len(Cpp) * np.eye(len(Cpp))
    Cqq += CCA_REG * np.trace(Cqq) / len(Cqq) * np.eye(len(Cqq))
    Wp, Wq = _isqrt(Cpp), _isqrt(Cqq)
    U, s, Vt = np.linalg.svd(Wp @ Cpq @ Wq)
    d = min(CCA_DIM, len(s))
    model = {'pca': pca, 'mp': mp, 'mq': mq, 'Pp': (Wp @ U)[:, :d], 'Pq': (Wq @ Vt.T)[:, :d], 'corr': s[:d]}
    return model, cca_transform(model, emb)


def cca_transform(model: dict, emb: dict, parts: bool = False):
    Xp, Xq = _cca_views(emb)
    Cp = _l2n((model['pca'].transform(Xp) - model['mp']) @ model['Pp'])
    Cq = _l2n((model['pca'].transform(Xq) - model['mq']) @ model['Pq'])
    Z = _l2n(Cp + Cq)
    return (Z, Cp, Cq) if parts else Z


def cca_diagnostics(model: dict, emb: dict, Z_old: np.ndarray, k: int = 30) -> None:
    """Tanpa label: seberapa sering pre & post pasangan yang sama jatuh ke klaster yang sama (ruang CCA vs ruang lama)."""
    _, Cp, Cq = cca_transform(model, emb, parts=True)
    km = KMeans(k, n_init=3, random_state=SEED).fit(np.concatenate([Cp, Cq]))
    same_cca = float(np.mean(km.predict(Cp) == km.predict(Cq)))
    Xp, Xq = _cca_views(emb)
    pc = PCA(n_components=min(64, Xp.shape[1]), random_state=SEED).fit(np.concatenate([Xp, Xq]))
    Bp, Bq = _l2n(pc.transform(Xp)), _l2n(pc.transform(Xq))
    kb = KMeans(k, n_init=3, random_state=SEED).fit(np.concatenate([Bp, Bq]))
    same_pca = float(np.mean(kb.predict(Bp) == kb.predict(Bq)))
    S = Cp @ Cq.T
    top10 = float(np.mean((S > np.diag(S)[:, None]).sum(1) < 10))
    log(f'v9-CCA: korelasi kanonik {np.round(model["corr"][:5], 3).tolist()} ... {model["corr"][-1]:.3f}; '
        f'pre&post pasangan sama satu klaster (K={k}): CCA {100 * same_cca:.1f}% vs PCA {100 * same_pca:.1f}%; '
        f'post sendiri di top-10 tetangga pre: {100 * top10:.1f}%')


@self_test
def test_cca_space_recovers_location():
    rng = np.random.default_rng(21)
    n, d = 600, 48
    loc = rng.normal(size=(n, 12))                       # identitas lokasi bersama
    Mp, Mq = rng.normal(size=(12, d)), rng.normal(size=(12, d))
    nuis = rng.normal(size=(n, 6)) @ rng.normal(size=(6, d)) * 3.0   # gangguan kuat hanya di post
    pre = loc @ Mp + 0.5 * rng.normal(size=(n, d))
    post = loc @ Mq + nuis + 0.5 * rng.normal(size=(n, d))
    emb = {'x': {'mean_pre': pre, 'cls_pre': pre, 'mean_post': post, 'cls_post': post}}
    global CCA_PCA_DIM, CCA_DIM
    old = (CCA_PCA_DIM, CCA_DIM)
    CCA_PCA_DIM, CCA_DIM = 40, 12
    try:
        model, Z = fit_cca_space(emb)
        _, Cp, Cq = cca_transform(model, emb, parts=True)
        S = Cp @ Cq.T
        hit = np.mean(S.argmax(1) == np.arange(n))
        assert Z.shape == (n, 12) and np.isfinite(Z).all() and hit > 0.5, hit
    finally:
        CCA_PCA_DIM, CCA_DIM = old
'''

TRAIN_OLD = """    kms, ccs, V = [], [], None
    if NAMING_ENS:   # v8-ENS: 15 klasterisasi, masing-masing dinamai dengan LP v4-RS, lalu rata-rata suara
        kms, ccs, V = ensemble_naming(Z, ev_raw)
        ref = next((i for i, m in enumerate(kms) if m.n_clusters == 30), 0)   # klasterisasi acuan (laporan)
        km = kms[ref]
        k, labels, conf = km.n_clusters, km.predict(Z), membership_conf(km, Z)"""
TRAIN_NEW = """    kms, ccs, V, cca_model = [], [], None, None
    if NAMING_ENS and USE_CCA_EVENTS:   # v9-CCA: klaster kejadian dibentuk di ruang CCA pre<->post
        cca_model, Zev = fit_cca_space(emb)
        cca_diagnostics(cca_model, emb, Z)
        Z = Zev
    if NAMING_ENS:   # v8-ENS: 15 klasterisasi, masing-masing dinamai dengan LP v4-RS, lalu rata-rata suara
        kms, ccs, V = ensemble_naming(Z, ev_raw)
        ref = next((i for i, m in enumerate(kms) if m.n_clusters == 30), 0)   # klasterisasi acuan (laporan)
        km = kms[ref]
        k, labels, conf = km.n_clusters, km.predict(Z), membership_conf(km, Z)"""

SAVE_OLD = "    joblib.dump(kms, ART / f'{ART_PREFIX}kmeans_ens.joblib')\n"
SAVE_NEW = ("    joblib.dump(kms, ART / f'{ART_PREFIX}kmeans_ens.joblib')\n"
            "    if cca_model is not None:\n"
            "        joblib.dump(cca_model, ART / f'{ART_PREFIX}cca.joblib')\n")
NAMING_OLD = "              'naming_ens': NAMING_ENS, 'ens_cluster_classes': [c.tolist() for c in ccs],"
NAMING_NEW = ("              'naming_ens': NAMING_ENS, 'ens_cluster_classes': [c.tolist() for c in ccs],\n"
              "              'use_cca_events': bool(cca_model is not None),")

INFER_OLD = """    Z = pca_transform(pca, scene_matrix(emb))
    labels = km.predict(Z)"""
INFER_NEW = """    Z = pca_transform(pca, scene_matrix(emb))
    if cfg.get('use_cca_events', False):   # v9-CCA: ruang kejadian tersimpan (tanpa fitting)
        Z = cca_transform(joblib.load(model_dir / f'{ART_PREFIX}cca.joblib'), emb)
    labels = km.predict(Z)"""

DOC = """### Tambahan v9-CCA — ruang kejadian
Tidak ada bobot/model baru. `fit_cca_space`: PCA (256) atas embedding pre & post bersama, lalu CCA teregularisasi
(reg 0,2) antara pandangan pre dan post dari pasangan yang sama; 64 arah kanonik pertama, ruang kejadian =
normalisasi(proyeksi pre + proyeksi post). Pasangan pre/post diberikan oleh struktur data (folder `<Id>/`), bukan label.
Referensi: Hotelling, H. (1936). *Relations between two sets of variates*. Biometrika 28(3/4).
Artefak tambahan: `v9_cca.joblib`; artefak lain berawalan `v9_` (`v9_stage4_naming.json`, `v9_pca.joblib`,
`v9_kmeans.joblib`, `v9_kmeans_ens.joblib`, `v9_pca_clf.joblib`, `v9_clf.joblib`)."""


def patch(nb: dict) -> dict:
    nb = copy.deepcopy(nb)
    cells = nb['cells']
    for c in cells:
        if c['cell_type'] == 'code':
            c['outputs'], c['execution_count'] = [], None

    def find(substr):
        hits = [i for i, c in enumerate(cells) if substr in src(c)]
        assert len(hits) == 1, (substr, hits)
        return hits[0]

    def replace(i, old, new, count=1):
        s = src(cells[i])
        assert s.count(old) == count, (i, old[:70], s.count(old))
        set_src(cells[i], s.replace(old, new))

    set_src(cells[0], HEADER + src(cells[0]).replace(
        '# Datavidia 11.0 — Task 2 · notebook tim (Farel) + **v4-RS** + **v8-ENS**', '## Catatan v8-ENS', 1))
    replace(find("ENS_K_LIST = [24, 30, 36, 42, 48]"), CFG_OLD, CFG_NEW)
    i18 = find("def ensemble_naming(")
    set_src(cells[i18], src(cells[i18]) + CCA_CODE)
    i24 = find("def run_train() -> dict:")
    replace(i24, TRAIN_OLD, TRAIN_NEW)
    replace(i24, SAVE_OLD, SAVE_NEW)
    replace(i24, NAMING_OLD, NAMING_NEW)
    replace(i24, INFER_OLD, INFER_NEW)
    replace(i24, "+ ([ART_PREFIX + 'kmeans_ens.joblib'] if NAMING_ENS else [])",
            "+ ([ART_PREFIX + 'kmeans_ens.joblib'] if NAMING_ENS else []) \\\n"
            "    + ([ART_PREFIX + 'cca.joblib'] if NAMING_ENS and USE_CCA_EVENTS else [])")
    replace(i24, "    assert cfg.get('naming_ens', False) == NAMING_ENS, 'set NAMING_ENS as in training'",
            "    assert cfg.get('naming_ens', False) == NAMING_ENS, 'set NAMING_ENS as in training'\n"
            "    assert cfg.get('use_cca_events', False) == (NAMING_ENS and USE_CCA_EVENTS), 'set USE_CCA_EVENTS as in training'")
    cells.append(md(DOC))
    return nb


for kind, path in SRC.items():
    nb = json.loads(path.read_text(encoding='utf-8'))
    out = patch(nb)
    dst = OUT / f'Datavidia_Task2_Notebook_FarelV9CCA_{kind}.ipynb'
    dst.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')
    print('wrote', dst)
