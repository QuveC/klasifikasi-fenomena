"""v8-ENS: notebook Farel v4-RS (skor publik 0,29111) + penamaan klaster ensemble. Perubahan minimal.

Sumber : farel_v4rs/Datavidia_Task2_Notebook_FarelV4RS_{Kaggle,Colab}.ipynb (versi yang menghasilkan 0,29111)
Keluaran: farel_v8/Datavidia_Task2_Notebook_FarelV8ENS_{Kaggle,Colab}.ipynb

Yang TIDAK berubah: preprocessing, registrasi, embedding DINOv2/DINOv3, model adegan RESISC45, bukti adegan,
RS_CLASS_TERMS, batas LP, classifier. Hash cache tahap 1 / 2 / 2b tidak berubah -> run ulang di Colab memakai cache
di Drive (work_farel_v4rs/artifacts) dan hanya menghitung ulang klasterisasi + penamaan + classifier.
"""
import json, copy
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
OUT = ROOT / 'farel_v8'
OUT.mkdir(exist_ok=True)
SRC = {'Kaggle': ROOT / 'farel_v4rs' / 'Datavidia_Task2_Notebook_FarelV4RS_Kaggle.ipynb',
       'Colab': ROOT / 'farel_v4rs' / 'Datavidia_Task2_Notebook_FarelV4RS_Colab.ipynb'}


def src(c):
    return ''.join(c['source'])


def set_src(c, s):
    lines = s.split('\n')
    c['source'] = [l + '\n' for l in lines[:-1]] + [lines[-1]]


def md(s):
    c = {'cell_type': 'markdown', 'metadata': {}, 'source': []}
    set_src(c, s)
    return c


HEADER = """# Datavidia 11.0 — Task 2 · notebook tim (Farel) + **v4-RS** + **v8-ENS**

**Perubahan v8-ENS (dibanding v4-RS, skor publik 0,29111):** hanya cara klaster dinamai. Fitur, model, bukti adegan,
bobot `RS_CLASS_TERMS`, batas LP, dan classifier **sama persis** dengan v4-RS.
1. **Penamaan ensemble.** v4-RS menamai satu klasterisasi (K=30, satu seed). Uji tanpa label: dua seed KMeans yang
   berbeda dengan bukti & bobot yang sama hanya sepakat ±75% per sampel → ±25% label ditentukan oleh kebetulan seed.
   v8 menjalankan 15 klasterisasi (K ∈ {24, 30, 36, 42, 48} × 3 seed), menamai masing-masing dengan LP v4-RS yang sama,
   lalu tiap sampel mendapat **proporsi suara** per kelas `V` (rata-rata 15 penamaan). Ini murni pengurangan varians
   (bagging), bukan aturan penamaan baru.
2. **Prior lunak.** Prior klaster di probabilitas akhir menjadi `0,03 + 0,82·V` (sama persis dengan prior one-hot
   0,85/0,03 v4-RS bila semua penamaan sepakat). Pseudo-label classifier hanya dari sampel yang disepakati ≥ 2/3 penamaan.
3. Artefak model v8 disimpan dengan awalan `v8_` (artefak v4-RS tidak ditimpa). Keluaran tetap hanya **satu**
   `submission.csv`.

---
"""

CFG_OLD = """if USE_RS_SCENE:
    K_LIST = [30]                  # v4-RS: klaster kejadian lebih halus agar penamaan per kejadian
"""
CFG_NEW = CFG_OLD + """NAMING_ENS = True                  # v8-ENS: penamaan = rata-rata suara dari banyak klasterisasi (bagging)
ENS_K_LIST = [24, 30, 36, 42, 48]  # v8-ENS: K tiap anggota ensemble
ENS_SEEDS = 3                      # v8-ENS: seed KMeans per K -> 15 klasterisasi
ENS_AGREE = 0.67                   # v8-ENS: pseudo-label hanya bila >= 2/3 penamaan sepakat
ART_PREFIX = 'v8_' if NAMING_ENS else ''   # artefak model v8 tidak menimpa artefak v4-RS
"""

ENS_CODE = '''

# ===================== v8-ENS: penamaan klaster ensemble (bagging atas klasterisasi) =====================
def _pad_cc(cc: np.ndarray, k: int) -> np.ndarray:
    """assign_clusters_rs memberi kelas untuk klaster 0..max(label); bila klaster terakhir kosong, isi kelas terbanyak."""
    cc = np.asarray(cc, dtype=int)
    if len(cc) < k:
        cc = np.concatenate([cc, np.full(k - len(cc), np.bincount(cc, minlength=len(CLASSES)).argmax())])
    return cc


def ensemble_naming(Z: np.ndarray, ev_raw: pd.DataFrame, kms: Optional[list] = None,
                    cluster_classes: Optional[list] = None) -> tuple:
    """train (kms=None): fit KMeans untuk tiap K di ENS_K_LIST x ENS_SEEDS seed, namai tiap klasterisasi dengan
    assign_clusters_rs (bukti & LP v4-RS yang sama). infer: pakai kms + cluster_classes tersimpan (tanpa fitting).
    -> (kms, ccs, V); V[i, j] = proporsi penamaan yang memberi sampel i kelas j (baris berjumlah 1)."""
    fit = kms is None
    if fit:
        kms, ccs = [], []
        for k in ENS_K_LIST:
            if k >= len(Z):
                continue
            for s in range(ENS_SEEDS):
                km = KMeans(k, n_init=4, random_state=SEED + 1000 * s + k).fit(Z)
                cc, _ = assign_clusters_rs(ev_raw, km.predict(Z))
                kms.append(km)
                ccs.append(_pad_cc(cc, k))
    else:
        ccs = [_pad_cc(c, km.n_clusters) for km, c in zip(kms, cluster_classes)]
    assert len(kms) == len(ccs) and len(kms) > 0, 'ensemble kosong'
    V = np.zeros((len(Z), len(CLASSES)))
    for km, cc in zip(kms, ccs):
        V[np.arange(len(Z)), cc[km.predict(Z)]] += 1.0
    return kms, ccs, V / len(kms)


@self_test
def test_ensemble_naming_votes():
    rng = np.random.default_rng(11)
    Z = rng.normal(size=(400, 8))
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    ev = pd.DataFrame(rng.random((400, len(RS_FEATURES))), columns=RS_FEATURES)
    global ENS_K_LIST, ENS_SEEDS
    old = (ENS_K_LIST, ENS_SEEDS)
    ENS_K_LIST, ENS_SEEDS = [12, 18], 2
    try:
        kms, ccs, V = ensemble_naming(Z, ev)
        assert len(kms) == 4 and V.shape == (400, 6) and np.allclose(V.sum(1), 1.0), V.shape
        _, _, V2 = ensemble_naming(Z, ev, kms, [c.tolist() for c in ccs])     # jalur infer: hasil identik
        assert np.allclose(V, V2)
    finally:
        ENS_K_LIST, ENS_SEEDS = old
'''

SOFT_CODE = '''

def final_probs_soft(clf_p: np.ndarray, V: np.ndarray) -> np.ndarray:
    """v8-ENS: prior lunak dari proporsi suara V. Bila V one-hot -> identik dengan final_probs v4-RS (0,85 / 0,03)."""
    prior = 0.03 + 0.82 * V
    prior /= prior.sum(1, keepdims=True)
    return BLEND_CLF * clf_p + (1.0 - BLEND_CLF) * prior


@self_test
def test_final_probs_soft_matches_onehot():
    rng = np.random.default_rng(4)
    clf_p = rng.dirichlet(np.ones(6), 50)
    labels = rng.integers(0, 5, 50)
    cc = np.array([0, 2, 4, 5, 1])
    V = np.eye(6)[cc[labels]]
    assert np.allclose(final_probs_soft(clf_p, V), final_probs(clf_p, labels, cc))
'''

RUN_OLD_TRAIN = """    X = scene_matrix(emb)
    pca, Z = fit_pca(X)
    k, ktab = choose_k(Z, K_LIST, N_SEEDS)
    print(ktab.to_string(index=False))
    km, labels, conf = fit_kmeans(Z, k)
    cluster_class, ctab = assign_clusters_rs(ev_raw, labels) if USE_RS_SCENE else assign_clusters(S, labels)
    log(f'K={k}; cluster -> class table:')
    print(ctab.to_string())

    Xc, pca_c = clf_features(emb, ev)
    y, mask = pseudo_labels(labels, conf, cluster_class)
    log(f'pseudo-labels: {int(mask.sum())}/{len(mask)}')
    clf, P_clf = self_train(Xc, y, mask)
    P = final_probs(P_clf, labels, cluster_class)
    bias = balance_bias(np.log(P + 1e-6), MIN_CLASS_FRAC)
    pred = predict_labels(P, bias)

    joblib.dump(pca, ART / 'pca.joblib')
    joblib.dump(km, ART / 'kmeans.joblib')
    joblib.dump(pca_c, ART / 'pca_clf.joblib')
    joblib.dump(clf, ART / 'clf.joblib')
    naming = {'k': k, 'cluster_class': cluster_class.tolist(), 'scale_stats': scale_stats,"""

RUN_NEW_TRAIN = """    X = scene_matrix(emb)
    pca, Z = fit_pca(X)
    kms, ccs, V = [], [], None
    if NAMING_ENS:   # v8-ENS: 15 klasterisasi, masing-masing dinamai dengan LP v4-RS, lalu rata-rata suara
        kms, ccs, V = ensemble_naming(Z, ev_raw)
        ref = next((i for i, m in enumerate(kms) if m.n_clusters == 30), 0)   # klasterisasi acuan (laporan)
        km = kms[ref]
        k, labels, conf = km.n_clusters, km.predict(Z), membership_conf(km, Z)
        cluster_class = ccs[ref]
        _, ctab = assign_clusters_rs(ev_raw, labels)
        ktab = pd.DataFrame({'k': [m.n_clusters for m in kms],
                             'agree_with_ensemble_%': [round(100 * float(np.mean(c[m.predict(Z)] == V.argmax(1))), 1)
                                                       for m, c in zip(kms, ccs)]})
        print(ktab.to_string(index=False))
        log(f'v8-ENS: {len(kms)} penamaan; sepakat >= {ENS_AGREE:.2f}: {100 * np.mean(V.max(1) >= ENS_AGREE):.1f}% '
            f'sampel; distribusi suara terbanyak: '
            + ', '.join(f'{c} {100 * np.mean(V.argmax(1) == j):.1f}%' for j, c in enumerate(CLASSES)))
        log(f'klasterisasi acuan K={k}; cluster -> class table:')
        print(ctab.to_string())
    else:
        k, ktab = choose_k(Z, K_LIST, N_SEEDS)
        print(ktab.to_string(index=False))
        km, labels, conf = fit_kmeans(Z, k)
        cluster_class, ctab = assign_clusters_rs(ev_raw, labels) if USE_RS_SCENE else assign_clusters(S, labels)
        log(f'K={k}; cluster -> class table:')
        print(ctab.to_string())

    Xc, pca_c = clf_features(emb, ev)
    if NAMING_ENS:
        y, mask = V.argmax(1).astype(int), V.max(1) >= ENS_AGREE
    else:
        y, mask = pseudo_labels(labels, conf, cluster_class)
    log(f'pseudo-labels: {int(mask.sum())}/{len(mask)}')
    clf, P_clf = self_train(Xc, y, mask)
    P = final_probs_soft(P_clf, V) if NAMING_ENS else final_probs(P_clf, labels, cluster_class)
    bias = balance_bias(np.log(P + 1e-6), MIN_CLASS_FRAC)
    pred = predict_labels(P, bias)

    joblib.dump(pca, ART / f'{ART_PREFIX}pca.joblib')
    joblib.dump(km, ART / f'{ART_PREFIX}kmeans.joblib')
    joblib.dump(kms, ART / f'{ART_PREFIX}kmeans_ens.joblib')
    joblib.dump(pca_c, ART / f'{ART_PREFIX}pca_clf.joblib')
    joblib.dump(clf, ART / f'{ART_PREFIX}clf.joblib')
    naming = {'k': k, 'cluster_class': cluster_class.tolist(), 'scale_stats': scale_stats,
              'naming_ens': NAMING_ENS, 'ens_cluster_classes': [c.tolist() for c in ccs],"""

INFER_OLD = """    pca, km = joblib.load(model_dir / 'pca.joblib'), joblib.load(model_dir / 'kmeans.joblib')
    Z = pca_transform(pca, scene_matrix(emb))
    labels = km.predict(Z)
    conf = membership_conf(km, Z)
    cluster_class = np.array(cfg['cluster_class'])
    Xc, _ = clf_features(emb, ev, joblib.load(model_dir / 'pca_clf.joblib'))
    P_clf = joblib.load(model_dir / 'clf.joblib').predict_proba(Xc)
    P = final_probs(P_clf, labels, cluster_class)"""
INFER_NEW = """    pca, km = joblib.load(model_dir / f'{ART_PREFIX}pca.joblib'), joblib.load(model_dir / f'{ART_PREFIX}kmeans.joblib')
    Z = pca_transform(pca, scene_matrix(emb))
    labels = km.predict(Z)
    conf = membership_conf(km, Z)
    cluster_class = np.array(cfg['cluster_class'])
    Xc, _ = clf_features(emb, ev, joblib.load(model_dir / f'{ART_PREFIX}pca_clf.joblib'))
    P_clf = joblib.load(model_dir / f'{ART_PREFIX}clf.joblib').predict_proba(Xc)
    if cfg.get('naming_ens', False):     # v8-ENS: suara dari klasterisasi tersimpan (tanpa fitting)
        _, _, V = ensemble_naming(Z, None, joblib.load(model_dir / f'{ART_PREFIX}kmeans_ens.joblib'),
                                  cfg['ens_cluster_classes'])
        P = final_probs_soft(P_clf, V)
    else:
        P = final_probs(P_clf, labels, cluster_class)"""

DOC = """### Tambahan v8-ENS — penamaan ensemble
Tidak ada bobot/model baru. `ensemble_naming` menjalankan KMeans untuk K ∈ {24, 30, 36, 42, 48} × 3 seed pada ruang
klasterisasi yang sama (PCA embedding DINOv2/DINOv3), menamai tiap klasterisasi dengan `assign_clusters_rs` (bukti adegan
RESISC45 + `RS_CLASS_TERMS` + LP berimbang, identik dengan v4-RS), lalu menghitung proporsi suara per kelas untuk tiap
sampel. Proporsi suara menggantikan prior one-hot klaster tunggal; pseudo-label classifier hanya dari sampel yang
disepakati ≥ 2/3 penamaan. Semua deterministik (`SEED`), tanpa label manual, tanpa leaderboard.
Mode `infer`: memuat `v8_kmeans_ens.joblib` + `ens_cluster_classes` di `v8_stage4_naming.json` (tanpa fitting).
Artefak yang dikumpulkan untuk v8: `v8_stage4_naming.json`, `v8_pca.joblib`, `v8_kmeans.joblib`,
`v8_kmeans_ens.joblib`, `v8_pca_clf.joblib`, `v8_clf.joblib`."""


def patch(nb: dict, kind: str) -> dict:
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

    # 0) header
    set_src(cells[0], HEADER + src(cells[0]).replace(
        '# Datavidia 11.0 — Task 2 · notebook tim (Farel) + perbaikan **v4-RS**', '## Catatan v4-RS', 1))
    # 1) konfigurasi
    replace(find("K_LIST = [8, 12, 16, 20, 24, 30]"), CFG_OLD, CFG_NEW)
    # 2) fungsi ensemble (setelah sel bukti & penamaan)
    i18 = find("EV_RAW = ['dark_gain', 'veg_pre'")
    set_src(cells[i18], src(cells[i18]) + ENS_CODE)
    # 3) prior lunak (sel classifier)
    i20 = find("class EnsembleClf:")
    replace(i20, "\n\ndef predict_labels(", SOFT_CODE + "\n\ndef predict_labels(")
    # 4) orkestrasi
    i24 = find("def run_train() -> dict:")
    replace(i24, "MODEL_FILES = ['stage4_naming.json', 'pca.joblib', 'kmeans.joblib', 'pca_clf.joblib', 'clf.joblib']",
            "MODEL_FILES = [ART_PREFIX + f for f in ('stage4_naming.json', 'pca.joblib', 'kmeans.joblib', 'pca_clf.joblib',\n"
            "                                       'clf.joblib')] + ([ART_PREFIX + 'kmeans_ens.joblib'] if NAMING_ENS else [])")
    replace(i24, RUN_OLD_TRAIN, RUN_NEW_TRAIN)
    replace(i24, "    (ART / 'stage4_naming.json').write_text(json.dumps(naming, indent=1))\n"
                 "    np.savez(ART / 'stage5_probs.npz',",
            "    (ART / f'{ART_PREFIX}stage4_naming.json').write_text(json.dumps(naming, indent=1))\n"
            "    np.savez(ART / f'{ART_PREFIX}stage5_probs.npz', V=V if V is not None else np.zeros((0, len(CLASSES))),")
    replace(i24, "    cfg = json.loads((model_dir / 'stage4_naming.json').read_text())",
            "    cfg = json.loads((model_dir / f'{ART_PREFIX}stage4_naming.json').read_text())\n"
            "    assert cfg.get('naming_ens', False) == NAMING_ENS, 'set NAMING_ENS as in training'")
    replace(i24, INFER_OLD, INFER_NEW)
    replace(i24, "    MODEL_DIR = find_input_dir('stage4_naming.json') or ART",
            "    MODEL_DIR = find_input_dir(f'{ART_PREFIX}stage4_naming.json') or ART")
    # 5) dokumentasi
    cells.append(md(DOC))
    return nb


for kind, path in SRC.items():
    nb = json.loads(path.read_text(encoding='utf-8'))
    out = patch(nb, kind)
    dst = OUT / f'Datavidia_Task2_Notebook_FarelV8ENS_{kind}.ipynb'
    dst.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')
    print('wrote', dst)
