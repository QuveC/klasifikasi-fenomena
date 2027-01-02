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
