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
