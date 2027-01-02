def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)


def pair_descriptors(Fe: dict, q: float = 0.25) -> pd.DataFrame:
    """Deskriptor per pasangan dari peta kemiripan patch + statistik piksel.
    Semua kontras dihitung relatif terhadap citra itu sendiri (kebal rona / kecerahan acak)."""
    sp, sq = Fe['stats_pre'].astype(np.float32), Fe['stats_post'].astype(np.float32)
    mp, mq = Fe['s_pre_map'].astype(np.float32), Fe['s_post_map'].astype(np.float32)
    rows = []
    yy, xx = np.indices((GRID, GRID))
    for i in range(len(sp)):
        r = {}
        for nm, st, s in (('pre', sp[i], mp[i]), ('post', sq[i], mq[i])):
            v = (st[6] > 0.6) & (s > -0.5)
            if v.sum() < 32:
                v = np.ones_like(v)
            sv = s[v]
            r[f'sim_{nm}_mean'] = float(sv.mean())
            r[f'sim_{nm}_q10'] = float(np.quantile(sv, 0.1))
            for t in (0.3, 0.4, 0.5):
                r[f'nov_{nm}_{t}'] = float((sv < t).mean())
            thr = np.quantile(sv, q)
            nov, rest = v & (s <= thr), v & (s > thr)
            for ci, c in enumerate(STAT_KEYS[:6]):
                x = st[ci]
                r[f'{nm}_{c}'] = float(x[v].mean())
                if nov.sum() > 3 and rest.sum() > 3:
                    r[f'd_{nm}_{c}'] = float((x[nov].mean() - x[rest].mean()) / (x[v].std() + 1e-3))
                else:
                    r[f'd_{nm}_{c}'] = 0.0
            w = np.clip(thr - s, 0, None) * v
            if w.sum() > 1e-6:
                cy, cx = (w * yy).sum() / w.sum(), (w * xx).sum() / w.sum()
                d2 = (yy - cy) ** 2 + (xx - cx) ** 2
                r[f'conc_{nm}'] = float(1 - np.sqrt((w * d2).sum() / w.sum()) / np.sqrt(d2[v].mean() + 1e-6))
            else:
                r[f'conc_{nm}'] = 0.0
            r[f'smooth_{nm}'] = float((st[1][v] < 0.025).mean())
        rows.append(r)
    return pd.DataFrame(rows)


def assign_clusters_lp(Zc: np.ndarray, sizes: np.ndarray, frac: tuple) -> np.ndarray:
    """Klaster -> kelas: maksimalkan total skor (ukuran x z-skor), tiap kelas mendapat porsi frac[0]..frac[1]."""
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


def knn_graph(Z: np.ndarray, Zref: np.ndarray, k: int, self_ref: bool) -> tuple:
    idx = np.empty((len(Z), k), np.int64)
    wts = np.empty((len(Z), k), np.float32)
    for s in range(0, len(Z), 1024):
        sim = Z[s:s + 1024] @ Zref.T
        if self_ref:
            sim[np.arange(sim.shape[0]), np.arange(s, s + sim.shape[0])] = -np.inf
        top = np.argpartition(-sim, k, axis=1)[:, :k]
        val = np.take_along_axis(sim, top, axis=1)
        w = np.exp(5.0 * np.clip(val, -1, 1))
        idx[s:s + 1024], wts[s:s + 1024] = top, w / w.sum(1, keepdims=True)
    return idx, wts


def balance_bias(logp: np.ndarray, min_f: float, max_f: float, step: float = 0.02, iters: int = 2000) -> np.ndarray:
    b = np.zeros(logp.shape[1])
    for _ in range(iters):
        share = np.bincount((logp + b).argmax(1), minlength=logp.shape[1]) / len(logp)
        low, high = share < min_f, share > max_f
        if not low.any() and not high.any():
            break
        b[low] += step
        b[high] -= step
    return b
