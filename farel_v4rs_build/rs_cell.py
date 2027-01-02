# ===================== v4-RS: bukti adegan citra satelit (pure-vision, bobot publik) =====================
# Model: ConvNeXt-tiny (timm `convnext_tiny.fb_in22k`) yang di-fine-tune pada NWPU-RESISC45 (45 kelas adegan citra
# satelit/udara) — https://huggingface.co/JorjoPM/geospotter-convnext-weights (lisensi MIT). Hanya inferensi, tanpa
# fine-tune ulang, tanpa prompt. Dipakai untuk bukti adegan: air/pesisir, permukiman padat, permukiman sedang/jarang,
# kawasan industri, vegetasi, lahan gersang — dan perubahannya dari pre ke post.
from concurrent.futures import ThreadPoolExecutor
from scipy.optimize import linprog

RS_REPO = 'JorjoPM/geospotter-convnext-weights'
RS_BACKBONE = 'convnext_tiny.fb_in22k'
RS_IMG = 448
RS_ART_CLASSES = ['cloud', 'sea_ice', 'snowberg']          # menangkap artefak (awan, blur/radar) -> dibuang
RS_GROUPS = {
    'water': ['beach', 'lake', 'river', 'wetland', 'island', 'harbor', 'ship'],
    'dense': ['dense_residential', 'commercial_area'],
    'suburb': ['medium_residential', 'sparse_residential', 'mobile_home_park', 'golf_course'],
    'industry': ['industrial_area', 'storage_tank', 'harbor', 'thermal_power_station', 'railway_station'],
    'veg': ['forest', 'chaparral', 'meadow'],
    'bare': ['desert', 'mountain', 'terrace'],
}
RS_FEATURES = ['rs_water', 'rs_dense', 'rs_suburb', 'rs_industry', 'rs_veg', 'rs_bare',
               'rs_water_gain', 'rs_veg_loss', 'rs_bare_gain', 'rs_struct_loss']
# Bobot tanda per kelas, dari deskripsi resmi panitia (adegan + perubahan):
RS_CLASS_TERMS = {
    # gempa: kawasan terbangun padat, kerusakan struktur membentang luas
    'Earthquake': {'rs_dense': 1.0, 'rs_struct_loss': 0.5, 'rs_veg': -0.5, 'rs_water': -0.5},
    # kebakaran: vegetasi hilang, area gelap & gersang
    'Fire': {'rs_veg_loss': 1.0, 'rs_bare_gain': 1.0, 'rs_veg': 0.25, 'rs_dense': -0.25},
    # badai tropis: permukiman bervegetasi, kerusakan tersebar, genangan
    'Hurricane': {'rs_suburb': 1.0, 'rs_water_gain': 0.5, 'rs_veg': 0.25, 'rs_bare': -0.5},
    # tsunami: pesisir/air, daratan tergenang, struktur terseret
    'Tsunami': {'rs_water': 1.0, 'rs_water_gain': 0.5, 'rs_struct_loss': 0.5, 'rs_suburb': 0.25},
    # gunung api: lahan gersang/pegunungan, material vulkanik menutupi lahan
    'Volcano': {'rs_bare': 1.0, 'rs_bare_gain': 0.5, 'rs_veg_loss': 0.25, 'rs_dense': -0.5, 'rs_suburb': -0.25},
    # ledakan: kawasan industri/terbangun, kerusakan di sekitar titik kejadian
    'Explosion': {'rs_industry': 1.0, 'rs_dense': 0.5, 'rs_struct_loss': 0.25, 'rs_veg': -0.5},
}
assert list(RS_CLASS_TERMS) == CLASSES
# Porsi kelas pada penamaan klaster. Petunjuk resmi (halaman Evaluation): submission berisi semua 'Earthquake'
# mendapat Macro F1 ~0,06 -> F1_EQ ~0,36 -> porsi Earthquake ~22%. Kelas lain: longgar 6–28%.
RS_FRAC_LO = np.array([0.18, 0.06, 0.06, 0.06, 0.06, 0.06])
RS_FRAC_HI = np.array([0.26, 0.28, 0.28, 0.28, 0.28, 0.28])
RS_HASH = config_hash({'v': 'rs-1', 'repo': RS_REPO, 'img': RS_IMG, 'views': 'full+4q+T'})


def _rs_border_valid(img: np.ndarray) -> np.ndarray:
    dark = cv2.medianBlur(img, 5).max(axis=2) <= 12
    lab, n = ndimage.label(dark)
    if n == 0:
        return np.ones(dark.shape, bool)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    b = np.isin(lab, edge[edge > 0])
    return cv2.erode((~b).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=3) > 0


def _rs_destripe(img: np.ndarray, valid: np.ndarray) -> np.ndarray:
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


def _rs_auto_levels(img: np.ndarray, m: np.ndarray) -> np.ndarray:
    if m.sum() < 500:
        return img
    f = img.astype(np.float32)
    sub = f[m]
    out = np.empty_like(f)
    for c in range(3):
        lo, hi = np.percentile(sub[:, c], (1, 99))
        out[..., c] = (f[..., c] - lo) * (255.0 / max(hi - lo, 255.0 / 4))
    return np.clip(out, 0, 255).astype(np.uint8)


def _rs_cloud_mask(img: np.ndarray, valid: np.ndarray) -> np.ndarray:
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


def _rs_prep(path: Path) -> np.ndarray:
    """median 3x3 -> 448 px -> mask border -> destripe -> auto-levels per kanal -> mask awan -> isi rata-rata."""
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise IOError(f'gagal membaca {path}')
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    im = cv2.medianBlur(im, 3)
    im = cv2.resize(im, (RS_IMG, RS_IMG), interpolation=cv2.INTER_AREA)
    v = _rs_border_valid(im)
    im = _rs_destripe(im, v)
    im = _rs_auto_levels(im, v)
    v = v & ~_rs_cloud_mask(im, v)
    fill = im[v].mean(0) if v.sum() > 100 else np.array([128, 128, 128])
    im[~v] = fill.astype(np.uint8)
    return im


class _RSConcatPool(nn.Module):
    def forward(self, x):
        return torch.cat([F.adaptive_max_pool2d(x, 1), F.adaptive_avg_pool2d(x, 1)], 1).flatten(1)


class _RSNet(nn.Module):
    def __init__(self, body: nn.Module, head: nn.Module):
        super().__init__()
        self.body, self.head = body, head

    def forward(self, x):
        return self.head(self.body.forward_features(x))


def load_rs_model() -> tuple:
    local = find_input_dir('geospotter/convnext_weights.pth')       # jalur offline: Dataset berisi folder geospotter/
    if local is not None:
        wdir, src = local / 'geospotter', f'offline {local / "geospotter"}'
    else:
        from huggingface_hub import hf_hub_download
        wdir = Path(hf_hub_download(RS_REPO, 'convnext_weights.pth')).parent
        hf_hub_download(RS_REPO, 'class_names.json')
        src = f'https://huggingface.co/{RS_REPO}'
    voc = json.loads((wdir / 'class_names.json').read_text())
    body = timm.create_model(RS_BACKBONE, pretrained=False, num_classes=0, global_pool='')
    head = nn.Sequential(_RSConcatPool(), nn.Identity(), nn.BatchNorm1d(1536), nn.Dropout(0.25),
                         nn.Linear(1536, 512, bias=False), nn.ReLU(), nn.BatchNorm1d(512), nn.Dropout(0.5),
                         nn.Linear(512, len(voc), bias=False))
    sd = torch.load(wdir / 'convnext_weights.pth', map_location='cpu', weights_only=True)
    body.load_state_dict({k[len('0.model.'):]: v for k, v in sd.items() if k.startswith('0.model.')}, strict=True)
    head.load_state_dict({k[2:]: v for k, v in sd.items() if k.startswith('1.')}, strict=True)
    log(f'v4-RS: model adegan {RS_BACKBONE} + kepala RESISC45 ({len(voc)} kelas) | {src}')
    return _RSNet(body, head).to(DEVICE).eval(), voc


@torch.inference_mode()
def _rs_probs(net: nn.Module, imgs: list) -> np.ndarray:
    """5 view (utuh + 4 kuadran, 224 px) x TTA transpose -> rata-rata probabilitas 45 kelas."""
    mean = torch.tensor(IMAGENET_DEFAULT_MEAN, device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_DEFAULT_STD, device=DEVICE).view(1, 3, 1, 1)
    x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).to(DEVICE).float() / 255.0
    full = F.interpolate(x, size=(224, 224), mode='bilinear', antialias=True, align_corners=False)
    h = RS_IMG // 2
    v = torch.stack([full, x[..., :h, :h], x[..., :h, h:], x[..., h:, :h], x[..., h:, h:]], 1).flatten(0, 1)
    v = (v - mean) / std
    with torch.autocast('cuda', dtype=torch.float16, enabled=DEVICE.type == 'cuda'):
        p = (net(v).float().softmax(-1) + net(v.transpose(-1, -2).contiguous()).float().softmax(-1)) / 2
    return p.view(len(imgs), 5, -1).mean(1).cpu().numpy()


def run_rs_scene(ids: list) -> tuple:
    """-> (P: N x 2 x 45 probabilitas adegan pre/post, voc). Cache per chunk seperti tahap lain."""
    cdir = ART / f'stage2_rs_{RS_HASH}'
    holder = {}

    def _load_one(p: Path) -> np.ndarray:
        try:
            return _rs_prep(p)
        except Exception as e:
            print(f'v4-RS: gagal memproses {p}: {type(e).__name__}: {e}', flush=True)
            return np.full((RS_IMG, RS_IMG, 3), 128, np.uint8)

    def chunk_fn(sub):
        if 'net' not in holder:
            holder['net'], holder['voc'] = load_rs_model()
        out = []
        with ThreadPoolExecutor(max(1, min(8, N_CPU))) as ex:
            for s in range(0, len(sub), 16):
                b = sub[s:s + 16]
                imgs = list(ex.map(_load_one, [FENOMENA_DIR / i / f'{w}.jpg' for i in b for w in ('pre', 'post')]))
                out.append(_rs_probs(holder['net'], imgs).reshape(len(b), 2, -1))
        return {'P': np.concatenate(out).astype(np.float16)}

    parts = run_chunked(ids, cdir, chunk_fn, desc='v4-RS scene', salt=RS_HASH)
    vfile = cdir / 'class_names.json'
    if 'voc' in holder:
        vfile.write_text(json.dumps(holder['voc']))
    if not vfile.exists():
        holder['net'], holder['voc'] = load_rs_model()
        vfile.write_text(json.dumps(holder['voc']))
    voc = json.loads(vfile.read_text())
    P = load_chunks(parts, ids)['P'].astype(np.float32)
    holder.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return P, voc


_RS_EV_CACHE = {}


def rs_evidence(ids: list) -> pd.DataFrame:
    """Bukti adegan per Id (mentah): komposisi adegan pre + perubahan pre->post."""
    key = _ids_digest(ids)
    if key in _RS_EV_CACHE:
        return _RS_EV_CACHE[key]
    P, voc = run_rs_scene(ids)
    keep = [i for i, v in enumerate(voc) if v not in RS_ART_CLASSES]
    Q = P[:, :, keep]
    Q = Q / (Q.sum(-1, keepdims=True) + 1e-9)
    kv = [voc[i] for i in keep]
    G = {g: Q[:, :, [kv.index(c) for c in cs]].sum(-1) for g, cs in RS_GROUPS.items()}
    ev = pd.DataFrame({
        'rs_water': G['water'][:, 0], 'rs_dense': G['dense'][:, 0], 'rs_suburb': G['suburb'][:, 0],
        'rs_industry': G['industry'][:, 0], 'rs_veg': G['veg'][:, 0], 'rs_bare': G['bare'][:, 0],
        'rs_water_gain': G['water'][:, 1] - G['water'][:, 0],
        'rs_veg_loss': G['veg'][:, 0] - G['veg'][:, 1],
        'rs_bare_gain': G['bare'][:, 1] - G['bare'][:, 0],
        'rs_struct_loss': (G['dense'][:, 0] + G['suburb'][:, 0]) - (G['dense'][:, 1] + G['suburb'][:, 1]),
    }, index=list(ids))
    _RS_EV_CACHE[key] = ev
    return ev


def assign_clusters_rs(ev_raw: pd.DataFrame, labels: np.ndarray) -> tuple:
    """Klaster -> kelas dari bukti adegan: rata-rata per klaster -> z antar-klaster -> skor kelas bertanda ->
    LP: maksimalkan total skor (ukuran x z), porsi tiap kelas dalam [RS_FRAC_LO, RS_FRAC_HI]."""
    k = int(labels.max()) + 1
    sizes = np.bincount(labels, minlength=k).astype(float)
    Cm = ev_raw[RS_FEATURES].groupby(np.asarray(labels)).mean().reindex(range(k))
    Zf = ((Cm - Cm.mean()) / (Cm.std() + 1e-9)).fillna(0.0).clip(-3, 3)
    S = np.stack([sum(w * Zf[f].to_numpy() for f, w in RS_CLASS_TERMS[c].items())
                  / sum(abs(w) for w in RS_CLASS_TERMS[c].values()) for c in CLASSES], 1)
    Zc = (S - S.mean(0)) / (S.std(0) + 1e-9)
    C, N = len(CLASSES), sizes.sum()
    cost = -(sizes[:, None] * Zc).ravel()
    A_eq = np.zeros((k, k * C))
    for c in range(k):
        A_eq[c, c * C:(c + 1) * C] = 1
    A_ub, b_ub = [], []
    for j in range(C):
        row = np.zeros(k * C)
        row[j::C] = sizes
        A_ub += [row, -row]
        b_ub += [RS_FRAC_HI[j] * N, -RS_FRAC_LO[j] * N]
    res = linprog(cost, A_ub=np.array(A_ub), b_ub=np.array(b_ub), A_eq=A_eq, b_eq=np.ones(k),
                  bounds=(0, 1), method='highs')
    cc = res.x.reshape(k, C).argmax(1) if res.status == 0 else Zc.argmax(1)
    if res.status != 0:
        log(f'v4-RS: LP tidak feasible ({res.message}); pakai argmax')
    for j in range(C):                       # tiap kelas minimal 1 klaster (Macro F1)
        if not (cc == j).any():
            cand = [c for c in np.argsort(-Zc[:, j]) if np.sum(cc == cc[c]) > 1]
            if cand:
                cc[cand[0]] = j
    tab = pd.concat([Cm.round(3), pd.DataFrame(Zc.round(2), columns=[f'z_{c}' for c in CLASSES])], axis=1)
    tab.insert(0, 'size', sizes.astype(int))
    tab.insert(1, 'class', [CLASSES[c] for c in cc])
    return cc, tab


@self_test
def test_assign_clusters_rs_all_classes():
    rng = np.random.default_rng(5)
    labels = np.repeat(np.arange(30), 30)
    ev = pd.DataFrame(rng.random((900, len(RS_FEATURES))), columns=RS_FEATURES)
    cc, _ = assign_clusters_rs(ev, labels)
    assert set(cc.tolist()) == set(range(6)), cc
