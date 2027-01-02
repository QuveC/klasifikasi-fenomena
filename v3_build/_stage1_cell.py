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
