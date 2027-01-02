"""v10-RARE: v9-CCA + prior kelas langka pada batas LP penamaan.

Sumber : farel_v9/Datavidia_Task2_Notebook_FarelV9CCA_{Kaggle,Colab}.ipynb (jalankan patch8.py lalu patch9.py dulu)
Keluaran: farel_v10/Datavidia_Task2_Notebook_FarelV10RARE_{Kaggle,Colab}.ipynb
"""
import json, copy
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
OUT = ROOT / 'farel_v10'
OUT.mkdir(exist_ok=True)
SRC = {k: ROOT / 'farel_v9' / f'Datavidia_Task2_Notebook_FarelV9CCA_{k}.ipynb' for k in ('Kaggle', 'Colab')}


def src(c):
    return ''.join(c['source'])


def set_src(c, s):
    lines = s.split('\n')
    c['source'] = [l + '\n' for l in lines[:-1]] + [lines[-1]]


def md(s):
    c = {'cell_type': 'markdown', 'metadata': {}, 'source': []}
    set_src(c, s)
    return c


HEADER = """# Datavidia 11.0 — Task 2 · notebook tim (Farel) + v4-RS + v8-ENS + v9-CCA + **v10-RARE**

**Perubahan v10-RARE (di atas v9-CCA):** hanya batas porsi kelas pada LP penamaan klaster.
- Petunjuk resmi: semua-`Earthquake` ≈ 0,06 Macro F1 → Earthquake ±22% (batas 18–26%, sama seperti sebelumnya).
- Pernyataan resmi: kelas **tidak seimbang** dan **kelas langka menentukan pemenang**. Pengetahuan domain tentang
  ketersediaan citra satelit resolusi sangat tinggi pasca-bencana: kejadian badai tropis dan kebakaran lahan jauh lebih
  sering terekam daripada tsunami, erupsi gunung api yang mengenai permukiman, dan ledakan besar. Maka batas LP:
  Fire & Hurricane 15–35%, Tsunami/Volcano/Explosion 4–12% (sebelumnya semua kelas non-gempa 6–28%).
- Bukti, bobot `RS_CLASS_TERMS`, ruang CCA, ensemble, classifier sama dengan v9. Artefak berawalan `v10_`.
  Batas ini ditetapkan dari teks resmi + pengetahuan domain, bukan dari skor leaderboard atau label.

---
"""

LP_OLD = """RS_FRAC_LO = np.array([0.18, 0.06, 0.06, 0.06, 0.06, 0.06])
RS_FRAC_HI = np.array([0.26, 0.28, 0.28, 0.28, 0.28, 0.28])
"""
LP_NEW = LP_OLD + """if RARE_PRIOR:   # v10-RARE: kelas langka (Tsunami, Volcano, Explosion) 4–12%; Fire & Hurricane 15–35%
    RS_FRAC_LO = np.array([0.18, 0.15, 0.15, 0.04, 0.04, 0.04])
    RS_FRAC_HI = np.array([0.26, 0.35, 0.35, 0.12, 0.12, 0.12])
"""
CFG_OLD = "ART_PREFIX = ('v9_' if USE_CCA_EVENTS else 'v8_') if NAMING_ENS else ''   # artefak tiap versi terpisah\n"
CFG_NEW = ("RARE_PRIOR = True                  # v10-RARE: batas LP kelas langka (lihat sel bukti adegan)\n"
           "ART_PREFIX = ('v10_' if RARE_PRIOR else 'v9_' if USE_CCA_EVENTS else 'v8_') if NAMING_ENS else ''\n")
NAMING_OLD = "              'use_cca_events': bool(cca_model is not None),"
NAMING_NEW = ("              'use_cca_events': bool(cca_model is not None), 'rare_prior': RARE_PRIOR,\n"
              "              'frac_lo': RS_FRAC_LO.tolist(), 'frac_hi': RS_FRAC_HI.tolist(),")
DOC = """### Tambahan v10-RARE
Batas porsi kelas LP: Earthquake 18–26% (petunjuk resmi), Fire & Hurricane 15–35%, Tsunami/Volcano/Explosion 4–12%
(pernyataan resmi "kelas tidak seimbang, kelas langka menentukan pemenang" + pengetahuan domain tentang frekuensi
kejadian yang terekam citra resolusi sangat tinggi). Tidak ada model/bobot baru. Artefak berawalan `v10_`."""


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
        '# Datavidia 11.0 — Task 2 · notebook tim (Farel) + v4-RS + v8-ENS + **v9-CCA**', '## Catatan v9-CCA', 1))
    replace(find("USE_CCA_EVENTS = True"), CFG_OLD, CFG_NEW)
    replace(find("RS_FRAC_LO = np.array("), LP_OLD, LP_NEW)
    replace(find("def run_train() -> dict:"), NAMING_OLD, NAMING_NEW)
    cells.append(md(DOC))
    return nb


for kind, path in SRC.items():
    nb = json.loads(path.read_text(encoding='utf-8'))
    dst = OUT / f'Datavidia_Task2_Notebook_FarelV10RARE_{kind}.ipynb'
    dst.write_text(json.dumps(patch(nb), indent=1, ensure_ascii=False), encoding='utf-8')
    print('wrote', dst)
