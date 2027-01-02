"""Generate Penjelasan_Dataset_Task2.pdf (dataset explanation, internal team use)."""
import os
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image as PI
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import cm

T = os.environ['TEMP'] + '/claude_s'
BASE = r'C:\backup file d\lomba\task 2 arka'
OUT = BASE + r'\Penjelasan_Dataset_Task2.pdf'
d = pd.read_csv(BASE + r'\work_local\eda0.csv')

fig, ax = plt.subplots(2, 3, figsize=(11, 6))
items = [('border', 'Fraksi border hitam (warp)'), ('cloudish', 'Fraksi awan sintetis'),
         ('stripe', 'Intensitas scanline'), ('sp', 'Fraksi noise salt-and-pepper'),
         ('L', 'Kecerahan rata-rata L*'), ('lapvar', 'Ketajaman (log var Laplacian)')]
for a, (c, t) in zip(ax.ravel(), items):
    a.hist(d[f'{c}_pre'], bins=40, alpha=.6, label='pre', color='#4c72b0')
    a.hist(d[f'{c}_post'], bins=40, alpha=.6, label='post', color='#dd8452')
    a.set_title(t, fontsize=10)
    a.legend(fontsize=8)
plt.tight_layout()
plt.savefig(T + '/fig_hist.png', dpi=130)
plt.close()

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].scatter(d.a_pre, d.b_pre, s=3, alpha=.4, label='pre')
ax[0].scatter(d.a_post, d.b_post, s=3, alpha=.4, label='post')
ax[0].set_xlabel('a* rata-rata')
ax[0].set_ylabel('b* rata-rata')
ax[0].set_title('Sebaran rona warna per citra (CIELAB)')
ax[0].legend()
ax[1].scatter(d.L_pre, d.L_post, s=3, alpha=.4, color='#55a868')
ax[1].plot([0, 100], [0, 100], 'k--', lw=1)
ax[1].set_xlabel('L* pre')
ax[1].set_ylabel('L* post')
ax[1].set_title('Kecerahan pre vs post (pasangan sama)')
plt.tight_layout()
plt.savefig(T + '/fig_color.png', dpi=130)
plt.close()

ss = getSampleStyleSheet()
H1 = ParagraphStyle('h1', parent=ss['Heading1'], fontSize=16, spaceAfter=8)
H2 = ParagraphStyle('h2', parent=ss['Heading2'], fontSize=12.5, spaceBefore=8, spaceAfter=4)
P = ParagraphStyle('p', parent=ss['BodyText'], fontSize=9.5, leading=13.5)
C = ParagraphStyle('c', parent=P, fontSize=8, textColor=colors.grey, alignment=1)
CELL = ParagraphStyle('cell', parent=P, fontSize=8.5, leading=11)


def tbl(rows, w):
    rows = [[Paragraph(str(x), CELL) for x in r] for r in rows]
    t = Table(rows, colWidths=w)
    t.setStyle(TableStyle([('GRID', (0, 0), (-1, -1), .4, colors.grey),
                           ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e8eef7')),
                           ('VALIGN', (0, 0), (-1, -1), 'TOP')]))
    return t


def img(p, w):
    im = PI.open(p)
    r = im.size[1] / im.size[0]
    return Image(p, width=w, height=w * r)


W = 17.5 * cm
s = [Paragraph('Penjelasan Dataset - Datavidia 11.0 Task 2', H1),
     Paragraph('Klasifikasi fenomena bencana dari pasangan citra udara pre/post (dokumen internal tim)', P),
     Spacer(1, 8),
     Paragraph('1. Ringkasan tugas', H2),
     Paragraph('Setiap sampel adalah sepasang citra udara/satelit: <b>pre.jpg</b> (sebelum kejadian) dan <b>post.jpg</b> '
               '(sesudah kejadian). Tugasnya menebak jenis fenomena tiap pasangan dari 6 kelas: Earthquake, Fire, '
               'Hurricane, Tsunami, Volcano, Explosion. <b>Tidak ada data latih berlabel</b>: seluruh 3.180 pasangan adalah '
               'data uji, sehingga pendekatannya harus <i>unsupervised</i> (clustering + penamaan klaster oleh model). '
               'Metrik: <b>Macro F1</b> (rata-rata F1 tiap kelas; kelas yang tidak pernah diprediksi bernilai F1 = 0). '
               'Leaderboard publik +/-30% sampel acak, privat +/-70%.', P),
     Paragraph('2. Struktur berkas', H2),
     tbl([['Komponen', 'Isi'],
          ['task-2-datavidia-11-0.zip', '1,49 GB; 6.361 berkas'],
          ['Task-2/Fenomena/&lt;Id&gt;/pre.jpg, post.jpg', '3.180 folder; Id = 12 karakter heksadesimal, unik'],
          ['Task-2/sample_submission.csv', 'Kolom Id, Phenomenon (contoh berisi "Earthquake" semua); 3.180 baris'],
          ['Ukuran citra', 'Semua 1024 x 1024 piksel, RGB JPEG'],
          ['Ukuran berkas', 'pre rata-rata 262 KB (41-524 KB); post rata-rata 257 KB (38-524 KB); total +/-1,6 GB']],
         [6.5 * cm, 11 * cm]),
     Paragraph('3. Kelas dan deskripsi', H2),
     tbl([['Kelas', 'Deskripsi', 'Ciri visual yang diharapkan'],
          ['Earthquake', 'Guncangan akibat pelepasan energi di kerak bumi; pola kerusakan membentang luas',
           'Kawasan terbangun padat, bangunan runtuh tersebar'],
          ['Fire', 'Kebakaran vegetasi/lahan/bangunan; area terbakar gelap dan gersang', 'Vegetasi hilang, area hangus gelap'],
          ['Hurricane', 'Badai tropis berangin kencang; merontokkan vegetasi, merusak struktur tersebar',
           'Permukiman bervegetasi, atap/pohon rusak, genangan'],
          ['Tsunami', 'Gelombang laut menggenangi daratan; mengubah garis pantai, menyeret material',
           'Pesisir, air, lumpur/sedimen, puing'],
          ['Volcano', 'Letusan gunung api; material vulkanik menutupi permukiman dan lahan',
           'Lahan gundul, lava gelap / abu kelabu akromatik'],
          ['Explosion', 'Ledakan besar merusak area sekitar titik kejadian secara radiatif',
           'Kawasan terbangun/industri, kerusakan memusat']],
         [2.4 * cm, 8 * cm, 7.1 * cm]),
     Paragraph('4. Contoh pasangan citra', H2),
     img(T + '/grid1.jpg', W),
     Paragraph('Gambar 1. 16 pasangan acak (kiri = pre, kanan = post): rona warna acak, awan, border hitam, scanline.', C),
     PageBreak(),
     Paragraph('5. Kerusakan (augmentasi) yang sengaja ditambahkan', H2),
     Paragraph('Citra lomba dirusak secara sintetis agar tidak bisa diselesaikan dengan fitur warna sederhana:', P),
     tbl([['Jenis kerusakan', 'Bukti / statistik'],
          ['Warp perspektif (border hitam)', 'Fraksi border rata-rata 3,7% (pre) / 3,9% (post); 7-8% citra punya border &gt; 10%, maks. 86%'],
          ['Awan sintetis', 'Rata-rata 1,3% / 1,6% piksel; 8-9% citra punya awan &gt; 5%, maks. +/-78%'],
          ['Scanline / garis horizontal', '+/-36% citra punya intensitas garis tinggi (&gt; 2)'],
          ['Noise salt-and-pepper', '+/-29-30% citra mengandung noise impuls yang terdeteksi'],
          ['Rona warna acak per kanal', 'a*/b* rata-rata tersebar -37..+37 (Gambar 3): vegetasi bisa tampak pink/ungu/biru'],
          ['Citra grayscale', '+/-8-9% citra (pre maupun post) tidak berwarna'],
          ['Blur / beda ketajaman', 'Sebaran log-var Laplacian lebar (1,8-7,1)'],
          ['Pasangan tidak sejajar', 'Post sering diputar/di-flip/beda sudut pandang; registrasi SIFT hanya +/-7-11% berhasil']],
         [5.5 * cm, 12 * cm]),
     Spacer(1, 6),
     img(T + '/fig_hist.png', W),
     Paragraph('Gambar 2. Distribusi indikator kerusakan untuk citra pre dan post.', C),
     img(T + '/fig_color.png', W * 0.9),
     Paragraph('Gambar 3. Kiri: rona warna rata-rata tiap citra menyebar sangat lebar (tint acak). Kanan: kecerahan pre dan '
               'post dari pasangan yang sama hampir tidak berkorelasi.', C),
     PageBreak(),
     Paragraph('6. Normalisasi warna (auto-levels per kanal)', H2),
     Paragraph('Rona acak bekerja per kanal (gain/offset), sehingga peregangan persentil 1-99 per kanal pada piksel valid '
               'mengembalikan warna yang mendekati alami (vegetasi kembali hijau). Ini dasar perbaikan utama pipeline v2.', P),
     img(T + '/autolev.jpg', W * 0.85),
     Paragraph('Gambar 4. Per baris: pre asli, pre ternormalisasi, post asli, post ternormalisasi (versi eksplorasi; di '
               'notebook final mask border memakai komponen terhubung ke tepi sehingga area gelap di tengah tidak terhapus).', C),
     PageBreak(),
     Paragraph('7. Pasangan yang tidak sejajar', H2),
     img(T + '/failreg.jpg', W),
     Paragraph('Gambar 5. Contoh pasangan gagal registrasi: post diputar/di-flip, sudut pandang berbeda, atau potongan area '
               'lain dari kejadian yang sama. Implikasi: fitur perubahan piksel-ke-piksel tidak andal; konteks adegan dan '
               'tampilan citra post lebih informatif.', C),
     Paragraph('8. Struktur laten (embedding DINOv2)', H2),
     Paragraph('Embedding DINOv2 ViT-L/14 (pre + post) di-cluster dengan KMeans. Silhouette rendah (0,03-0,06 untuk K = 6-30): '
               'tidak ada pemisahan alami yang tegas. Klaster cenderung mengelompok menurut <b>tipe adegan/kejadian</b> '
               '(permukiman pesisir berkanal, kota padat, hutan, lahan pertanian, lahan gundul/batuan); tetangga terdekat sering '
               'berasal dari kejadian yang sama (gaya atap, vegetasi, tata kota serupa) walau bukan lokasi yang sama.', P),
     img(T + '/ov_a.jpg', W),
     Paragraph('Gambar 6. Contoh 8 klaster DINOv2 (K = 16), 7 pasangan per klaster.', C),
     Paragraph('9. Implikasi untuk pemodelan', H2)]
for t in ['Wajib preprocessing: mask border, median filter, destripe, auto-levels per kanal, mask awan.',
          'Encoder pure-vision kuat (DINOv2-L, DINOv3-L SAT) + TTA orientasi karena pasangan bisa diputar/di-flip.',
          'Bukti kelas berbasis konteks adegan (vegetasi, bangunan, air, lahan gundul, saturasi) dan tampilan post, '
          'diagregasi per klaster agar noise per citra teredam.',
          'Macro F1 menghukum kelas yang hilang: penamaan klaster memakai LP dengan batas porsi per kelas (8-30%).',
          'Tidak ada label untuk validasi lokal: perbandingan antar-varian hanya lewat leaderboard (maks. 3 submission/hari), '
          'tanpa probing label.']:
    s.append(Paragraph('- ' + t, P))
SimpleDocTemplate(OUT, pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm, topMargin=1.5 * cm,
                  bottomMargin=1.5 * cm, title='Penjelasan Dataset Task 2').build(s)
print('ok', OUT)
