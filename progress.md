# Progress — Datavidia 11.0 Task 2 (Fenomena)

## Status: 28 Nov 2026 ±14:00 — **v4-RS = 0,29111 (terbaik)**. Sisa 3 submit. Urutan: v9-CCA → v10-RARE → (ditentukan).

### v9-CCA (`farel_v9/`, `python farel_v8_build/patch9.py` setelah patch8) — SUBMIT #1
- v8-ENS + klaster kejadian di ruang CCA pre↔post (self-supervised dari pasangan, tanpa label).
- Uji held-out (CCA dilatih separuh pasangan, diuji separuh lain, DINOv2): post sendiri di top-10 tetangga pre 79–81%
  (ruang PCA lama 58–59%); pre & post sepasang di klaster yang sama 65,5% vs 49,6% (K=30). Bukan artefak grayscale/awan
  (|korelasi| komponen dengan penanda artefak ≤ 0,07).
- Lokal: penamaan berubah ±25% vs v8; distribusi EQ 18 / FI 16 / HU 21 / TS 15 / VO 20 / EX 11 %.
- Uji: 19 self-test, run 60 pasang, jalur `infer` mereproduksi prediksi 100%. Artefak `v9_*`.

### v10-RARE (`farel_v10/`, `patch10.py`) — SUBMIT #2
- v9-CCA + batas LP: EQ 18–26%, Fire & HU 15–35%, TS/VO/EX 4–12% (teks resmi "kelas langka" + pengetahuan domain).
- Lokal: ±13% label berubah vs v9 (VO 20→11%, TS 15→12%; pindah ke Fire/HU). Artefak `v10_*`.

### Dicoba & dibuang (28 Nov)
- fMoW-RGB ViT-L (SatMAE++ fine-tune, `mubashir04/checkpoint_ViT-L_finetune_fmow_rgb`): kelas benar, tapi
  `debris_or_rubble`/`flooded_road` hampir tidak berubah pre→post (≤0,015; model berpusat objek) → tidak dipakai.
- Agregasi kuantil bukti perubahan, buang SAR/grayscale: ±2–3% label berubah → tidak dipakai.

### v8-ENS (`farel_v8/`, dibangun `python farel_v8_build/patch8.py` dari notebook v4-RS)
- Satu perubahan: penamaan klaster ensemble. Uji lokal tanpa label: dua seed KMeans (bukti & bobot sama) hanya
  sepakat ±75% per sampel → v4-RS ±25% ditentukan kebetulan seed. v8: 15 klasterisasi (K 24/30/36/42/48 × 3 seed),
  masing-masing dinamai LP v4-RS, lalu proporsi suara `V` → prior lunak `0,03 + 0,82·V`; pseudo-label bila V ≥ 0,67.
- Fitur, model, `RS_CLASS_TERMS`, batas LP, classifier tidak berubah → hash cache sama → run Colab pakai
  `work_farel_v4rs/artifacts` (tanpa ekstraksi DINO/RESISC45), ±15–25 menit. Artefak model berawalan `v8_`.
- Uji: 18 self-test lulus; run end-to-end 60 pasang lulus (cache dipakai, tidak ada ekstraksi ulang).
- Analisis lokal: penamaan v4-RS praktis ditentukan oleh *konteks adegan pre* (agregasi perubahan pakai kuantil atau
  buang SAR/grayscale hanya mengubah ±2–3% label). Artefak (SAR ±225, grayscale ±250 pasangan, berpasangan) tersebar
  merata antar klaster → bukan sumber error utama.
- Estimasi jujur: kenaikan kecil (±0,29 → 0,30–0,34), bisa juga turun bila seed v4 kebetulan bagus. 0,58 tidak realistis
  tanpa label; perbaikan semantik (mis. Tsunami=pesisir bukan wetland) mengubah ±13% label dan belum bisa divalidasi.
- Akmal v6-RS (`akmal/v3/`): ekstraksi ulang penuh (4-rotasi TTA 2× ViT-L + ConvNeXt-B ImageNet) ±3–4 jam, banyak
  perubahan sekaligus (v5-RS yang mirip turun ke 0,209) + kepala ImageNet = area abu-abu #1 → tidak disarankan hari ini.

## Status: 27 Nov 2026 — **Farel v4-RS sedang di-run user di Colab (mode penuh)**. Kuota GPU Kaggle habis.

### Run Colab Farel v4-RS (27 Nov) — checklist
- Notebook: `farel_v4rs/Datavidia_Task2_Notebook_FarelV4RS_Colab.ipynb`, Runtime T4 GPU, Run all.
- Data: `Drive Saya/arkavidia/task 2/Task-2/` (disalin sekali ke `/content/data/Task-2`).
- Output: `Drive Saya/arkavidia/task 2/work_farel_v4rs/submission.csv` + `artifacts/` (wajib dikumpulkan).
- Mode: **penuh** (`FENOMENA_LIGHT='0'`: DINOv2 + DINOv3 + tile, sama dengan pipeline Farel), estimasi ±3–3,5 jam.
  Bila kuota GPU Colab habis: set `FENOMENA_LIGHT='1'` (DINOv2 global saja, ±1–1,5 jam), Run all.
- Bila sesi putus: Run all lagi (cache chunk di Drive `work_farel_v4rs/artifacts/`).
- Penanda log: `all 16 self-tests passed` → `stage1 chunk x/13` → `stage2 ... chunk` → `v4-RS scene chunk` →
  `K=30; cluster -> class table` (user kirim screenshot untuk dicek) → `wrote .../submission.csv`.
- [ ] Run selesai tanpa error
- [ ] Tabel klaster → kelas dicek
- [ ] Submit `submission.csv` (maks. 3/hari) & catat skor di tabel Log
- [ ] Simpan `artifacts/` + notebook (ganti nama `NamaTim_Task2_Notebook.ipynb`) untuk pengumpulan

### Farel v4-RS (notebook Farel + perbaikan minimal) — YANG DISUBMIT BERIKUTNYA
- File: `farel_v4rs/Datavidia_Task2_Notebook_FarelV4RS_Kaggle.ipynb`, `..._Colab.ipynb` (dibangun oleh
  `python farel_v4rs_build/patch.py` dari `parel/datavidia_fenomena.ipynb`; sel baru di `farel_v4rs_build/rs_cell.py`).
- Perubahan: (1) bukti adegan citra satelit dari ConvNeXt-tiny RESISC45 publik (MIT,
  huggingface.co/JorjoPM/geospotter-convnext-weights) → `CLASS_TERMS` + penamaan LP (Earthquake 18–26% sesuai
  petunjuk resmi, lainnya 6–28%), K=30; (2) fix Akmal: registrasi coba post di-flip, PCA klaster tanpa whiten;
  (3) hanya `submission.csv`.
- Analisis lokal (K=30, tanpa label): adegan satelit konsisten per klaster (kota padat/komersial, industri,
  permukiman sedang+golf+mobile home, lahan basah→genangan, hutan→gersang). Penamaannya sangat berbeda dari v2/v3/Farel.
- Uji: 16 self-test lulus (termasuk registrasi cermin & penamaan RS); unit test sel RS lulus; uji integrasi kecil
  (60 pasang) train end-to-end lulus. Run penuh tidak bisa di laptop (RAM 8 GB) → dijalankan di Kaggle/Colab.
- Butuh Internet ON (bobot DINOv2/DINOv3 + RESISC45 dari HuggingFace).
- Estimasi jujur: belum terukur; harapan ±0,25–0,35, tidak dijamin.

### Log
| Tanggal | Kejadian | Skor publik |
|---|---|---|
| 26 Nov | v1 (notebook lama `datavidia_fenomena.ipynb`) | 0,17244 |
| 26 Nov | v2 selesai ditulis, uji FAST 300 pasang lulus. Siap di-run di Colab oleh user | – (belum submit) |
| 26 Nov | v2 run penuh (DINOv2+DINOv3) disubmit | **0,15305** (lebih jelek dari v1 & dari submission Farel) |
| 26 Nov | Akmal (`akmal/datavidia_task2_v3_kaggle.ipynb` = v2 + ensemble, 77% prediksi sama dengan v2) | **0,14575** |
| 26 Nov | v3 (`v3_notebooks/`): uji FAST train+infer lulus lokal; uji konsistensi → penamaannya mirip v2 (kemungkinan salah) | – (tidak disubmit) |
| 26 Nov | Classifier ImageNet-21k dicoba sebagai bukti adegan → tidak bermakna di citra udara | – |
| 27 Nov | Akmal kirim v4 (`akmal/datavidia_task2_v4_kaggle.ipynb`, 4 cacat struktural); belum di-run | – |
| 27 Nov | **Farel v4-RS** (`farel_v4rs/`): Farel + bukti adegan RESISC45 + LP (EQ 18–26%) + fix Akmal (flip, PCA tanpa whiten); 16 self-test + uji integrasi lulus | **0,29111** |
| 27–28 Nov | Akmal v5-RS (`akmal/v2/`, banyak perubahan sekaligus dari v4-RS) | 0,209 |
| 28 Nov | v8-ENS (`farel_v8/`): v4-RS + penamaan ensemble 15 klasterisasi | – (tidak disubmit; sudah termasuk di v9/v10) |
| 28 Nov | v9-CCA (`farel_v9/`): v8 + klaster kejadian di ruang CCA pre↔post | – (disubmit hanya bila teman beri jatah) |
| 28 Nov ±14:00 | **v10-RARE** (`farel_v10/`): v9 + batas LP kelas langka (TS/VO/EX 4–12%) — di-run user di Colab, jatah submit terakhir user | – (menunggu; estimasi 0,30–0,38, paling mungkin ±0,33) |
| 28 Nov | LB: top-100 ±0,50, top-1 ±0,85. Dicoba & dibuang: fMoW ViT-L, Incidents1M (sinyal lemah di citra satelit) | – |

**Final:** pilih skor tertinggi di antara v4-RS (0,29111), v10, dan v9 (bila disubmit). Kumpulkan notebook + artefak versi itu
(`v10_*` / `v9_*` di `work_farel_v4rs/artifacts/`; v4-RS: artefak tanpa awalan). Ganti nama notebook `NamaTim_Task2_Notebook.ipynb`.

### v3 — 26 Nov malam
**File:** `v3_notebooks/Datavidia_Task2_Notebook_v3_Kaggle.ipynb`, `v3_notebooks/Datavidia_Task2_Notebook_v3_Colab.ipynb`
(sumber: `v3_build/_*.py|md` → `nb_src.py` → `python v3_build/build.py`). Output hanya `submission.csv`;
model `artifacts/fenomena_v3_model.joblib`.

**Diagnosis 3 submission lama (semua ≈ acak 1/6):** penamaan klaster memakai fitur yang rusak oleh augmentasi:
warna/kecerahan absolut (rona acak), perubahan piksel via SIFT (hanya ±10% pasangan teregistrasi), dan detektor
"bangunan/air" relatif-per-citra (lahan pertanian & pegunungan terbaca "kota" → dinamai Explosion).

**Temuan EDA (tanpa label):**
- Klaster embedding warna+gray pre+post mengikuti kejadian: pre & post pasangan yang sama jatuh ke klaster yang sama ±54% (acak 5,5%).
- Awan sintetis membentuk klaster sendiri bila tidak di-mask → sekarang di-mask sebelum embedding.
- ±100–250 post berupa citra radar (SAR) dari kejadian berbeda-beda → dikecualikan dari deskriptor perubahan.
- Pencocokan patch pre↔post tahan rotasi berlaku untuk 100% pasangan (tanpa registrasi).

**Catatan jujur:** tidak ada label → skor hanya bisa diketahui lewat submit. Target 0,58 tidak bisa dijamin.

**Uji konsistensi dengan 3 skor lama (26 Nov ±23:30):** bila penamaan v3 dianggap benar, v2/Akmal seharusnya dapat
±0,40 — kenyataannya 0,15. Penamaan v3 banyak sama dengan v2/Akmal (klaster bervegetasi→Fire, berair→Tsunami, dst.),
jadi kemungkinan besar salah di bagian yang sama → estimasi v3 saat ini ±0,15–0,20. Inferensi Bayes per klaster dari
3 skor saja (tanpa prior fisik) memberi ekspektasi terbaik ±0,21 — informasinya lemah. Pelajaran: heuristik
"adegan → kelas" yang jelas (vegetasi=Fire, air=Tsunami) tampaknya tidak cocok dengan data ini.
Uji penuh lokal dihentikan (RAM laptop habis); notebook kini berhenti dengan error bila >1% citra gagal diproses.

**Aturan Task 2 (lihat `aturan/`):** menebak label dari skor leaderboard DILARANG → analisis Bayes di atas hanya
diagnosis, tidak dipakai di notebook. Model pretrained pure-vision dengan bobot publik boleh. Petunjuk resmi:
semua-"Earthquake" ≈ 0,06 → Earthquake ±22% data, kelas tidak seimbang.

**Uji classifier ImageNet-21k (convnext_base.fb_in22k, 26 Nov ±23:35):** pada citra udara keluarannya tidak bermakna
untuk bencana (top: sinkhole, swastika, oxbow, tract housing, crater) dan perubahan pre→post per klaster ≈ 0 →
tidak dipakai.

### Checklist run Colab
- [ ] Upload zip ke `Drive Saya/arkavidia/task 2/` sudah 100% selesai (di screenshot masih "Mengupload 1 item")
- [ ] Runtime → T4 GPU; cek log awal `gpus=1` (bila `gpus=0`, hentikan → pakai versi Kaggle)
- [ ] Run all, izinkan akses Drive, biarkan tab tetap terbuka
- [ ] Ambil `work_v2/submission.csv` → submit (maks. 3/hari)
- [ ] Simpan `work_v2/artifacts/fenomena_v2_model.joblib` (wajib dikumpulkan bersama notebook)
- [ ] Catat skor publik di tabel Log di atas

### Estimasi waktu run penuh (Colab T4): ±50–70 menit, maks. ±1,5 jam → jatah 3 jam cukup
Unzip ±3–5 mnt · tahap 1 CPU ±10–15 mnt · unduh bobot ±2–3 mnt · DINOv2 ±15–20 mnt · DINOv3 ±15–20 mnt · clustering + classifier ±1–2 mnt.
Bila sesi putus: Run all lagi, chunk yang sudah selesai dilewati (cache di `work_v2/cache/`).

### File baru
| File | Isi |
|---|---|
| `v2_notebooks/Datavidia_Task2_Notebook_Colab.ipynb` | Versi Colab (mount Drive, path `Drive Saya/arkavidia/task 2/`) |
| `v2_notebooks/Datavidia_Task2_Notebook_Kaggle.ipynb` | Versi Kaggle (Competition Data di `/kaggle/input`) |
| `Penjelasan_Dataset_Task2.pdf` | Penjelasan dataset (6 halaman, untuk internal tim / bahan write-up) |
| `v2_build/nb_src.py` | Sumber tunggal kedua notebook. Edit di sini, lalu `python v2_build/build.py` |
| `v2_build/make_pdf.py` | Generator PDF |

Sebelum dikumpulkan, ganti nama notebook jadi `NamaTim_Task2_Notebook.ipynb`.

### Cara run di Colab
1. Upload notebook Colab → Runtime → Change runtime type → **T4 GPU** → **Run all**.
2. Zip dibaca dari `Drive Saya/arkavidia/task 2/task-2-datavidia-11-0.zip` lalu diekstrak ke `/content/data`.
3. Output: `Drive Saya/arkavidia/task 2/work_v2/submission.csv`. Model: `work_v2/artifacts/fenomena_v2_model.joblib`.
4. Kalau sesi putus: Run all lagi. Chunk yang sudah selesai tidak diulang (cache di `work_v2/cache/`).
5. Perkiraan waktu di T4: ±50–70 menit (tahap 1 CPU ±11 menit, DINOv2 + DINOv3 masing-masing ±15–20 menit).
6. Mode inferensi tanpa training ulang: set `MODE = 'infer'` di sel setup.

### Cara run di Kaggle
GPU T4 x2, Add Data → Competition Data, Internet ON → Run all. Untuk `infer`: lampirkan Dataset berisi `artifacts/`.

### Temuan EDA (kenapa v1 dapat 0,172 ≈ tebakan acak)
- Tidak ada label sama sekali, jadi ini tugas unsupervised: clustering lalu penamaan klaster.
- Rona warna acak per kanal (pink/ungu/biru), awan, scanline, noise, blur, ±8–9% citra grayscale. Fitur warna v1 jadi tidak bermakna.
- **Pre/post sering tidak sejajar** (diputar, di-flip, potongan berbeda). Registrasi SIFT hanya berhasil ±7–11%, token DINO menambah ±2–9%. Fitur "perubahan" lemah.
- Klaster DINOv2 mengelompok per tipe adegan/kejadian (silhouette 0,03–0,06; tidak ada pemisahan tegas).

### Perubahan v2
1. Auto-levels per kanal (persentil 1–99), destripe, median, mask border & awan → warna alami kembali.
2. DINOv2-L/14 + DINOv3-L/16 SAT (publik, pure-vision, tanpa prompt) + TTA transpose (tahan rotasi/flip).
3. Peta perubahan di ruang token + registrasi cadangan via token DINO (mutual NN + RANSAC).
4. Bukti kelas lebih menekankan konteks adegan & tampilan post (vegetasi, bangunan, air, lahan gundul, saturasi, hangus, lumpur, abu).
5. Penamaan klaster pakai LP berimbang (tiap kelas 8–30%), bukan Hungarian.
6. Classifier self-training + kNN smoothing + minimal 5% per kelas.

### Pengujian
- Uji FAST (300 pasang) lokal di RTX 4050: lulus end-to-end dalam 5,9 menit. Distribusi prediksi: EQ 15%, Fire 17%, Hurricane 16%, Tsunami 11%, Volcano 24%, Explosion 17%.
- Run penuh 3.180 pasang **belum** dijalankan (akan dijalankan user di Colab).

### Catatan jujur soal target 0,59
- Tidak ada label, jadi skor **tidak bisa diukur secara lokal**. Satu-satunya cara tahu skornya adalah submit.
- Bagian paling berisiko adalah penamaan klaster (terutama Earthquake vs Explosion, karena keduanya sama-sama kawasan kota padat). Target 0,59 tidak bisa dijamin.
- Batas 3 submission/hari. Leaderboard hanya untuk membandingkan varian pipeline utuh, jangan untuk menebak label.

### Kepatuhan aturan
Tidak ada label manual/hardcode, tidak memakai LLM/VLM/CLIP/SAM/AutoML, dan tidak ada data eksternal berlabel. Bobot DINO bersumber publik dan dicantumkan, semua seed di-set, dan mode `infer` tersedia. Saat EDA saya melihat contoh citra untuk memahami data, tapi penamaan klaster di notebook sepenuhnya otomatis (bobot `CLASS_TERMS` diturunkan dari deskripsi kelas).

### Next step (setelah submit pertama)
- Bila skor masih rendah: coba `USE_DINOV3=False` atau ubah `K_LIST`/`CLASS_FRAC` sebagai varian (maks. 3 per hari).
- Write-up 1 (deadline 29 Nov): pakai isi PDF + bagian "Perubahan v2".

### 26 Nov — run Kaggle macet
- Log Kaggle: stage 2 selesai di ±2630 s, lalu tidak ada output sampai ±9900 s → deadlock di clustering (OpenMP/BLAS setelah fork pool + torch), bukan lambat.
- Fix: `threadpool_limits(1)` + `torch.set_num_threads(1)` setelah stage 2, plus log per langkah (bukti, PCA, K, LP, classifier). Notebook di-rebuild.
- Tes FAST lokal (300 pasang) dengan fix: lulus end-to-end 4,5 menit, semua log langkah muncul.

### 26 Nov — evaluasi setelah v2 gagal
- v2 (tulis ulang oleh Claude) = **0,15305**, lebih jelek dari notebook Farel `datavidia_fenomena.ipynb` = **0,17244**.
- Instruksi user dari awal: **kembangkan notebook Farel**, bukan tulis ulang. v2 melanggar itu. Mulai sekarang semua perubahan dilakukan di notebook Farel, satu perubahan per versi.
- Diagnosis: 0,15 dan 0,17 sama-sama di level tebakan acak (1/6 ≈ 0,167). Titik lemahnya **penamaan klaster → kelas** (sel 15 notebook Farel: `CLASS_TERMS` + z-score + Hungarian), bukan embedding/preprocessing.
- User sudah memberikan CSV v2 + CSV Farel ke **Akmal**. Sekarang menunggu Akmal submit.

### Next step (setelah Akmal submit)
1. Catat skor Akmal di tabel Log.
2. Bila skor Akmal > Farel: pelajari pendekatannya, jadikan baseline baru.
3. Bandingkan CSV v2 vs Farel vs Akmal (persentase kesepakatan, matriks kelas ketuker), tanpa perlu submit.
4. Untuk iterasi penamaan klaster tanpa GPU: butuh folder `artifacts/` (cache `part_*.npz`) dari run Farel. Bila tidak ada, ekstrak fitur lokal (±1 jam background).

### 28 Nov — sumber data Colab: kagglehub
- Salin data dari Drive sering gagal (gambar tidak lengkap). Sel 1 di notebook Colab v4rs/v8/v9/v10 sekarang mengunduh lewat `kagglehub.competition_download('task-2-datavidia-11-0')`, mengecek semua 3.180 pre/post (ukuran > 0), mengunduh ulang kalau belum lengkap (maks. 3x), lalu kembali ke salin Drive kalau Kaggle gagal.
- Butuh Colab Secrets `KAGGLE_USERNAME` + `KAGGLE_KEY` (atau `MyDrive/arkavidia/kaggle.json`), dan akunnya sudah Join Competition.
- Pipeline tidak berubah; cache `work_farel_v4rs/artifacts` di Drive tetap dipakai (hash fitur tidak bergantung pada path data).

### 28 Nov 14:10 — fix error sel 1 Colab (FileNotFoundError `d9083435f983/pre.jpg`)
- Penyebab: Colab Secrets Kaggle tidak ada (`SecretNotFoundError`) → jatuh ke salin Drive → satu gambar tidak terbaca di Drive → seluruh sel crash.
- Fix (`farel_v8_build/patch_colab_data.py`, dipasang di Colab v4rs/v8/v9/v10; pipeline/penamaan tidak berubah):
  urutan sumber data: data lokal sesi ini → kagglehub (Secrets `KAGGLE_USERNAME`+`KAGGLE_KEY` **atau** `KAGGLE_API_TOKEN`, atau `MyDrive/arkavidia/kaggle.json`) → zip kompetisi di Drive → salin folder Drive (retry per file, tidak crash).
  Gambar yang benar-benar tidak ada ditulis ke `MyDrive/arkavidia/task 2/missing_drive.txt`; kalau cache stage1/stage2 sudah ada di `work_farel_v4rs/artifacts`, run lanjut (gambar tidak dibaca ulang), kalau belum berhenti dengan pesan jelas.
  Diagnostik `feature_direction_test` melewati gambar yang tidak bisa dibaca.
- Diuji lokal dengan Drive tiruan: file hilang tanpa cache (stop jelas), dengan cache (lanjut), Drive lengkap, Run all ulang, zip di Drive — semua sesuai.

### 28 Nov 14:17 WIB — token Kaggle dites lokal
- Akun `cuvecl`, token baru `KGAT_...` (lihat `akr (2).png`) **jalan**: bisa lihat file kompetisi (sudah Join) dan daftar submission tim. CLI `kaggle` 2.2.5 + `kagglehub` 1.0.3 terpasang di Python lokal.
- Submission tim (WIB): 26/11 15:14 Farel 0,17244 · 26/11 20:14 v2 0,15305 · 26/11 21:30 Akmal v3 0,14575 · 27/11 10:24 v4-RS **0,29111** · 27/11 12:30 Akmal v5-RS 0,20307.
- Hari ini (UTC 28/11, reset 07:00 WIB) **belum ada submission** → v10 belum masuk. Kompetisi tutup ±23:00 WIB.
- Colab: isi Secret `KAGGLE_API_TOKEN` (Notebook access ON) atau taruh file `MyDrive/arkavidia/access_token` berisi token → sel 1 unduh via kagglehub.
