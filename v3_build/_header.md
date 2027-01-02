#%% md
# Datavidia 11.0 — Task 2: Klasifikasi Fenomena dari Pasangan Citra Pre/Post (pipeline v3)

**Masalah.** 3.180 pasang citra udara (`pre.jpg`, `post.jpg`) harus dikelompokkan ke 6 kelas
(`Earthquake`, `Fire`, `Hurricane`, `Tsunami`, `Volcano`, `Explosion`). **Tidak ada label sama sekali** → *unsupervised*.
Metrik: Macro F1.

**Evaluasi versi sebelumnya (v1 tim 0,172; v2 0,153; v2+ensemble 0,146 — semuanya ≈ tebakan acak 1/6).**
Ketiganya sama-sama lemah di langkah *penamaan klaster → kelas*:
1. fitur bukti berbasis warna/kecerahan absolut rusak oleh rona & kecerahan acak per citra;
2. fitur perubahan bergantung registrasi SIFT yang hanya berhasil ±10% pasangan;
3. detektor "bangunan/air" relatif-per-citra sehingga tidak sebanding antar-citra (lahan pertanian terbaca "kota").

**Perubahan utama v3:**
1. **Mask awan** sebelum embedding (awan sintetis tidak lagi membentuk klaster sendiri) + versi **grayscale ter-ekualisasi**.
2. **Pencocokan patch pre↔post tahan rotasi/flip** di ruang token DINOv2 → ukuran perubahan untuk **100%** pasangan
   tanpa registrasi; post dari sensor/domain berbeda (mis. radar) dideteksi dan dikecualikan dari deskriptor perubahan.
3. **Deskriptor fisik ber-ambang absolut setelah auto-levels** (vegetasi, air, kawasan terbangun, lahan terbuka, gelap)
   + deskriptor perubahan (kebaruan, vegetasi hilang, penggelapan, air baru, konsentrasi spasial).
4. **Klaster kejadian** dari embedding warna + grayscale pre + post (dicek tanpa label: pre & post dari pasangan yang sama
   jatuh ke klaster yang sama ±54% vs acak 5,5%).
5. Penamaan klaster via **LP berimbang** dengan bobot tanda dari deskripsi resmi; classifier pseudo-label + kNN smoothing.

Semua langkah deterministik (`SEED=42`). Mode `infer` memuat `fenomena_v3_model.joblib` tanpa training ulang.
Output: **hanya satu file `submission.csv`**.
