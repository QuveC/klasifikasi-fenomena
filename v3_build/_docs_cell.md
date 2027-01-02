#%% md
## Dokumentasi untuk panitia

### Bobot pretrained (publik, hanya encoder gambar, tanpa fine-tune)
| Bobot | Sumber | Versi | Lisensi | Modifikasi |
|---|---|---|---|---|
| DINOv2 ViT-L/14 + 4 register | https://huggingface.co/timm/vit_large_patch14_reg4_dinov2.lvd142m (asal https://github.com/facebookresearch/dinov2) | `vit_large_patch14_reg4_dinov2.lvd142m` (timm ≥ 1.0.20) | Apache-2.0 | Tanpa training. Kepala klasifikasi tidak dipakai (`num_classes=0`). Positional embedding diinterpolasi timm ke 448 px (32×32 token). |

Pretraining DINOv2 bersifat *self-supervised* tanpa label. Tidak ada encoder teks, prompt, LLM, VLM, CLIP, atau AutoML.

### Kepatuhan aturan
- **Tanpa label manual**: tidak ada satu pun citra yang diberi label oleh manusia; tidak ada Id / nomor klaster yang di-hardcode.
- **Penamaan klaster sepenuhnya algoritmik**: bobot tanda (+/−) tiap kelas diturunkan dari deskripsi kelas resmi
  (lihat `CLASS_SIGNATURE`) dan diterapkan pada deskriptor fisik yang dihitung otomatis.
- **Tanpa data eksternal berlabel**; satu-satunya sumber eksternal adalah bobot DINOv2 publik di atas.
- **Seed** di-set untuk Python, NumPy, PyTorch, KMeans, dan semua estimator scikit-learn (`SEED = 42`).
- **Mode `infer`** memuat `fenomena_v3_model.joblib` dan tidak melakukan fitting apa pun.

### Artefak model
`fenomena_v3_model.joblib` berisi: PCA embedding adegan, KMeans, pemetaan klaster→kelas, statistik skala deskriptor,
classifier `LogisticRegression`, referensi kNN (`Z_ref`, `P_ref`), dan bias kelas.

### Referensi
- Oquab et al., 2023. *DINOv2: Learning Robust Visual Features without Supervision*. arXiv:2304.07193.
- Darcet et al., 2023. *Vision Transformers Need Registers*. arXiv:2309.16588.
- Woebbecke et al., 1995 (Excess Green index).
- Library: PyTorch, timm, OpenCV, scikit-learn, SciPy, NumPy, pandas, joblib.
