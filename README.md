# Pipeline 10 spesies berbasis jurnal rujukan

Pipeline ini diadaptasi ke metode dua jurnal rujukan, mengikuti saran dosen agar metode diambil dari penelitian serupa:

- **[S]** Suwita dkk. (2026), JUTIM 11(1), *Klasifikasi Suara Burung Lokal Indonesia*: MFCC + SVM RBF.
- **[X]** Xie dkk. (2019), IEEE Access 7, *Investigation of Different CNN-Based Models for Improved Bird Sound Classification*: mel/HPSS dan class-based late fusion.

### Ringkasan metode

| Tahap | Pilihan | Sumber |
|---|---|---|
| Data | `../dataset-burung`: 10 spesies × ±200 rekaman. 4 file duplikat lintas spesies dikecualikan (`manifest.exclude_files`). | – |
| Model | KNN, XGBoost, dan SVM RBF (StandardScaler, probabilitas dari Platt/sigmoid) | [S] SVM |
| Penggabungan | Class-based late fusion: Score_k = Σ posterior model yang memprediksi kelas k (`mode: fusion`) | [X] pers. 2–3 |
| Evaluasi | Split 85/15 per rekaman, diulang 5×. Grid search lewat CV 5-fold hanya di bagian 85%. Metrik: acc, balanced acc, P/R/F1 macro+weighted, ROC-AUC, confusion matrix | [X] split, [S] metrik |
| Skenario A (utama) | Preprocessing + fitur pipeline ini: segmen 4 s overlap 50%, 432 fitur (`config/config_10sp_A.yaml`) | – |
| Skenario B (pembanding) | Mengikuti jurnal secara ketat (`config/config_10sp_B.yaml`, tiap baris diberi tanda [S]/[X]): satu vektor per rekaman, 140 fitur MFCC + log-mel + HPSS | [S][X] |

Skenario A dipakai karena macro-F1 tingkat rekamannya lebih tinggi 0,17–0,21 daripada B pada rekaman uji yang sama.

### File baru / berubah untuk pipeline ini
- Baru:
  - `src/models/svm.py`
  - `src/models/fusion.py`
  - `src/models/repeated_eval.py` (stage `repeated_eval`)
  - `config/config_10sp_A.yaml`, `config/config_10sp_B.yaml`
- Berubah:
  - `src/data/manifest.py`: `exclude_files`.
  - `src/data/preprocess.py`: `min_duration_s`, segmen null = satu rekaman utuh, `pad_mode: repeat`.
  - `src/data/augment.py`: `strategy: per_method`, `subsets`.
  - `src/features/extractors.py`: `pre_emphasis`, grup `hpss_mel`.
  - `src/models/metrics.py`: balanced acc, P/R macro+weighted, ROC-AUC.
  - `src/models/factory.py`, `params.py`, `tune.py`: mode `svm`/`fusion`.
  - `run_pipeline.py`

### Menjalankan

```powershell
# Skenario B (sekalian membuat manifest + split yang dipakai bersama)
.venv\Scripts\python.exe run_pipeline.py --config config/config_10sp_B.yaml --stage manifest,split,preprocess,augment,extract,repeated_eval
# Skenario A
.venv\Scripts\python.exe run_pipeline.py --config config/config_10sp_A.yaml --stage preprocess,augment,extract,repeated_eval
```

Hasil masuk ke `experiments_10sp/{A,B}/repeated_eval/`:
- `summary.md` / `summary.csv`: mean ± std per model.
- `all_reps.csv`.
- `rep*.json`.
- Confusion matrix dan ROC per model.

Repetisi yang sudah selesai dilewati bila perintah diulang. Pakai `--force` untuk mengulang dari awal. Folder `data_10sp/`, `experiments_10sp/`, dan `logs_10sp/` tidak ikut repo (lihat `.gitignore`).

---

*Dokumentasi umum pipeline (stage dan opsi) ada di bawah ini.*

# Klasifikasi Spesies Burung dari Audio: Hybrid KNN + XGBoost

Pipeline penelitian end-to-end: data `.wav` → split → preprocessing → augmentasi → ekstraksi fitur → training (KNN / XGBoost / Hybrid stacking) → evaluasi.
Semua pengaturan ada di satu file, `config/config.yaml`. Setiap tahap adalah file/stage terpisah, bisa dijalankan sendiri, dan hasilnya di-cache.

---

## 1. Persiapan (device baru)

Kebutuhan: **Python 3.10+** (diuji pada Python 3.13), dan sekitar beberapa GB disk bergantung ukuran data.

### Instalasi Dasar (CPU)

```bash
# 1) masuk ke folder proyek
cd birdclf

# 2) buat virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows (PowerShell): .venv\Scripts\Activate.ps1

# 3) pasang dependensi
pip install -r requirements.txt
# versi persis yang dipakai saat pengujian (untuk reproduksi ketat):
# pip install -r requirements-lock.txt
```

### Instalasi dengan CUDA (Opsional, untuk akselerasi GPU)

Untuk memanfaatkan GPU NVIDIA dengan CUDA:

```bash
# Install PyTorch dengan CUDA (pilih versi sesuai CUDA Anda)
# CUDA 11.8:
pip install torch --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1:
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Atau install CuPy untuk operasi array GPU (opsional):
pip install cupy-cuda11x  # untuk CUDA 11.x
pip install cupy-cuda12x  # untuk CUDA 12.x
```

Catatan: `soundfile` memakai library sistem `libsndfile`. Di Windows/macOS ikut terpasang lewat pip. Di Linux minimal bila error: `sudo apt install libsndfile1`.

### Konfigurasi Device (CUDA/CPU)

Di `config/config.yaml`, bagian `device`:

```yaml
device:
  type: auto              # auto | cuda | cpu
                          # auto = gunakan CUDA jika tersedia, fallback ke CPU
                          # cuda = paksa menggunakan CUDA (error jika tidak tersedia)
                          # cpu  = paksa menggunakan CPU
  cuda_device_id: 0       # ID GPU untuk CUDA (0 = GPU pertama)
```

- **`auto`** (default): Otomatis menggunakan CUDA jika tersedia, jika tidak fallback ke CPU
- **`cuda`**: Memaksa penggunaan CUDA, akan error jika CUDA tidak tersedia
- **`cpu`**: Memaksa penggunaan CPU, berguna untuk testing atau device tanpa GPU

### Uji cepat (disarankan dijalankan sekali di device baru)

Memakai data sintetis (bukan suara burung asli) untuk memastikan semua tahap berjalan:

```bash
python scripts/make_demo_data.py
python run_pipeline.py --config config/config_demo.yaml --stage all
```

Selesai dalam ± 1–2 menit (atau lebih cepat dengan GPU). Hasil ada di `experiments_demo/`. Hapus `data/demo/` dan `experiments_demo/` setelah itu bila tidak diperlukan.

---

## 2. Menyiapkan data

Taruh rekaman `.wav` Anda (hasil unduhan manual) dengan struktur **satu folder per spesies**:

```
data/raw/
├── Pycnonotus_aurigaster/
│   ├── XC123456.wav
│   └── XC123457.wav
├── Orthotomus_sutorius/
│   └── ...
└── ...
```

Nama folder = label spesies.

### `recording_id` (penting untuk mencegah kebocoran data)

`recording_id` menentukan **grup**: semua segmen dari satu rekaman asli selalu masuk subset (train/test) dan fold yang sama.

- Jika 1 file = 1 rekaman asli, tidak perlu mengatur apa pun (id = nama file).
- Jika satu rekaman panjang Anda potong menjadi beberapa file (mis. `XC123456_part1.wav`, `XC123456_part2.wav`), atur regex di `config.yaml`:

```yaml
manifest:
  recording_id_regex: '^(.*?)(?:_part\d+)?$'   # -> "XC123456"
```

### Metadata opsional (recordist, lokasi, lisensi)

Buat CSV dengan kolom `file_name` (nama file + ekstensi) plus kolom bebas (`recordist`, `location`, `date`, `license`, ...), lalu:

```yaml
manifest:
  metadata_csv: data/metadata.csv
split:
  group_by: recordist      # split lebih ketat: satu perekam tidak muncul di train DAN test
```

---

## 3. Menjalankan pipeline

```bash
python run_pipeline.py --stage all
```

Atau tahap demi tahap (lebih disarankan saat penelitian):

| Stage | Fungsi | Keluaran |
|---|---|---|
| `manifest` | Daftar semua rekaman dari struktur folder, ringkasan data per spesies | `data/manifest.csv` |
| `split` | Train/test di level rekaman + fold CV (Stratified GroupKFold) di dalam train | `data/split.csv` |
| `tune_preprocess` | (opsional) cari band-pass terbaik lewat CV di train | `experiments/bandpass_search/` |
| `preprocess` | mono → resample → band-pass → noise reduction → buang hening → segmentasi → normalisasi | `data/processed/<bp>/` |
| `augment` | augmentasi, **hanya data train** | `data/processed/<bp>/aug/` |
| `extract` | ekstraksi fitur (sekali, di-cache) | `data/features/<bp>/features.parquet` |
| `tune` | (opsional) tuning hyperparameter dengan Optuna lewat CV | `experiments/tuned_params.json` |
| `ablation` | (opsional) bandingkan KNN, XGBoost, Hybrid-1/2/3 lewat CV | `experiments/ablation/` |
| `train` | CV lalu latih model final pada seluruh train | `experiments/<run>/model.joblib` |
| `evaluate` | evaluasi di **test set** | `experiments/<run>/metrics.json`, plot, laporan |
| `predict` | prediksi file `.wav` baru | tabel di layar |

Contoh penggunaan:

```bash
python run_pipeline.py --stage manifest,split           # beberapa stage sekaligus (pisah koma)
python run_pipeline.py --stage preprocess,augment,extract
python run_pipeline.py --stage train,evaluate --set model.mode=knn
python run_pipeline.py --stage predict --input rekaman_baru.wav
python run_pipeline.py --stage extract --force          # abaikan cache

# Gunakan CPU untuk testing/debugging:
python run_pipeline.py --stage train --set device.type=cpu

# Gunakan GPU tertentu:
python run_pipeline.py --stage train --set device.cuda_device_id=1
```

Opsi umum: `--config <file>`, `--set kunci=nilai` (menimpa config tanpa mengedit file, bisa diulang), `--force`, `--run <nama_folder_run>` (untuk evaluate/predict; default run terbaru).

**Cache:** `preprocess`, `augment`, dan `extract` dilewati otomatis jika outputnya ada dan config tahap itu tidak berubah. Ubah config → tahap yang terdampak dihitung ulang sendiri.

`manifest.csv` tidak ditimpa bila sudah ada (agar edit manual aman); pakai `--force` untuk membuat ulang.

---

## 4. Alur dan prinsip anti-kebocoran

```
.wav + manifest → split (level rekaman) → [cari band-pass] → preprocess → augment (train saja)
               → extract fitur (sekali) → train (hybrid | knn | xgboost) → evaluate (test set)
```

- Split di **level rekaman/grup**, bukan segmen: segmen dari rekaman yang sama tidak pernah terpisah antara train dan test.
- Preprocessing **sama untuk semua rekaman** dan tidak memakai label (satu band-pass global, bukan per spesies).
- Augmentasi, scaler, PCA, dan model **hanya di-fit pada train**. Test set tidak pernah diaugmentasi.
- Fitur KNN untuk training hybrid dihitung **out-of-fold** (lihat bagian 7).
- Pemilihan band-pass, varian hybrid, dan hyperparameter hanya memakai **CV di train**. Test set dibuka sekali di akhir (`evaluate`).

---

## 5. Augmentasi: toggle per jenis

Di `config.yaml` bagian `augmentation.methods`, tiap jenis punya `enabled` (true/false), `p` (peluang diterapkan), dan rentang parameter:

```yaml
augmentation:
  enabled: true
  copies_per_segment: 2
  methods:
    gaussian_noise: {enabled: true,  p: 0.5, snr_db: [10, 30]}
    pitch_shift:    {enabled: true,  p: 0.3, semitones: [-1.0, 1.0]}
    reverb:         {enabled: false, p: 0.3, rt60_s: [0.1, 0.6], wet: [0.2, 0.5]}
```

Jenis tersedia: `gaussian_noise`, `background_noise` (butuh folder `.wav` noise lingkungan di `data/noise`), `time_shift`, `pitch_shift`, `time_stretch`, `gain`, `random_bandpass`, `reverb`, `time_masking`, `freq_masking`. Untuk mematikan semua augmentasi: `augmentation.enabled: false`.

Setiap jenis adalah **satu fungsi** di `src/data/augment.py` (didaftarkan dengan `@register("nama")`). Menambah augmentasi baru: tulis fungsi `fn(y, sr, rng, **param)` dengan dekorator itu, lalu tambahkan entri di config.

Tiap salinan augmentasi tercatat di `segments_aug.csv` (kolom `aug_of`, `aug_methods`), mewarisi `recording_id` dan `fold` induknya.

---

## 6. Ekstraksi fitur: toggle per grup

Di `config.yaml` bagian `features`. Fitur dihitung **sekali** dan dipakai semua mode model.

```yaml
features:
  mfcc:     {enabled: true, n_mfcc: 20, n_mels: 64, delta: true, delta2: true}
  spectral: {enabled: true, centroid: true, bandwidth: true, rolloff: true, contrast: true, flatness: true}
  temporal: {enabled: true, zcr: true, rms: true}
  chroma:   {enabled: false}
  mel_stats: {enabled: false, n_mels: 32}
  aggregation: [mean, std, min, max, skew, kurtosis]
```

Satu grup fitur = satu fungsi di `src/features/extractors.py` (`@register("nama")`). Menambah grup baru: tulis fungsi, lalu tambahkan blok `nama: {enabled: true}` di config.

---

## 7. Model

Pilih mode lewat config (hanya satu yang berjalan):

```yaml
model:
  mode: hybrid     # hybrid | knn | xgboost
```

- **`knn`**: scaler → KNN. **`xgboost`**: XGBoost pada fitur akustik.
- **`hybrid`** (stacking): KNN menghasilkan fitur (probabilitas kelas + jarak tetangga) yang ditambahkan ke fitur akustik; **XGBoost adalah classifier akhir**.
  - Pada data latih, fitur KNN dihitung **out-of-fold** (tiap baris diprediksi KNN yang dilatih pada fold lain saja).
  - Pada data baru (validation/test/inferensi), KNN dilatih pada seluruh train.

**Akselerasi GPU:** XGBoost otomatis menggunakan GPU (`tree_method='gpu_hist'`) jika device diatur ke CUDA. Training bisa 5-10x lebih cepat pada dataset besar.

Fitur KNN yang dipakai diatur di `model.hybrid.knn_features`:

```yaml
hybrid:
  knn_features:
    class_proba: true              # probabilitas kelas
    neighbor_dist_nearest: true    # jarak ke tetangga terdekat
    neighbor_dist_mean: true       # rata-rata jarak ke k tetangga
    neighbor_dist_per_class: false # jarak terdekat per kelas (menambah 1 fitur per spesies)
```

### Ablation: bandingkan varian

`ablation.variants` berisi KNN, XGBoost, Hybrid-1 (probabilitas), Hybrid-2 (probabilitas + jarak ringkas, default), Hybrid-3 (+ jarak per kelas).

```bash
python run_pipeline.py --stage ablation
```

Hasil: `experiments/ablation/ablation_results.csv` (skor per fold) dan `ablation_best.json`. Pemenang = varian **paling sederhana** yang skornya masih dalam `tolerance_std` × std dari yang terbaik. Untuk melatih varian tertentu:

```bash
python run_pipeline.py --stage train,evaluate --set train.variant=hybrid2_proba_dist
python run_pipeline.py --stage train,evaluate --set train.variant=auto     # pakai pemenang ablation
```

### Tuning hyperparameter (Optuna)

```bash
python run_pipeline.py --stage tune
```

Memakai CV di train; ruang pencarian di `tuning.space`. Hasil ke `experiments/tuned_params.json` dan dipakai otomatis oleh `train`/`ablation` selama `train.use_tuned_params: true`. Hapus file itu bila ingin kembali ke nilai di config.

---

## 8. Band-pass: global, dengan opsi pencarian

Default: satu rentang global untuk semua spesies (`preprocess.bandpass.low_hz/high_hz`). Tidak per spesies, karena spesies rekaman uji tidak diketahui saat inferensi.

Untuk mencari rentang terbaik dari beberapa kandidat (nyalakan toggle):

```yaml
preprocess:
  bandpass:
    search:
      enabled: true
      candidates:
        - {low_hz: 300,  high_hz: 8000}
        - {low_hz: 500,  high_hz: 10000}
        - null            # tanpa band-pass
```

```bash
python run_pipeline.py --stage tune_preprocess
python run_pipeline.py --stage preprocess,augment,extract,train,evaluate
```

Kandidat dinilai lewat CV di train (data train saja, tanpa augmentasi) dengan model `eval_model`. Pemenang disimpan di `experiments/bandpass_search/bandpass_best.json` dan dipakai otomatis selama `search.enabled: true`. Bila selisih skor ≤ `tolerance`, dipilih rentang terlebar (`null`/tanpa filter dihitung paling lebar). Hasil tiap kandidat ada di `bandpass_search.csv`.

Catatan: `high_hz` ≥ Nyquist (sample_rate/2) akan diabaikan dengan peringatan. Bila vokal spesies Anda di atas ±10 kHz, naikkan `preprocess.sample_rate` ke 32000. Skrip opsional `python analysis/spectrum_profile.py` mengusulkan rentang dari spektrum data train.

Folder cache per kandidat (`data/processed/*__search`, `data/features/*__search`) boleh dihapus kapan saja.

---

## 9. Hasil dan evaluasi

Setiap `train` membuat folder `experiments/<tanggal>_<mode>_<varian>/`:

| File | Isi |
|---|---|
| `model.joblib` | model final + scaler + daftar kelas + config |
| `config_snapshot.yaml` | config yang dipakai (untuk reproduksi) |
| `train_info.json` | seed, hasil CV, versi library, waktu latih, **device (CPU/CUDA)** |
| `metrics.json` | hasil test set: accuracy, macro-F1, weighted-F1, top-k, log-loss, confusion terbanyak |
| `report_segment.csv`, `report_recording.csv` | precision/recall/F1 per spesies |
| `confusion_*.csv/.png` | confusion matrix |
| `feature_importance.csv` | pentingnya fitur (XGBoost/hybrid) |

Evaluasi dilaporkan di dua level: **segmen** dan **rekaman** (probabilitas segmen digabung per `recording_id`, `evaluation.recording_aggregation`).

**Sanity check kebocoran (hybrid):** `evaluate` mencetak akurasi KNN out-of-fold di train vs akurasi KNN di test. Jika OOF jauh lebih tinggi (> 0.10), ada peringatan: curigai kebocoran (cek `recording_id`/split) atau perbedaan domain rekaman.

Evaluasi ulang run tertentu: `python run_pipeline.py --stage evaluate --run <nama_folder_run>`.

---

## 10. Struktur proyek

```
birdclf/
├── config/config.yaml          # satu-satunya tempat pengaturan
├── config/config_demo.yaml     # config uji cepat
├── run_pipeline.py             # entry point (--stage ...)
├── requirements.txt / requirements-lock.txt
├── data/ raw/ processed/ features/ manifest.csv split.csv
├── src/
│   ├── data/      manifest.py split.py preprocess.py augment.py tune_preprocess.py
│   ├── features/  extractors.py build_features.py
│   ├── models/    knn.py xgb.py hybrid.py factory.py cv.py tune.py ablation.py train.py ...
│   ├── evaluate.py predict.py
│   └── utils/     config.py dsp.py audio_io.py cache.py paths.py seed.py logging.py device.py
├── analysis/spectrum_profile.py
├── scripts/make_demo_data.py
└── experiments/                # keluaran run
```

---

## 11. Reproduksi di device lain

1. Salin folder proyek (termasuk `data/raw/` atau unduh ulang datanya) dan `data/manifest.csv` + `data/split.csv` bila ingin split yang identik. Path di dalamnya relatif, jadi proyek bebas dipindah.
2. `pip install -r requirements-lock.txt` (dan PyTorch/CuPy dengan CUDA jika ingin GPU).
3. Seed dikunci di `seed:` dan disimpan di tiap run. Pemisahan data (`split.csv`) tetap kecuali Anda menghapusnya.
4. Hasil numerik bisa sedikit berbeda antar versi library/OS (mis. resampling dan noise reduction). Versi library tiap run tercatat di `train_info.json`.
5. Device yang digunakan (CPU/CUDA) tercatat di `train_info.json`. Model yang dilatih dengan CUDA dapat digunakan untuk prediksi di CPU dan sebaliknya.

## 12. Troubleshooting

| Gejala | Solusi |
|---|---|
| `Spesies DIBUANG karena grup < N` | Spesies punya terlalu sedikit rekaman. Tambah data atau turunkan `split.min_groups_per_species`. |
| `Hybrid butuh split.n_folds >= 3` | Naikkan `split.n_folds` (hapus `split.csv` atau `--stage split --force` lalu ulangi). |
| Perubahan config tidak berefek | Stage ber-cache; ubah config yang relevan atau pakai `--force`. Perubahan di `split` perlu `--stage split` ulang, lalu stage setelahnya. |
| Kehabisan RAM saat ekstraksi | Turunkan `n_jobs` (mis. `--set n_jobs=2`). |
| Tidak ada segmen dihasilkan | Longgarkan `silence_removal.top_db`, `segment.min_energy_ratio`, atau matikan `noise_reduction`. |
| `high_hz >= Nyquist` | Naikkan `preprocess.sample_rate` (mis. 32000). |
| Ingin ulang dari nol | Hapus isi `data/processed/`, `data/features/`, dan `experiments/` (jangan hapus `data/raw/`). |
| CUDA diminta tapi tidak tersedia | Install PyTorch dengan CUDA atau CuPy, atau ubah `device.type` ke `cpu` atau `auto`. |
| Out of memory di GPU | Turunkan `n_jobs`, gunakan batch lebih kecil, atau gunakan `device.type=cpu`. |

## 13. Catatan penggunaan data

Rekaman dari xeno-canto berlisensi Creative Commons yang berbeda-beda. Simpan `recordist` dan `license` di metadata, dan cantumkan atribusi sesuai lisensi di publikasi Anda.
