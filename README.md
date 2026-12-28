# NusaRasa AI — Explainable Multi-Task Learning untuk Resep Kuliner Indonesia

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-AMP%20FP16-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/Models-Hugging%20Face%20Hub-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/3cdiqolbu/nusarasa-mtl-models)
[![PDM](https://img.shields.io/badge/Package%20Manager-PDM-7C3AED)](https://pdm-project.org/)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

Implementasi **Multi-Task Learning (MTL)** berbasis **Explainable AI (XAI)** untuk memprediksi secara simultan **Kategori Hidangan**, **Metode Memasak**, dan **Profil 6 Alergen** pada korpus resep masakan Indonesia (`junwatu/indonesian-recipes`). Proyek ini membandingkan empat pendekatan—mulai dari *baseline* klasik hingga *pretrained Transformer* lintas bahasa—yang seluruhnya dioptimalkan untuk pelatihan lokal pada GPU **NVIDIA GeForce RTX 3050 Laptop (4 GB VRAM)**.

---

## Ringkasan Tugas Multi-Task (3 Head)

Satu masukan teks resep terstruktur (`[JUDUL] ... [BAHAN] ... [LANGKAH] ...`) diproses oleh *shared encoder* menuju tiga *task-specific additive attention head* independen:

| Head | Jenis Tugas | Jumlah Kelas / Label | Daftar Kelas / Label |
| :--- | :--- | :---: | :--- |
| **Head 1 — Kategori Hidangan** | Multi-Class | 4 | `Lauk Utama (Gurih / Manis / Panggang)`, `Hidangan Berkuah & Sayur`, `Kudapan, Mi & Olahan Nasi`, `Olahan Pedas & Sambal` |
| **Head 2 — Metode Memasak** | Multi-Class | 4 | `Rebus / Kuah`, `Tumis / Oseng`, `Goreng`, `Kukus / Bakar / Panggang` |
| **Head 3 — Profil Alergen** | Multi-Label (Biner) | 6 | `telur`, `kacang`, `seafood`, `dairy`, `gluten`, `kedelai` |

---

## Dataset & Data Pipeline (Tahap 1)

Sumber data utama: [`junwatu/indonesian-recipes`](https://huggingface.co/datasets/junwatu/indonesian-recipes) (format Parquet).

### Ringkasan Pembersihan & Split Data

| Tahap | Jumlah Baris | Keterangan |
| :--- | ---: | :--- |
| Data mentah (*raw*) | 69.915 | 6 kolom (`title`, `ingredients`, `steps`, dll.), 0 *missing values* |
| Setelah *cleaning* & deduplikasi | 69.818 | 97 *near-duplicate* (`judul + 120 char awal bahan`) dihapus |
| Terlabeli lengkap (MTL v2) | **68.505** | Memenuhi ambang korpus besar ($\ge 50.000$ teks) |
| **Train (80%)** | 54.804 | *Stratified split* gabungan (`y_kategori × y_metode`), 0 *overlap* |
| **Validation (10%)** | 6.850 | Digunakan untuk *early stopping* & *per-label threshold tuning* |
| **Test (10%)** | 6.851 | Evaluasi final murni (`input_full` & *ablation* `input_bahan_only`) |

Seluruh `class_weight` (Head 1 & 2) dan `pos_weight` (Head 3, di-*clip* ke `[1.0, 10.0]`) dihitung murni dari `train_mtl.parquet` untuk mencegah *data leakage*.

### Distribusi Label & Audit Panjang Token

* **Head 1 (Kategori):** Lauk Utama (29.191), Berkuah & Sayur (20.552), Kudapan/Mi/Nasi (10.217), Pedas & Sambal (8.545).
* **Head 2 (Metode):** Rebus/Kuah (21.124), Tumis/Oseng (20.345), Goreng (15.862), Kukus/Bakar/Panggang (11.174).
* **Head 3 (Prevalensi Alergen):** `kedelai` (51,11%), `seafood` (34,46%), `telur` (31,02%), `gluten` (12,96%), `kacang` (10,52%), `dairy` (10,40%).
* **Audit Token (`MAX_LEN = 256`):**
  * `indobenchmark/indobert-base-p1` → P50: `146` | P90: `188` | P95: `201` | P99: `237`
  * `xlm-roberta-base` → P50: `178` | P90: `230` | P95: `245` | P99: `288`

---

## Arsitektur Model & Optimasi RTX 3050 (4 GB VRAM)

1. **Baseline Klasik — TF-IDF (1–2 gram, 35.000 fitur) + Logistic Regression**
   Dilatih terpisah (*Single-Task*) dengan `class_weight="balanced"` dan `OneVsRestClassifier` untuk 6 alergen sebagai *lower bound*.
2. **Model 1 (Non-Pretrained) — Multi-Task BiLSTM + Task-Specific Attention**
   *From-scratch* PyTorch (`4.156.046` parameter, *vocab* `11.989` token dari `train`): `Embedding(192)` → `SpatialDropout1D(0.20)` → `2-Layer BiLSTM(hidden=192×2)` → `LayerNorm` → **3 Modul Additive Attention terpisah** → 3 *Classifier Heads*.
3. **Model 2 (Pretrained Bahasa Indonesia) — Multi-Task IndoBERT**
   `indobenchmark/indobert-base-p1` (`125.629.838` parameter, *full fine-tuning* 12 layer, *Peak VRAM* `2.39 GB`) dengan 3 *Task-Specific Additive Attention Pooling* di atas `last_hidden_state`.
4. **Model 3 (Pretrained Multilingual) — Multi-Task XLM-RoBERTa**
   `xlm-roberta-base` (~278M parameter) dengan strategi **Embedding Freezing** agar tabel embedding 250k token tetap stabil dan muat dalam batas 4 GB VRAM.

**Teknik Optimasi & Joint Loss:**
* **Joint Loss:** $\mathcal{L}_{\text{total}} = 1.0 \cdot \mathcal{L}_{\text{kategori}} + 1.0 \cdot \mathcal{L}_{\text{metode}} + 1.2 \cdot \mathcal{L}_{\text{alergen}}$ (memprioritaskan keselamatan pangan pada Head 3, dengan `label_smoothing=0.05` pada Head 1 & 2).
* **Efisiensi GPU 4 GB:** *Mixed Precision* (AMP `fp16`) dengan *attention softmax* terkunci di `float32` (`mask = -1e4`, bebas NaN), *Dynamic Padding* per-*batch* (kelipatan 8 untuk Tensor Cores), *Gradient Checkpointing*, *Gradient Accumulation* (`8 × 4 = 32`), serta *Differential Learning Rate* (`2e-5` *backbone*, `2e-4` *heads*) + *Cosine Warmup*.

---

## Hasil Evaluasi Test Set (`6.851` Resep)

### 1. Evaluasi Penuh (`input_full`)

| Model | Parameter | Waktu Latih | Composite Macro-F1 | Head 1 Kategori (Acc / F1) | Head 2 Metode (Acc / F1) | Head 3 Alergen (Macro-F1 / PR-AUC / Exact Match) |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF + LogReg** *(Baseline)* | 35k fitur | ~47 dtk | 0.9025 | 0.9113 / 0.9035 | 0.8345 / 0.8360 | 0.9681 / 0.9908 / 0.9334 |
| **Multi-Task BiLSTM + Attn** | 4,16M | 15,93 mnt | 0.9703 | **0.9993 / 0.9991** | 0.9132 / 0.9124 | **0.9994 / 0.9996 / 0.9991** |
| **Multi-Task IndoBERT** | 125,63M | 92,05 mnt | **0.9706** | 0.9988 / 0.9987 | **0.9149 / 0.9149** | 0.9983 / 0.9996 / 0.9968 |
| **Multi-Task XLM-RoBERTa** | ~278M | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

*(Isi baris XLM-RoBERTa dari `artifacts/metrics/metrics_xlmr_mtl.json` setelah eksekusi penuh.)*

### 2. Studi Ablasi (`input_bahan_only` — Tanpa Judul & Langkah)

Uji ketahanan konteks untuk mengukur ketergantungan model pada judul dan langkah memasak:

| Model | Composite Macro-F1 | Head 1 Kategori F1 | Head 2 Metode F1 | Head 3 Alergen F1 |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + LogReg** | **0.7252** | 0.6606 | 0.5240 | 0.9910 |
| **Multi-Task BiLSTM + Attn** | 0.5165 | 0.1494 | 0.4006 | **0.9994** |
| **Multi-Task IndoBERT** | 0.5117 | 0.2149 | 0.3404 | 0.9799 |
| **Multi-Task XLM-RoBERTa** | *TBD* | *TBD* | *TBD* | *TBD* |

**Temuan Kunci:**
* Model *deep learning* Multi-Task melonjakkan **Composite Macro-F1 sebesar +6,8 poin** dibanding baseline TF-IDF, dengan peningkatan paling signifikan pada **Head 2 (Metode Memasak)** dari `0.8360` menjadi `0.9149` (IndoBERT).
* Pada uji ablasi `input_bahan_only`, **Head 3 (Alergen)** tetap sangat tangguh (`0.9799–0.9994`) karena sinyal alergen murni berada di daftar bahan, sementara penurunan tajam pada Head 1 & Head 2 mengonfirmasi bahwa modul *Task-Specific Attention* benar-benar memanfaatkan `[JUDUL]` untuk kategori dan `[LANGKAH]` untuk metode memasak—sejalan dengan audit XAI per kata.

---

## Visualisasi & Explainable AI (XAI)

Seluruh grafik evaluasi ramah buta warna (palet **Okabe-Ito**) tersimpan di folder `artifacts/figures/`:

* **EDA & Distribusi Label:** `01_eda_raw_distributions.png`, `02_eda_label_distributions.png`
* **Baseline TF-IDF:** `06_cm_tfidf_baseline.png`
* **Multi-Task BiLSTM + Attention:** `07_bilstm_learning_curves.png` & *confusion matrix / XAI plots*
* **Multi-Task IndoBERT & XLM-RoBERTa:** `11_indobert_learning_curves.png`, `11b_cm_indobert_mtl.png`, `11c_xai_indobert_attention.png` (serta varian XLM-RoBERTa dan grafik komparasi 4 model)

---

## Struktur Repositori & Penyimpanan Model

Bobot model berukuran besar (`.pt`, `.joblib`) dan dataset mentah Parquet tidak disimpan di GitHub agar repositori tetap ringan. Seluruh *checkpoint* terlatih di-hosting di **Hugging Face Hub**: [`3cdiqolbu/nusarasa-mtl-models`](https://huggingface.co/3cdiqolbu/nusarasa-mtl-models).

```text
indonesian-recipe-multitask/
├── notebooks/ (atau root)
│   ├── Stage-1.ipynb               # Data Understanding, EDA, Cleaning, Weak Supervision & Split
│   ├── Stage-2.ipynb               # Baseline TF-IDF & Multi-Task BiLSTM + Attention
│   └── Stage-3.ipynb               # Fine-Tuning IndoBERT, XLM-RoBERTa, Komparasi & XAI Audit
├── data_mtl/
│   └── label_maps.json             # Pemetaan ID-label, distribusi kelas, class_weight & pos_weight
├── artifacts/
│   ├── figures/                    # Grafik EDA, Learning Curves, Confusion Matrix & XAI (PNG)
│   ├── metrics/                    # Laporan metrik JSON & history CSV semua model
│   └── models/
│       └── bilstm_vocab.json       # Vocabulary BiLSTM (checkpoint .pt/.joblib di Hugging Face)
├── upload_models_hf.py             # Skrip backup & sinkronisasi artefak ke Hugging Face Hub
├── pyproject.toml                  # Konfigurasi dependensi PDM (Python 3.11)
├── .gitignore
└── README.md
```

---

## Instalasi & Cara Menjalankan

### 1. Clone Repositori & Pasang Dependensi (PDM)

```bash
git clone [https://github.com/3cdiqolbu/indonesian-recipe-multitask.git](https://github.com/3cdiqolbu/indonesian-recipe-multitask.git)
cd indonesian-recipe-multitask
pdm install
```

### 2. Konfigurasi File `.env`

Buat file `.env` di direktori root proyek (jangan di-commit ke Git):

```env
HF_HOME=E:/indonesian-recipe-multitask/hf_cache
HF_TOKEN=hf_token_anda_disini
```

### 3. Reproduksi Pipeline Notebook

Jalankan notebook secara berurutan menggunakan kernel `.venv` (Python 3.11):
1. `Stage-1.ipynb` — Unduh/muat dataset, EDA, *cleaning*, pelabelan 3 *head*, dan *stratified split*.
2. `Stage-2.ipynb` — Latih dan evaluasi Baseline TF-IDF serta Multi-Task BiLSTM + Attention.
3. `Stage-3.ipynb` — *Fine-tuning* IndoBERT dan XLM-RoBERTa, komparasi 4 model, serta audit XAI.

### 4. Sinkronisasi Checkpoint dengan Hugging Face Hub

* **Upload backup model** (membutuhkan token bertipe `Write`):
  ```bash
  pdm run python upload_models_hf.py
  ```
* **Unduh model untuk inferensi / Streamlit** (cukup token `Read` di Streamlit Secrets):
  ```python
  from huggingface_hub import hf_hub_download

  ckpt_path = hf_hub_download(
      repo_id="3cdiqolbu/nusarasa-mtl-models",
      filename="models/indobert_mtl_best.pt",
      token=HF_TOKEN,
  )
  ```

---

## Author & Kredit

* **Author:** Tricahyo Diqolbu ([@3cdiqolbu](https://github.com/3cdiqolbu)) — Teknik Informatika (Data Science), Universitas Muhammadiyah Malang.
* **Dataset:** [`junwatu/indonesian-recipes`](https://huggingface.co/datasets/junwatu/indonesian-recipes).
* **Pretrained Backbones:** [`indobenchmark/indobert-base-p1`](https://huggingface.co/indobenchmark/indobert-base-p1) & [`xlm-roberta-base`](https://huggingface.co/FacebookAI/xlm-roberta-base).