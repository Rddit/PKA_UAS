# Analisis Sentimen Ulasan Pengguna GTA VI Menggunakan Support Vector Machine (SVM)

> **Proyek Akhir Mata Kuliah Pengantar Kecerdasan Artificial (PKA)**
> Klasifikasi sentimen ulasan pengguna *Grand Theft Auto VI (GTA VI)* menggunakan algoritma *Machine Learning* non-ANN: **Support Vector Machine (SVM)** dengan Python.

---

## 1. Latar Belakang (*Background*)

*Grand Theft Auto VI (GTA VI)* merupakan salah satu perilisan gim yang paling dinantikan dan menghasilkan volume ulasan pengguna yang sangat besar serta beragam di berbagai platform. Ulasan pengguna tersebut memuat opini, pujian, maupun kritik terkait aspek grafis, performa, alur cerita, hingga mekanika permainan.

Menganalisis ribuan ulasan secara manual tidak efisien dan rentan terhadap subjektivitas. Oleh karena itu, proyek ini menerapkan pendekatan *Natural Language Processing (NLP)* dan algoritma *Machine Learning* klasik berbasis **Support Vector Machine (SVM)** (non-ANN) untuk mengklasifikasikan sentimen ulasan pengguna secara otomatis, terukur, dan dapat direproduksi. Pemilihan SVM didasarkan pada efektivitasnya yang tinggi dalam menangani ruang fitur teks berdimensi tinggi seperti representasi **TF-IDF**.

### Tujuan Proyek

1. Melakukan *Exploratory Data Analysis (EDA)* untuk memahami karakteristik dan distribusi data ulasan pengguna GTA VI.
2. Membangun *pipeline* pembersihan dan *preprocessing* teks yang terstruktur dan modular.
3. Menerapkan ekstraksi fitur teks menggunakan **TF-IDF** dan melatih beberapa variasi model **Support Vector Machine (SVM)** (*non-ANN*).
4. Mengevaluasi serta membandingkan performa model secara komprehensif (*Accuracy*, *Precision*, *Recall*, *F1-Score*, dan *Confusion Matrix*).
5. Menghasilkan visual (**300 DPI PNG**) dan laporan metrik (**CSV/TXT**).

---

## 2. Informasi Dataset

Dataset mentah tersimpan pada `data/reviews.csv` dengan kolom utama sebagai berikut:

| Kolom              | Deskripsi                                                 |
| :----------------- | :-------------------------------------------------------- |
| `platform`       | Tempat ulasan dikirimkan                                  |
| `review_id`      | Pengenal unik (*unique identifier*) untuk setiap ulasan |
| `published_date` | Tanggal publikasi ulasan                                  |
| `score`          | Skor penilaian numerik pengguna (skala 0–10)             |
| `review_text`    | Teks ulasan mentah dari pengguna                          |

Hasil pembersihan teks dan pelabelan sentimen akan disimpan pada `data/cleaned_reviews.csv`.

---

## 3. Struktur Direktori Repositori

```text
PKA_UAS/
├── data/
│   ├── reviews.csv                       # Dataset ulasan mentah GTA VI
│   └── cleaned_reviews.csv               # Dataset bersih hasil preprocessing (dihasilkan oleh skrip)
├── notebooks/
│   └── 01_eda_and_svm_experiment.ipynb   # Notebook interaktif untuk EDA, visualisasi & eksperimen SVM
├── src/
│   ├── __init__.py                       # Inisialisasi paket Python src
│   ├── preprocessing.py                  # Modul fungsi text cleaning & preprocessing
│   └── train_svm.py                      # Skrip pelatihan, perbandingan, dan evaluasi model SVM
├── results/
│   └── .gitkeep                          # Direktori output gambar PNG (300 DPI) & laporan metrik (CSV/TXT)
├── .gitignore                            # Aturan pengecualian file Git
├── requirements.txt                      # Daftar pustaka Python yang digunakan
└── README.md                             # Dokumentasi utama proyek
```

---

## 4. Cara Instalasi & Menjalankan Proyek

### Prasyarat

- Python **3.9+** (disarankan Python 3.10 atau 3.11)
- `pip` dan `venv` (atau `conda`)

### Langkah Instalasi

1. **Kloning repositori dan masuk ke direktori proyek:**

   ```bash
   git clone <URL_REPOSITORI_GITHUB_ANDA>
   cd PKA_UAS
   ```
2. **Buat dan aktifkan *virtual environment*:**

   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **Linux / macOS:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
3. **Instal seluruh dependensi dari `requirements.txt`:**

   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

### Cara Menjalankan Alur Kerja (*Workflow*)

1. **Menjalankan Pipeline Lengkap End-to-End** (EDA, Preprocessing, TF-IDF, Pelatihan & Evaluasi SVM Linear vs RBF, serta seluruh grafik 300 DPI di `results/`):
   ```bash
   python src/train_svm.py
   ```

   *(atau `python -m src.train_svm`)*
2. **Menjalankan Preprocessing Saja** (menghasilkan `data/cleaned_reviews.csv` dan `results/preprocessing_samples.csv`):
   ```bash
   python src/preprocessing.py
   ```
3. **Membuka Jupyter Notebook Interaktif:**
   ```bash
   jupyter notebook notebooks/01_eda_and_svm_experiment.ipynb
   ```

---

## 5. Ringkasan Hasil Eksperimen (*Results Summary*)

### Ringkasan Dataset & Konfigurasi Eksperimen

- **Data Mentah (`data/reviews.csv`):** `43.260` ulasan × `5` kolom (`platform`, `review_id`, `published_date`, `score`, `review_text`)
- **Pasca-EDA (penghapusan 522 duplikat teks):** `42.738` ulasan
- **Filter Bahasa Inggris (`langdetect`, `lang == 'en'`, `seed=42`):** `32.910` ulasan (`77,00%`) dari `45` bahasa terdeteksi (`9.828` ulasan non-Inggris seperti Spanyol `es` 11,29%, Portugis `pt` 5,60%, Prancis `fr` 1,90%, Jerman `de` 0,74%, Rusia `ru` 0,60%, dll. disisihkan)
- **Data Bersih Siap Latih (`data/cleaned_reviews.csv`, pasca hapus 2 teks kosong setelah cleaning):** `32.908` ulasan
  - **Negatif (skor 0–4):** `17.949` (`54,54%`)
  - **Netral (skor 5–6):** `1.778` (`5,40%`)
  - **Positif (skor 7–10):** `13.181` (`40,05%`)
  - **Status Keseimbangan:** *Imbalanced* (rasio maks/min = `10,10x`) → mengaktifkan `class_weight='balanced'`
- **Pembagian Data:** `26.326` data latih (80%) & `6.582` data uji (20%) dengan `stratify=y`, `random_state=42`
- **Ekstraksi Fitur:** `TfidfVectorizer(max_features=5000, ngram_range=(1, 2))`

### Perbandingan Performa Model SVM (Non-ANN)

| Model / Konfigurasi SVM                                                              |       Accuracy       |  Precision (Macro)  |    Recall (Macro)    |   F1-Score (Macro)   | F1-Score (Weighted) | Support Vectors |  Waktu Latih  |
| :----------------------------------------------------------------------------------- | :------------------: | :------------------: | :------------------: | :------------------: | :------------------: | :-------------: | :------------: |
| **SVM Kernel Linear** (`C=1.0`, `class_weight='balanced'`)                 |      `80,07%`      |      `65,52%`      | **`68,80%`** | **`65,30%`** |      `82,58%`      |   `13.658`   | `255,06 dtk` |
| **SVM Kernel RBF** (`C=1.0`, `gamma='scale'`, `class_weight='balanced'`) | **`87,62%`** | **`69,91%`** |      `64,27%`      |      `64,96%`      | **`86,16%`** |   `16.355`   | `357,51 dtk` |

**Temuan Utama:**

- Penambahan filter bahasa Inggris meningkatkan performa kedua model secara konsisten (**Accuracy RBF naik +2,27%** dari `85,35%` menjadi **`87,62%`**, dan **Accuracy Linear naik +1,92%** dari `78,15%` menjadi **`80,07%`**), sekaligus membersihkan seluruh WordCloud dari kata non-Inggris.
- **SVM Kernel RBF** unggul signifikan pada **Accuracy (`87,62%` vs `80,07%`)** dan **Weighted F1-Score (`86,16%` vs `82,58%`)**, dengan F1 kelas Negatif **`90,34%`** dan Positif **`90,16%`**.
- **SVM Kernel Linear** menghasilkan **Macro F1-Score sedikit lebih tinggi (`65,30%` vs `64,96%`)** karena lebih sensitif menangkap kelas minoritas **Netral** (Recall Netral `40,45%` vs `9,27%`) dengan waktu latih dan jumlah *support vectors* lebih rendah.

### Artefak Output di `results/` (300 DPI & Laporan Metrik)

- `results/01_rating_distribution.png` — Grafik distribusi skor/rating awal (0–10)
- `results/02_sentiment_distribution.png` — Grafik jumlah & proporsi kelas sentimen
- `results/preprocessing_samples.csv` — 5 sampel perbandingan teks sebelum & sesudah preprocessing
- `results/evaluation_metrics.txt` — *Classification Report* & *Confusion Matrix* lengkap kedua model
- `results/model_comparison.csv` — Tabel komparasi metrik & efisiensi SVM Linear vs RBF
- `results/03_confusion_matrix_comparison.png` — Perbandingan *Confusion Matrix* berdampingan (Linear vs RBF)
- `results/04_wordcloud_positif.png` — WordCloud ulasan sentimen Positif
- `results/04_wordcloud_negatif.png` — WordCloud ulasan sentimen Negatif
- `results/04_wordcloud_netral.png` — WordCloud ulasan sentimen Netral

---

## 6. Pustaka Utama (*Tech Stack*)

- **Data & Komputasi:** `pandas`, `numpy`, `scipy`
- **NLP & Text Processing:** `nltk`, `regex`, `emoji`, `langdetect`
- **Machine Learning (Non-ANN):** `scikit-learn` (SVM & TF-IDF), `imbalanced-learn`, `joblib`
- **Visualisasi (300 DPI):** `matplotlib`, `seaborn`, `wordcloud`
- **Eksperimen Interaktif:** `jupyter`, `notebook`, `ipykernel`
