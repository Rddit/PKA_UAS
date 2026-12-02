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
5. Menghasilkan artefak visual beresolusi tinggi (**300 DPI PNG**) dan laporan metrik (**CSV/TXT**) yang siap digunakan untuk kebutuhan **Bab IV Laporan**.

---

## 2. Informasi Dataset

Dataset mentah tersimpan pada `data/reviews.csv` dengan kolom utama sebagai berikut:

| Kolom | Deskripsi |
| :--- | :--- |
| `platform` | Platform tempat ulasan dikirimkan (mis. `playstation-5`, dll.) |
| `review_id` | Pengenal unik (*unique identifier*) untuk setiap ulasan |
| `published_date` | Tanggal publikasi ulasan |
| `score` | Skor penilaian numerik pengguna (skala 0–10) |
| `review_text` | Teks ulasan mentah dari pengguna |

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

1. **Menjalankan Preprocessing Data** (menghasilkan `data/cleaned_reviews.csv`):
   ```bash
   python -m src.preprocessing
   ```
2. **Menjalankan Pelatihan, Perbandingan, & Evaluasi Model SVM** (menyimpan hasil ke `results/`):
   ```bash
   python -m src.train_svm
   ```
3. **Membuka Jupyter Notebook Interaktif:**
   ```bash
   jupyter notebook notebooks/01_eda_and_svm_experiment.ipynb
   ```

---

## 5. Ringkasan Hasil Eksperimen (*Results Summary*)

> **Status saat ini:** Struktur repositori telah siap (*Tugas 1 selesai*). Tabel ringkasan metrik dan tautan visualisasi di bawah ini akan diperbarui secara otomatis setelah tahap preprocessing, pelatihan, dan evaluasi model SVM dijalankan pada tugas berikutnya.

| Model / Konfigurasi SVM | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Catatan |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Linear SVM (`LinearSVC` / `kernel='linear'`) | *TBD* | *TBD* | *TBD* | *TBD* | Menunggu eksperimen |
| RBF SVM (`kernel='rbf'`) | *TBD* | *TBD* | *TBD* | *TBD* | Menunggu eksperimen |
| Tuned Best SVM | *TBD* | *TBD* | *TBD* | *TBD* | Menunggu eksperimen |

### Artefak Output di `results/`
Setelah eksperimen dijalankan, direktori `results/` akan berisi:
- Visualisasi EDA & distribusi sentimen (`*.png`, **300 DPI**)
- *Confusion Matrix* dan perbandingan performa model SVM (`*.png`, **300 DPI**)
- Laporan metrik klasifikasi lengkap (`*.csv`, `*.txt`) untuk dokumentasi **Bab IV Laporan**

---

## 6. Pustaka Utama (*Tech Stack*)

- **Data & Komputasi:** `pandas`, `numpy`, `scipy`
- **NLP & Text Processing:** `nltk`, `regex`, `emoji`, `langdetect`
- **Machine Learning (Non-ANN):** `scikit-learn` (SVM & TF-IDF), `imbalanced-learn`, `joblib`
- **Visualisasi (300 DPI):** `matplotlib`, `seaborn`, `wordcloud`
- **Eksperimen Interaktif:** `jupyter`, `notebook`, `ipykernel`
