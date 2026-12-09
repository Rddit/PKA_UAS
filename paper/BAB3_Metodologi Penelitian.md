# 3.1 Alur Penelitian

Penelitian ini menggunakan pendekatan eksperimental kuantitatif berbasis *Machine Learning* non-*Artificial Neural Network* (non-ANN) untuk mengklasifikasikan sentimen ulasan pengguna *Grand Theft Auto VI* (GTA VI) secara otomatis. Seluruh tahapan penelitian dirancang berurutan mulai dari pengumpulan data hingga evaluasi kinerja model sebagaimana digambarkan pada **Gambar 3.1**. Karena beberapa tahap pengolahan data memiliki proses internal yang cukup panjang, keempat fungsi subproses (*predefined process*) pada alur utama digambarkan secara terpisah pada **Gambar 3.2.**

*(Letakkan **Gambar 3.1** Flowchart Alur Utama Penelitian di sini)*

Secara garis besar, alur penelitian pada Gambar 3.1 terdiri atas sembilan tahapan utama berikut:

1. **Pengumpulan Data:** Mengunduh *dataset* mentah ulasan pengguna GTA VI dari repositori publik Kaggle.
2. **Pemeriksaan dan Pembersihan Awal (*Exploratory Data Analysis*):** Mendeteksi tipe data, memeriksa nilai kosong (*missing values*), dan menghapus ulasan duplikat melalui subproses `handle_missing_and_duplicates()`.
3. **Penyaringan Bahasa:** Memilih ulasan berbahasa Inggris saja agar seragam dengan kamus pembersihan teks melalui subproses `filter_english_reviews()`.
4. **Pelabelan Sentimen Otomatis:** Mengelompokkan skor penilaian (0 hingga 10) ke dalam kategori sentimen Positif, Netral, dan Negatif melalui subproses `label_sentiment_from_score()`\.
5. **Pembersihan Teks (*Text Preprocessing*):** Menyeragamkan huruf kecil, membersihkan karakter non-alfabet, memecah kata, membuang kata umum, dan mengembalikan kata ke bentuk dasar melalui subproses `preprocess_dataframe()`.
6. **Pembagian Data (*Train-Test Split*):** Membagi data bersih secara proporsional menjadi 80% data latih dan 20% data uji.
7. **Pembobotan Kata (TF-IDF):** Mengubah teks bersih menjadi angka berdasarkan tingkat kepentingan 5.000 kata dan frasa teratas dari data latih.
8. **Pelatihan Model SVM (Non-ANN):** Melatih dan membandingkan dua model SVM secara seimbang, yaitu SVM Kernel Linear dan SVM Kernel RBF.
9. **Evaluasi dan Visualisasi:** Mengukur kinerja kedua model menggunakan *Confusion Matrix* dan metrik klasifikasi, serta menyusun visualisasi *WordCloud*.

Untuk memperjelas alur kerja di dalam tiap modul pemanggilan fungsi, rincian keempat subproses (*predefined process*) disajikan pada Gambar 3.2:

- *(Letakkan **Gambar 3.2** Flowchart Predefined)*

Seluruh eksperimen dijalankan menggunakan bahasa pemrograman **Python 3.14.4** beserta pustaka pendukung utama yang dirangkum pada Tabel 3.1.

**Tabel 3.1** Perangkat Lunak dan Pustaka Python yang Digunakan

| Perangkat / Pustaka  |      Versi      | Fungsi Utama dalam Penelitian                                  |
| :------------------- | :-------------: | :------------------------------------------------------------- |
| Python               |     3.14.4     | Bahasa pemrograman utama eksperimen                            |
| Pandas & NumPy       |  3.1.2 / 2.4.6  | Pengolahan tabel *dataset* dan komputasi numerik             |
| `langdetect`       |      1.0.9      | Deteksi otomatis bahasa ulasan (*language filtering*)        |
| NLTK                 |     3.10.4     | Tokenisasi kata, daftar *stopwords*, dan *lemmatization*   |
| Scikit-Learn         |      1.9.1      | Pembagian data, pembobotan TF-IDF, pemodelan SVC, dan evaluasi |
| Matplotlib & Seaborn | 3.10.9 / 0.13.2 | Pembuatan grafik distribusi dan *Confusion Matrix* 300 DPI   |
| WordCloud            |      1.9.6      | Visualisasi kata paling dominan per kategori sentimen          |

---

# 3.2 Sumber dan Deskripsi Dataset

Data yang digunakan dalam penelitian ini merupakan *dataset* publik *GTA VI User Reviews* yang diperoleh dari Kaggle (ektarr, 2026). *Dataset* tersebut menghimpun sebanyak **43.260 baris ulasan mentah** pengguna dari situs Metacritic pada dua konsol generasi terbaru, yakni PlayStation 5 sebanyak 39.055 ulasan dan Xbox Series X sebanyak 4.205 ulasan. Setiap baris ulasan memiliki lima kolom sebagaimana dijelaskan pada Tabel 3.2.

**Tabel 3.2** Struktur Kolom *Dataset* Mentah (`data/reviews.csv`)

| Nama Kolom         |   Tipe Data   | Keterangan Penggunaan                                               |
| :----------------- | :------------: | :------------------------------------------------------------------ |
| `platform`       |      Teks      | Konsol asal ulasan (PlayStation 5 / Xbox Series X)                  |
| `review_id`      |      Teks      | Pengenal profil pengulas pada platform Metacritic                   |
| `published_date` |    Tanggal    | Tanggal publikasi ulasan pengguna                                   |
| `score`          | Bilangan bulat | Skor penilaian pengguna (0–10), dasar **pelabelan sentimen** |
| `review_text`    |      Teks      | Teks ulasan mentah, menjadi **fitur masukan utama**           |

Dari sisi waktu pengumpulan, ulasan dalam *dataset* mencakup empat hari pertama peluncuran GTA VI (19 hingga 22 November 2026). Rincian volume ulasan harian disajikan pada Tabel 3.3 yang memperlihatkan lonjakan tajam jumlah ulasan setelah masa tunggu ulasan pengguna di situs Metacritic berakhir pada tanggal 20 November 2026 dan mencapai puncaknya pada 21 November 2026.

**Tabel 3.3** Distribusi Jumlah Ulasan Berdasarkan Tanggal Publikasi

| Tanggal Publikasi |  Jumlah Ulasan  | Keterangan                                               |
| :---------------- | :--------------: | :------------------------------------------------------- |
| 19 November 2026  |        3        | Hari peluncuran awal (masa tunggu masih berlaku)         |
| 20 November 2026  |      9.270      | Lonjakan awal setelah *embargo* ulasan pengguna dibuka |
| 21 November 2026  |      25.097      | Puncak volume ulasan pemain terbanyak                    |
| 22 November 2026  |      8.890      | Ulasan lanjutan akhir pekan peluncuran                   |
| **Total**   | **43.260** | **Seluruh data mentah awal**                       |

Dikarenakan *dataset* mentah belum memiliki kolom label sentimen, kolom `score` berskala 0 hingga 10 dikonversi secara otomatis menjadi tiga kategori sentimen dengan aturan yang merujuk pada pengelompokan warna penilaian standar Metacritic, seperti ditunjukkan pada Tabel 3.4.

**Tabel 3.4** Aturan Konversi Skor Rating Menjadi Label Sentimen

| Rentang Skor (`score`) | Label Sentimen | Makna Penilaian                                |
| :----------------------: | :------------: | :--------------------------------------------- |
|       7 sampai 10       |    Positif    | Penilaian baik hingga sangat memuaskan         |
|        5 sampai 6        |     Netral     | Penilaian campuran (*mixed*) atau biasa saja |
|        0 sampai 4        |    Negatif    | Penilaian buruk hingga sangat mengecewakan     |

---

# 3.3 Pengolahan Awal Data dan Pembobotan Kata

Sebelum dilatih menggunakan algoritma SVM, data mentah menjalani serangkaian tahapan pembersihan dan persiapan agar bebas dari gangguan (*noise*) serta siap diubah ke bentuk angka:

1. **Pemeriksaan dan Penghapusan Duplikasi:** Pemeriksaan awal memastikan tidak ada nilai kosong (*missing value*) pada kolom `review_text` maupun `score`, namun ditemukan 522 teks ulasan ganda (*duplicate*). Seluruh ulasan tersebut dihapus, namun dengan tetap mempertahankan data pertamanya, sehingga tersisa **42.738 ulasan unik**.
2. **Penyaringan Bahasa Inggris:** Hasil deteksi menggunakan pustaka `langdetect` (`seed=42`) mengidentifikasi adanya **45 bahasa berbeda** pada *dataset* (seperti Spanyol, Portugis, Prancis, Jerman, Rusia, dan puluhan bahasa lain). Penelitian ini membatasi data pada ulasan berbahasa Inggris agar konsisten dengan kamus penghapusan kata umum dan kata dasar bahasa Inggris yang digunakan. Sebanyak **32.910 ulasan berbahasa Inggris (77%)** dipertahankan, sedangkan 9.828 (23%) ulasan non-Inggris disisihkan.
3. **Pembersihan Teks (*Text Preprocessing*):** Pada 32.910 ulasan terpilih dilakukan lima langkah pembersihan terurut:
   - *Case folding*: mengubah seluruh huruf menjadi huruf kecil agar kata seperti `Game` dan `game` dianggap sama.
   - Pembersihan karakter non-alfabet: menghapus tanda baca, angka, dan simbol khusus sehingga hanya tersisa huruf `a–z`.
   - Tokenisasi: memecah kalimat menjadi daftar kata tunggal agar setiap kata dapat diperiksa, disaring dari kata umum, dan diubah ke bentuk dasarnya satu per satu.
   - *Stopword removal*: menghapus 397 kata hubung bahasa Inggris (gabungan daftar NLTK dan Scikit-Learn) yang tidak membawa makna sentimen (seperti `the`, `is`, `and`, `of`, dan `that`).
   - *Lemmatization*: mengubah kata berimbuhan atau jamak ke bentuk dasarnya menggunakan *WordNetLemmatizer* (seperti `games` menjadi `game`).
   - Setelah pembersihan, 2 ulasan yang menjadi kosong dihapus sehingga diperoleh 32.908 ulasan bersih, dengan rincian: **17.949 Negatif**, **13.181 Positif**, dan **1.778 Netral**.
4. **Pembobotan Kata dengan TF-IDF:** Teks ulasan yang sudah bersih tidak dapat langsung dibaca oleh model SVM sehingga harus diubah menjadi vektor angka menggunakan metode *Term Frequency–Inverse Document Frequency* (TF-IDF). Metode ini memberi bobot tinggi pada kata yang sering muncul dalam satu ulasan tertentu tetapi jarang muncul secara merata di seluruh ulasan. Konfigurasi yang dipakai adalah **5.000 kata dan frasa teratas** (`max_features=5000`). Untuk mencegah kebocoran informasi dari data uji (*data leakage*), pembobotan TF-IDF dihitung **hanya dari data latih** setelah proses pembagian data dilakukan.

---

# 3.4 Skenario Pengujian dan Metode Evaluasi Model SVM

Setelah data ulasan bersih dan siap diolah, tahap selanjutnya adalah merancang skenario pengujian model klasifikasi sentimen serta menentukan tolok ukur penilaiannya. Pengujian pada penelitian ini dibagi menjadi tiga bagian utama, yaitu skenario pembagian data, skenario perbandingan dua fungsi kernel SVM, dan metode evaluasi kinerja model.

### 3.4.1 Skenario Pembagian Data (*Train-Test Split*)

Sebanyak 32.908 data bersih dibagi menjadi **80% data latih (26.326 ulasan)** dan **20% data uji (6.582 ulasan)** menggunakan metode pembagian proporsional (`stratify=y`, `random_state=42`). Pemilihan pembagian secara proporsional memastikan perbandingan jumlah kelas Negatif, Netral, dan Positif di dalam data latih maupun data uji tetap sama persis dengan kondisi data aslinya, sementara `random_state=42` menjaga hasil pembagian tetap konsisten saat eksperimen dijalankan ulang.

### 3.4.2 Skenario Pengujian Kernel SVM (Non-ANN)

Pemodelan klasifikasi sentimen dilakukan menggunakan *Support Vector Classifier* (SVC) dari pustaka Scikit-Learn (Scikit-Learn Developers, 2026) yang termasuk kelompok algoritma *Machine Learning* non-ANN. Penelitian ini membandingkan kinerja dua jenis fungsi pemisah data (kernel), yakni **Kernel Linear** untuk mencari garis pemisah datar berdimensi tinggi dan **Kernel RBF (*Radial Basis Function*)** untuk membentuk batas pemisah melengkung (*non-linear*).

Karena data bersih memiliki ketimpangan jumlah data sebesar **10,10 kali lipat** antara kelas terbanyak (Negatif: 54,54%) dan tersedikit (Netral: 5,40%), kedua model diuji dengan mengaktifkan pengaturan **`class_weight='balanced'`**. Pengaturan ini secara otomatis memberi bobot penalti lebih besar apabila model salah menebak kelas minoritas Netral selama proses pelatihan. Rincian skenario pengujian disajikan pada Tabel 3.5.

**Tabel 3.5** Skenario Pengujian dan Konfigurasi Model SVM

| Skenario Model       | Fungsi Kernel | Parameter `C` | Parameter `gamma` | Penyeimbangan Kelas (`class_weight`) |
| :------------------- | :------------ | :-------------: | :------------------: | :------------------------------------: |
| Model 1 (SVM Linear) | `linear`    |       1.0       |   Tidak digunakan   |              `balanced`              |
| Model 2 (SVM RBF)    | `rbf`       |       1.0       | `scale` (otomatis) |              `balanced`              |

Keterangan parameter pada Tabel 3.5 adalah sebagai berikut:

- **`C=1.0`:** Nilai standar pengatur keseimbangan antara lebar jarak pemisah antarkelas (*margin*) dan toleransi kesalahan klasifikasi pada data latih.
- **`gamma='scale'`:** Pengaturan bawaan Scikit-Learn khusus kernel RBF yang menghitung jangkauan pengaruh tiap titik data secara otomatis berdasarkan jumlah kata/fitur dan keragaman sebaran datanya.

### 3.4.3 Metode Evaluasi Model

Kinerja kedua model pada 6.582 data uji dibandingkan menggunakan **Confusion Matrix** berukuran 3x3 (memetakan prediksi Positif, Netral, dan Negatif terhadap label aslinya) serta empat metrik evaluasi standar klasifikasi:

1. **Accuracy:** Persentase keseluruhan tebakan model yang benar dari total seluruh data uji.
2. **Precision:** Tingkat ketepatan model saat menebak suatu kelas sentimen (seberapa sedikit tebakan positif yang ternyata salah).
3. **Recall:** Kemampuan model menemukan kembali seluruh data asli dari suatu kelas sentimen (sangat penting untuk melihat kepekaan model terhadap kelas minoritas Netral).
4. **F1-Score:** Rata-rata harmonis antara *Precision* dan *Recall*. Penelitian ini melaporkan ***Macro F1-Score*** (rata-rata setara untuk ketiga kelas agar kelas Netral tetap terukur adil) dan ***Weighted F1-Score*** (rata-rata yang memperhitungkan proporsi jumlah data tiap kelas).

Selain metrik numerik, penelitian ini juga menghasilkan visualisasi ***WordCloud*** beresolusi tinggi (300 DPI) untuk memetakan kata-kata paling dominan pada masing-masing kategori sentimen Positif, Netral, dan Negatif sebagai bahan interpretasi hasil pada Bab 4.
