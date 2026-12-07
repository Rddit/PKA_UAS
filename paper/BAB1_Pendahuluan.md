# Ketentuan-ketentuan

* BAB 1 memiliki kerangka sebagai berikut: 1.1 Latar Belakang, 1.2 Rumusan Masalah, 1.3 Tujuan Penelitian, 1.4 Manfaat Penelitian, 1.5 Batasan Masalah.
* Gunakan data-data dari sumber yang terpercaya seperti:
* 1. Lembaga Pemerintah & Resmi (Data Demografi / Nasional)
     • BPS (Badan Pusat Statistik): Untuk data statistik Indonesia.
     • Kementerian Komunikasi dan Digital (Komdigi) / APJII: Untuk data penetrasi internet, pengguna digital, atau perilaku konsumen daring di Indonesia.
     • Statista: Platform agregator statistik global yang menyajikan data pasar teknologi dan pengguna platform digital (pastikan mencatat sumber primer yang tertera di bawah grafik Statista).
  2. Publikasi Ilmiah (Jurnal & Prosiding)
     • Google Scholar, IEEE Xplore, ScienceDirect, ACM Digital Library: Digunakan untuk mengutip metode penelitian terdahulu (misalnya penelitian sebelumnya tentang akurasi algoritma SVM untuk analisis sentimen).
     • Sinta (Science and Technology Index): Rujukan jurnal ilmiah terakreditasi di Indonesia.
  3. Repositori Data Publik & Dokumentasi Resmi (Dataset & Teknis)
     • Kaggle / UCI Machine Learning Repository: Diakui sebagai sumber dataset publik standar untuk eksperimen Machine Learning (seperti dataset GTA VI User Reviews yang digunakan), selama saya mencantumkan tautan repositori dan nama pembuat datasetnya secara jelas.
     • Dokumentasi Resmi Library (misal: Scikit-learn): Digunakan untuk merujuk rumus matematis atau parameter algoritma SVM yang dipakai dalam eksperimen.
* Dengan ketentuan masing-masing kerangkanya yaitu
* 1.1 Latar Belakang: Fenomena peluncuran GTA VI yang menuai pro-kontra atau perbedaan skor ulasan di Metacritic, serta urgensi analisis sentimen otomatis menggunakan  *Machine Learning*. Alur Umum Latar Belakang (Pola Piramida Terbalik)
  • Awal (1–2 paragraf): Pengantar topik atau fenomena umum serta kondisi ideal/teori.
  • Tengah (2–4 paragraf): Fakta/data aktual di lapangan, masalah, serta dampaknya.
  • Akhir (1–4 paragraf): Penelitian terdahulu, research gap, urgensi penelitian, dan arah ke judul skripsi.
* Saran tambahan: Gunakanlah data dari Newzoo Global Games Market Report 2026 ([newzoo.com/articles/games-market-2026-year-to-date](https://newzoo.com/articles/games-market-2026-year-to-date)) untuk menyusun 1.1 Latar Belakang ini
* 1.2 Rumusan Masalah: Bagaimana performa algoritma SVM dalam mengklasifikasikan sentimen ulasan pemain GTA VI (Positif/Negatif/Netral) serta berapa tingkat akurasinya. Intinya, bagian ini memuat masalah yang akan diteliti dan ditanyakan dalam kalimat tanya. Rumusan masalah mengandung parameter-parameter yang akan dipakai dalam penelitian serta variabel-variabel yang akan digunakan. Misalkan:

Berdasarkan latar belakang di atas, rumusan masalah dalam penelitian ini adalah sebagai berikut:

1. ...
2. ...
3. ...

* 1.3 Tujuan Penelitian: Menjelaskan tujuan yang ingin dicapai sesuai rumusan masalah. Disusun dalam bentuk pernyataan yang jelas dan operasional
* 1.4 Manfaat Penelitian: Menjelaskan kegunaan hasil penelitian secara teoritis dan praktis. Ditujukan bagi pihak terkait seperti peneliti, guru, atau lembaga.
* 1.5 Batasan Penelitian: Menjelaskan ruang lingkup penelitian agar tidak melebar. Pembatasan mencakup variabel, subjek, atau materi penelitian, misalkan:

Agar penelitian ini terfokus dan tidak meluas dari topik yang diteuntukan, maka batasan masalah dalam penelitian ini ditetapkan sebagai berikut:

1. ...
2. ...
3. ...

# 1.1 Latar Belakang

Industri *video game* merupakan salah satu sektor hiburan digital terbesar di dunia. Laporan *Games Market 2026 Year-to-Date* edisi November 2026 (Newzoo, 2026) memproyeksikan pendapatan pasar *game* global mencapai 216,9 miliar dolar Amerika Serikat dengan pertumbuhan sebesar 7,6% secara tahunan. Di tengah persaingan pasar yang ketat, ulasan pemain di platform digital idealnya dimanfaatkan sebagai bahan evaluasi objektif bagi pengembang sekaligus referensi tepercaya bagi calon pembeli.

Salah satu fenomena terbesar tahun ini adalah peluncuran *Grand Theft Auto VI* (GTA VI) pada 19 November 2026. Laporan Newzoo Tahun 2026 mencatat penjualan digital GTA VI mencapai sekitar 180 juta dolar di enam pasar utama Barat hanya dalam minggu pertama pembukaan *pre-order*. Banyaknya dan tingginya ekspektasi publik memicu perbedaan penilaian yang mencolok di situs Metacritic: para kritikus memberikan *Metascore* hampir sempurna (99 dari 100), sedangkan penilaian rata-rata pemain (*User Score*) jauh lebih rendah di angka 6,1 dari 10 pada hari peluncuran, yang masuk kategori campuran (*mixed or average*).

Kesenjangan tersebut tampak nyata pada 43.260 ulasan mentah pemain GTA VI yang dikumpulkan dari Metacritic melalui Kaggle (ektarr, 2026). Penilaian pemain terbelah tajam di antara skor tertinggi dan terendah dengan beragam pro dan kontra mengenai grafis, cerita, performa, hingga kendala teknis (*bug*). Membaca dan menyimpulkan puluhan ribu ulasan teks secara manual tidak efisien serta rentan terhadap subjektivitas, terlebih data ulasan nyata memiliki keragaman bahasa, duplikasi, karakter tidak relevan, dan ketimpangan jumlah data pada kategori netral.

Untuk mengatasi kendala tersebut, analisis sentimen otomatis berbasis *Machine Learning* menjadi solusi yang cepat dan terukur. Di antara algoritma non-*Artificial Neural Network* (non-ANN), *Support Vector Machine* (SVM) terbukti tangguh dalam klasifikasi teks. Sejak studi pionir Pang dkk. (2002) yang meraih akurasi 82,9% pada ulasan film, keandalan SVM terus teruji pada ulasan *game* terkini, seperti penelitian Dewi dkk. (2025) pada *Roblox* dengan akurasi 87,03% serta Azhar dan Widodo (2026) pada *EA FC 26* di Steam dengan akurasi 82,26% yang mengungguli *Naïve Bayes*.

Meskipun demikian, sebagian besar penelitian terdahulu masih berfokus pada *game* *mobile* atau klasifikasi dua kategori saja (positif dan negatif), sehingga kajian ulasan *game* konsol berskala besar yang terpolarisasi ekstrem ke dalam tiga kategori sentimen (Positif, Netral, dan Negatif) masih terbatas. Oleh karena itu, penelitian ini menguji dan membandingkan performa algoritma SVM non-ANN menggunakan kernel Linear dan kernel *Radial Basis Function* (RBF) guna menghasilkan klasifikasi sentimen ulasan pemain GTA VI yang akurat, efisien, dan dapat dipertanggungjawabkan.

# 1.2 Rumusan Masalah

Berdasarkan latar belakang di atas, rumusan masalah dalam penelitian ini adalah sebagai berikut:

1. Bagaimana performa algoritma *Support Vector Machine* (SVM) non-*Artificial Neural Network* (non-ANN) dalam mengklasifikasikan sentimen ulasan pemain *Grand Theft Auto VI* ke dalam kategori Positif, Netral, dan Negatif?
2. Berapa tingkat akurasi yang dicapai oleh kernel Linear dan kernel *Radial Basis Function* (RBF)?
3. Manakah konfigurasi SVM antara kernel Linear dan kernel *Radial Basis Function* (RBF) yang memberikan kinerja paling optimal sekaligus mampu menyikapi ketimpangan jumlah data pada kategori sentimen netral?

# 1.3 Tujuan Penelitian

Sejalan dengan rumusan masalah yang telah dirumuskan, tujuan yang ingin dicapai dalam penelitian ini adalah sebagai berikut:

1. Mengimplementasikan dan mengevaluasi performa klasifikasi sentimen otomatis menggunakan algoritma *Support Vector Machine* (SVM) non-ANN.
2. Mengukur tingkat akurasi dari kernel Linear dan kernel *Radial Basis Function* (RBF).
3. Membandingkan kinerja kernel Linear dan kernel *Radial Basis Function* (RBF) untuk menentukan model SVM terbaik beserta kelebihan dan keterbatasannya dalam menangani ketimpangan jumlah data antarkategori sentimen.

# 1.4 Manfaat Penelitian

Hasil dari penelitian ini diharapkan dapat memberikan kontribusi baik secara teoritis maupun praktis bagi berbagai pihak terkait, antara lain:

### 1.4.1 Manfaat Teoritis

1. Memperkaya khazanah literatur ilmiah di bidang kecerdasan buatan dan pengolahan bahasa alami, khususnya penerapan algoritma *Machine Learning* non-ANN (*Support Vector Machine*) pada data teks ulasan *game* berskala puluhan ribu dengan kondisi polarisasi dan ketimpangan data.
2. Memberikan bahan rujukan berbasis hasil pengujian nyata terkait perbandingan efektivitas kernel Linear dan kernel *Radial Basis Function* (RBF) pada klasifikasi sentimen tiga kelas (Positif, Netral, dan Negatif), yang dapat dijadikan acuan bagi mahasiswa maupun peneliti selanjutnya.

### 1.4.2 Manfaat Praktis

1. Memberikan gambaran objektif dan terstruktur bagi pengembang *game* terkait kekuatan produk maupun keluhan utama yang paling sering disuarakan pemain GTA VI, sehingga dapat dimanfaatkan sebagai masukan perbaikan pembaruan *game* di masa mendatang.
2. Menyajikan ringkasan opini publik secara lebih jernih dan berimbang kepada calon pembeli di tengah maraknya polarisasi penilaian ekstrem pada situs ulasan *online*.
3. Menjadi contoh studi kasus bagi akademisi, dosen, dan institusi pendidikan terkait penerapan kecerdasan buatan yang utuh, terukur, dan dapat direproduksi dalam penelitian lanjutan di bidang ilmu komputer.

# 1.5 Batasan Masalah

Agar penelitian ini terfokus dan tidak meluas dari topik yang ditentukan, maka batasan masalah dalam penelitian ini ditetapkan sebagai berikut:

1. Data penelitian bersumber dari *dataset* publik *GTA VI User Reviews* pada platform Kaggle (ektarr, 2026) yang menghimpun ulasan pengguna *Grand Theft Auto VI* dari Metacritic untuk konsol PlayStation 5 dan Xbox Series X selama periode awal peluncuran (19 hingga 22 November 2026) sebanyak 43.260 ulasan mentah.
2. Penelitian ini dibatasi khusus pada ulasan berbahasa Inggris yang diperoleh melalui proses penyaringan bahasa otomatis agar sesuai dengan kamus pembersihan kata yang dipakai, sehingga ulasan dalam bahasa selain Inggris tidak disertakan pada tahap pemodelan.
3. Sentimen ulasan dibagi menjadi tiga kategori, yakni Positif, Netral, dan Negatif, yang ditentukan secara otomatis berdasarkan rentang skor penilaian pengguna pada skala 0 hingga 10 tanpa melibatkan pelabelan manual oleh ahli bahasa.
4. Pemodelan klasifikasi sentimen dibatasi secara ketat pada pendekatan *Machine Learning* non-*Artificial Neural Network* (non-ANN), yaitu algoritma *Support Vector Machine* (SVM), dengan membandingkan dua jenis fungsi kernel: kernel Linear dan kernel *Radial Basis Function* (RBF).
5. Evaluasi kinerja model dilakukan secara *offline* menggunakan data uji yang telah disiapkan beserta visualisasi pola kata, tanpa membangun sistem aplikasi web atau pemantauan sentimen secara waktu nyata (*real-time*).
