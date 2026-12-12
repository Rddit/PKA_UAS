# 4.1 Hasil Eksplorasi Data dan Visualisasi Teks

Tahap awal analisis berfokus pada temuan pola distribusi data serta gambaran kata yang paling menonjol di tiap sentimen. Pembahasan pada subbab ini dibagi menjadi tiga bagian, yaitu hasil eksplorasi distribusi data, sampel hasil pembersihan teks, dan visualisasi kata dominan (*WordCloud*).

### 4.1.1 Hasil Eksplorasi Distribusi Rating dan Sentimen

Hasil eksplorasi skor awal pada **Gambar 4.1** memperlihatkan pola polarisasi berbentuk huruf U yang sangat tajam. Sebagian besar ulasan berkumpul pada dua kutub ekstrem, yakni skor 0 sebanyak **30,9% (10.160 ulasan)** dan skor 10 sebanyak **31,9% (10.514 ulasan)**, sedangkan skor menengah atau netral (5 hingga 6) masing-masing hanya menyumbang 2,1% sampai 3,3%.

*(Letakkan **Gambar 4.1** `results/01_rating_distribution.png` Distribusi Skor / Rating Awal Ulasan Pengguna GTA VI di sini)*

Pola polarisasi tersebut berdampak langsung pada komposisi ketiga kategori sentimen pada **Gambar 4.2**. Sentimen **Negatif** menempati porsi terbesar (**54,55%**), diikuti **Positif** (**40,05%**), sementara kategori **Netral** hanya mencapai **5,40%**. Kesenjangan hingga **10,10 kali lipat** antara kelas terbesar dan terkecil inilah yang menjadi tantangan utama model dalam mengenali ulasan Netral pada tahap pengujian.

*(Letakkan **Gambar 4.2** `results/02_sentiment_distribution.png` Distribusi Kelas Sentimen Ulasan Pengguna GTA VI di sini)*

### 4.1.2 Sampel Hasil Pembersihan Teks

Untuk memperlihatkan perubahan konkret dari proses pembersihan teks yang dijelaskan pada Bab 3, **Tabel 4.1** menampilkan lima sampel ulasan sebelum dan sesudah pembersihan dari `results/preprocessing_samples.csv`.

**Tabel 4.1** Sampel Perbandingan Teks Sebelum dan Sesudah Pembersihan

| No | Skor | Sentimen | Teks Ulasan Awal (*Original*) | Teks Bersih (*Cleaned Text*) |
| :---: | :---: | :---: | :--- | :--- |
| 1 | 10 | Positif | *Holy Peak it’s an incredible masterpiece the visuals the sound the characters the story just everything is so pretty and good* | `holy peak incredible masterpiece visuals sound character story pretty good` |
| 2 | 8 | Positif | *THE game is really great rockstar only need to fix a few bugs and broken animations* | `game really great rockstar need fix bug broken animation` |
| 3 | 0 | Negatif | *it's just another gta game with more unwanted Realism, you will have fun seeing the new features at first after then every thing going to be boring too fast, and the story isn't good at all, the worst story in all gta history.. it's just a disappointment* | `gta game unwanted realism fun seeing new feature thing going boring fast story good worst story gta history disappointment` |
| 4 | 0 | Negatif | *I mean I'm really dissapointed in this, the hype was massive and we got another Cyperpunk at release. I mean really, GREATEST GAME OF ALL TIME? Not even close* | `mean really dissapointed hype massive got cyperpunk release mean really greatest game time close` |
| 5 | 5 | Netral | *The game have bunch of bugs, but as far as I played it was enjoyable, story is pretty good, but the best part for me is a lot of cool easter eggs.* | `game bunch bug far played enjoyable story pretty good best lot cool easter egg` |

Tabel 4.1 menunjukkan bahwa huruf kapital (`THE`), tanda baca, dan kata umum telah bersih, sedangkan bentuk jamak berubah menjadi kata dasar (`bugs` menjadi `bug`, `features` menjadi `feature`) sehingga menyisakan kata kunci penentu sentimen seperti `masterpiece`, `disappointment`, dan `enjoyable`.

### 4.1.3 Visualisasi Kata Dominan (*WordCloud*) per Sentimen

Pola topik pembicaraan pemain di ketiga sentimen dipetakan melalui visualisasi *WordCloud* pada **Gambar 4.3, Gambar 4.4, dan Gambar 4.5**.

*(Letakkan **Gambar 4.3** `results/04_wordcloud_positif.png` WordCloud Sentimen Positif di sini)*

*(Letakkan **Gambar 4.4** `results/04_wordcloud_negatif.png` WordCloud Sentimen Negatif di sini)*

*(Letakkan **Gambar 4.5** `results/04_wordcloud_netral.png` WordCloud Sentimen Netral di sini)*

Pengamatan ketiga *WordCloud* tersebut mengungkap perbedaan fokus opini pemain sebagai berikut:

1. **Sentimen Positif:** Di luar kata objek gim (`game`, `gta`, `rockstar`), pemain paling banyak memuji luas dunia dan cerita melalui kata `world` (5.513 kali), `story` (5.030 kali), `best` (4.155 kali), `good` (2.667 kali), `graphic` (2.610 kali), dan `great` (2.336 kali), beserta pujian kuat seperti `amazing`, `incredible`, dan `masterpiece`.
2. **Sentimen Negatif:** Keluhan didominasi isu performa, lamanya penantian, dan kebosanan, tampak dari kata `year` (4.988 kali), `fps` (4.567 kali), `boring` (4.006 kali), `simulator` (3.366 kali), serta istilah kritik seperti `bug`, `chore`, `woke`, `garbage`, dan `disappointment`.
3. **Sentimen Netral:** Kosakata dominannya bercampur antara pujian (`world` 783 kali, `good` 732 kali, `great`) dan keluhan (`fps` 660 kali, `bug`, `boring`), yang membuat batas pembedanya dengan dua kelas ekstrem relatif tipis.

---

# 4.2 Hasil Pengujian dan Perbandingan Model SVM

Pengujian kedua variasi model SVM pada 6.582 data uji menghasilkan perbandingan performa keseluruhan pada **Tabel 4.2** dan rincian metrik per kelas pada **Tabel 4.3**.

**Tabel 4.2** Perbandingan Kinerja Model SVM Kernel Linear dan Kernel RBF

| Model SVM | *Accuracy* | *Macro Precision* | *Macro Recall* | *Macro F1-Score* | *Weighted F1-Score* | *Support Vectors* | Waktu Latih (detik) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SVM Kernel Linear | 80,07% | 65,52% | **68,80%** | **65,30%** | 82,58% | **13.658** | **260,92** |
| SVM Kernel RBF | **87,62%** | **69,91%** | 64,27% | 64,96% | **86,16%** | 16.355 | 313,00 |

**Tabel 4.3** Rincian Performa per Kelas Sentimen pada Data Uji

| Model | Kelas Sentimen | *Precision* | *Recall* | *F1-Score* | Jumlah Data Uji |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **SVM Kernel Linear** | Negatif | 89,21% | 78,75% | 83,65% | 3.590 |
| | Netral | 16,14% | **40,45%** | **23,08%** | 356 |
| | Positif | 91,19% | 87,22% | 89,16% | 2.636 |
| **SVM Kernel RBF** | Negatif | 87,06% | **93,87%** | **90,34%** | 3.590 |
| | Netral | **32,04%** | 9,27% | 14,38% | 356 |
| | Positif | 90,64% | **89,68%** | **90,16%** | 2.636 |

Sebaran prediksi benar dan salah di tiap kategori sentimen ditampilkan secara berdampingan pada *Confusion Matrix* di **Gambar 4.6**.

*(Letakkan **Gambar 4.6** `results/03_confusion_matrix_comparison.png` Perbandingan Confusion Matrix SVM Kernel Linear vs RBF di sini)*

Berdasarkan Tabel 4.2, Tabel 4.3, dan Gambar 4.6, terdapat tiga temuan utama:

1. **Keunggulan Akurasi Kernel RBF:** SVM Kernel RBF mencapai akurasi tertinggi sebesar **87,62%** (*Weighted F1-Score* **86,16%**), unggul **+7,55%** dari Kernel Linear (**80,07%**). Pada Gambar 4.6, Kernel RBF menebak benar **93,9%** ulasan Negatif (3.370 dari 3.590) dan **89,7%** ulasan Positif (2.364 dari 2.636), sehingga *F1-Score* kedua kelas utama melampaui 90%. Hal ini membuktikan batas pemisah melengkung (*non-linear*) milik RBF lebih cocok menangkap kombinasi kata ulasan gim.
2. **Kepekaan Kernel Linear pada Kelas Netral:** Kernel Linear meraih *Macro F1-Score* sedikit lebih tinggi (**65,30%** berbanding **64,96%**) karena mampu mengenali **144 dari 356 ulasan Netral (*Recall* 40,45%)**, jauh di atas Kernel RBF yang hanya menangkap **33 ulasan Netral (*Recall* 9,27%)** akibat mayoritas data Netral (255 ulasan atau 71,6%) tertarik ke kelas Negatif.
3. **Efisiensi Komputasi:** Kernel Linear lebih cepat dilatih (**260,92 detik** berbanding **313,00 detik**) dengan jumlah *support vectors* lebih ringkas (**13.658** berbanding **16.355**).

---

# 4.3 Analisis Kesalahan Prediksi (*Error Analysis*)

Pada model terbaik (SVM Kernel RBF), masih terdapat **815 kesalahan prediksi (12,38%)** dari 6.582 data uji. Pemeriksaan langsung terhadap sampel kesalahan tersebut dirangkum pada **Tabel 4.4**.

**Tabel 4.4** Contoh Nyata Kesalahan Prediksi Model SVM pada Data Uji

| Kasus | Skor | Label Asli | Prediksi RBF | Kutipan Ulasan Asli (*Original*) | Hasil Pembersihan (*Cleaned Text*) |
| :---: | :---: | :---: | :---: | :--- | :--- |
| 1 | 0 | Negatif | Positif | *"The best videogame of the history. Absolute perfection. 100000 new mechanics."* | `best videogame history absolute perfection new mechanic` |
| 2 | 0 | Negatif | Positif | *"A game without story and nothing original new in the game just like others gta games, the best gta is 4"* | `game story original new game like gta game best gta` |
| 3 | 8 | Positif | Negatif | *"Honestly, that doesn't even feel like Grand Theft Auto anymore it’s completely lost the identity that made the series great it just feels like red dead but in a stupid modern world plus there's no freedom like we used to"* | `honestly feel like grand theft auto anymore completely lost identity series great feel like red dead stupid modern world plus freedom like used` |
| 4 | 5 | Netral | Negatif | *"It’s mid guys. Graphics are great forsure. But it’s boring to the point at which I’d rather just go outside and play real life. It feels like a chore to play."* | `mid guy graphic great forsure boring point outside play real life feel like chore play` |

Keempat pola utama penyebab kesalahan prediksi pada Tabel 4.4 meliputi:

1. **Sarkasme dan Ironi (Kasus 1):** Pengulas memberi skor 0, tetapi menulis kalimat pujian ekstrem (*"Absolute perfection"*). Karena TF-IDF hanya menghitung bobot kata tanpa memahami sindiran, kata `best` dan `perfection` membuat model menebak Positif.
2. **Hilangnya Kata Negasi (Kasus 2):** Kata penyangkal `without` dan `nothing` ikut terhapus pada tahap *stopword removal*, sehingga sisa teksnya (`story original new`, `best gta`) terbaca sebagai pujian.
3. **Ketidaksesuaian Skor dan Isi Ulasan / *Rating-Review Mismatch* (Kasus 3):** Pengguna memberi skor tinggi (8), namun isi ulasannya penuh kritik (`lost`, `stupid`). Dalam hal ini, prediksi model sebenarnya sesuai dengan nada teks, tetapi dinilai salah oleh label skor.
4. **Ulasan Campuran pada Kelas Netral (Kasus 4):** Ulasan skor 5 hingga 6 menggabungkan pujian (`great`) sekaligus keluhan (`boring`, `chore`). Ditambah porsi kelas Netral yang sangat kecil (5,40%), model RBF cenderung menarik ulasan campuran tersebut ke kelas Negatif (323 dari 356 ulasan Netral salah terklasifikasi).
