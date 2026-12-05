
# App Moods – Analisis Sentimen Ulasan Shopee Menggunakan Multilayer Perceptron (MLP)

## Anggota Kelompok

| Nama | NIM | GitHub |
|---|---|---|
| Diva Cahya Fatikhah | 23031554206 | [@divacahya21](https://github.com/divacahya21) |
| Rosdiana Vivia Syandana | 23031554171 | [@vviasyanda](https://github.com/vviasyanda) |
| Eka Arinda Wulandari | 23031554185 | [@ekaarinda](https://github.com/ekaarinda) |

## Deskripsi Proyek

App Moods merupakan aplikasi analisis sentimen berbasis Text Mining dan Natural Language Processing (NLP) yang dikembangkan untuk mengidentifikasi sentimen pengguna berdasarkan ulasan pada platform e-commerce Shopee.

Sistem menerapkan tahapan text preprocessing yang meliputi case folding, text cleaning, normalisasi kata tidak baku, stopword removal, stemming, dan tokenization untuk menghasilkan representasi teks yang lebih terstruktur.

Teks hasil preprocessing kemudian ditransformasikan menjadi representasi numerik menggunakan Bag of Words (BoW) dan diproses oleh model Multilayer Perceptron (MLP) untuk mengklasifikasikan ulasan ke dalam tiga kelas sentimen, yaitu Positif, Netral, dan Negatif.

Model klasifikasi diintegrasikan ke dalam aplikasi web berbasis Streamlit yang memungkinkan pengguna memasukkan teks ulasan dan rating produk, serta memperoleh hasil analisis sentimen dalam bentuk visual secara interaktif.

## Tujuan Proyek

- Mengimplementasikan konsep Text Mining dan Natural Language Processing dalam analisis sentimen.
- Menerapkan tahapan text preprocessing pada ulasan berbahasa Indonesia.
- Melakukan normalisasi kata tidak baku menggunakan kamus bahasa alay.
- Mengimplementasikan Bag of Words sebagai metode representasi fitur teks.
- Mengimplementasikan Multilayer Perceptron untuk klasifikasi sentimen.
- Mengklasifikasikan ulasan pengguna ke dalam kelas Positif, Netral, dan Negatif.
- Mengintegrasikan model klasifikasi ke dalam aplikasi web berbasis Streamlit.
- Menyajikan hasil analisis sentimen melalui visualisasi yang interaktif dan mudah dipahami.

## Data dan Kelas Sentimen

Sistem dirancang untuk memproses data berupa teks ulasan pengguna Shopee berbahasa Indonesia.

Ulasan dapat mengandung kata baku, kata tidak baku, singkatan, angka, tanda baca, serta variasi penggunaan bahasa sehari-hari.

### Karakteristik Data

| Karakteristik | Keterangan |
|---|---|
| Jenis data | Data tekstual |
| Domain | Ulasan e-commerce |
| Platform | Shopee |
| Bahasa | Bahasa Indonesia |
| Input utama | Teks ulasan |
| Input tambahan | Rating produk |
| Rentang rating | 1–5 |
| Jumlah kelas | 3 |
| Jenis klasifikasi | Multiclass Classification |

### Kelas Sentimen

| Kelas | Deskripsi | Contoh Ulasan |
|---|---|---|
| Positif | Menunjukkan kepuasan atau pengalaman positif pengguna. | Barang bagus, pengiriman cepat, sangat puas. |
| Netral | Menunjukkan opini yang relatif netral atau tidak memiliki kecenderungan sentimen yang kuat. | Barang sudah diterima sesuai pesanan. |
| Negatif | Menunjukkan ketidakpuasan, keluhan, atau pengalaman negatif pengguna. | Barang rusak dan pengiriman sangat lama. |

Contoh ulasan pada tabel merupakan ilustrasi karakteristik setiap kelas sentimen.

Repository ini berfokus pada implementasi text preprocessing, inferensi model klasifikasi yang telah dilatih, dan deployment aplikasi.

## Metode

### 1. Text Input

Pengguna memasukkan teks ulasan melalui antarmuka aplikasi Streamlit.

Selain teks ulasan, pengguna dapat memilih rating produk dengan skala 1–5 menggunakan slider.

Sistem melakukan validasi untuk memastikan teks ulasan tidak kosong sebelum proses analisis sentimen dilakukan.

### 2. Text Preprocessing

Text preprocessing dilakukan untuk membersihkan dan menyeragamkan representasi teks sebelum proses ekstraksi fitur dan klasifikasi.

Tahapan text preprocessing yang digunakan adalah sebagai berikut.

#### Case Folding

Case folding merupakan proses mengubah seluruh karakter huruf menjadi huruf kecil untuk menyeragamkan penulisan kata.

Contoh:

| Sebelum | Sesudah |
|---|---|
| Barang BAGUS Banget | barang bagus banget |

#### Text Cleaning

Text cleaning dilakukan menggunakan Regular Expression (Regex) dan modul `string` untuk menghilangkan elemen teks yang tidak diperlukan.

Elemen yang dibersihkan meliputi:

- Mention atau username.
- URL dan tautan.
- Penanda retweet pada awal teks.
- Angka.
- Tanda baca ASCII.

Contoh:

| Sebelum | Sesudah |
|---|---|
| Barang bagus!!! Rating 5 | barang bagus rating |

#### Text Normalization

Normalisasi teks dilakukan untuk mengubah kata tidak baku, singkatan, dan bahasa informal menjadi kata yang lebih baku.

Proses normalisasi menggunakan kamus yang tersimpan dalam file `kamus_alay.csv`.

Kamus tersebut memiliki dua atribut utama:

| Atribut | Deskripsi |
|---|---|
| `slang` | Kata tidak baku atau bahasa informal. |
| `formal` | Bentuk kata baku hasil normalisasi. |

Data kamus dibaca menggunakan Pandas dan dikonversi menjadi dictionary untuk mempermudah proses pencocokan kata.

Normalisasi dilakukan dengan mengganti kata yang terdapat dalam kamus menggunakan bentuk kata formal yang sesuai.

#### Stopword Removal

Stopword removal dilakukan untuk menghapus kata-kata umum menggunakan daftar stopword Bahasa Indonesia dari Natural Language Toolkit (NLTK).

Tahapan ini bertujuan mengurangi jumlah kata yang dianggap kurang informatif dalam representasi fitur teks.

Resource stopword NLTK akan diunduh secara otomatis apabila belum tersedia pada perangkat.

#### Stemming

Stemming dilakukan untuk mengubah kata berimbuhan menjadi bentuk kata dasar menggunakan library Sastrawi.

Contoh:

| Kata Berimbuhan | Kata Dasar |
|---|---|
| Pengiriman | Kirim |
| Pembelian | Beli |
| Menggunakan | Guna |
| Pelayanan | Layan |
| Memuaskan | Puas |

Proses stemming membantu mengurangi variasi bentuk kata sehingga representasi fitur menjadi lebih konsisten.

#### Tokenization

Tokenization dilakukan menggunakan Regular Expression untuk memisahkan teks menjadi token berdasarkan pola kata.

Pola Regex yang digunakan:

```python
r"\b\w+\b"
```

Token hasil preprocessing kemudian digabungkan kembali menjadi satu string agar dapat digunakan sebagai masukan pada vectorizer.

### 3. Feature Extraction

Ekstraksi fitur dilakukan menggunakan pendekatan Bag of Words (BoW).

Bag of Words merupakan metode representasi teks yang mengubah kumpulan kata menjadi vektor numerik berdasarkan kosakata dan kemunculan kata.

Ilustrasi representasi Bag of Words:

| Dokumen | bagus | barang | cepat | kirim | rusak |
|---|---:|---:|---:|---:|---:|
| barang bagus | 1 | 1 | 0 | 0 | 0 |
| kirim cepat | 0 | 0 | 1 | 1 | 0 |
| barang rusak | 0 | 1 | 0 | 0 | 1 |

Vectorizer yang telah disimpan sebelumnya dimuat dari file:

`bow_vectorizer.pkl`

Pada proses inferensi, sistem menggunakan fungsi `transform()` untuk mengubah teks hasil preprocessing menjadi vektor fitur tanpa membentuk kosakata baru.

Hal ini dilakukan agar representasi fitur masukan tetap sesuai dengan kebutuhan model klasifikasi.

### 4. Multilayer Perceptron (MLP)

Multilayer Perceptron merupakan algoritma Artificial Neural Network (ANN) yang menggunakan beberapa lapisan neuron untuk mempelajari hubungan antara fitur masukan dan kelas target.

Secara konseptual, arsitektur MLP terdiri dari:

| Lapisan | Fungsi |
|---|---|
| Input Layer | Menerima representasi numerik teks hasil vectorization. |
| Hidden Layer | Mempelajari hubungan dan pola antarfitur. |
| Output Layer | Menghasilkan prediksi kelas sentimen. |

Ilustrasi konseptual arsitektur MLP:

```mermaid
flowchart LR
    A[Bag of Words Features] --> B[Input Layer]
    B --> C[Hidden Layer]
    C --> D[Output Layer]
    D --> E[Positif]
    D --> F[Netral]
    D --> G[Negatif]
```

Model klasifikasi yang telah dilatih sebelumnya disimpan dalam file:

`mlp_model.pkl`

Model dimuat menggunakan Joblib dan digunakan untuk menghasilkan prediksi sentimen berdasarkan vektor fitur teks.

### 5. Sentiment Classification

Teks ulasan yang telah melalui preprocessing dan vectorization diproses menggunakan model MLP melalui fungsi `predict()`.

Model menghasilkan salah satu dari tiga kelas sentimen:

- Positif
- Netral
- Negatif

Aplikasi juga memiliki kondisi logika berdasarkan kesesuaian rating dan hasil prediksi model.

| Prediksi Model | Kondisi Rating | Hasil Akhir |
|---|---|---|
| Positif | 4–5 | Positif |
| Netral | 3 | Netral |
| Negatif | 1–2 | Negatif |
| Kondisi lainnya | Semua rating | Mengikuti prediksi model |

Pada implementasi saat ini, rating digunakan dalam pemeriksaan kondisi setelah prediksi, tetapi tidak mengubah kelas yang dihasilkan oleh model MLP.

### 6. Model Deployment

Model klasifikasi dan vectorizer diintegrasikan ke dalam aplikasi web menggunakan Streamlit.

Komponen yang dimuat pada proses deployment meliputi:

- Model Multilayer Perceptron.
- Bag of Words vectorizer.
- Kamus normalisasi bahasa alay.
- Resource stopword Bahasa Indonesia.
- Stemmer Sastrawi.
- Aset visual hasil klasifikasi sentimen.

Aplikasi dapat melakukan analisis sentimen tanpa melakukan pelatihan ulang model setiap kali pengguna memasukkan ulasan.

## Alur Sistem

```mermaid
flowchart TD
    A[Input Ulasan Pengguna] --> B{Ulasan Kosong?}
    B -->|Ya| C[Tampilkan Peringatan]
    B -->|Tidak| D[Case Folding]
    D --> E[Text Cleaning]
    E --> F[Text Normalization]
    G[Kamus Alay CSV] --> F
    F --> H[Stopword Removal]
    H --> I[Stemming Sastrawi]
    I --> J[Regex Tokenization]
    J --> K[Penggabungan Token]
    K --> L[Bag of Words Vectorization]
    M[BoW Vectorizer] --> L
    L --> N[MLP Classification]
    O[Pretrained MLP Model] --> N
    N --> P[Prediksi Sentimen]
    Q[Input Rating 1-5] --> R[Pemeriksaan Kondisi Rating]
    P --> R
    R --> S{Hasil Sentimen}
    S -->|Positif| T[Visualisasi Positif]
    S -->|Netral| U[Visualisasi Netral]
    S -->|Negatif| V[Visualisasi Negatif]
```

## Fitur Aplikasi

| Fitur | Deskripsi |
|---|---|
| Text Input | Memasukkan teks ulasan pengguna melalui text area. |
| Rating Input | Memilih rating produk dengan skala 1–5 menggunakan slider. |
| Input Validation | Memastikan teks ulasan tidak kosong sebelum diproses. |
| Text Cleaning | Membersihkan elemen teks yang tidak diperlukan. |
| Text Normalization | Mengubah kata tidak baku menjadi bentuk formal. |
| Stopword Removal | Menghapus kata umum berdasarkan stopword Bahasa Indonesia. |
| Stemming | Mengubah kata berimbuhan menjadi kata dasar. |
| Tokenization | Memisahkan teks menjadi token menggunakan Regex. |
| Text Vectorization | Mengubah teks menjadi representasi numerik menggunakan Bag of Words. |
| Sentiment Classification | Mengklasifikasikan ulasan menggunakan model MLP. |
| Sentiment Visualization | Menampilkan gambar dan emotikon sesuai kelas sentimen hasil prediksi. |

## Hasil dan Visualisasi

Aplikasi menghasilkan keluaran berupa klasifikasi sentimen berdasarkan teks ulasan yang dimasukkan oleh pengguna.

Hasil klasifikasi ditampilkan menggunakan dua jenis aset visual, yaitu gambar label sentimen dan gambar emotikon.

| Hasil Prediksi | Visualisasi Sentimen | Visualisasi Emotikon |
|---|---|---|
| Positif | `positif.jpg` | `positif_emotikon.jpg` |
| Netral | `netral.jpg` | `netral_emotikon.jpg` |
| Negatif | `negatif.jpg` | `negatif_emotikon.jpg` |

### Visualisasi Sentimen

| Positif | Netral | Negatif |
|:---:|:---:|:---:|
| <img src="positif_emotikon.jpg" width="180"> | <img src="netral_emotikon.jpg" width="180"> | <img src="negatif_emotikon.jpg" width="180"> |

Visualisasi tersebut digunakan untuk membantu pengguna memahami hasil analisis sentimen secara lebih intuitif.

## Struktur Repository

```text
App-moods-TXT-Project/
│
├── AppMoods.py
├── bow_vectorizer.pkl
├── mlp_model.pkl
├── kamus_alay.csv
├── emoji.json
│
├── background final.png
├── bintang kosong.jpg
├── bintang.png
├── tombol search.jpg
│
├── positif.jpg
├── positif_emotikon.jpg
├── netral.jpg
├── netral_emotikon.jpg
├── negatif.jpg
├── negatif_emotikon.jpg
│
├── requirements.txt
└── README.md
```

### Deskripsi File

| File | Deskripsi |
|---|---|
| `AppMoods.py` | Program utama aplikasi yang berisi implementasi text preprocessing, vectorization, klasifikasi sentimen, dan antarmuka Streamlit. |
| `bow_vectorizer.pkl` | Vectorizer yang telah disimpan untuk mengubah teks menjadi representasi fitur numerik menggunakan pendekatan Bag of Words. |
| `mlp_model.pkl` | Model klasifikasi Multilayer Perceptron yang digunakan untuk memprediksi kelas sentimen. |
| `kamus_alay.csv` | Kamus normalisasi kata tidak baku dan bahasa informal ke dalam bentuk kata formal. |
| `emoji.json` | Kamus emoji yang dimuat oleh aplikasi sebagai resource pendukung. |
| `background final.png` | Aset background yang tersedia dalam repository. |
| `bintang kosong.jpg` | Aset visual ilustrasi bintang kosong. |
| `bintang.png` | Aset visual ilustrasi rating bintang. |
| `tombol search.jpg` | Aset visual tombol pencarian. |
| `positif.jpg` | Gambar hasil klasifikasi sentimen positif. |
| `positif_emotikon.jpg` | Gambar emotikon yang merepresentasikan sentimen positif. |
| `netral.jpg` | Gambar hasil klasifikasi sentimen netral. |
| `netral_emotikon.jpg` | Gambar emotikon yang merepresentasikan sentimen netral. |
| `negatif.jpg` | Gambar hasil klasifikasi sentimen negatif. |
| `negatif_emotikon.jpg` | Gambar emotikon yang merepresentasikan sentimen negatif. |
| `requirements.txt` | Daftar library Python yang diperlukan untuk menjalankan aplikasi. |
| `README.md` | Dokumentasi proyek, metode, struktur repository, dan panduan penggunaan aplikasi. |

## Cara Menjalankan Aplikasi

### 1. Clone Repository

```bash
git clone https://github.com/DivSyanKa-DivaSyandaEka/App-moods-TXT-Project.git

cd App-moods-TXT-Project
```

### 2. Membuat Virtual Environment

```bash
python -m venv venv
```

Aktivasi virtual environment pada Windows:

```bash
venv\Scripts\activate
```

Aktivasi virtual environment pada Linux atau macOS:

```bash
source venv/bin/activate
```

### 3. Instalasi Library

Instal seluruh dependensi Python yang tersedia pada file `requirements.txt`.

```bash
pip install -r requirements.txt
```

### 4. Persiapan Resource NLTK

Aplikasi akan mengunduh resource stopword secara otomatis apabila belum tersedia.

Resource tersebut juga dapat diunduh secara manual menggunakan perintah:

```bash
python -m nltk.downloader stopwords
```

### 5. Menjalankan Aplikasi

```bash
streamlit run AppMoods.py
```

Aplikasi dapat diakses melalui browser pada alamat:

```text
http://localhost:8501
```

Pastikan aplikasi dijalankan dari direktori utama repository agar seluruh file model, vectorizer, kamus, dan aset visual dapat ditemukan.

### 6. Penggunaan Aplikasi

1. Masukkan teks ulasan Shopee pada kolom yang tersedia.
2. Pilih rating produk dengan skala 1–5.
3. Klik tombol Analisis Sentimen.
4. Sistem melakukan text preprocessing dan vectorization.
5. Model MLP menghasilkan prediksi sentimen.
6. Hasil klasifikasi ditampilkan dalam bentuk gambar dan emotikon sesuai kelas sentimen.

## Keterbatasan

- Sistem menggunakan pendekatan Bag of Words yang tidak mempertimbangkan urutan dan konteks antarkata secara menyeluruh.
- Stopword removal berpotensi menghapus kata negasi yang memiliki peran penting dalam analisis sentimen.
- Normalisasi teks bergantung pada cakupan kosakata yang tersedia dalam kamus bahasa alay.
- Kamus emoji telah dimuat, tetapi belum diintegrasikan ke dalam tahapan text preprocessing.
- Rating produk belum digunakan sebagai fitur masukan model klasifikasi.
- Informasi dataset pelatihan dan hasil evaluasi model belum tersedia dalam repository.

## Referensi

- [Python Documentation](https://docs.python.org/3/)
- [Natural Language Toolkit (NLTK)](https://www.nltk.org/)
- [Sastrawi Python](https://github.com/sastrawi/sastrawi)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Scikit-learn Text Feature Extraction](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction)
- [Scikit-learn Neural Network Models](https://scikit-learn.org/stable/modules/neural_networks_supervised.html)
- [Multilayer Perceptron Classifier](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html)
- [Joblib Documentation](https://joblib.readthedocs.io/)
- [Streamlit Documentation](https://docs.streamlit.io/)

## Teknologi

<picture><img alt="Python" src="https://img.shields.io/badge/Python-7895B2?style=flat&logo=python&logoColor=white"></picture>
<picture><img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-CE8275?style=flat&logo=streamlit&logoColor=white"></picture>
<picture><img alt="Pandas" src="https://img.shields.io/badge/Pandas-9785BA?style=flat&logo=pandas&logoColor=white"></picture>
<picture><img alt="NLTK" src="https://img.shields.io/badge/NLTK-70A9A1?style=flat&logo=python&logoColor=white"></picture>
<picture><img alt="Sastrawi" src="https://img.shields.io/badge/Sastrawi-C5AD68?style=flat&logo=python&logoColor=white"></picture>
<picture><img alt="Regular Expression" src="https://img.shields.io/badge/Regular%20Expression-789BA8?style=flat"></picture>
<picture><img alt="Scikit-learn" src="https://img.shields.io/badge/Scikit--learn-D5A373?style=flat&logo=scikitlearn&logoColor=white"></picture>
<picture><img alt="Natural Language Processing" src="https://img.shields.io/badge/Natural%20Language%20Processing-91A982?style=flat"></picture>
<picture><img alt="Text Mining" src="https://img.shields.io/badge/Text%20Mining-B78DAF?style=flat"></picture>
<picture><img alt="Bag of Words" src="https://img.shields.io/badge/Bag%20of%20Words-789BA8?style=flat"></picture>
<picture><img alt="Multilayer Perceptron" src="https://img.shields.io/badge/Multilayer%20Perceptron-9785BA?style=flat"></picture>
<picture><img alt="Sentiment Analysis" src="https://img.shields.io/badge/Sentiment%20Analysis-CE8275?style=flat"></picture>
<picture><img alt="JSON" src="https://img.shields.io/badge/JSON-C5AD68?style=flat&logo=json&logoColor=white"></picture>
<picture><img alt="Pillow" src="https://img.shields.io/badge/Pillow-D5A373?style=flat&logo=python&logoColor=white"></picture>
<picture><img alt="Joblib" src="https://img.shields.io/badge/Joblib-91A982?style=flat&logo=python&logoColor=white"></picture>
<picture><img alt="GitHub" src="https://img.shields.io/badge/GitHub-8C899B?style=flat&logo=github&logoColor=white"></picture>
