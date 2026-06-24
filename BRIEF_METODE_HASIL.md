# Project Brief — Bab METODE & HASIL DAN DISKUSI

> Brief ini menjelaskan **approach** sistem dan menuliskan **hanya** dua bab paper:
> **Metode** dan **Hasil dan Diskusi**. (Judul, Abstrak, Pendahuluan, Kajian Pustaka,
> dan Kesimpulan sengaja TIDAK ditulis di sini, sesuai permintaan.)
>
> *Judul kerja (orientasi saja):* "Sistem Question Answering dan Peringkasan Dokumen
> Bahasa Indonesia berbasis Word Embedding, Cosine Similarity, Social Network Analysis,
> dan Klusterisasi Teks."
>
> Gambar yang dirujuk ada di folder `gambar_laporan/`; angka dari `hasil_analisis/`.

---

# 3. METODE

## 3.1 Gambaran Umum & Arsitektur Sistem

Penelitian ini merancang sebuah aplikasi penambangan teks yang mengubah satu dokumen
PDF Bahasa Indonesia menjadi basis pengetahuan interaktif. Sistem mengadopsi kerangka
**Retrieval-Augmented Generation (RAG)** dan menyediakan tiga mode: (1) *Question
Answering* (QA) untuk menjawab pertanyaan dari isi dokumen, (2) *Sidang* untuk menguji
pemahaman pengguna disertai penilaian otomatis, dan (3) *Ringkasan* berbasis klusterisasi
kalimat. Secara garis besar arsitektur terdiri atas **fase indexing** (dijalankan sekali
saat dokumen diunggah) dan **fase penggunaan** (tiga mode), sebagaimana ditunjukkan pada
**Gambar 1** (`01_arsitektur.png`).

Pada fase indexing, dokumen melewati rangkaian: ekstraksi teks → pembersihan → pemecahan
menjadi potongan (*chunk*) → pembobotan vektor (*embedding*) → penyimpanan ke basis data
vektor. Dari teks yang sama dibangun pula **graf Social Network Analysis (SNA)** berbasis
ko-okurensi kata kunci. Kedua artefak ini — basis vektor dan graf SNA — menjadi *sumber
retrieval bersama* yang dipakai oleh mode QA dan Sidang, sedangkan mode Ringkasan memakai
jalur pemrosesan kalimat tersendiri.

Implementasi menggunakan bahasa **Python** dengan pustaka utama: `sentence-transformers`
(word embedding), `scikit-learn` (cosine similarity dan K-Means), `ChromaDB` (basis vektor),
`networkx` dan `pyvis` (SNA), `PyMuPDF` (ekstraksi PDF), `PySastrawi` (pra-pemrosesan
Bahasa Indonesia), serta antarmuka `Streamlit`. Model bahasa besar (LLM) bersifat dapat
dipilih antara **Groq** (Llama-3.3-70B) dan **Google Gemini** (gemini-2.5-flash).

## 3.2 Data

Dokumen uji adalah draf skripsi Bahasa Indonesia (≈51 halaman; ±104.000 karakter setelah
daftar pustaka dibuang) bertema deteksi *shoplifting* pada video pengawasan. Setelah
dipecah, dokumen menghasilkan **99 chunk** (untuk QA) dan **433 kalimat isi** (untuk
ringkasan, setelah penyaringan). Aplikasi bersifat generik sehingga dokumen dapat diganti
tanpa mengubah kode.

## 3.3 Pra-pemrosesan Teks

Teks diekstraksi dari PDF menggunakan PyMuPDF. Tahap berikutnya adalah **penghapusan
daftar pustaka**: sistem memotong teks mulai dari heading "DAFTAR PUSTAKA"/"REFERENCES"
(kemunculan terakhir, pada paruh akhir dokumen) agar entri sitasi tidak mencemari korpus
maupun kata kunci. Selanjutnya dilakukan *cleaning* (menghapus karakter non-alfanumerik
selain tanda baca dasar) dan *case folding*. Untuk keperluan analisis frekuensi tersedia
pula tokenisasi, penghapusan *stopword*, dan *stemming* Bahasa Indonesia (PySastrawi).

## 3.4 Pembobotan Kata (TF-IDF) dan Word Embedding

**TF-IDF** dipakai untuk mengekstrak 50 kata kunci paling representatif; agar nilai IDF
bermakna, setiap kalimat diperlakukan sebagai satu "dokumen". Untuk representasi makna,
digunakan **word embedding** dari model *sentence-transformers*
`paraphrase-multilingual-MiniLM-L12-v2` (384 dimensi) yang mendukung Bahasa Indonesia.
Setiap chunk diubah menjadi vektor; embedding dihitung dari **teks chunk asli**, bukan
dari versi yang telah disisipi konteks dokumen (lihat pembahasan *contextual chunking*).

## 3.5 Pemecahan Chunk, Penyimpanan Vektor, dan Cosine Similarity

Dokumen dipecah dengan **sliding window** berbasis kata (200 kata per chunk, *overlap* 50
kata). Vektor chunk disimpan dalam **ChromaDB** secara persisten dengan metrik **cosine**,
sehingga embedding tidak perlu dihitung ulang antar-sesi. **Cosine similarity** menjadi
ukuran kemiripan utama: pada *retrieval*, kemiripan antara vektor kueri dan seluruh chunk
dihitung untuk mengambil *top-k* potongan paling relevan; pada mode Sidang, cosine juga
mengukur relevansi jawaban mahasiswa terhadap chunk acuan.

## 3.6 Social Network Analysis (Graf Ko-okurensi) dan Query Expansion

SNA dibangun sebagai **graf ko-okurensi kata kunci**. *Node* adalah 50 kata kunci hasil
TF-IDF; *edge* dibuat antara dua kata kunci yang **muncul bersama dalam kalimat yang sama**,
dengan bobot berupa **koefisien Jaccard**. Sebuah edge hanya dibuat bila pasangan kata
berko-okurensi minimal dua kali **dan** Jaccard ≥ ambang (default 0,15). Dari graf dihitung
**degree** dan **betweenness centrality** untuk mengidentifikasi konsep sentral, serta
dilakukan **deteksi komunitas** (*greedy modularity*) untuk menampilkan klaster topik.

Graf SNA dimanfaatkan untuk **query expansion**: kueri pengguna ditambatkan ke node kata
kunci yang paling mirip (berdasarkan embedding), lalu diperluas dengan kata-kata kunci
tetangganya pada graf sebelum *retrieval* dijalankan. Pendekatan ko-okurensi dipilih
karena mencerminkan relasi pemakaian kata yang nyata di dalam dokumen, berbeda dari graf
berbasis kemiripan-embedding yang cenderung hanya menautkan sinonim.

## 3.7 Question Answering dan Mode Sidang (RAG + LLM-as-judge)

Pada **mode QA**, potongan relevan hasil retrieval disuntikkan ke dalam *prompt* dan LLM
diminta menjawab **hanya** berdasarkan konteks tersebut untuk menekan halusinasi. Pada
**mode Sidang**, LLM berperan sebagai dosen penguji: mengajukan pertanyaan dari isi
dokumen, menanggapi jawaban mahasiswa, lalu melanjutkan ke pertanyaan berikutnya. Setiap
jawaban dinilai secara **hibrida**: (a) skor objektif *cosine similarity* terhadap chunk
acuan, dan (b) penilaian kualitatif **LLM-as-judge** pada akhir sesi yang menghasilkan
rapor empat kategori dengan skala bintang 0–5; skor akhir dihitung deterministik dari
rata-rata bintang.

## 3.8 Peringkasan Dokumen berbasis Klusterisasi Teks (Topik #7)

Mode Ringkasan menerapkan **klusterisasi teks** sebagai alat bantu peringkasan ekstraktif.
Tahapannya: (1) dokumen dipecah menjadi kalimat dengan *sentence splitter* Bahasa Indonesia
yang melindungi singkatan ("dll."), gelar ("Dr."), dan angka desimal, didahului normalisasi
Unicode (NFKC); (2) **lapisan filter** deterministik membuang *front matter*, Daftar Isi/
Gambar/Tabel, heading, fragmen list/sitasi, entri daftar pustaka, teks ter-spasi hasil OCR,
rumus/bullet, serta kalimat berbahasa Inggris (deteksi `langdetect`, seed terkunci); (3)
setiap kalimat di-*embed* dengan SBERT (kalimat mentah, tanpa *stopword removal*), lalu
**dedup** *near-duplicate* (cosine > 0,95) untuk membuang kalimat kembar; (4) kalimat
dikelompokkan dengan **K-Means** sehingga tiap klaster mewakili satu sub-topik; (5) dari
tiap klaster dipilih **kalimat terdekat ke centroid** sebagai wakil, lalu diurutkan sesuai
posisi aslinya menjadi ringkasan ekstraktif. Kualitas diukur dengan **silhouette score**,
*compression ratio*, dan *redundancy* (rata-rata cosine antar-wakil; makin rendah makin
baik). Fungsi `find_optimal_k` menyapu nilai *k* untuk memperoleh k\* (silhouette
tertinggi) sebagai diagnostik. Seluruh K-Means memakai `random_state=42` dan `n_init=10`
agar hasil deterministik.

## 3.9 Skema Pengujian

Pengujian dilakukan secara **otomatis dan dapat direproduksi**. Untuk QA, set uji dibuat
dengan teknik *synthetic QA generation* (selaras pendekatan RAGAS): LLM menyusun 10 pasang
(pertanyaan, jawaban) dari chunk dokumen, lalu diukur **Hit@k**, **Mean Reciprocal Rank
(MRR)** dengan relevansi berbasis konten. Untuk metode, dilakukan empat eksperimen (efek
ambang SNA, efek *top-k*, *contextual* vs *naive chunking*, dan query expansion SNA). Untuk
ringkasan, dilakukan studi parameter *k*, perbandingan strategi pemilihan wakil, dan analisis
dampak lapisan filter. Metrik retrieval (Hit@k, MRR) bersifat deterministik dan tidak
bergantung LLM, sehingga menjadi hasil utama yang stabil.

---

# 4. HASIL DAN DISKUSI

## 4.1 Akurasi Question Answering

**Tabel 1** dan **Gambar 2** (`02_qa_hitk_mrr.png`) merangkum akurasi retrieval QA pada 10
pertanyaan uji. Tanpa query expansion SNA, sistem memperoleh Hit@1 = 0,60; Hit@3 = 0,90;
Hit@5 = 0,90; dan MRR = 0,762. Dengan SNA, hasilnya naik menjadi Hit@1 = 0,70; Hit@3 = 0,90;
Hit@5 = 1,00; dan MRR = 0,803. Artinya, sistem menemukan potongan yang memuat jawaban di
antara tiga peringkat teratas pada ±90% kasus. Capaian ini menunjukkan bahwa kombinasi
word embedding + cosine similarity sudah efektif untuk QA atas dokumen Bahasa Indonesia.

| Mode | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| Tanpa SNA | 0,60 | 0,90 | 0,90 | 0,762 |
| Dengan SNA | 0,70 | 0,90 | 1,00 | 0,803 |

*Tabel 1. Akurasi retrieval QA (n = 10).*

## 4.2 Pengaruh Ambang Asosiasi SNA terhadap Struktur Graf

**Tabel 2** dan **Gambar 3** (`03_sna_threshold.png`) memperlihatkan bahwa ambang Jaccard
mengontrol kepadatan graf secara monoton: pada ambang 0,05 graf sangat padat (357 edge,
3 komunitas), sedangkan pada 0,30 graf terfragmentasi (9 edge, 32 komunitas). Nilai
**0,15** dipilih sebagai kompromi karena menghasilkan graf yang ringkas namun tetap
bermakna (52 edge, 12 komunitas) — cukup terhubung untuk *query expansion*, namun tidak
menjadi "hairball" yang sulit ditafsirkan.

| min_assoc (Jaccard) | edge | densitas | komunitas |
|---|---|---|---|
| 0,05 | 357 | 0,458 | 3 |
| 0,10 | 136 | 0,174 | 5 |
| **0,15** | **52** | **0,067** | **12** |
| 0,20 | 20 | 0,026 | 24 |
| 0,30 | 9 | 0,012 | 32 |

*Tabel 2. Struktur graf SNA pada berbagai ambang asosiasi.*

## 4.3 Pengaruh Top-K Retrieval

**Gambar 5** (`05_topk.png`) menunjukkan rata-rata relevansi menurun sangat landai dari
0,403 (k=1) ke 0,394 (k=5). Penurunan yang kecil ini mengindikasikan bahwa potongan
peringkat teratas memang paling relevan, sementara penambahan k hanya menyertakan potongan
yang sedikit kurang relevan. Nilai *top-k* moderat (mis. 3) memberikan keseimbangan antara
cakupan konteks dan ketepatan.

## 4.4 Contextual vs Naive Chunking

**Gambar 6** (`06_chunking.png`) membandingkan dua strategi *chunking*. Mengejutkan,
**naive chunking** justru lebih unggul (relevansi 0,640) dibanding **contextual chunking**
(0,403). Penyebabnya, menyisipkan konteks dokumen yang sama ke setiap chunk
**menyeragamkan** embedding sehingga fakta spesifik "tenggelam". Temuan ini menjadi dasar
keputusan untuk meng-*embed* teks chunk asli. Manfaat *contextual chunking* diperkirakan
baru muncul pada korpus dengan banyak referensi anaforik, bukan pada dokumen tunggal ini.

## 4.5 Pengaruh Query Expansion SNA

**Gambar 4** (`04_sna_relevansi.png`) menegaskan kontribusi SNA: rata-rata relevansi
retrieval naik dari **0,403** (tanpa SNA) menjadi **0,462** (dengan SNA), atau **+14,6%**.
Hasil ini konsisten dengan kenaikan MRR pada Subbab 4.1. Diskusi penting: pada rancangan
awal, SNA dibangun dari kemiripan-embedding antar kata kunci dan justru **menurunkan**
kualitas; setelah diubah ke **ko-okurensi**, *query expansion* menjadi bermanfaat.
Pelajaran metodologisnya: untuk SNA pada teks, **relasi ko-okurensi lebih tepat daripada
kemiripan makna**.

## 4.6 Studi Parameter k (Ringkasan)

**Gambar 7** (`07_silhouette_k.png`) menyajikan sapuan nilai *k*. Silhouette tertinggi
berada pada k\* = 15 (≈0,073), namun rentang silhouette sangat sempit (0,06–0,07) sehingga
**tidak ada k yang benar-benar dominan**. Nilai silhouette yang rendah ini **wajar** untuk
klaster kalimat berdimensi tinggi yang temanya saling tumpang-tindih, dan bukan indikasi
kegagalan. Sebaliknya, *redundancy* turun konsisten (0,52 → 0,31) seiring naiknya *k*,
sementara *compression ratio* naik — artinya makin banyak klaster, ringkasan makin beragam
namun makin panjang. Karena itu panjang ringkasan diserahkan ke kendali pengguna, dengan
k\* hanya sebagai diagnostik.

## 4.7 Strategi Pemilihan Kalimat Representatif

Perbandingan strategi (`strategi_representatif.csv`) menunjukkan **centroid-nearest**
menghasilkan ringkasan lebih tidak redundan (*redundancy* = 0,309) dibanding pemilihan
berbasis **skor TF-IDF tertinggi** (*redundancy* = 0,339). Memilih kalimat terdekat ke
centroid tiap klaster membuat wakil antar-klaster saling berjauhan, sehingga pengulangan
informasi ditekan.

## 4.8 Dampak Lapisan Filter terhadap Kualitas Klaster

**Gambar 8** (`08_filter_impact.png`) membuktikan manfaat pembersihan: sebelum filter
korpus berisi 643 kalimat (silhouette 0,061; redundancy 0,316), sesudah filter menjadi
433 kalimat dengan **silhouette naik (0,073)** dan **redundancy turun (0,309)**. Dengan
demikian, membuang *front matter*, daftar isi, sitasi, dan kalimat non-prosa terbukti
menaikkan kualitas klaster sekaligus menekan duplikasi.

## 4.9 Diskusi Umum dan Keterbatasan

Sintesis temuan: (1) **SNA ko-okurensi** memperbaiki retrieval (+14,6%; MRR 0,762→0,803);
(2) **contextual chunking tidak selalu lebih baik** — pada dokumen tunggal justru menurunkan
relevansi; (3) **cosine similarity bukan ukuran kebenaran/kedalaman** — pada mode Sidang
jawaban benar tetapi dangkal dapat berskor cosine tinggi (mis. 0,70) namun dinilai rendah
oleh LLM-judge (mis. 35/100), sehingga **evaluasi hibrida** (cosine + LLM-judge) lebih
adil; (4) **kebersihan data krusial** baik untuk QA (membuang daftar pustaka) maupun untuk
ringkasan (lapisan filter); (5) **klusterisasi menekan redundansi** ringkasan.

Keterbatasan penelitian: variansi LLM-judge antar-run; sensitivitas cosine terhadap gaya
bahasa; kesulitan *dense retrieval* pada fakta numerik pendek; ketergantungan pada kuota
API LLM (dimitigasi dengan *retry* dan pilihan provider); serta evaluasi pada satu dokumen
sehingga generalisasi memerlukan korpus yang lebih luas.
