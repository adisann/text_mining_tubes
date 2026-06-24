# Knowledge Transfer / Brief Paper — "Penguji Skripsi AI"

> Dokumen konteks untuk menulis **laporan paper** Tugas Besar Penambangan Teks.
> Ditujukan untuk **manusia** (penulis laporan) **dan LLM** (asisten penulisan).
> Berisi: ringkasan sistem, metode, hasil pengujian, analisis, keputusan desain,
> keterbatasan, dan pemetaan ke struktur laporan yang diminta.

---

## 0. Identitas Tugas

- **Mata kuliah:** Penambangan Teks (Text Mining), Semester 6.
- **Sub-CLO 3:** merancang, mengimplementasikan, **menguji**, dan **menganalisis**
  metode penambangan teks.
- **Topik #9:** *Question Answering system* dengan menerapkan **word embedding** dan
  **cosine similarity** serta **menggunakan SNA (Social Network Analysis)**.
- **Topik #7:** *Text Summarization* dengan bantuan **Klusterisasi Teks** (K-Means).
- **Bahasa pemrograman:** Python.
- **Dataset uji:** dokumen skripsi Bahasa Indonesia (deteksi *shoplifting* pada video
  pengawasan berbasis estimasi postur tubuh & klasifikasi sekuens temporal).
  ⚠️ **Catatan kepatuhan:** tugas menyarankan dataset terbuka (mis. Kaggle ≥2024).
  Penggunaan dokumen sendiri PERLU dikonfirmasi ke dosen; aplikasi bersifat generik
  sehingga dataset dapat diganti tanpa mengubah kode.

---

## 1. Ringkasan Sistem (Executive Summary)

**Penguji Skripsi AI** adalah aplikasi berbasis **Retrieval-Augmented Generation (RAG)**
yang mengubah sebuah dokumen PDF (skripsi) menjadi basis pengetahuan yang dapat:

1. **Menjawab pertanyaan** pengguna berdasarkan isi dokumen (mode *Question Answering*),
2. **Menguji pemahaman** pengguna layaknya dosen penguji sidang (mode *Sidang*), lengkap
   dengan evaluasi jawaban dan **rapor penilaian** akhir,
3. **Meringkas dokumen** secara ekstraktif berbasis **klusterisasi kalimat** (mode
   *Ringkasan*, Topik #7) — mencakup seluruh sub-topik, minim redundansi.

Teknik penambangan teks inti yang diterapkan:
- **Word embedding** — `sentence-transformers` (paraphrase-multilingual-MiniLM-L12-v2).
- **Cosine similarity** — pencarian potongan relevan, evaluasi jawaban, pemilihan wakil klaster.
- **SNA** — graf **ko-okurensi** kata kunci (node=keyword, edge=kemunculan bersama),
  untuk peta konsep + *query expansion*.
- **Klusterisasi teks (K-Means)** — mengelompokkan kalimat per sub-topik untuk ringkasan
  (Topik #7), dengan diagnostik *silhouette*.

Antarmuka: **Streamlit** (3 mode). LLM dapat dipilih: **Groq** (Llama 3.3 70B) atau
**Google Gemini** (gemini-2.5-flash) via toggle `.env`.

---

## 2. Arsitektur & Alur Data (Pipeline)

```
PDF → [extract teks] → [buang Daftar Pustaka] → [clean/lowercase]
    → [chunking sliding-window 200 kata, overlap 50]
    → [embedding tiap chunk] → [simpan ke ChromaDB (persisten)]
    → [TF-IDF keyword → graf SNA ko-okurensi]
                                   │
Pertanyaan user → [query expansion via SNA] → [embed query]
    → [cosine similarity vs chunk] → [top-k chunk] → [LLM menjawab dari konteks]
```

### Modul (folder `modules/`)
| Modul | Fungsi |
|---|---|
| `preprocessor.py` | ekstraksi PDF (PyMuPDF), **buang daftar pustaka**, cleaning, tokenisasi, stopword & stemming Sastrawi |
| `chunker.py` | sliding-window chunking + *contextual chunking* (chunk + konteks dokumen) |
| `embedder.py` | `ChunkEmbedder` — word embedding + cosine similarity |
| `vector_store.py` | `ChromaVectorStore` — penyimpanan vektor persisten (ChromaDB) |
| `sna_builder.py` | `SNABuilder` — TF-IDF keyword, graf ko-okurensi, centrality, komunitas, query expansion |
| `retriever.py` | `DocumentRetriever` — query expansion + cosine retrieval |
| `penguji.py` | `PengujiSkripsi` — persona penguji, QA, generate sidang, evaluasi, rapor (LLM-as-judge) |
| `cluster_summarizer.py` | **Topik #7** — filter kalimat, klusterisasi K-Means, pilih wakil, metrik (silhouette/compression/redundancy), `find_optimal_k` |
| `llm.py` | pemilih provider (Groq/Gemini) + retry transient error |

### Skrip pengujian (root)
| Skrip | Guna |
|---|---|
| `test_pipeline.py` | uji fungsional tiap modul (cetak ke terminal) |
| `analisis_pengujian.py` | 4 eksperimen analisis metode QA/SNA → `hasil_analisis/*.csv/png` |
| `analisis_summarization.py` | **Topik #7** — sweep k, strategi wakil, dampak filter, ROUGE → `hasil_analisis/` |
| `evaluasi_qa.py` | evaluasi akurasi QA dinamis (Hit@k, MRR, answer-match) → `hasil_analisis/` |
| `generate_figures.py` | figur paper 300dpi → `figures/` |
| `plot_style.py` | panduan visual bersama (anti-misleading) untuk seluruh grafik |

---

## 3. Metode / Teknik Penambangan Teks (untuk bab Metode)

1. **Pra-pemrosesan teks**
   - Ekstraksi teks PDF (PyMuPDF/`fitz`).
   - **Penghapusan daftar pustaka**: memotong teks mulai heading "DAFTAR PUSTAKA/
     REFERENCES" (kemunculan terakhir, paruh akhir dokumen) agar sitasi tidak
     mencemari korpus & keyword.
   - *Cleaning*: hapus karakter non-alfanumerik (kecuali . , ?), *case folding*.
   - (Tersedia) tokenisasi, *stopword removal* & *stemming* Bahasa Indonesia (PySastrawi).

2. **Pembobotan kata — TF-IDF**
   - Dipakai untuk mengekstrak top-N keyword (kalimat diperlakukan sebagai dokumen
     agar IDF bermakna).

3. **Word embedding**
   - Model multilingual MiniLM (384 dimensi), mendukung Bahasa Indonesia.
   - Embedding **teks chunk asli** (`original`) — lihat Keputusan Desain #2.

4. **Chunking**
   - *Sliding window* berbasis kata (200 kata, overlap 50).
   - *Contextual chunking* (chunk + ringkasan dokumen) diimplementasikan dan diuji
     sebagai pembanding (lihat Temuan).

5. **Penyimpanan vektor — ChromaDB**
   - Persisten ke disk (folder `chroma_db/`), metrik **cosine** (`hnsw:space=cosine`),
     similarity = 1 − distance.

6. **Cosine similarity**
   - Retrieval: kemiripan query vs seluruh chunk → top-k.
   - Evaluasi jawaban: kemiripan jawaban mahasiswa vs chunk relevan (badge skor).

7. **Social Network Analysis (SNA) — graf ko-okurensi**
   - **Node** = keyword (TF-IDF top-50).
   - **Edge** = dua keyword muncul bersama dalam kalimat yang sama; bobot =
     **koefisien Jaccard**; dibuat bila ko-okurensi ≥2 dan Jaccard ≥ ambang (default 0.15).
   - **Centrality**: degree & betweenness (mengidentifikasi konsep sentral).
   - **Deteksi komunitas**: *greedy modularity* (klaster topik berwarna pada visualisasi).
   - **Query expansion**: query ditambatkan ke node keyword terdekat (embedding), lalu
     diperluas dengan tetangga ko-okurensinya sebelum retrieval.

8. **RAG + LLM**
   - Potongan relevan disuntikkan ke prompt; LLM menjawab HANYA dari konteks (anti-halu).
   - **LLM-as-judge**: rapor sidang akhir (4 kategori, bintang 0–5) dinilai LLM; skor
     akhir dihitung deterministik dari rata-rata bintang.

9. **Klusterisasi Teks untuk Ringkasan (Topik #7)** — `cluster_summarizer.py`
   - **Sentence splitter Bahasa Indonesia** (lindungi singkatan "dll.", gelar "Dr.",
     desimal) + normalisasi Unicode NFKC.
   - **Lapisan filter kalimat (deterministik)**: buang front matter, Daftar Isi/Gambar/
     Tabel & heading, fragmen list/sitasi, entri daftar pustaka/nama penulis, teks
     ter-spasi OCR, rumus/bullet, dan kalimat Inggris (langdetect, `seed=0`).
   - **Embedding kalimat** (SBERT, kalimat mentah — TANPA stopword removal) +
     **dedup near-duplicate** (cosine > 0,95).
   - **K-Means** mengelompokkan kalimat → tiap klaster = satu sub-topik.
   - **Pemilihan wakil**: kalimat terdekat ke centroid tiap klaster, diurutkan posisi asli.
   - **Metrik**: silhouette (kualitas klaster), compression ratio, redundancy (cosine
     antar-wakil; makin rendah makin baik). `find_optimal_k` menyapu silhouette untuk k*.
   - (opsional) **refine_with_llm**: ringkasan ekstraktif dirangkai jadi paragraf abstraktif.

---

## 4. Dataset

- **Dokumen:** draft skripsi (≈51 halaman, ~104k karakter setelah buang daftar pustaka),
  menghasilkan **99 chunk**.
- **Domain:** computer vision — deteksi *shoplifting* dari CCTV (UCF-Crime), estimasi
  pose YOLOv8 (17 keypoint COCO, 51 fitur), tracking ByteTrack, *multivariate
  time-series*, model XceptionTime vs InceptionTime, pelabelan *weakly supervised*,
  resample 15 fps.
- **Bahasa:** Indonesia (isi) dengan istilah teknis Inggris.
- ⚠️ **Kepatuhan dataset** = satu-satunya item terbuka (konfirmasi ke dosen).

---

## 5. Pengujian & Hasil (untuk bab Hasil & Diskusi)

> Sumber angka: folder `hasil_analisis/` (CSV + PNG). Jalankan ulang skrip untuk
> regenerasi. Angka di bawah dari pengujian pada dokumen skripsi.

### 5.1 Evaluasi Akurasi QA (`evaluasi_qa.py`)
Set uji dibuat **otomatis** (synthetic QA generation à la RAGAS): LLM membuat 10 pasang
(pertanyaan, jawaban) dari chunk dokumen; relevansi diukur berbasis konten.

| Mode | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| Tanpa SNA | 0.60 | 0.90 | 0.90 | 0.762 |
| Dengan SNA | 0.70 | 0.90 | 1.00 | 0.803 |

→ Sistem menemukan potongan yang memuat jawaban di **top-3 ≈ 90%** kasus (MRR ≈ 0,8).
  Metrik retrieval ini **deterministik & stabil** (tidak butuh LLM) → hasil utama untuk laporan.
→ *Answer match rate* (jawaban LLM memuat inti kunci) bersifat opsional dan bergantung
  kuota LLM; jalankan `python evaluasi_qa.py "dokumen.pdf"` saat kuota Gemini longgar
  untuk mengisinya. Tidak wajib — metrik retrieval di atas sudah cukup sebagai hasil QA.

### 5.2 Eksperimen Analisis Metode (`analisis_pengujian.py`)

**Eksperimen 1 — Ambang asosiasi SNA → struktur graf:**
| min_assoc (Jaccard) | edge | densitas | komunitas |
|---|---|---|---|
| 0.05 | 357 | 0.458 | 3 |
| 0.10 | 136 | 0.174 | 5 |
| 0.15 | 52 | 0.067 | 12 |
| 0.20 | 20 | 0.026 | 24 |
| 0.30 | 9 | 0.012 | 32 |

**Eksperimen 2 — Top-K retrieval:** rata-rata relevansi turun landai 0.403→0.393
(K=1→5); chunk peringkat bawah makin kurang relevan.

**Eksperimen 3 — Contextual vs Naive chunking:** Naive **0.640** vs Contextual **0.403**.

**Eksperimen 4 — Query expansion SNA:** Tanpa SNA **0.403** vs Dengan SNA **0.462** (+14,6%).

### 5.3 Eksperimen Ringkasan / Klusterisasi (`analisis_summarization.py`, Topik #7)
Dokumen menghasilkan **433 kalimat isi** (dari 643 sebelum filter & dedup).

- **Studi parameter k** (`metrik_sweep.csv`, `silhouette_vs_k.png`): silhouette tertinggi
  pada **k\* = 15** (≈0,073), namun rentang silhouette kecil (0,06–0,07) → tidak ada k
  dominan; saat k naik **redundancy turun** (0,52 → 0,31) dan **compression naik**.
- **Strategi pemilihan wakil** (`strategi_representatif.csv`): **centroid-nearest
  redundancy 0,309 < TF-IDF 0,339** → centroid menghasilkan ringkasan lebih tidak redundan.
- **Dampak lapisan filter** (`perbandingan_filtering.csv/png`): sebelum 643 kalimat
  (silhouette 0,061; redundancy 0,316) → **sesudah 433 kalimat (silhouette 0,073 ↑;
  redundancy 0,309 ↓)** — bukti filter menaikkan kualitas klaster.
- **ROUGE** (opsional, `--reference`): dilewati bila tanpa ringkasan acuan.

---

## 6. Analisis & Temuan Utama (inti diskusi)

1. **SNA ko-okurensi memperbaiki retrieval (+0.06 relevansi; MRR 0.762→0.803).**
   Versi awal SNA memakai *kemiripan embedding* antar keyword (seperti tesaurus) yang
   justru menurunkan kualitas; setelah diubah ke **ko-okurensi** (relasi pemakaian nyata
   di teks), query expansion menjadi bermanfaat. Pelajaran: untuk SNA teks, **relasi
   ko-okurensi lebih tepat daripada kemiripan makna**.

2. **Contextual chunking MENURUNKAN kualitas pada dokumen ini.** Menempelkan konteks
   dokumen yang sama ke setiap chunk **menyeragamkan** embedding sehingga fakta spesifik
   tenggelam (0.640 → 0.403). Manfaat contextual chunking baru muncul pada korpus dengan
   banyak referensi anaforik; di sini retrieval memakai teks `original`.

3. **Cosine similarity ≠ kebenaran/kedalaman jawaban.** Pada mode sidang, jawaban benar
   namun dangkal bisa berskor cosine tinggi (mis. 0.70) tetapi dinilai rendah oleh
   LLM-judge (mis. 35/100). Ini membenarkan **pendekatan hybrid**: cosine (objektif,
   kemiripan leksikal) + LLM-judge (kualitatif, kedalaman).

4. **Kebersihan data krusial.** Tanpa membuang **daftar pustaka** dan menyaring **daftar
   isi**, retrieval salah menarik entri sitasi alih-alih isi metodologi. Data cleaning
   menaikkan kualitas QA secara signifikan.

5. **Trade-off ambang SNA.** Ambang asosiasi mengontrol kepadatan graf: rendah →
   "hairball" padat; tinggi → graf terfragmentasi. Nilai ~0.15 memberi graf ringkas
   namun bermakna (52 edge, 12 komunitas).

6. **Klusterisasi menekan redundansi ringkasan (Topik #7).** Memilih wakil dari klaster
   berbeda membuat kalimat ringkasan saling berjauhan → redundancy turun seiring k.
   Strategi centroid-nearest mengungguli TF-IDF (redundancy 0,309 vs 0,339).

7. **Lapisan filter menaikkan kualitas klaster (Topik #7).** Membuang front matter,
   daftar isi, sitasi, dan kalimat non-prosa menaikkan silhouette (0,061→0,073) dan
   menekan redundancy. **Silhouette rendah (~0,07) wajar** untuk klaster kalimat
   berdimensi tinggi yang temanya tumpang-tindih — bukan indikasi kegagalan.

---

## 7. Keterbatasan (untuk Diskusi/Kesimpulan)

- **Variansi LLM-judge**: penilaian sidang sedikit berbeda antar-run (sifat LLM).
- **Cosine sensitif gaya bahasa**: jawaban benar dengan diksi berbeda berskor rendah.
- **Retrieval fakta numerik pendek** (mis. "15") kadang sulit bagi *dense retrieval*.
- **Ketergantungan API**: butuh koneksi & kuota LLM (diatasi dengan retry + toggle provider).
- **Dataset tunggal**: evaluasi pada satu dokumen; generalisasi perlu korpus lebih luas.

---

## 8. Keputusan Desain Penting & Alasannya (untuk pertahanan ujian lisan)

| # | Keputusan | Alasan |
|---|---|---|
| 1 | SNA **ko-okurensi**, bukan kemiripan-embedding | relasi pemakaian nyata; graf bermakna; expansion membantu |
| 2 | Embed **`original`**, bukan `enhanced` (contextual) | terbukti retrieval lebih baik (Eksperimen 3) |
| 3 | **Buang daftar pustaka** sebelum chunking | mencegah sitasi mencemari korpus & keyword |
| 4 | Skor sidang **dihitung dari bintang 0–5** | adil (jawaban menyerah → 0) & deterministik |
| 5 | **Hybrid** cosine + LLM-judge | cosine objektif tapi dangkal; LLM menilai kedalaman |
| 6 | **ChromaDB** persisten | embedding tidak dihitung ulang tiap sesi |
| 7 | **Toggle provider** (Groq/Gemini) + retry | tahan rate-limit & error transient |
| 8 | Ringkasan: **embed kalimat MENTAH** (tanpa stopword removal) | stopword removal menurunkan kualitas embedding SBERT |
| 9 | Ringkasan: wakil = **centroid-nearest** | redundancy lebih rendah daripada TF-IDF (terbukti) |
| 10 | Ringkasan: **lapisan filter + dedup** sebelum klaster | menaikkan silhouette, menekan noise & duplikat |
| 11 | **Panjang ringkasan dikontrol pengguna**, terpisah dari k\* | k\* hanya diagnostik; user atur sesuai kebutuhan |

---

## 9. Pemetaan ke Struktur Laporan (panduan menulis)

- **Judul** — cerminkan: *Sistem Question Answering berbasis Word Embedding, Cosine
  Similarity, dan Social Network Analysis untuk Dokumen Bahasa Indonesia*.
- **Abstrak (≤250 kata)** — tujuan (QA atas dokumen ID), metode (RAG + embedding +
  cosine + SNA ko-okurensi), hasil utama (Hit@3 ≈0.9, MRR ≈0.8; temuan SNA & chunking).
- **Pendahuluan** — motivasi: kebutuhan menggali informasi dokumen panjang; pentingnya
  text mining; rumusan: bagaimana QA + SNA bekerja pada teks Indonesia.
- **Kajian Pustaka** — word embedding (Sentence-BERT/MiniLM), TF-IDF, cosine similarity,
  RAG, SNA/co-occurrence network & centrality, TextRank, query expansion, RAGAS
  (evaluasi RAG), **clustering-based extractive summarization (K-Means, silhouette)**.
  (Min. 15 referensi, 5 tahun terakhir.)
- **Metode** — uraikan Bagian 2 & 3 dokumen ini (pipeline + teknik QA/SNA + klusterisasi).
- **Hasil dan Diskusi** — tabel & grafik Bagian 5 (QA/SNA **dan** ringkasan) + analisis Bagian 6.
- **Kesimpulan** — sistem berhasil pada 2 topik; temuan utama (SNA ko-okurensi membantu,
  contextual chunking tidak selalu lebih baik, hybrid evaluation, klusterisasi menekan
  redundansi ringkasan); saran: korpus lebih besar, re-ranking, evaluasi manusia.

> Catatan: bila laporan mengangkat **dua topik (#9 + #7)**, judul & abstrak harus menyebut
> keduanya (QA berbasis SNA **dan** ringkasan berbasis klusterisasi).

### Kata kunci pencarian referensi
sentence embedding, multilingual MiniLM, cosine similarity retrieval, retrieval-augmented
generation, co-occurrence network text mining, keyword co-occurrence graph, degree/
betweenness centrality, community detection modularity, query expansion, RAG evaluation
RAGAS, clustering-based text summarization, K-Means sentence clustering, silhouette score,
Indonesian text mining, PySastrawi.

---

## 10. Cara Mereproduksi Hasil

```powershell
cd penguji-skripsi
.\venv\Scripts\Activate.ps1
python analisis_pengujian.py "PATH\dokumen.pdf"     # 4 eksperimen QA/SNA → hasil_analisis/
python analisis_summarization.py "PATH\dokumen.pdf" # eksperimen ringkasan (Topik #7)
python evaluasi_qa.py "PATH\dokumen.pdf" 10          # Hit@k, MRR, answer-match
python generate_figures.py                          # figur paper → figures/
streamlit run app.py                                # demo aplikasi (3 mode)
```
Konfigurasi LLM di `.env`: `LLM_PROVIDER=gemini|groq` + API key terkait.
Gambar siap-laporan terkurasi ada di folder **`gambar_laporan/`** (8 gambar).
