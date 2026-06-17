# text_mining_tubes — Penguji Skripsi AI

Sistem **Question Answering** berbasis RAG untuk dokumen Bahasa Indonesia, menerapkan
**word embedding**, **cosine similarity**, dan **Social Network Analysis (SNA)**.
Tugas Besar mata kuliah Penambangan Teks.

## Fitur
- **Mode Tanya-Jawab (QA):** bertanya, sistem menjawab dari isi dokumen.
- **Mode Sidang:** AI menguji pemahaman layaknya dosen penguji + rapor penilaian.
- **Mode Ringkasan (Topik 7):** ringkasan ekstraktif berbasis **klusterisasi
  kalimat** (K-Means) — kalimat di-embed (SBERT), dikelompokkan per sub-topik,
  lalu kalimat terdekat ke centroid tiap klaster dirangkai jadi ringkasan.
  Sebelum embedding, kalimat melewati **lapisan filter** (normalisasi Unicode
  NFKC, buang front matter, Daftar Isi/Gambar/Tabel, heading, fragmen list/sitasi,
  daftar pustaka/nama penulis, teks ter-spasi OCR, rumus/bullet, dan kalimat
  Inggris) + **dedup near-duplicate** (cosine > 0,95) agar ringkasan bebas noise.
  Filter ini menjaga dokumen slide/materi bilingual tetap bersih, namun hasil
  terbaik tetap pada dokumen **prosa** (badan skripsi) — sesuai sifat ringkasan
  ekstraktif berbasis klaster.
  **Panjang ringkasan** dikontrol pengguna, TERPISAH dari `k*` silhouette-optimal
  yang ditampilkan sebagai diagnostik kualitas cluster (kurva silhouette vs k).
  Metrik: silhouette, compression ratio, redundancy.
- **SNA ko-okurensi:** peta konsep keyword (centrality, komunitas) + query expansion.
- **Vector store persisten** (ChromaDB), provider LLM dapat dipilih (Groq / Gemini).

## Teknik Penambangan Teks
Pra-pemrosesan (PySastrawi) · TF-IDF · word embedding (sentence-transformers
multilingual MiniLM) · cosine similarity · contextual & sliding-window chunking ·
SNA co-occurrence network · Retrieval-Augmented Generation · LLM-as-judge.

## Struktur
```
app.py                     # Aplikasi Streamlit
modules/                   # preprocessor, chunker, embedder, vector_store,
                           # sna_builder, retriever, penguji, llm,
                           # cluster_summarizer (ringkasan + klusterisasi)
analisis_pengujian.py      # 4 eksperimen analisis metode QA/SNA
analisis_summarization.py  # analisis fitur Ringkasan (sweep k, strategi, ROUGE)
evaluasi_qa.py             # evaluasi akurasi QA (Hit@k, MRR, answer-match)
test_pipeline.py           # uji fungsional pipeline
KONTEKS_LAPORAN.md         # dokumen konteks untuk laporan
```

## Menjalankan
```bash
python -m venv venv
# Windows: .\venv\Scripts\Activate.ps1   |  Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # lalu isi API key (Groq atau Gemini)
streamlit run app.py
```

## Analisis offline (untuk laporan)
```bash
# Eksperimen metode QA/SNA (4 eksperimen) → folder hasil_analisis/
python analisis_pengujian.py path/ke/dokumen.pdf

# Analisis fitur Ringkasan: sweep k (silhouette_vs_k.png + metrik_sweep.csv),
# perbandingan strategi representatif (strategi_representatif.csv),
# dampak filter BEFORE vs AFTER (perbandingan_filtering.csv + .png), ROUGE opsional.
python analisis_summarization.py path/ke/dokumen.pdf
python analisis_summarization.py path/ke/dokumen.pdf --reference ringkasan_acuan.txt
```

## Reproducibility
- Diuji pada **Python 3.11**. Versi seluruh paket di-pin di `requirements.txt`.
- Seluruh K-Means memakai **seed 42** (`random_state=42`, `n_init=10`) sehingga
  ringkasan & pemilihan `k*` deterministik: dokumen yang sama → angka identik.
- Embedding kalimat di-cache (`st.cache_data`) dengan key = isi dokumen, jadi
  tidak di-compute ulang dan hasilnya konsisten.
- Filter bahasa memakai `langdetect` dengan `DetectorFactory.seed = 0` sehingga
  deteksi bahasa (dan lapisan filter secara keseluruhan) deterministik.

## Konfigurasi (.env)
```
LLM_PROVIDER=gemini        # atau groq
GEMINI_API_KEY=...         # https://aistudio.google.com/apikey
GROQ_API_KEY=...           # https://console.groq.com/keys
```

> Catatan: `.env`, `venv/`, `chroma_db/`, dan dokumen PDF tidak disertakan ke repo
> (lihat `.gitignore`).
