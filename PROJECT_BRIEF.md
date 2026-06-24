# PROJECT BRIEF — Penguji Skripsi AI

> Dokumen ringkas yang menjelaskan **apa yang telah dikerjakan**, **skema/arsitektur**,
> **flow tiap fitur**, dan **inventaris seluruh hasil evaluasi** (untuk bab Hasil &
> Pembahasan laporan). Pendamping: `KONTEKS_LAPORAN.md` (konteks penulisan paper).

---

## 1. Ikhtisar — Apa yang Telah Dibuat

Sebuah aplikasi **Streamlit** bernama **Penguji Skripsi AI** yang mengubah dokumen PDF
(skripsi Bahasa Indonesia) menjadi basis pengetahuan interaktif. Mengerjakan **dua topik**
penambangan teks sekaligus, dengan fondasi *word embedding* yang sama:

| Topik | Fitur | Teknik inti |
|---|---|---|
| **#9** | Question Answering + Sidang | word embedding, cosine similarity, **SNA** (co-occurrence), RAG, LLM-as-judge |
| **#7** | Ringkasan Dokumen | **klusterisasi teks** (K-Means), pemilihan kalimat representatif, silhouette |

Tiga mode aplikasi:
1. **Mode Tanya-Jawab (QA)** — pengguna bertanya, sistem menjawab dari isi dokumen.
2. **Mode Sidang** — AI menguji pemahaman layaknya dosen penguji + rapor penilaian.
3. **Mode Ringkasan** — ringkasan ekstraktif berbasis klusterisasi kalimat (Topik 7).

Provider LLM dapat dipilih (**Groq** Llama-3.3-70B atau **Google Gemini** 2.5-flash) via toggle `.env`.

---

## 2. Tech Stack

| Lapisan | Teknologi |
|---|---|
| UI | Streamlit |
| Word embedding | sentence-transformers · `paraphrase-multilingual-MiniLM-L12-v2` (384-d) |
| Similarity | scikit-learn `cosine_similarity` |
| Klusterisasi | scikit-learn `KMeans` + `silhouette_score` |
| Vector store | ChromaDB (persisten, metrik cosine) |
| SNA | networkx (graf ko-okurensi) + pyvis (visualisasi) |
| PDF | PyMuPDF (fitz) |
| Pra-pemrosesan ID | PySastrawi · langdetect |
| LLM | Groq / Google Gemini (endpoint OpenAI-compatible) |
| Evaluasi ringkasan | rouge-score (opsional) |

---

## 3. Skema Arsitektur

Diagram lengkap: **`figures/gambar1_arsitektur.png`** (fase indexing + 2 cabang mode).
Versi ringkas:

```
                         ┌──────────── FASE INDEXING (sekali, saat upload) ────────────┐
  PDF ─► Ekstraksi teks ─► Hapus Daftar Pustaka ─► Cleaning/case-fold ─► Chunking(200/50)
                                       │                                       │
                                       │                              Embedding MiniLM 384-d
                                       │                                       │
                              TF-IDF top-50 keyword                      ChromaDB (vektor)
                                       │                                       │
                              Graf SNA (Jaccard ≥ 0,15)                        │
                                       └───────────────┬───────────────────────┘
                                                       ▼
                              SUMBER RETRIEVAL BERSAMA:
                              ChromaDB (cosine search)  +  Graf SNA (query expansion)
                                                       │
          ┌────────────────────────────┬──────────────┴───────────────┐
          ▼                            ▼                               ▼
    MODE QA                      MODE SIDANG                     MODE RINGKASAN (Topik 7)
 (user bertanya)            (AI menguji & menilai)            (klusterisasi kalimat)
```

---

## 4. Flow Detail per Fitur

### 4.1 Fase Indexing (umum, saat dokumen diproses)
```
extract_text_from_pdf  →  remove_references  →  clean_text
   →  split_into_chunks(200 kata, overlap 50)
   →  embed_chunks (MiniLM, teks 'original')  →  ChromaVectorStore (persisten)
   →  TF-IDF extract_keywords(top 50)  →  SNABuilder.build_graph (ko-okurensi, Jaccard)
   →  DocumentRetriever(embedder, sna, vector_store)
```
File: `modules/preprocessor.py`, `chunker.py`, `embedder.py`, `vector_store.py`,
`sna_builder.py`, `retriever.py`. Orkestrasi di `app.py::process_document`.

### 4.2 Mode QA (Question Answering)
```
pertanyaan  →  SNA.expand_query (perluas dengan keyword ko-okuren)
            →  embed_query  →  cosine vs ChromaDB  →  top-k chunk
            →  LLM menjawab HANYA dari konteks (anti-halu)
            →  jawaban + tampil chunk sumber & skor relevansi
```
File: `modules/penguji.py::answer_question`, `app.py::render_qa`.

### 4.3 Mode Sidang (uji + nilai)
```
generate_opening (grounded ke sampul/abstrak)  →  pertanyaan pembuka
ulang tiap giliran:
   jawaban mahasiswa  →  evaluate_answer (cosine vs chunk → badge skor)
                      →  retrieve konteks  →  LLM: tanggapan + pertanyaan berikutnya
akhir:  generate_final_review  →  rapor (4 kategori, bintang 0–5)
        skor akhir = rata-rata bintang / 5 × 100  (deterministik)
```
File: `modules/penguji.py` (`generate_opening`, `generate_response`,
`evaluate_answer`, `generate_final_review`), `app.py::render_chat`, `render_review`.

### 4.4 Mode Ringkasan — Klusterisasi Teks (Topik 7)
```
teks  →  split_into_sentences (sentence splitter ID: lindungi "dll.", "Dr.", desimal)
      →  filter_sentences (4 lapis: front-matter, ToC/heading, non-kalimat, bahasa)
      →  embed kalimat (SBERT, kalimat mentah)
      →  dedup_by_similarity (buang near-duplicate cosine > 0,95)
      →  KMeans(k) kluster kalimat        ← KLUSTERISASI (inti Topik 7)
      →  select_representatives (kalimat terdekat ke centroid tiap klaster)
      →  urut posisi asli  →  ringkasan ekstraktif
      →  (opsional) refine_with_llm → paragraf abstraktif
Diagnostik: find_optimal_k (sweep silhouette → k*), metrik silhouette/compression/redundancy.
```
File: `modules/cluster_summarizer.py`, `app.py::render_summary`.

### 4.5 Pembangunan Graf SNA (ko-okurensi)
```
TF-IDF top-50 keyword  →  hitung ko-okurensi pasangan keyword per kalimat
   →  bobot edge = Jaccard; edge dibuat bila co-occur ≥2 DAN Jaccard ≥ ambang
   →  degree & betweenness centrality + deteksi komunitas (greedy modularity)
   →  query expansion: tambatkan query ke node terdekat, perluas dgn tetangga
```
File: `modules/sna_builder.py`.

---

## 5. Inventaris Hasil Evaluasi (untuk Hasil & Pembahasan)

> Semua file di folder **`hasil_analisis/`** (CSV + PNG) dan **`figures/`** (figur paper).

### 5.1 Evaluasi Akurasi QA — `evaluasi_qa.py`
Set uji dibuat OTOMATIS (synthetic QA generation à la RAGAS), relevansi berbasis konten.

| Mode | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| Tanpa SNA | 0.60 | 0.90 | 0.90 | 0.762 |
| Dengan SNA | 0.70 | 0.90 | 1.00 | 0.803 |

File: `hasil_analisis/evaluasi_qa.csv` · `evaluasi_qa.png` · figur `figures/gambar4_hitk_mrr.png`.
*(Answer-match rate: jalankan ulang dgn Gemini — Groq sempat 0% karena rate-limit.)*

### 5.2 Eksperimen Metode QA/SNA — `analisis_pengujian.py`
- **Exp 1** ambang Jaccard → struktur graf: edge 357→9, komunitas 3→32 (`eksperimen1_asosiasi_sna.*`, `figures/gambar5_threshold.png`).
- **Exp 2** top-k → relevansi turun landai 0.403→0.393 (`eksperimen2_topk.*`).
- **Exp 3** Contextual vs Naive chunking: **Naive 0.640 > Contextual 0.403** (`eksperimen3_chunking.*`).
- **Exp 4** Query expansion SNA: **Tanpa 0.403 → Dengan 0.462 (+14,6%)** (`eksperimen4_sna.*`, `figures/gambar6_relevansi_sna.png`).

### 5.3 Eksperimen Ringkasan (Topik 7) — `analisis_summarization.py`
Dokumen menghasilkan **433 kalimat isi** (dari 643 sebelum filter & dedup).

- **Exp 1 — sweep k** (`metrik_sweep.csv`, `silhouette_vs_k.png`): silhouette tertinggi pada
  **k\* = 15** (0,073). Saat k naik, **redundancy turun** (0,52 → 0,31) dan **compression naik** —
  klaster lebih banyak ⇒ ringkasan lebih beragam. (Silhouette rendah ~0,06–0,07 wajar untuk
  klaster kalimat berdimensi tinggi yang saling tumpang-tindih.)
- **Exp 2 — strategi wakil** (`strategi_representatif.csv`): **centroid-nearest redundancy 0,309 <
  TF-IDF 0,339** → memilih kalimat terdekat ke centroid menghasilkan ringkasan lebih tidak redundan.
- **Exp 4 — dampak filter** (`perbandingan_filtering.csv/png`): sebelum filter 643 kalimat
  (silhouette 0,061; redundancy 0,316) → **sesudah filter 433 kalimat (silhouette 0,073 ↑;
  redundancy 0,309 ↓)** — bukti kuantitatif lapisan filter menaikkan kualitas klaster.
- **Exp 3 — ROUGE** (opsional): dilewati bila tanpa `--reference`.

### 5.4 Figur Paper — `generate_figures.py`
`figures/gambar1_arsitektur.png` (arsitektur), `gambar4_hitk_mrr.png`, `gambar5_threshold.png`,
`gambar6_relevansi_sna.png`. (Gambar 2,3,7,8 = screenshot aplikasi, diambil manual.)

---

## 6. Temuan Utama (ringkas — detail di `KONTEKS_LAPORAN.md` §6)

1. **SNA ko-okurensi memperbaiki retrieval** (+14,6% relevansi; MRR 0.762→0.803) — versi
   embedding-similarity sebelumnya justru menurunkan; ko-okurensi (relasi pemakaian nyata) lebih tepat.
2. **Contextual chunking menurunkan kualitas** (0.640→0.403) karena menyeragamkan embedding →
   retrieval memakai teks `original`.
3. **Cosine ≠ kedalaman jawaban** → evaluasi sidang memakai HYBRID (cosine + LLM-judge).
4. **Lapisan filter menaikkan kualitas klaster** ringkasan (silhouette ↑, redundancy ↓) —
   lihat Exp 4 ringkasan.
5. **Klusterisasi menekan redundansi** ringkasan: wakil antar-klaster saling berjauhan.

---

## 7. Peta File

```
app.py                      # Streamlit: 3 mode (QA, Sidang, Ringkasan)
modules/
  preprocessor.py           # ekstraksi PDF, hapus pustaka, cleaning, Sastrawi
  chunker.py                # sliding-window + contextual chunking
  embedder.py               # word embedding + cosine similarity
  vector_store.py           # ChromaDB persisten
  sna_builder.py            # graf ko-okurensi + centrality + komunitas + expansion
  retriever.py              # query expansion + cosine retrieval
  penguji.py                # QA, sidang, evaluasi, rapor (LLM-as-judge)
  cluster_summarizer.py     # Topik 7: filter + klusterisasi + ringkasan + metrik
  llm.py                    # pemilih provider (Groq/Gemini) + retry
analisis_pengujian.py       # 4 eksperimen metode QA/SNA      → hasil_analisis/
analisis_summarization.py   # 4 eksperimen ringkasan + ROUGE  → hasil_analisis/
evaluasi_qa.py              # Hit@k, MRR, answer-match         → hasil_analisis/
generate_figures.py         # figur paper                     → figures/
test_pipeline.py            # uji fungsional pipeline
KONTEKS_LAPORAN.md          # konteks penulisan paper
PROJECT_BRIEF.md            # dokumen ini
```

---

## 8. Cara Reproduksi Seluruh Hasil

```bash
.\venv\Scripts\Activate.ps1
# Eksperimen QA/SNA
python analisis_pengujian.py "PATH\dokumen.pdf"
# Evaluasi akurasi QA (butuh LLM/Gemini)
python evaluasi_qa.py "PATH\dokumen.pdf" 10
# Eksperimen ringkasan (Topik 7)
python analisis_summarization.py "PATH\dokumen.pdf"
python analisis_summarization.py "PATH\dokumen.pdf" --reference acuan.txt   # + ROUGE
# Figur paper
python generate_figures.py
# Aplikasi
streamlit run app.py
```
Reproducibility: Python 3.11/3.12, versi paket di-pin di `requirements.txt`, seluruh
K-Means `random_state=42` & `n_init=10`, langdetect `seed=0` → hasil deterministik.
