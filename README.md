# text_mining_tubes — Penguji Skripsi AI

Sistem **Question Answering** berbasis RAG untuk dokumen Bahasa Indonesia, menerapkan
**word embedding**, **cosine similarity**, dan **Social Network Analysis (SNA)**.
Tugas Besar mata kuliah Penambangan Teks.

## Fitur
- **Mode Tanya-Jawab (QA):** bertanya, sistem menjawab dari isi dokumen.
- **Mode Sidang:** AI menguji pemahaman layaknya dosen penguji + rapor penilaian.
- **SNA ko-okurensi:** peta konsep keyword (centrality, komunitas) + query expansion.
- **Vector store persisten** (ChromaDB), provider LLM dapat dipilih (Groq / Gemini).

## Teknik Penambangan Teks
Pra-pemrosesan (PySastrawi) · TF-IDF · word embedding (sentence-transformers
multilingual MiniLM) · cosine similarity · contextual & sliding-window chunking ·
SNA co-occurrence network · Retrieval-Augmented Generation · LLM-as-judge.

## Struktur
```
app.py                  # Aplikasi Streamlit
modules/                # preprocessor, chunker, embedder, vector_store,
                        # sna_builder, retriever, penguji, llm
analisis_pengujian.py   # 4 eksperimen analisis metode
evaluasi_qa.py          # evaluasi akurasi QA (Hit@k, MRR, answer-match)
test_pipeline.py        # uji fungsional pipeline
KONTEKS_LAPORAN.md      # dokumen konteks untuk laporan
```

## Menjalankan
```bash
python -m venv venv
# Windows: .\venv\Scripts\Activate.ps1   |  Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # lalu isi API key (Groq atau Gemini)
streamlit run app.py
```

## Konfigurasi (.env)
```
LLM_PROVIDER=gemini        # atau groq
GEMINI_API_KEY=...         # https://aistudio.google.com/apikey
GROQ_API_KEY=...           # https://console.groq.com/keys
```

> Catatan: `.env`, `venv/`, `chroma_db/`, dan dokumen PDF tidak disertakan ke repo
> (lihat `.gitignore`).
