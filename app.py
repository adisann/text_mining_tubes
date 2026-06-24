"""app.py.

Antarmuka Streamlit aplikasi "Penguji Skripsi AI".

Aplikasi melalui tiga state utama:
- STATE 1: belum ada dokumen diunggah.
- STATE 2: dokumen diunggah & diproses, sidang belum dimulai.
- STATE 3: sidang berlangsung (chat interface aktif).
"""

import os

import streamlit as st
from dotenv import load_dotenv

from modules import preprocessor
from modules import chunker
from modules.embedder import ChunkEmbedder
from modules.sna_builder import SNABuilder
from modules.retriever import DocumentRetriever
from modules.penguji import PengujiSkripsi
from modules.vector_store import ChromaVectorStore
from modules import cluster_summarizer
from modules.llm import get_client as get_llm_client, missing_key_message

# set_page_config WAJIB menjadi perintah Streamlit PERTAMA — taruh paling atas.
st.set_page_config(page_title="Penguji Skripsi AI", page_icon="🎓", layout="wide")

# Memuat environment variable (provider, API key) dari file .env (lokal).
load_dotenv()

# Di Streamlit Community Cloud tidak ada file .env; secret disuplai lewat
# st.secrets. Jembatani ke environment variable agar kode berbasis os.getenv
# (modules/llm.py) tetap berfungsi sama di lokal maupun cloud.
# Hanya diakses bila file secrets.toml benar-benar ada, agar di lokal (yang
# memakai .env) tidak memunculkan pesan "No secrets found".
from pathlib import Path  # noqa: E402

_secrets_exist = any(
    p.exists() for p in (
        Path.home() / ".streamlit" / "secrets.toml",
        Path(".streamlit") / "secrets.toml",
    )
)
if _secrets_exist:
    try:
        for _key in ("LLM_PROVIDER", "GEMINI_API_KEY", "GEMINI_MODEL", "GROQ_API_KEY"):
            if _key in st.secrets and not os.getenv(_key):
                os.environ[_key] = str(st.secrets[_key])
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# Inisialisasi session state
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    """Menyiapkan seluruh key session_state yang dibutuhkan aplikasi."""
    defaults = {
        # List chunk hasil contextual chunking yang sudah memiliki embedding.
        "chunks": [],
        # Riwayat chat sidang (format Groq: {"role": ..., "content": ...}).
        "messages": [],
        # Riwayat chat mode Tanya-Jawab (QA) — terpisah dari sidang.
        "qa_messages": [],
        # List skor evaluasi (float) per jawaban mahasiswa.
        "scores": [],
        # Penanda apakah graf SNA sudah dibangun.
        "sna_built": False,
        # Penanda apakah sidang sudah dimulai.
        "sidang_started": False,
        # Penanda apakah sidang sudah diakhiri (menampilkan penilaian).
        "sidang_ended": False,
        # Hasil penilaian akhir (dict) dari LLM juri.
        "review_result": None,
        # Penanda apakah dokumen sudah selesai diproses.
        "doc_processed": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    # Objek berat (model, builder, dsb.) juga disimpan agar tidak dibuat ulang.
    for key in ("embedder", "sna_builder", "retriever", "penguji",
                "sna_html", "centrality_stats", "vector_store", "doc_context",
                "raw_text", "summary_result"):
        if key not in st.session_state:
            st.session_state[key] = None


# ---------------------------------------------------------------------------
# Pemuatan resource (cache agar tidak di-load berulang)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_embedder() -> ChunkEmbedder:
    """Memuat model embedding satu kali dan menyimpannya di cache."""
    return ChunkEmbedder()


@st.cache_data(show_spinner=False)
def embed_sentences_cached(doc_text: str):
    """Memecah → MENYARING → meng-embed kalimat dokumen (di-cache per dokumen).

    Cache di-key oleh ISI dokumen (`doc_text`) sehingga dokumen yang sama tidak
    pernah diproses ulang dan hasilnya deterministik. Pipeline mengikuti
    `cluster_summarizer.prepare_corpus`: kalimat dibersihkan dari noise
    (front matter, Daftar Isi/Gambar/Tabel, heading, kalimat Inggris) lalu
    di-embed MENTAH (tanpa stopword removal) dan di-dedup near-duplicate.

    Mengembalikan tuple (sentences, embeddings).
    """
    embedder = load_embedder()
    return cluster_summarizer.prepare_corpus(doc_text, embedder)


@st.cache_data(show_spinner=False)
def tsne_coords_cached(doc_text: str):
    """Proyeksi t-SNE 2D dari embedding kalimat (di-cache per dokumen).

    Koordinat t-SNE hanya bergantung pada embedding dokumen (BUKAN pada k),
    jadi cukup dihitung sekali lalu di-reuse untuk semua nilai k — pewarnaan
    per-klaster cukup diganti tanpa hitung ulang t-SNE. Deterministik (seed=42).
    Mengembalikan array (n_kalimat, 2) atau None bila kalimat terlalu sedikit.
    """
    sentences, embeddings = embed_sentences_cached(doc_text)
    if embeddings is None or len(embeddings) < 5:
        return None
    from sklearn.manifold import TSNE
    perplexity = float(min(30, max(5, (len(embeddings) - 1) // 3)))
    coords = TSNE(n_components=2, random_state=42, init="pca",
                  perplexity=perplexity, learning_rate="auto").fit_transform(embeddings)
    return coords


def get_groq_client():
    """Membuat client LLM sesuai provider aktif (Groq/Gemini); None bila key kosong."""
    return get_llm_client()


def llm_busy_message(error: Exception) -> str:
    """Pesan ramah saat model AI sibuk/tidak tersedia sesaat (mis. 503)."""
    return (
        "⚠️ Model AI sedang sibuk atau tidak tersedia sesaat (kemungkinan "
        "lonjakan permintaan di server). Ini bersifat sementara — silakan coba "
        f"lagi beberapa saat. (Detail: {type(error).__name__})"
    )


# ---------------------------------------------------------------------------
# Pipeline pemrosesan dokumen
# ---------------------------------------------------------------------------
def process_document(pdf_file, min_assoc: float) -> None:
    """Menjalankan seluruh pipeline pemrosesan dokumen.

    Alur: extract -> clean -> chunk -> contextual chunking -> embed ->
    build graf SNA ko-okurensi. Hasil disimpan ke session_state.
    """
    embedder = load_embedder()
    st.session_state.embedder = embedder

    # 1) Ekstraksi teks dari PDF.
    raw_text = preprocessor.extract_text_from_pdf(pdf_file)

    # 1b) Buang daftar pustaka agar tidak mencemari korpus & keyword SNA.
    raw_text = preprocessor.remove_references(raw_text)

    # Simpan teks (untuk fitur ringkasan berbasis klusterisasi).
    st.session_state.raw_text = raw_text

    # 2) Pembersihan teks (untuk keperluan ekstraksi keyword/SNA).
    cleaned_text = preprocessor.clean_text(raw_text)

    # 3) Sliding window chunking pada teks mentah (konteks natural terjaga).
    raw_chunks = chunker.split_into_chunks(raw_text, chunk_size=200, overlap=50)

    # 4) Bangun konteks dokumen lalu terapkan contextual chunking.
    doc_context = chunker.generate_document_context(raw_text, title=pdf_file.name)
    contextual_chunks = chunker.apply_contextual_chunking(raw_chunks, doc_context)

    # Simpan konteks dokumen untuk grounding persona penguji (anti-halu judul).
    st.session_state.doc_context = doc_context

    # 5) Embed seluruh chunk (memakai field 'enhanced').
    embedded_chunks = embedder.embed_chunks(contextual_chunks)
    st.session_state.chunks = embedded_chunks

    # 6) Simpan chunk ke ChromaDB (persisten ke disk).
    #    reset() dulu agar tidak tercampur dengan dokumen sebelumnya.
    vector_store = ChromaVectorStore()
    vector_store.reset()
    vector_store.add_chunks(embedded_chunks)
    st.session_state.vector_store = vector_store

    # 7) Bangun graf SNA ko-okurensi dari keyword dokumen.
    sna_builder = SNABuilder(embedder, min_assoc=min_assoc)
    keywords = sna_builder.extract_keywords(cleaned_text, top_n=50)
    sna_builder.build_graph(keywords, cleaned_text)
    st.session_state.sna_builder = sna_builder

    # 8) Retriever memakai ChromaDB sebagai backend pencarian.
    st.session_state.retriever = DocumentRetriever(
        embedder, sna_builder, vector_store=vector_store
    )

    # 9) Render graf SNA & hitung statistik centrality untuk sidebar.
    html_path = sna_builder.visualize_graph(output_path="sna_graph.html")
    with open(html_path, "r", encoding="utf-8") as f:
        st.session_state.sna_html = f.read()
    st.session_state.centrality_stats = sna_builder.get_centrality_stats()

    st.session_state.sna_built = True
    st.session_state.doc_processed = True


# ---------------------------------------------------------------------------
# Komponen sidebar
# ---------------------------------------------------------------------------
def render_sidebar() -> None:
    """Menyusun sidebar: upload, parameter, graf SNA, dan top keyword."""
    with st.sidebar:
        st.header("⚙️ Konfigurasi")

        # Unggah dokumen PDF skripsi.
        pdf_file = st.file_uploader("Unggah PDF Skripsi", type=["pdf"])

        # Slider parameter SNA & retrieval.
        min_assoc = st.slider(
            "Kekuatan asosiasi SNA", min_value=0.05, max_value=0.30, value=0.15, step=0.05,
            help="Ambang Jaccard ko-okurensi: dua keyword dihubungkan bila cukup "
                 "sering muncul bersama. Makin tinggi, graf makin ringkas/selektif.",
        )
        top_k = st.slider(
            "Top-K Retrieval", min_value=1, max_value=5, value=3, step=1,
            help="Jumlah chunk relevan yang diambil setiap retrieval.",
        )
        st.session_state.top_k = top_k

        # STATE 1: belum ada dokumen.
        if pdf_file is None:
            st.info(
                "Silakan unggah file PDF skripsi terlebih dahulu untuk "
                "memulai. Setelah diproses, graf SNA akan muncul di sini."
            )
            return

        # STATE 2: dokumen diunggah tetapi belum diproses.
        if not st.session_state.doc_processed:
            if st.button("🚀 Proses Dokumen", use_container_width=True):
                with st.spinner("Memproses dokumen: ekstraksi → chunk → embed → SNA..."):
                    process_document(pdf_file, min_assoc)
                st.success("Dokumen selesai diproses!")
                st.rerun()
            return

        # STATE 2/3: dokumen sudah diproses — tampilkan hasil SNA.
        if st.session_state.sna_built:
            st.subheader("🕸️ Graf SNA Keyword")
            st.components.v1.html(st.session_state.sna_html, height=520)

            st.subheader("🔑 Top 10 Keyword (Degree Centrality)")
            stats = st.session_state.centrality_stats or {}
            top_keywords = sorted(
                stats.items(), key=lambda item: item[1]["degree"], reverse=True
            )[:10]
            table = [
                {"Keyword": kw, "Degree": round(val["degree"], 3),
                 "Betweenness": round(val["betweenness"], 3)}
                for kw, val in top_keywords
            ]
            st.dataframe(table, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Komponen area utama
# ---------------------------------------------------------------------------
def render_main() -> None:
    """Menyusun area utama: header, kontrol sidang, dan chat interface."""
    st.title("🎓 Penguji Skripsi AI")
    st.caption("Hadapi sesi tanya-jawab layaknya menghadapi dosen penguji.")

    # STATE 1: belum ada dokumen diproses.
    if not st.session_state.doc_processed:
        st.info(
            "👋 Selamat datang! Unggah skripsi Anda melalui sidebar, lalu "
            "klik **Proses Dokumen**. Setelah selesai, Anda dapat memulai "
            "sidang."
        )
        return

    # Pastikan client LLM tersedia sebelum sidang dapat dimulai.
    client = get_groq_client()
    if client is None:
        st.error(missing_key_message())
        return

    # Pemilihan mode aplikasi.
    mode = st.radio(
        "Pilih mode:",
        [
            "🎓 Mode Sidang (AI menguji Anda)",
            "💬 Mode Tanya-Jawab (Anda bertanya)",
            "📝 Ringkasan Dokumen (klusterisasi)",
        ],
        horizontal=True,
    )
    st.divider()

    # Mode Tanya-Jawab = Question Answering klasik.
    if mode.startswith("💬"):
        render_qa(client)
        return

    # Mode Ringkasan = text summarization berbasis klusterisasi (Topik 7).
    if mode.startswith("📝"):
        render_summary(client)
        return

    # ---- Mode Sidang ----
    # STATE 2: dokumen siap, sidang belum dimulai.
    if not st.session_state.sidang_started:
        st.success("Dokumen siap. Anda dapat memulai sidang sekarang.")
        if st.button("▶️ Mulai Sidang", use_container_width=True):
            if start_sidang(client):
                st.rerun()
        return

    # STATE 4: sidang sudah diakhiri — tampilkan kartu penilaian.
    if st.session_state.sidang_ended:
        render_review(st.session_state.review_result)
        render_transcript_readonly()
        if st.button("🔄 Ulangi Sidang dari Awal", use_container_width=True):
            reset_sidang()
            st.rerun()
        return

    # STATE 3: sidang berlangsung.
    render_chat(client)

    # Tombol akhiri sidang muncul setelah minimal 2 jawaban terkumpul.
    st.divider()
    if len(st.session_state.scores) >= 2:
        if st.button("🏁 Akhiri Sidang & Lihat Penilaian", use_container_width=True):
            with st.spinner("Dewan penguji sedang menyusun penilaian akhir..."):
                review = st.session_state.penguji.generate_final_review(
                    st.session_state.messages, st.session_state.scores
                )
            st.session_state.review_result = review
            st.session_state.sidang_ended = True
            st.rerun()
    else:
        st.caption("💡 Jawab minimal 2 pertanyaan untuk dapat mengakhiri sidang.")


def ensure_penguji(client) -> PengujiSkripsi:
    """Membuat objek PengujiSkripsi bila belum ada, lalu mengembalikannya.

    Dipakai bersama oleh mode Sidang dan mode Tanya-Jawab agar retriever,
    embedder, dan konteks dokumen tidak dibuat berulang.
    """
    if st.session_state.penguji is None:
        st.session_state.penguji = PengujiSkripsi(
            groq_client=client,
            retriever=st.session_state.retriever,
            embedder=st.session_state.embedder,
            chunks=st.session_state.chunks,
            doc_context=st.session_state.doc_context or "",
        )
    return st.session_state.penguji


def render_qa(client) -> None:
    """Antarmuka Question Answering: pengguna bertanya, sistem menjawab.

    Menjawab HANYA dari isi dokumen (RAG) dan menampilkan chunk sumber
    beserta skor cosine similarity-nya untuk transparansi.
    """
    penguji = ensure_penguji(client)

    st.subheader("💬 Tanya-Jawab Dokumen")
    st.caption(
        "Ajukan pertanyaan tentang isi dokumen. Sistem mencari potongan "
        "relevan (word embedding + cosine similarity + ekspansi SNA) lalu "
        "menjawab berdasarkan dokumen."
    )

    # Tampilkan riwayat tanya-jawab.
    for message in st.session_state.qa_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Input pertanyaan pengguna.
    question = st.chat_input("Tulis pertanyaan tentang dokumen...")
    if not question:
        return

    st.session_state.qa_messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Cari jawaban dari dokumen.
    with st.chat_message("assistant"):
        with st.spinner("Mencari jawaban di dokumen..."):
            try:
                answer, sources = penguji.answer_question(question)
            except Exception as error:  # noqa: BLE001
                st.error(llm_busy_message(error))
                return
        st.markdown(answer)

        # Tampilkan chunk sumber + skor relevansinya (transparansi RAG).
        with st.expander("📄 Sumber jawaban (chunk yang dipakai)"):
            for source in sources:
                st.markdown(
                    f"- *(relevansi {source['score']:.2f})* "
                    f"{source['original'][:200]}…"
                )

    st.session_state.qa_messages.append({"role": "assistant", "content": answer})


def render_summary(client) -> None:
    """Mode ringkasan dokumen berbasis klusterisasi kalimat (Topik 7).

    Kalimat dokumen di-embed lalu dikelompokkan dengan K-Means; kalimat paling
    representatif (terdekat ke centroid) tiap klaster diambil sebagai ringkasan
    sehingga mencakup seluruh sub-topik, bukan hanya bagian awal. Tersedia dua
    mode pemilihan k: Manual (slider) dan Otomatis (k* via silhouette).
    """
    st.subheader("📝 Ringkasan Dokumen (berbasis Klusterisasi)")
    st.caption(
        "Setiap kalimat di-embed dengan SBERT lalu dikelompokkan (K-Means). "
        "Kalimat paling representatif tiap klaster dirangkai menjadi ringkasan "
        "ekstraktif yang mencakup seluruh tema dokumen."
    )

    # Embed kalimat (di-cache per isi dokumen → deterministik & tidak re-compute).
    with st.spinner("Memecah & meng-embed kalimat dokumen..."):
        sentences, embeddings = embed_sentences_cached(st.session_state.raw_text or "")

    n_sentences = len(sentences)

    # Edge case: dokumen terlalu pendek untuk diklusterkan.
    if n_sentences < 4:
        st.warning(
            "Dokumen terlalu pendek untuk diringkas dengan klusterisasi "
            f"(hanya {n_sentences} kalimat terdeteksi). Diperlukan minimal 4 "
            "kalimat. Coba unggah dokumen yang lebih panjang."
        )
        return

    # Batas k mengikuti spesifikasi: 2 .. min(15, n//2).
    k_max = min(15, n_sentences // 2)
    if k_max < 2:
        st.warning(
            f"Dokumen hanya memiliki {n_sentences} kalimat — terlalu sedikit "
            "untuk membentuk minimal 2 klaster. Unggah dokumen lebih panjang."
        )
        return

    st.caption(
        f"Setelah pembersihan, **{n_sentences} kalimat** isi dipakai untuk "
        "klusterisasi (front matter, Daftar Isi/Gambar/Tabel, heading, dan "
        "kalimat berbahasa Inggris telah dibuang)."
    )

    # Panjang ringkasan disimpan di session_state agar mode Otomatis dapat
    # MENERAPKAN k* secara otomatis (tanpa perlu menggeser slider lagi).
    if "summary_len" not in st.session_state:
        st.session_state.summary_len = min(7, k_max)
    # Jaga nilai tetap valid bila dokumen berganti (k_max berubah).
    st.session_state.summary_len = max(2, min(st.session_state.summary_len, k_max))

    # Mode penentuan k: Manual (atur sendiri) atau Otomatis (terapkan k*).
    mode = st.radio(
        "Mode penentuan jumlah klaster (k):",
        ["Manual", "Otomatis (terapkan k optimal)"],
        horizontal=True,
        help="Otomatis menghitung k* (silhouette tertinggi) lalu LANGSUNG "
             "menerapkannya sebagai panjang ringkasan. Tetap bisa diubah manual.",
    )

    if mode.startswith("Otomatis"):
        st.caption(
            f"Menyapu k dari 2 hingga {k_max}, memilih k\\* dengan **silhouette "
            "score** tertinggi, lalu menerapkannya otomatis ke panjang ringkasan."
        )
        if st.button("🔎 Cari & terapkan k optimal", use_container_width=True):
            with st.spinner("Menyapu k & menghitung silhouette tiap k..."):
                sweep_result = cluster_summarizer.find_optimal_k(
                    embeddings, sentences, k_min=2, k_max=k_max
                )
            st.session_state.summary_sweep = sweep_result
            st.session_state.summary_sweep_n = n_sentences
            # Terapkan k* otomatis ke panjang ringkasan (hindari kerja ganda).
            st.session_state.summary_len = sweep_result["best_k"]
            st.rerun()

    # Slider panjang ringkasan; memakai key agar mode Otomatis bisa menyetelnya.
    summary_len = st.slider(
        "Panjang ringkasan (jumlah kalimat)", min_value=2, max_value=k_max, step=1,
        key="summary_len",
        help="Jumlah kalimat pada ringkasan akhir (= jumlah klaster K-Means).",
    )

    # Kurva silhouette vs k (diagnostik) bila analisis Otomatis sudah dijalankan.
    if mode.startswith("Otomatis"):
        sweep_result = st.session_state.get("summary_sweep")
        if sweep_result and st.session_state.get("summary_sweep_n") == n_sentences:
            best_k = sweep_result["best_k"]
            st.success(
                f"k\\* = **{best_k}** (silhouette tertinggi) sudah diterapkan sebagai "
                "panjang ringkasan. Geser slider bila ingin ringkasan lebih "
                "pendek/panjang."
            )
            _render_silhouette_chart(sweep_result["sweep"], best_k)

    # Susun ringkasan memakai panjang terpilih (deterministik).
    with st.spinner("Mengelompokkan kalimat (K-Means) & menyusun ringkasan..."):
        result = cluster_summarizer.summarize(sentences, embeddings, summary_len)
    st.session_state.summary_result = result

    # Kartu metrik (silhouette, compression, redundancy) pada kalimat terfilter.
    _render_metric_cards(result["metrics"])

    # Visualisasi K-Means: proyeksi t-SNE kalimat + pusat klaster + kalimat wakil.
    with st.spinner("Memproyeksikan klaster (t-SNE)..."):
        coords = tsne_coords_cached(st.session_state.raw_text or "")
    if coords is not None:
        _render_cluster_scatter(coords, result)

    # Ringkasan ekstraktif (kalimat representatif tiap klaster).
    st.markdown(
        f"#### Ringkasan ekstraktif "
        f"({len(result['summary'])} kalimat dari {result['n_sentences']} kalimat isi)"
    )
    for i, sentence in enumerate(result["summary"], 1):
        st.markdown(f"{i}. {sentence}")

    # Opsional: perhalus menjadi paragraf via LLM (abstraktif).
    if st.button("✨ Perhalus jadi paragraf (AI)"):
        with st.spinner("Merangkai menjadi paragraf..."):
            try:
                paragraph = cluster_summarizer.refine_with_llm(client, result["summary"])
            except Exception as error:  # noqa: BLE001
                st.error(llm_busy_message(error))
                return
        st.markdown("#### Ringkasan abstraktif (AI)")
        st.write(paragraph)

    # Transparansi: tampilkan isi tiap klaster + tandai kalimat terpilih.
    selected = set(result["selected_indices"])
    with st.expander("🔍 Lihat isi tiap klaster (kalimat terpilih ditandai ⭐)"):
        # Petakan indeks global → posisi dalam tiap klaster untuk penandaan.
        labels = result["labels"]
        for cluster_id in sorted(result["clusters"].keys()):
            members = [i for i, lbl in enumerate(labels) if int(lbl) == cluster_id]
            st.markdown(f"**Klaster {cluster_id + 1}** — {len(members)} kalimat")
            for idx in members[:6]:
                mark = "⭐ " if idx in selected else "• "
                st.caption(f"{mark}{sentences[idx][:170]}")


def _render_metric_cards(metrics: dict) -> None:
    """Menampilkan tiga kartu metrik kualitas ringkasan secara ringkas."""
    col_sil, col_comp, col_red = st.columns(3)
    sil = metrics.get("silhouette")
    col_sil.metric(
        "Silhouette", f"{sil:.3f}" if sil is not None else "—",
        help="Kualitas pemisahan klaster (-1..1). Makin tinggi makin baik.",
    )
    col_comp.metric(
        "Compression ratio", f"{metrics['compression_ratio']:.1%}",
        help="Jumlah kata ringkasan ÷ kata dokumen. Makin kecil makin ringkas.",
    )
    col_red.metric(
        "Redundancy", f"{metrics['redundancy']:.3f}",
        help="Rata-rata kemiripan antar kalimat terpilih. Makin RENDAH makin baik "
             "(bukti klusterisasi menekan pengulangan).",
    )


def _render_cluster_scatter(coords, result: dict) -> None:
    """Menampilkan visualisasi K-Means: proyeksi t-SNE + pusat klaster + wakil.

    Tiap titik = satu kalimat (diwarnai per klaster). 'X' = pusat klaster di
    ruang t-SNE; bintang = kalimat wakil (yang masuk ringkasan). Silhouette
    score ditampilkan di judul agar kualitas klaster langsung terlihat.
    """
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = np.asarray(result["labels"])
    k = result["k"]
    selected = result["selected_indices"]
    sil = result["metrics"].get("silhouette")

    cmap = plt.get_cmap("tab20" if k > 10 else "tab10")
    fig, ax = plt.subplots(figsize=(7, 5))
    for c in range(k):
        pts = coords[labels == c]
        if len(pts):
            ax.scatter(pts[:, 0], pts[:, 1], s=22, alpha=0.6, color=cmap(c % cmap.N))
    centers = np.vstack([coords[labels == c].mean(axis=0)
                         for c in range(k) if (labels == c).any()])
    ax.scatter(centers[:, 0], centers[:, 1], marker="X", s=130, c="black",
               edgecolors="white", linewidths=1.1, zorder=5, label="Pusat klaster")
    rep = coords[selected]
    ax.scatter(rep[:, 0], rep[:, 1], marker="*", s=240, c="gold", edgecolors="black",
               linewidths=0.8, zorder=6, label="Kalimat wakil (ringkasan)")

    title = f"Visualisasi K-Means (proyeksi t-SNE) — k = {k}"
    if sil is not None:
        title += f"  ·  silhouette = {sil:.3f}"
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Dimensi t-SNE 1")
    ax.set_ylabel("Dimensi t-SNE 2")
    ax.legend(loc="best", fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "Tiap warna = satu klaster (sub-topik). Bintang = kalimat wakil yang "
        "masuk ringkasan; tersebarnya bintang menandakan ringkasan mencakup "
        "beragam sub-topik."
    )


def _render_silhouette_chart(sweep: list[dict], best_k: int) -> None:
    """Membuat line chart silhouette vs k dengan k* di-highlight.

    Sumbu sekunder menampilkan compression ratio & redundancy agar trade-off
    antar metrik terlihat transparan (untuk pembuktian saat ujian lisan).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ks = [row["k"] for row in sweep]
    sils = [row["silhouette"] if row["silhouette"] is not None else float("nan")
            for row in sweep]
    comps = [row["compression"] for row in sweep]
    reds = [row["redundancy"] for row in sweep]

    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(ks, sils, "o-", color="tab:blue", label="Silhouette")
    ax1.set_xlabel("Jumlah klaster (k)")
    ax1.set_ylabel("Silhouette score", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.set_xticks(ks)

    ax2 = ax1.twinx()
    ax2.plot(ks, comps, "s--", color="tab:green", label="Compression ratio", alpha=0.8)
    ax2.plot(ks, reds, "^--", color="tab:red", label="Redundancy", alpha=0.8)
    ax2.set_ylabel("Compression / Redundancy", color="tab:gray")

    # Highlight k* terpilih.
    ax1.axvline(best_k, color="tab:orange", linestyle="--", linewidth=1.6, alpha=0.9)
    ax1.annotate(
        f"k* = {best_k}", xy=(best_k, max(s for s in sils if s == s)),
        color="tab:orange", fontweight="bold", ha="center", va="bottom",
    )

    # Gabungkan legenda kedua sumbu.
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best", fontsize=8, frameon=False)

    ax1.set_title("Silhouette vs k (k* = silhouette tertinggi)")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def start_sidang(client) -> bool:
    """Menginisialisasi penguji & pertanyaan pembuka. Return True bila sukses."""
    penguji = ensure_penguji(client)

    # Hasilkan pembuka yang ter-grounding ke bagian awal dokumen
    # (sampul/abstrak), agar judul/topik tidak dikarang oleh model.
    try:
        opening_question = penguji.generate_opening()
    except Exception as error:  # noqa: BLE001
        st.error(llm_busy_message(error))
        return False

    st.session_state.sidang_started = True
    st.session_state.messages.append(
        {"role": "assistant", "content": opening_question}
    )
    return True


def render_chat(client) -> None:
    """Menampilkan riwayat chat dan menangani input jawaban mahasiswa."""
    penguji: PengujiSkripsi = st.session_state.penguji

    # Tampilkan seluruh riwayat percakapan.
    score_iter = iter(st.session_state.scores)
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            # Jawaban mahasiswa diberi badge skor evaluasinya.
            if message["role"] == "user":
                score = next(score_iter, None)
                if score is not None:
                    render_score_badge(score)

    # Input jawaban mahasiswa.
    user_answer = st.chat_input("Ketik jawaban Anda...")
    if not user_answer:
        return

    # Tampilkan & simpan jawaban mahasiswa, lalu evaluasi.
    st.session_state.messages.append({"role": "user", "content": user_answer})
    evaluation = penguji.evaluate_answer(user_answer)
    st.session_state.scores.append(evaluation["score"])

    with st.chat_message("user"):
        st.markdown(user_answer)
        render_score_badge(evaluation["score"])

    # Hasilkan pertanyaan/feedback berikutnya dari penguji.
    with st.chat_message("assistant"):
        with st.spinner("Dosen penguji sedang menilai..."):
            try:
                reply = penguji.generate_response(st.session_state.messages, user_answer)
            except Exception as error:  # noqa: BLE001
                st.error(llm_busy_message(error))
                return
        st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})


def render_score_badge(score: float) -> None:
    """Menampilkan badge skor cosine similarity dengan warna kontekstual."""
    if score >= 0.6:
        color, label = "green", "Relevan"
    elif score >= 0.4:
        color, label = "orange", "Cukup Relevan"
    else:
        color, label = "red", "Kurang Relevan"
    st.markdown(
        f":{color}[**Skor Evaluasi: {score:.2f} — {label}**]"
    )


# ---------------------------------------------------------------------------
# Penilaian akhir sidang
# ---------------------------------------------------------------------------
def render_review(review: dict) -> None:
    """Menampilkan kartu rapor hasil penilaian akhir sidang."""
    if not review:
        st.warning("Hasil penilaian tidak tersedia.")
        return

    st.header("📋 Hasil Penilaian Sidang")

    # Skor akhir & predikat.
    col_score, col_verdict = st.columns(2)
    col_score.metric("Skor Akhir", f"{review.get('overall_score', 0)}/100")
    col_verdict.metric("Predikat", review.get("verdict", "-"))

    st.divider()

    # Bintang per kategori.
    st.subheader("Penilaian per Kategori")
    for category, data in review.get("categories", {}).items():
        stars = int(data.get("stars", 0))
        star_str = "★" * stars + "☆" * (5 - stars)
        st.markdown(f"**{category}** &nbsp;&nbsp; :orange[{star_str}] ({stars}/5)")
        if data.get("feedback"):
            st.caption(data["feedback"])

    st.divider()

    # Metrik objektif (cosine) ditampilkan terpisah.
    st.markdown(
        f"**Relevansi leksikal terhadap dokumen (cosine):** "
        f"{review.get('avg_cosine', 0):.2f} / 1.00"
    )
    st.caption(
        "Metrik objektif kemiripan kata jawaban dengan isi dokumen. Skor rendah "
        "bisa berarti perbedaan gaya bahasa, belum tentu jawaban salah."
    )

    st.divider()

    # Kekuatan & saran perbaikan berdampingan.
    col_strength, col_improve = st.columns(2)
    with col_strength:
        st.markdown("#### ✅ Kekuatan")
        for point in review.get("strengths", []):
            st.markdown(f"- {point}")
    with col_improve:
        st.markdown("#### 📈 Saran Perbaikan")
        for point in review.get("improvements", []):
            st.markdown(f"- {point}")

    # Kalimat penutup.
    if review.get("closing"):
        st.info(review["closing"])


def render_transcript_readonly() -> None:
    """Menampilkan kembali transkrip sidang dalam mode baca (tanpa input)."""
    with st.expander("📜 Lihat kembali transkrip sidang", expanded=False):
        score_iter = iter(st.session_state.scores)
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message["role"] == "user":
                    score = next(score_iter, None)
                    if score is not None:
                        render_score_badge(score)


def reset_sidang() -> None:
    """Mengatur ulang state sidang agar dapat diulang dari awal.

    Dokumen yang sudah diproses (chunk, SNA, vector store) tetap dipertahankan,
    hanya riwayat sidang yang dikosongkan.
    """
    st.session_state.messages = []
    st.session_state.scores = []
    st.session_state.sidang_started = False
    st.session_state.sidang_ended = False
    st.session_state.review_result = None
    st.session_state.penguji = None


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    """Fungsi utama aplikasi Streamlit."""
    init_session_state()
    render_sidebar()
    render_main()


if __name__ == "__main__":
    main()
