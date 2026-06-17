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
from modules.llm import get_client as get_llm_client, missing_key_message

# Memuat environment variable (provider, API key) dari file .env (lokal).
load_dotenv()

# Di Streamlit Community Cloud tidak ada file .env; secret disuplai lewat
# st.secrets. Jembatani ke environment variable agar kode berbasis os.getenv
# (modules/llm.py) tetap berfungsi sama di lokal maupun cloud.
try:
    for _key in ("LLM_PROVIDER", "GEMINI_API_KEY", "GEMINI_MODEL", "GROQ_API_KEY"):
        if _key in st.secrets and not os.getenv(_key):
            os.environ[_key] = str(st.secrets[_key])
except Exception:  # noqa: BLE001 - st.secrets bisa kosong saat lokal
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
                "sna_html", "centrality_stats", "vector_store", "doc_context"):
        if key not in st.session_state:
            st.session_state[key] = None


# ---------------------------------------------------------------------------
# Pemuatan resource (cache agar tidak di-load berulang)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_embedder() -> ChunkEmbedder:
    """Memuat model embedding satu kali dan menyimpannya di cache."""
    return ChunkEmbedder()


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

    # Pemilihan mode aplikasi: sidang (AI bertanya) atau QA (user bertanya).
    mode = st.radio(
        "Pilih mode:",
        ["🎓 Mode Sidang (AI menguji Anda)", "💬 Mode Tanya-Jawab (Anda bertanya)"],
        horizontal=True,
    )
    st.divider()

    # Mode Tanya-Jawab = Question Answering klasik.
    if mode.startswith("💬"):
        render_qa(client)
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
    st.set_page_config(
        page_title="Penguji Skripsi AI", page_icon="🎓", layout="wide"
    )
    init_session_state()
    render_sidebar()
    render_main()


if __name__ == "__main__":
    main()
