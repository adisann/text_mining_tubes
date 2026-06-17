"""test_pipeline.py.

Skrip pengujian seluruh pipeline aplikasi "Penguji Skripsi AI" TANPA
Streamlit. Menggunakan teks sample Bahasa Indonesia (3 paragraf tentang
metodologi penelitian) untuk memverifikasi tiap modul secara berurutan.

Jalankan dengan:
    python test_pipeline.py
"""

import os

import numpy as np
from dotenv import load_dotenv

from modules import preprocessor
from modules import chunker
from modules.embedder import ChunkEmbedder
from modules.sna_builder import SNABuilder
from modules.retriever import DocumentRetriever

# Memuat .env agar GROQ_API_KEY tersedia untuk uji koneksi Groq.
load_dotenv()

# Teks sample: 3 paragraf tentang metodologi penelitian.
SAMPLE_TEXT = (
    "Penelitian ini menggunakan pendekatan kuantitatif untuk menganalisis "
    "pengaruh metode pembelajaran daring terhadap hasil belajar mahasiswa. "
    "Metode tersebut dipilih karena mampu mengukur variabel secara objektif "
    "dan menghasilkan data yang dapat digeneralisasi. Populasi penelitian "
    "adalah seluruh mahasiswa tingkat akhir di sebuah universitas negeri.\n\n"
    "Teknik pengumpulan data dilakukan melalui penyebaran kuesioner serta "
    "wawancara terstruktur kepada responden terpilih. Instrumen kuesioner "
    "telah diuji validitas dan reliabilitasnya sebelum digunakan secara luas. "
    "Pengujian tersebut memastikan bahwa setiap pertanyaan benar-benar "
    "mengukur konsep yang ingin diteliti dalam studi ini.\n\n"
    "Analisis data menggunakan teknik regresi linier berganda dengan bantuan "
    "perangkat lunak statistik. Hasil analisis menunjukkan bahwa metode "
    "pembelajaran daring berpengaruh signifikan terhadap peningkatan hasil "
    "belajar. Temuan ini memperkuat teori sebelumnya tentang efektivitas "
    "teknologi dalam dunia pendidikan modern."
)


def print_header(title: str) -> None:
    """Mencetak header bagian uji agar output mudah dibaca."""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def test_preprocessor() -> None:
    """Menguji pipeline preprocessing tahap demi tahap."""
    print_header("1. TEST PREPROCESSOR")

    cleaned = preprocessor.clean_text(SAMPLE_TEXT)
    print("clean_text (200 char pertama):")
    print(cleaned[:200], "...\n")

    tokens = preprocessor.tokenize(cleaned)
    print(f"tokenize -> {len(tokens)} token. 15 pertama:")
    print(tokens[:15], "\n")

    no_stop = preprocessor.remove_stopwords(tokens)
    print(f"remove_stopwords -> {len(no_stop)} token tersisa. 15 pertama:")
    print(no_stop[:15], "\n")

    stemmed = preprocessor.stem_tokens(no_stop)
    print("stem_tokens (15 pertama):")
    print(stemmed[:15])


def test_chunker() -> list[dict]:
    """Menguji chunking + contextual chunking, kembalikan contextual chunks."""
    print_header("2. TEST CHUNKER")

    raw_chunks = chunker.split_into_chunks(SAMPLE_TEXT, chunk_size=30, overlap=8)
    doc_context = chunker.generate_document_context(SAMPLE_TEXT, title="Metodologi Penelitian")
    contextual = chunker.apply_contextual_chunking(raw_chunks, doc_context)

    print(f"Jumlah chunk: {len(contextual)}\n")
    for i in (0, 1):
        if i < len(contextual):
            print(f"--- Chunk #{contextual[i]['index']} ---")
            print("ORIGINAL :", contextual[i]["original"])
            print("ENHANCED :", contextual[i]["enhanced"])
            print()

    return contextual


def test_embedder(contextual: list[dict]) -> tuple[ChunkEmbedder, list[dict]]:
    """Menguji embedding 5 chunk pertama, kembalikan embedder + chunk."""
    print_header("3. TEST EMBEDDER")

    embedder = ChunkEmbedder()
    subset = contextual[:5]
    embedded = embedder.embed_chunks(subset)

    print(f"Mengembed {len(embedded)} chunk pertama.")
    print("Shape vektor embedding chunk-0:", embedded[0]["embedding"].shape)
    print("Tipe data:", type(embedded[0]["embedding"]))

    return embedder, embedded


def test_sna(embedder: ChunkEmbedder) -> SNABuilder:
    """Menguji pembangunan graf SNA dan query expansion."""
    print_header("4. TEST SNA")

    sna_builder = SNABuilder(embedder, min_assoc=0.15)
    keywords = sna_builder.extract_keywords(SAMPLE_TEXT, top_n=30)
    sna_builder.build_graph(keywords, SAMPLE_TEXT)

    print(f"Jumlah node : {sna_builder.graph.number_of_nodes()}")
    print(f"Jumlah edge : {sna_builder.graph.number_of_edges()}\n")

    stats = sna_builder.get_centrality_stats()
    top5 = sorted(stats.items(), key=lambda item: item[1]["degree"], reverse=True)[:5]
    print("Top 5 keyword (degree centrality):")
    for kw, val in top5:
        print(f"  {kw:20s} degree={val['degree']:.3f} betweenness={val['betweenness']:.3f}")

    expanded = sna_builder.expand_query("metode penelitian")
    print("\nexpand_query('metode penelitian'):")
    print(" ->", expanded)

    return sna_builder


def test_retriever(embedder: ChunkEmbedder, sna_builder: SNABuilder, chunks: list[dict]) -> None:
    """Menguji retrieval top-3 chunk untuk sebuah kueri."""
    print_header("5. TEST RETRIEVER")

    retriever = DocumentRetriever(embedder, sna_builder)
    query = "apa metode yang digunakan dalam penelitian ini?"
    results = retriever.retrieve(query, chunks, top_k=3)

    print(f"Query: {query}\n")
    for rank, item in enumerate(results, start=1):
        print(f"#{rank} (index={item['index']}, score={item['score']:.4f})")
        print("   ", item["original"][:120], "...\n")


def test_groq() -> None:
    """Menguji koneksi ke Groq API dengan satu pesan sederhana."""
    print_header("6. TEST KONEKSI GROQ")

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        print("GROQ_API_KEY tidak ditemukan di .env — uji koneksi dilewati.")
        return

    try:
        from groq import Groq

        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "user", "content": "Halo, balas singkat dalam satu kalimat."}
            ],
            temperature=0.5,
        )
        print("Respons Groq:")
        print(" ->", response.choices[0].message.content)
    except Exception as exc:  # noqa: BLE001 - tampilkan error apa pun saat uji
        print(f"Gagal terhubung ke Groq: {exc}")


def main() -> None:
    """Menjalankan seluruh rangkaian uji pipeline secara berurutan."""
    test_preprocessor()
    contextual = test_chunker()

    # Embed seluruh chunk agar retriever punya data lengkap untuk diuji.
    embedder, _ = test_embedder(contextual)
    all_embedded = embedder.embed_chunks(contextual)

    sna_builder = test_sna(embedder)
    test_retriever(embedder, sna_builder, all_embedded)
    test_groq()

    print("\n" + "=" * 60)
    print("SELURUH TEST PIPELINE SELESAI DIJALANKAN.")
    print("=" * 60)


if __name__ == "__main__":
    main()
