"""analisis_pengujian.py.

Skrip PENGUJIAN & ANALISIS metode penambangan teks untuk sistem
Question Answering ini. Menjalankan 4 eksperimen dan menyimpan hasilnya
sebagai tabel CSV + grafik PNG (untuk slide & laporan).

Eksperimen:
  1. Efek threshold SNA terhadap struktur graf keyword.
  2. Efek top-k retrieval terhadap rata-rata relevansi.
  3. Contextual Chunking vs Naive Chunking (kualitas retrieval).
  4. Query Expansion SNA aktif vs nonaktif (kualitas retrieval).

Cara pakai:
  python analisis_pengujian.py                 # pakai teks sample bawaan
  python analisis_pengujian.py path/ke/dok.pdf # pakai dokumen sendiri

Hasil disimpan ke folder 'hasil_analisis/'.
"""

import os
import sys
import csv

import numpy as np
import networkx as nx

from modules import preprocessor, chunker
from modules.embedder import ChunkEmbedder
from modules.sna_builder import SNABuilder

# matplotlib bersifat opsional; jika tidak ada, grafik dilewati.
try:
    import matplotlib
    matplotlib.use("Agg")  # backend non-interaktif (tanpa jendela)
    import matplotlib.pyplot as plt
    from plot_style import apply_style, clean_axes, label_bars, PALETTE
    apply_style()
    HAS_PLT = True
except ImportError:
    HAS_PLT = False

# Folder output hasil analisis.
OUTPUT_DIR = "hasil_analisis"

# Teks sample (Bahasa Indonesia) bila tidak ada PDF yang diberikan.
SAMPLE_TEXT = (
    "Penelitian ini bertujuan mendeteksi perilaku shoplifting pada video "
    "pengawasan menggunakan estimasi postur tubuh. Dataset yang digunakan "
    "adalah UCF-Crime yang diambil dari rekaman CCTV asli di YouTube tanpa "
    "rekayasa aktor. Pendekatan ini dipilih karena data nyata dianggap lebih "
    "representatif untuk kondisi minimarket. "
    "Tahap preprocessing dimulai dengan ekstraksi frame pada lima belas frame "
    "per detik. Setiap frame diproses dengan YOLOv8 untuk memperoleh bounding "
    "box dan keypoint pose. Tracking antar objek dilakukan menggunakan "
    "ByteTrack sehingga pergerakan setiap individu dapat diikuti antar waktu. "
    "Fitur pose kemudian disusun menjadi data deret waktu multivariat. "
    "Pelabelan dilakukan secara weakly supervised pada tingkat video karena "
    "anotasi per frame sangat mahal. Model klasifikasi sekuens temporal "
    "dilatih untuk membedakan aktivitas normal dan aktivitas shoplifting. "
    "Evaluasi performa menggunakan metrik akurasi dan waktu inferensi. "
    "Hasil eksperimen menunjukkan representasi pose memberikan waktu inferensi "
    "yang lebih ringan dibandingkan model ekstraksi fitur citra seperti I3D, "
    "sehingga lebih layak diterapkan pada perangkat berkomputasi terbatas."
)

# Kueri uji yang relevan dengan teks sample.
TEST_QUERIES = [
    "apa metode yang digunakan dalam penelitian ini?",
    "dataset apa yang dipakai dan dari mana sumbernya?",
    "bagaimana proses preprocessing data video?",
    "metode tracking apa yang digunakan?",
    "bagaimana cara pelabelan data dilakukan?",
    "apa hasil dan kelebihan pendekatan yang diusulkan?",
]


def print_header(title: str) -> None:
    """Mencetak judul bagian agar output rapi."""
    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)


def save_csv(filename: str, rows: list[dict]) -> None:
    """Menyimpan list-of-dict ke file CSV."""
    if not rows:
        return
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  [tersimpan] {path}")


def load_text(path: str | None) -> str:
    """Memuat teks dari PDF bila path diberikan, atau pakai teks sample."""
    if path and os.path.exists(path):
        print(f"Menggunakan dokumen: {path}")
        return preprocessor.extract_text_from_pdf(path)
    print("Menggunakan teks sample bawaan (tidak ada PDF diberikan).")
    return SAMPLE_TEXT


def build_chunks(text: str, embedder: ChunkEmbedder, contextual: bool = True) -> list[dict]:
    """Membangun chunk lalu meng-embed teks 'enhanced' (contextual) atau 'original' (naive)."""
    raw_chunks = chunker.split_into_chunks(text, chunk_size=60, overlap=15)
    doc_context = chunker.generate_document_context(text, title="Dokumen Uji")
    chunks = chunker.apply_contextual_chunking(raw_chunks, doc_context)

    field = "enhanced" if contextual else "original"
    texts = [chunk[field] for chunk in chunks]
    vectors = embedder.model.encode(texts, show_progress_bar=False)
    for chunk, vector in zip(chunks, vectors):
        chunk["embedding"] = vector
    return chunks


def avg_top1_relevance(embedder, chunks, queries, sna=None) -> float:
    """Rata-rata cosine similarity tertinggi (top-1) atas seluruh kueri uji.

    Bila `sna` diberikan, kueri diperluas dulu via query expansion.
    """
    chunk_vecs = np.array([chunk["embedding"] for chunk in chunks])
    scores = []
    for query in queries:
        final_query = sna.expand_query(query) if sna else query
        query_vec = embedder.embed_query(final_query)
        sims = embedder.compute_similarity(query_vec, chunk_vecs)
        scores.append(float(np.max(sims)))
    return float(np.mean(scores))


# ---------------------------------------------------------------------------
# Eksperimen 1: efek minimum ko-okurensi terhadap struktur graf SNA
# ---------------------------------------------------------------------------
def exp_threshold(embedder: ChunkEmbedder, text: str) -> list[dict]:
    print_header("EKSPERIMEN 1 — Efek Ambang Asosiasi (Jaccard) terhadap Struktur Graf SNA")

    keywords = SNABuilder(embedder).extract_keywords(text, top_n=40)

    rows = []
    for min_assoc in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
        builder = SNABuilder(embedder, min_assoc=min_assoc)
        builder.build_graph(keywords, text)
        graph = builder.graph
        rows.append({
            "min_assoc": min_assoc,
            "jumlah_node": graph.number_of_nodes(),
            "jumlah_edge": graph.number_of_edges(),
            "densitas": round(nx.density(graph), 4),
            "komponen_terpisah": nx.number_connected_components(graph),
            "jumlah_komunitas": len(builder.detect_communities()),
        })

    print(f"{'min_assoc':>10} {'edge':>6} {'densitas':>10} {'komunitas':>11}")
    for r in rows:
        print(f"{r['min_assoc']:>10} {r['jumlah_edge']:>6} {r['densitas']:>10} {r['jumlah_komunitas']:>11}")
    save_csv("eksperimen1_asosiasi_sna.csv", rows)

    if HAS_PLT:
        xs = [r["min_assoc"] for r in rows]
        edges = [r["jumlah_edge"] for r in rows]
        comps = [r["komponen_terpisah"] for r in rows]
        fig, ax1 = plt.subplots(figsize=(7.2, 4.4))
        # Edge sebagai BAR (mulai 0) — perubahan besar 357→9 tampil jujur.
        bars = ax1.bar([str(x).replace(".", ",") for x in xs], edges,
                       width=0.6, color=PALETTE["edge"], alpha=0.85)
        ax1.set_xlabel("Ambang asosiasi (Jaccard)")
        ax1.set_ylabel("Jumlah edge", color=PALETTE["edge"])
        ax1.tick_params(axis="y", labelcolor=PALETTE["edge"])
        for bar in bars:
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                     f"{int(bar.get_height())}", ha="center", va="bottom", fontsize=9,
                     color=PALETTE["edge"])
        # Komponen terpisah sebagai garis (skala berbeda → twin-axis berlabel).
        ax2 = ax1.twinx()
        ax2.plot(range(len(xs)), comps, "o--", color=PALETTE["warn"],
                 linewidth=1.8, label="Komponen terpisah")
        ax2.set_ylabel("Komponen terpisah", color=PALETTE["warn"])
        ax2.tick_params(axis="y", labelcolor=PALETTE["warn"])
        ax1.set_title("Efek Ambang Asosiasi terhadap Struktur Graf SNA")
        ax1.spines[["top"]].set_visible(False)
        ax2.spines[["top"]].set_visible(False)
        fig.tight_layout()
        _savefig("eksperimen1_asosiasi_sna.png")

    return rows


# ---------------------------------------------------------------------------
# Eksperimen 2: efek top-k retrieval terhadap relevansi
# ---------------------------------------------------------------------------
def exp_topk(embedder: ChunkEmbedder, chunks: list[dict]) -> list[dict]:
    print_header("EKSPERIMEN 2 — Efek Top-K Retrieval terhadap Relevansi")

    chunk_vecs = np.array([chunk["embedding"] for chunk in chunks])
    rows = []
    for k in [1, 2, 3, 4, 5]:
        per_query = []
        for query in TEST_QUERIES:
            query_vec = embedder.embed_query(query)
            sims = embedder.compute_similarity(query_vec, chunk_vecs)
            top_k_scores = np.sort(sims)[::-1][:k]
            per_query.append(float(np.mean(top_k_scores)))
        rows.append({"top_k": k, "rata2_relevansi": round(float(np.mean(per_query)), 4)})

    print(f"{'top_k':>6} {'rata2_relevansi':>16}")
    for r in rows:
        print(f"{r['top_k']:>6} {r['rata2_relevansi']:>16}")
    save_csv("eksperimen2_topk.csv", rows)

    if HAS_PLT:
        ks = [r["top_k"] for r in rows]
        vals = [r["rata2_relevansi"] for r in rows]
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.plot(ks, vals, "o-", color=PALETTE["primary"], linewidth=1.8, markersize=6)
        for x, v in zip(ks, vals):
            ax.annotate(f"{v:.3f}", (x, v), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=9)
        ax.set_xlabel("Top-K")
        ax.set_ylabel("Rata-rata relevansi (cosine)")
        ax.set_xticks(ks)
        # Sumbu MULAI 0 agar penurunan kecil (~0,01) tidak tampak dramatis.
        ax.set_ylim(0, max(vals) * 1.25)
        ax.set_title("Efek Top-K terhadap Rata-rata Relevansi")
        clean_axes(ax)
        fig.tight_layout()
        _savefig("eksperimen2_topk.png")

    return rows


# ---------------------------------------------------------------------------
# Eksperimen 3 & 4: perbandingan metode
# ---------------------------------------------------------------------------
def exp_chunking(embedder: ChunkEmbedder, text: str) -> dict:
    print_header("EKSPERIMEN 3 — Contextual Chunking vs Naive Chunking")

    ctx_chunks = build_chunks(text, embedder, contextual=True)
    naive_chunks = build_chunks(text, embedder, contextual=False)
    ctx_score = avg_top1_relevance(embedder, ctx_chunks, TEST_QUERIES)
    naive_score = avg_top1_relevance(embedder, naive_chunks, TEST_QUERIES)

    result = {"Naive Chunking": round(naive_score, 4),
              "Contextual Chunking": round(ctx_score, 4)}
    for name, score in result.items():
        print(f"  {name:>22}: {score}")
    save_csv("eksperimen3_chunking.csv", [{"metode": k, "rata2_relevansi": v} for k, v in result.items()])

    if HAS_PLT:
        _bar_chart(result, "Contextual vs Naive Chunking", "eksperimen3_chunking.png")
    return result


def exp_sna_expansion(embedder: ChunkEmbedder, chunks: list[dict], text: str) -> dict:
    print_header("EKSPERIMEN 4 — Query Expansion SNA: Aktif vs Nonaktif")

    builder = SNABuilder(embedder, min_cooccur=2)
    builder.build_graph(builder.extract_keywords(text, top_n=40), text)
    off_score = avg_top1_relevance(embedder, chunks, TEST_QUERIES, sna=None)
    on_score = avg_top1_relevance(embedder, chunks, TEST_QUERIES, sna=builder)

    result = {"Tanpa SNA": round(off_score, 4), "Dengan SNA": round(on_score, 4)}
    for name, score in result.items():
        print(f"  {name:>12}: {score}")
    save_csv("eksperimen4_sna.csv", [{"metode": k, "rata2_relevansi": v} for k, v in result.items()])

    if HAS_PLT:
        _bar_chart(result, "Pengaruh Query Expansion SNA", "eksperimen4_sna.png")
    return result


# ---------------------------------------------------------------------------
# Utilitas grafik
# ---------------------------------------------------------------------------
def _savefig(filename: str) -> None:
    """Menyimpan figure matplotlib aktif ke folder output."""
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path)
    plt.close()
    print(f"  [grafik]    {path}")


def _bar_chart(data: dict, title: str, filename: str) -> None:
    """Membuat bar chart dari dict {label: nilai} (sumbu MULAI 0)."""
    values = list(data.values())
    fig, ax = plt.subplots(figsize=(6, 4.2))
    bars = ax.bar(list(data.keys()), values, width=0.55,
                  color=[PALETTE["baseline"], PALETTE["primary"]])
    ax.set_ylabel("Rata-rata relevansi (cosine)")
    # Sumbu y mulai 0 agar tinggi bar sebanding nilainya (anti-misleading).
    ax.set_ylim(0, max(values) * 1.2)
    ax.set_title(title)
    label_bars(ax, bars)
    clean_axes(ax)
    fig.tight_layout()
    _savefig(filename)


def main() -> None:
    """Menjalankan seluruh rangkaian eksperimen."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else None

    print_header("PENGUJIAN & ANALISIS METODE PENAMBANGAN TEKS")
    text = load_text(pdf_path)
    if not HAS_PLT:
        print("(matplotlib tidak terpasang — grafik dilewati, CSV tetap dibuat.)")

    embedder = ChunkEmbedder()
    chunks = build_chunks(text, embedder, contextual=True)

    exp_threshold(embedder, text)
    exp_topk(embedder, chunks)
    exp_chunking(embedder, text)
    exp_sna_expansion(embedder, chunks, text)

    print_header("SELESAI")
    print(f"Semua hasil (CSV + grafik) tersimpan di folder '{OUTPUT_DIR}/'.")


if __name__ == "__main__":
    main()
