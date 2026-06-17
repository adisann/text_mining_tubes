"""analisis_summarization.py.

Skrip PENGUJIAN & ANALISIS offline untuk fitur Ringkasan berbasis Klusterisasi
Teks (Topik 7). Menjalankan beberapa eksperimen pada SATU dokumen sampel dan
menyimpan hasilnya sebagai tabel CSV + grafik PNG untuk slide & laporan.

Eksperimen:
  1. Studi parameter k: sweep k → silhouette, compression, redundancy.
     Output: silhouette_vs_k.png + metrik_sweep.csv.
  2. Perbandingan strategi pemilihan kalimat representatif:
     centroid-nearest vs TF-IDF tertinggi. Output: strategi_representatif.csv.
  3. (OPSIONAL) ROUGE: bila --reference diberikan, hitung ROUGE-1/2/L ringkasan
     terhadap ringkasan acuan. Output: rouge.csv. Bila tidak ada, dilewati.

Cara pakai:
  python analisis_summarization.py path/ke/dokumen.pdf
  python analisis_summarization.py path/ke/dokumen.pdf --reference ringkasan_acuan.txt

REPRODUCIBILITY: seluruh K-Means memakai random_state=42 & n_init=10. Sweep k
deterministik sehingga angka identik tiap dijalankan untuk dokumen yang sama.

Hasil disimpan ke folder 'hasil_analisis/'.
"""

import os
import sys
import csv
import argparse

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from modules import preprocessor
from modules import cluster_summarizer as cs
from modules.embedder import ChunkEmbedder

# matplotlib bersifat opsional; jika tidak ada, grafik dilewati.
try:
    import matplotlib
    matplotlib.use("Agg")  # backend non-interaktif (tanpa jendela)
    import matplotlib.pyplot as plt
    HAS_PLT = True
except ImportError:
    HAS_PLT = False

OUTPUT_DIR = "hasil_analisis"
RANDOM_STATE = cs.RANDOM_STATE  # 42 — sama dengan modul produksi.


def print_header(title: str) -> None:
    """Mencetak judul bagian agar output rapi."""
    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)


def save_csv(filename: str, rows: list[dict]) -> None:
    """Menyimpan list-of-dict ke file CSV di folder output."""
    if not rows:
        return
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  [tersimpan] {path}")


def load_raw_text(pdf_path: str) -> str:
    """Ekstrak teks PDF lalu buang daftar pustaka di akhir."""
    raw_text = preprocessor.extract_text_from_pdf(pdf_path)
    return preprocessor.remove_references(raw_text)


def _silhouette_at_k(embeddings: np.ndarray, k: int) -> float:
    """Silhouette score dari klusterisasi K-Means pada k klaster (atau NaN)."""
    from sklearn.metrics import silhouette_score
    if embeddings is None or len(embeddings) <= k or k < 2:
        return float("nan")
    labels, _ = cs.cluster_sentences(embeddings, k, random_state=RANDOM_STATE)
    return float(silhouette_score(embeddings, labels))


def _redundancy_summary_at_k(sentences: list[str], embeddings: np.ndarray, k: int) -> float:
    """Redundancy ringkasan (rata-rata cosine antar wakil) pada k klaster."""
    if embeddings is None or len(embeddings) <= k or k < 2:
        return float("nan")
    result = cs.summarize(sentences, embeddings, k, random_state=RANDOM_STATE)
    return result["metrics"]["redundancy"]


# ---------------------------------------------------------------------------
# Eksperimen 1: studi parameter k (sweep silhouette/compression/redundancy)
# ---------------------------------------------------------------------------
def exp_sweep_k(sentences: list[str], embeddings: np.ndarray) -> dict:
    print_header("EKSPERIMEN 1 — Studi Parameter k (sweep silhouette/compression/redundancy)")

    k_max = min(15, len(sentences) // 2)
    sweep_result = cs.find_optimal_k(embeddings, sentences, k_min=2, k_max=k_max,
                                     random_state=RANDOM_STATE)
    sweep = sweep_result["sweep"]
    best_k = sweep_result["best_k"]

    rows = [{
        "k": row["k"],
        "silhouette": round(row["silhouette"], 4) if row["silhouette"] is not None else "",
        "compression_ratio": round(row["compression"], 4),
        "redundancy": round(row["redundancy"], 4),
    } for row in sweep]

    print(f"  k* (silhouette tertinggi) = {best_k}")
    print(f"{'k':>4} {'silhouette':>11} {'compression':>12} {'redundancy':>11}")
    for r in rows:
        print(f"{r['k']:>4} {str(r['silhouette']):>11} "
              f"{r['compression_ratio']:>12} {r['redundancy']:>11}")
    save_csv("metrik_sweep.csv", rows)

    if HAS_PLT:
        ks = [row["k"] for row in sweep]
        sils = [row["silhouette"] if row["silhouette"] is not None else float("nan")
                for row in sweep]
        comps = [row["compression"] for row in sweep]
        reds = [row["redundancy"] for row in sweep]

        fig, ax1 = plt.subplots(figsize=(7.5, 4.6))
        ax1.plot(ks, sils, "o-", color="tab:blue", label="Silhouette")
        ax1.set_xlabel("Jumlah klaster (k)")
        ax1.set_ylabel("Silhouette score", color="tab:blue")
        ax1.tick_params(axis="y", labelcolor="tab:blue")
        ax1.set_xticks(ks)

        ax2 = ax1.twinx()
        ax2.plot(ks, comps, "s--", color="tab:green", label="Compression ratio", alpha=0.8)
        ax2.plot(ks, reds, "^--", color="tab:red", label="Redundancy", alpha=0.8)
        ax2.set_ylabel("Compression / Redundancy")

        if best_k is not None:
            ax1.axvline(best_k, color="tab:orange", linestyle="--", linewidth=1.6)
            ax1.text(best_k, max(s for s in sils if s == s), f"  k* = {best_k}",
                     color="tab:orange", fontweight="bold", va="bottom")

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="best", fontsize=8, frameon=False)
        ax1.set_title("Silhouette vs k (Studi Parameter Klusterisasi)")
        fig.tight_layout()
        path = os.path.join(OUTPUT_DIR, "silhouette_vs_k.png")
        fig.savefig(path, dpi=120)
        plt.close(fig)
        print(f"  [grafik]    {path}")

    return sweep_result


# ---------------------------------------------------------------------------
# Eksperimen 2: strategi pemilihan representatif — centroid vs TF-IDF
# ---------------------------------------------------------------------------
def _select_by_tfidf(sentences: list[str], labels: np.ndarray, n_clusters: int) -> list[int]:
    """Memilih wakil tiap klaster sebagai kalimat ber-skor TF-IDF tertinggi.

    Skor sebuah kalimat = jumlah bobot TF-IDF kata-katanya. Stopword Bahasa
    Indonesia dibuang dahulu (hanya untuk analisis frekuensi ini, BUKAN untuk
    embedding). Wakil = kalimat dengan skor tertinggi di dalam klasternya.
    """
    stop_list = list(preprocessor._stopwords)
    vectorizer = TfidfVectorizer(stop_words=stop_list)
    tfidf = vectorizer.fit_transform(sentences)
    # Skor tiap kalimat = jumlah bobot TF-IDF (kepadatan kata penting).
    sentence_scores = np.asarray(tfidf.sum(axis=1)).ravel()

    selected = []
    for cluster_id in range(n_clusters):
        member_idx = np.where(labels == cluster_id)[0]
        if member_idx.size == 0:
            continue
        best = member_idx[int(np.argmax(sentence_scores[member_idx]))]
        selected.append(int(best))
    return sorted(selected)


def exp_strategy_comparison(sentences: list[str], embeddings: np.ndarray,
                            k: int) -> list[dict]:
    print_header("EKSPERIMEN 2 — Strategi Pemilihan Representatif: Centroid vs TF-IDF")

    labels, kmeans = cs.cluster_sentences(embeddings, k, random_state=RANDOM_STATE)

    # Strategi A: terdekat ke centroid (strategi produksi).
    centroid_idx = cs.select_representatives(sentences, embeddings, labels, kmeans)
    centroid_metrics = cs.compute_metrics(embeddings, labels, centroid_idx, sentences)

    # Strategi B: TF-IDF tertinggi per klaster.
    tfidf_idx = _select_by_tfidf(sentences, labels, k)
    tfidf_metrics = cs.compute_metrics(embeddings, labels, tfidf_idx, sentences)

    rows = [
        {
            "strategi": "centroid-nearest",
            "k": k,
            "compression_ratio": round(centroid_metrics["compression_ratio"], 4),
            "redundancy": round(centroid_metrics["redundancy"], 4),
        },
        {
            "strategi": "tfidf-tertinggi",
            "k": k,
            "compression_ratio": round(tfidf_metrics["compression_ratio"], 4),
            "redundancy": round(tfidf_metrics["redundancy"], 4),
        },
    ]
    for r in rows:
        print(f"  {r['strategi']:>18}: redundancy={r['redundancy']} "
              f"compression={r['compression_ratio']}")
    save_csv("strategi_representatif.csv", rows)
    return rows


# ---------------------------------------------------------------------------
# Eksperimen 3 (opsional): ROUGE terhadap ringkasan acuan
# ---------------------------------------------------------------------------
def exp_rouge(summary_sentences: list[str], reference_path: str) -> None:
    print_header("EKSPERIMEN 3 (opsional) — ROUGE terhadap Ringkasan Acuan")

    if not reference_path or not os.path.exists(reference_path):
        print("  (tidak ada --reference yang valid — eksperimen ROUGE dilewati.)")
        return

    try:
        from rouge_score import rouge_scorer
    except ImportError:
        print("  (paket 'rouge-score' belum terpasang — eksperimen ROUGE dilewati.)")
        print("   Pasang dengan: pip install rouge-score")
        return

    with open(reference_path, "r", encoding="utf-8") as f:
        reference = f.read().strip()

    candidate = " ".join(summary_sentences)
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    scores = scorer.score(reference, candidate)

    rows = []
    for metric in ("rouge1", "rouge2", "rougeL"):
        s = scores[metric]
        rows.append({
            "metrik": metric,
            "precision": round(s.precision, 4),
            "recall": round(s.recall, 4),
            "fmeasure": round(s.fmeasure, 4),
        })
        print(f"  {metric:>8}: P={s.precision:.4f} R={s.recall:.4f} F={s.fmeasure:.4f}")
    save_csv("rouge.csv", rows)


# ---------------------------------------------------------------------------
# Eksperimen 4: dampak lapisan filter (BEFORE vs AFTER filtering)
# ---------------------------------------------------------------------------
def exp_filtering_comparison(raw_text: str, embedder: ChunkEmbedder, k_eval: int) -> list[dict]:
    """Membandingkan kualitas korpus SEBELUM vs SESUDAH lapisan filter.

    Melaporkan (jumlah kalimat, silhouette, redundancy) pada k yang SAMA agar
    perbandingan adil. Bukti kuantitatif bahwa pembersihan menaikkan kualitas
    klusterisasi & menekan redundansi.
    """
    print_header("EKSPERIMEN 4 — Dampak Lapisan Filter (BEFORE vs AFTER)")

    # BEFORE: tanpa filter & tanpa dedup (kalimat mentah hasil split).
    before_sents, before_emb = cs.prepare_corpus(
        raw_text, embedder, apply_filter=False, dedup=False
    )
    # AFTER: dengan filter + dedup (pipeline produksi).
    after_sents, after_emb = cs.prepare_corpus(
        raw_text, embedder, apply_filter=True, dedup=True
    )

    # Pilih k yang valid untuk KEDUA korpus agar silhouette sebanding.
    k = max(2, min(k_eval, len(before_sents) - 1, len(after_sents) - 1))

    rows = [
        {
            "kondisi": "before_filtering",
            "jumlah_kalimat": len(before_sents),
            "k_evaluasi": k,
            "silhouette": round(_silhouette_at_k(before_emb, k), 4),
            "redundancy": round(_redundancy_summary_at_k(before_sents, before_emb, k), 4),
        },
        {
            "kondisi": "after_filtering",
            "jumlah_kalimat": len(after_sents),
            "k_evaluasi": k,
            "silhouette": round(_silhouette_at_k(after_emb, k), 4),
            "redundancy": round(_redundancy_summary_at_k(after_sents, after_emb, k), 4),
        },
    ]

    print(f"  (silhouette & redundancy dihitung pada k = {k})")
    print(f"{'kondisi':>18} {'kalimat':>8} {'silhouette':>11} {'redundancy':>11}")
    for r in rows:
        print(f"{r['kondisi']:>18} {r['jumlah_kalimat']:>8} "
              f"{r['silhouette']:>11} {r['redundancy']:>11}")
    save_csv("perbandingan_filtering.csv", rows)

    if HAS_PLT:
        labels = ["Sebelum\nFilter", "Sesudah\nFilter"]
        sil = [rows[0]["silhouette"], rows[1]["silhouette"]]
        red = [rows[0]["redundancy"], rows[1]["redundancy"]]
        x = np.arange(len(labels))
        w = 0.36

        fig, ax = plt.subplots(figsize=(6.5, 4.6))
        b1 = ax.bar(x - w / 2, sil, w, label="Silhouette (↑ lebih baik)", color="tab:blue")
        b2 = ax.bar(x + w / 2, red, w, label="Redundancy (↓ lebih baik)", color="tab:red")
        for bars in (b1, b2):
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                        f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Skor")
        ax.set_title(f"Dampak Lapisan Filter terhadap Kualitas Cluster (k = {k})")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        fig.tight_layout()
        path = os.path.join(OUTPUT_DIR, "perbandingan_filtering.png")
        fig.savefig(path, dpi=120)
        plt.close(fig)
        print(f"  [grafik]    {path}")

    return rows


def main() -> None:
    """Menjalankan seluruh rangkaian eksperimen analisis ringkasan."""
    parser = argparse.ArgumentParser(
        description="Analisis offline fitur Ringkasan berbasis Klusterisasi Teks."
    )
    parser.add_argument("pdf", help="Path ke dokumen PDF sampel.")
    parser.add_argument("--reference", default=None,
                        help="(Opsional) path file teks ringkasan acuan untuk ROUGE.")
    args = parser.parse_args()

    if not os.path.exists(args.pdf):
        print(f"File tidak ditemukan: {args.pdf}")
        sys.exit(1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print_header("ANALISIS RINGKASAN BERBASIS KLUSTERISASI TEKS (Topik 7)")
    print(f"Dokumen   : {args.pdf}")
    print(f"Seed      : {RANDOM_STATE} (deterministik)")
    if not HAS_PLT:
        print("(matplotlib tidak terpasang — grafik dilewati, CSV tetap dibuat.)")

    embedder = ChunkEmbedder()
    raw_text = load_raw_text(args.pdf)

    # Korpus produksi: kalimat SUDAH difilter + dedup (pipeline aplikasi).
    sentences, embeddings = cs.prepare_corpus(raw_text, embedder)
    print(f"Kalimat   : {len(sentences)} kalimat isi (setelah filter & dedup).")

    if len(sentences) < 4:
        print("Dokumen terlalu pendek (<4 kalimat isi) untuk dianalisis. Berhenti.")
        sys.exit(1)

    # Eksperimen 1: sweep k → tentukan k* untuk eksperimen berikutnya.
    sweep_result = exp_sweep_k(sentences, embeddings)
    best_k = sweep_result["best_k"] or min(5, len(sentences) // 2)

    # Eksperimen 2: perbandingan strategi pada k* terpilih.
    exp_strategy_comparison(sentences, embeddings, best_k)

    # Eksperimen 4: dampak lapisan filter (BEFORE vs AFTER) pada k* terpilih.
    exp_filtering_comparison(raw_text, embedder, best_k)

    # Ringkasan final (strategi produksi) untuk eksperimen ROUGE opsional.
    final = cs.summarize(sentences, embeddings, best_k, random_state=RANDOM_STATE)
    exp_rouge(final["summary"], args.reference)

    print_header("SELESAI")
    print(f"Semua hasil (CSV + grafik) tersimpan di folder '{OUTPUT_DIR}/'.")


if __name__ == "__main__":
    main()
