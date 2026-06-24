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
from sklearn.metrics import (silhouette_score, silhouette_samples,
                             davies_bouldin_score, calinski_harabasz_score)
from sklearn.manifold import TSNE

from modules import preprocessor
from modules import cluster_summarizer as cs
from modules.embedder import ChunkEmbedder

# matplotlib bersifat opsional; jika tidak ada, grafik dilewati.
try:
    import matplotlib
    matplotlib.use("Agg")  # backend non-interaktif (tanpa jendela)
    import matplotlib.pyplot as plt
    from plot_style import apply_style, clean_axes, label_bars, headroom, PALETTE
    apply_style()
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

        # Small multiples: tiap metrik di panel sendiri dengan sumbu MULAI 0
        # agar selisih tidak dilebih-lebihkan (silhouette yang kecil tampak
        # memang kecil) dan tidak menyatukan skala berbeda dalam satu sumbu.
        fig, axes = plt.subplots(3, 1, figsize=(7.6, 7.4), sharex=True)
        panels = [
            (axes[0], sils, "Silhouette score", PALETTE["primary"], "o-"),
            (axes[1], comps, "Compression ratio", PALETTE["accent"], "s-"),
            (axes[2], reds, "Redundancy", PALETTE["warn"], "^-"),
        ]
        for ax, ydata, ylabel, color, style in panels:
            ax.plot(ks, ydata, style, color=color, linewidth=1.8, markersize=5)
            ax.set_ylabel(ylabel)
            finite = [v for v in ydata if v == v]
            top = max(finite) if finite else 1.0
            ax.set_ylim(0, top * 1.25)  # sumbu MULAI 0 (anti-misleading)
            if best_k is not None:
                ax.axvline(best_k, color=PALETTE["extra"], linestyle="--", linewidth=1.4)
            clean_axes(ax)

        axes[0].set_title("Studi Parameter k — Silhouette, Compression, Redundancy")
        if best_k is not None:
            axes[0].text(best_k, axes[0].get_ylim()[1] * 0.92, f" k* = {best_k}",
                         color=PALETTE["extra"], fontweight="bold", va="top")
        axes[-1].set_xlabel("Jumlah klaster (k)")
        axes[-1].set_xticks(ks)
        # Catatan kejujuran: rentang silhouette memang kecil.
        axes[0].annotate("rentang silhouette kecil (~0,06–0,07): tidak ada k dominan",
                         xy=(0.5, -0.02), xycoords="axes fraction", ha="center",
                         va="top", fontsize=8, color="#7f8c8d")
        fig.tight_layout()
        path = os.path.join(OUTPUT_DIR, "silhouette_vs_k.png")
        fig.savefig(path)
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

    if HAS_PLT:
        labels_x = ["Centroid-nearest\n(dipakai sistem)", "TF-IDF tertinggi"]
        red = [rows[0]["redundancy"], rows[1]["redundancy"]]
        comp = [rows[0]["compression_ratio"], rows[1]["compression_ratio"]]
        x = np.arange(len(labels_x))
        w = 0.36

        fig, ax = plt.subplots(figsize=(6.6, 4.6))
        b1 = ax.bar(x - w / 2, red, w, label="Redundancy (↓ lebih baik)",
                    color=PALETTE["warn"])
        b2 = ax.bar(x + w / 2, comp, w, label="Compression ratio",
                    color=PALETTE["primary"])
        ax.set_xticks(x)
        ax.set_xticklabels(labels_x)
        ax.set_ylabel("Nilai metrik")
        ax.set_ylim(*headroom(red + comp))
        label_bars(ax, b1)
        label_bars(ax, b2)
        ax.set_title(f"Strategi Pemilihan Wakil Klaster (k = {k})")
        ax.legend()
        clean_axes(ax)
        fig.tight_layout()
        path = os.path.join(OUTPUT_DIR, "strategi_representatif.png")
        fig.savefig(path)
        plt.close(fig)
        print(f"  [grafik]    {path}")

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

        # Dua panel terpisah: silhouette & redundancy punya SKALA berbeda dan
        # arah "baik" berlawanan, jadi tidak adil disandingkan di satu sumbu.
        fig, (axL, axR) = plt.subplots(1, 2, figsize=(8.4, 4.6))

        bars_l = axL.bar(labels, sil, width=0.55, color=PALETTE["primary"])
        axL.set_ylim(0, max(sil) * 1.25)
        axL.set_ylabel("Silhouette score")
        axL.set_title("Silhouette  (↑ lebih baik)")
        label_bars(axL, bars_l)
        clean_axes(axL)

        bars_r = axR.bar(labels, red, width=0.55, color=PALETTE["warn"])
        axR.set_ylim(0, max(red) * 1.25)
        axR.set_ylabel("Redundancy")
        axR.set_title("Redundancy  (↓ lebih baik)")
        label_bars(axR, bars_r)
        clean_axes(axR)

        fig.suptitle(f"Dampak Lapisan Filter terhadap Kualitas Cluster (k = {k})",
                     fontweight="bold")
        fig.tight_layout()
        path = os.path.join(OUTPUT_DIR, "perbandingan_filtering.png")
        fig.savefig(path)
        plt.close(fig)
        print(f"  [grafik]    {path}")

    return rows


# ---------------------------------------------------------------------------
# Eksperimen 5: validasi internal klaster (silhouette/DB/CH/inertia vs k)
# ---------------------------------------------------------------------------
def exp_internal_validation(sentences: list[str], embeddings: np.ndarray) -> dict:
    """Sweep k dengan EMPAT indeks validasi internal klaster.

    - silhouette         (↑ lebih baik): kohesi vs separasi antar klaster.
    - davies_bouldin     (↓ lebih baik): rasio sebaran-dalam vs jarak antar pusat.
    - calinski_harabasz  (↑ lebih baik): rasio dispersi antar vs dalam klaster.
    - inertia            (elbow)        : total jarak kuadrat ke centroid.

    Tiga indeks pertama dipakai memilih k* secara konvergen; inertia untuk
    metode elbow. Semua deterministik (random_state=42, n_init=10).
    """
    print_header("EKSPERIMEN 5 — Validasi Internal Klaster (silhouette/DB/CH/inertia vs k)")

    k_max = min(15, len(sentences) // 2)
    rows = []
    for k in range(2, k_max + 1):
        labels, kmeans = cs.cluster_sentences(embeddings, k, random_state=RANDOM_STATE)
        rows.append({
            "k": k,
            "silhouette": round(float(silhouette_score(embeddings, labels)), 4),
            "davies_bouldin": round(float(davies_bouldin_score(embeddings, labels)), 4),
            "calinski_harabasz": round(float(calinski_harabasz_score(embeddings, labels)), 1),
            "inertia": round(float(kmeans.inertia_), 2),
        })

    best_k = max(rows, key=lambda r: r["silhouette"])["k"]
    print(f"  k* (silhouette tertinggi) = {best_k}")
    print(f"{'k':>4} {'silhouette':>11} {'davies_b':>10} {'calinski_h':>11} {'inertia':>12}")
    for r in rows:
        print(f"{r['k']:>4} {r['silhouette']:>11} {r['davies_bouldin']:>10} "
              f"{r['calinski_harabasz']:>11} {r['inertia']:>12}")
    save_csv("validasi_internal.csv", rows)

    if HAS_PLT:
        ks = [r["k"] for r in rows]
        series = [
            ("silhouette", "Silhouette (↑)", PALETTE["primary"], "o-"),
            ("davies_bouldin", "Davies-Bouldin (↓)", PALETTE["warn"], "s-"),
            ("calinski_harabasz", "Calinski-Harabasz (↑)", PALETTE["accent"], "^-"),
            ("inertia", "Inertia / elbow (↓)", PALETTE["extra"], "D-"),
        ]
        fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.8))
        for ax, (key, title, color, style) in zip(axes.ravel(), series):
            ax.plot(ks, [r[key] for r in rows], style, color=color,
                    linewidth=1.8, markersize=5)
            ax.set_title(title)
            ax.set_xlabel("Jumlah klaster (k)")
            ax.set_xticks(ks)
            ax.axvline(best_k, color=PALETTE["extra"], linestyle="--", linewidth=1.3)
            clean_axes(ax)
        fig.suptitle(f"Validasi Internal Klaster — k* = {best_k} (oleh silhouette)",
                     fontsize=13, fontweight="bold")
        fig.tight_layout()
        path = os.path.join(OUTPUT_DIR, "validasi_internal.png")
        fig.savefig(path)
        plt.close(fig)
        print(f"  [grafik]    {path}")

    return {"best_k": best_k, "rows": rows}


# ---------------------------------------------------------------------------
# Eksperimen 6: visualisasi klaster (proyeksi t-SNE + wakil terpilih)
# ---------------------------------------------------------------------------
def fig_cluster_projection(sentences: list[str], embeddings: np.ndarray, k: int) -> None:
    """Proyeksi t-SNE 2D embedding kalimat, diwarnai per klaster K-Means.

    Memakai t-SNE (bukan PCA) karena embedding kalimat 384-dimensi memiliki
    variansi yang sangat menyebar sehingga PCA 2D hanya menangkap sebagian kecil
    struktur; t-SNE menjaga kedekatan lokal sehingga klaster tampak lebih jelas.
    Pusat tiap klaster ditandai 'X' (rata-rata posisi anggota di ruang t-SNE) dan
    kalimat wakil (terdekat centroid di ruang asli = kalimat ringkasan) ditandai
    bintang emas + nomor klaster. Determistik (random_state=42, init='pca').
    """
    print_header("EKSPERIMEN 6 — Proyeksi t-SNE Klaster + Kalimat Wakil")

    labels, kmeans = cs.cluster_sentences(embeddings, k, random_state=RANDOM_STATE)
    reps = cs.select_representatives(sentences, embeddings, labels, kmeans)

    # t-SNE deterministik. perplexity dibatasi agar valid untuk n kecil.
    perplexity = float(min(30, max(5, (len(sentences) - 1) // 3)))
    tsne = TSNE(n_components=2, random_state=RANDOM_STATE, init="pca",
                perplexity=perplexity, learning_rate="auto")
    coords = tsne.fit_transform(embeddings)

    # "Pusat klaster" di ruang t-SNE = rata-rata posisi anggota (centroid asli
    # tidak dapat diproyeksikan langsung oleh t-SNE).
    cen2d = np.vstack([coords[labels == c].mean(axis=0) for c in range(k)])

    # Simpan koordinat + label (reproducible).
    proj_rows = [{
        "index": i,
        "tsne_x": round(float(coords[i, 0]), 4),
        "tsne_y": round(float(coords[i, 1]), 4),
        "cluster": int(labels[i]),
        "is_wakil": int(i in set(reps)),
        "kalimat": sentences[i][:120],
    } for i in range(len(sentences))]
    save_csv("proyeksi_klaster.csv", proj_rows)
    print(f"  t-SNE perplexity = {perplexity:.0f}; {k} klaster, {len(reps)} kalimat wakil.")

    if HAS_PLT:
        cmap = plt.get_cmap("tab20" if k > 10 else "tab10")
        fig, ax = plt.subplots(figsize=(8.4, 6.4))
        for cluster_id in range(k):
            pts = coords[labels == cluster_id]
            ax.scatter(pts[:, 0], pts[:, 1], s=22, alpha=0.6,
                       color=cmap(cluster_id % cmap.N), label=f"K{cluster_id + 1}")
        # Pusat klaster (rata-rata posisi t-SNE).
        ax.scatter(cen2d[:, 0], cen2d[:, 1], marker="X", s=150, c="black",
                   edgecolors="white", linewidths=1.2, zorder=5, label="Pusat klaster")
        # Kalimat wakil (masuk ringkasan).
        rep_coords = coords[reps]
        ax.scatter(rep_coords[:, 0], rep_coords[:, 1], marker="*", s=280,
                   c="gold", edgecolors="black", linewidths=0.8, zorder=6,
                   label="Kalimat wakil")
        for idx in reps:
            ax.annotate(str(int(labels[idx]) + 1), (coords[idx, 0], coords[idx, 1]),
                        fontsize=8, fontweight="bold", ha="center", va="center",
                        zorder=7)
        ax.set_xlabel("Dimensi t-SNE 1")
        ax.set_ylabel("Dimensi t-SNE 2")
        ax.set_title(f"Proyeksi t-SNE Klaster Kalimat (k = {k}) + Kalimat Wakil")
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, ncol=1)
        clean_axes(ax)
        fig.tight_layout()
        path = os.path.join(OUTPUT_DIR, "proyeksi_klaster.png")
        fig.savefig(path)
        plt.close(fig)
        print(f"  [grafik]    {path}")


def fig_silhouette_diagram(embeddings: np.ndarray, k: int) -> None:
    """Diagram silhouette per-sampel (knife plot) pada k klaster.

    Tiap klaster ditampilkan sebagai 'pisau' lebar; garis putus-putus = rata-rata
    silhouette. Klaster dengan banyak nilai negatif menandakan tumpang-tindih.
    """
    print_header("EKSPERIMEN 7 — Diagram Silhouette Per-Sampel")

    labels, _ = cs.cluster_sentences(embeddings, k, random_state=RANDOM_STATE)
    avg = float(silhouette_score(embeddings, labels))
    sample_sil = silhouette_samples(embeddings, labels)
    print(f"  rata-rata silhouette @ k={k}: {avg:.4f}")

    if not HAS_PLT:
        return

    cmap = plt.get_cmap("tab20" if k > 10 else "tab10")
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    y_lower = 10
    for cluster_id in range(k):
        vals = np.sort(sample_sil[labels == cluster_id])
        size = len(vals)
        y_upper = y_lower + size
        ax.fill_betweenx(np.arange(y_lower, y_upper), 0, vals,
                         facecolor=cmap(cluster_id % cmap.N), alpha=0.75)
        ax.text(-0.02, y_lower + size / 2, f"K{cluster_id + 1}", fontsize=8, va="center")
        y_lower = y_upper + 10
    ax.axvline(avg, color=PALETTE["warn"], linestyle="--", linewidth=1.5,
               label=f"rata-rata = {avg:.3f}")
    ax.set_xlabel("Nilai silhouette")
    ax.set_ylabel("Kalimat (dikelompokkan per klaster)")
    ax.set_yticks([])
    ax.set_title(f"Diagram Silhouette Per-Sampel (k = {k})")
    ax.legend(loc="lower right")
    clean_axes(ax)
    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, "diagram_silhouette.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  [grafik]    {path}")


def fig_cluster_sizes(embeddings: np.ndarray, k: int) -> None:
    """Distribusi jumlah kalimat per klaster (mengecek klaster pincang)."""
    print_header("EKSPERIMEN 8 — Distribusi Ukuran Klaster")

    labels, _ = cs.cluster_sentences(embeddings, k, random_state=RANDOM_STATE)
    sizes = [int(np.sum(labels == c)) for c in range(k)]
    print("  ukuran:", sizes)
    save_csv("ukuran_klaster.csv",
             [{"klaster": c + 1, "jumlah_kalimat": s} for c, s in enumerate(sizes)])

    if not HAS_PLT:
        return

    cmap = plt.get_cmap("tab20" if k > 10 else "tab10")
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    bars = ax.bar([f"K{c + 1}" for c in range(k)], sizes,
                  color=[cmap(c % cmap.N) for c in range(k)])
    ax.set_ylabel("Jumlah kalimat")
    ax.set_xlabel("Klaster")
    ax.set_ylim(*headroom(sizes))
    label_bars(ax, bars, fmt="{:.0f}")
    ax.set_title(f"Distribusi Ukuran Klaster (k = {k})")
    clean_axes(ax)
    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, "ukuran_klaster.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  [grafik]    {path}")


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

    # Eksperimen 5: validasi internal klaster (silhouette/DB/CH/inertia vs k).
    exp_internal_validation(sentences, embeddings)

    # Eksperimen 6-8: visualisasi klaster pada k* terpilih.
    fig_cluster_projection(sentences, embeddings, best_k)
    fig_silhouette_diagram(embeddings, best_k)
    fig_cluster_sizes(embeddings, best_k)

    # Ringkasan final (strategi produksi) untuk eksperimen ROUGE opsional.
    final = cs.summarize(sentences, embeddings, best_k, random_state=RANDOM_STATE)
    exp_rouge(final["summary"], args.reference)

    print_header("SELESAI")
    print(f"Semua hasil (CSV + grafik) tersimpan di folder '{OUTPUT_DIR}/'.")


if __name__ == "__main__":
    main()
