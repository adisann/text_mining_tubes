"""Generator gambar untuk makalah Sistem Penguji Skripsi.

Menghasilkan figur yang dapat diturunkan dari hasil/alur kode:
  - Gambar 1 : Arsitektur pipeline sistem (indexing + query).
  - Gambar 4 : Hit@k & MRR (Tabel 1) — Tanpa vs Dengan SNA.
  - Gambar 5 : Pengaruh ambang Jaccard terhadap edge & komponen (Tabel 2).
  - Gambar 6 : Relevansi retrieval Tanpa vs Dengan SNA (Tabel 4).

Catatan: Gambar 2, 3, 7, 8 adalah tangkapan layar aplikasi Streamlit dan
harus diambil manual dari aplikasi yang berjalan.

Output: folder ./figures/*.png (300 dpi, siap tempel ke makalah).
"""

import os

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUTDIR = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(OUTDIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Palet warna konsisten antar gambar.
C_NO = "#95a5a6"      # abu-abu  : tanpa SNA / baseline
C_YES = "#2980b9"     # biru     : dengan SNA
C_EDGE = "#3498db"
C_COMP = "#e74c3c"
C_ACCENT = "#27ae60"


# ---------------------------------------------------------------------------
def gambar1_arsitektur():
    """Diagram arsitektur: fase indexing + dua cabang mode (QA vs Sidang)."""
    DARK, GREEN, BLUE = "#34495e", "#16a085", "#2980b9"
    PURPLE, RED, GREEN_DK, ORANGE = "#8e44ad", "#c0392b", "#27ae60", "#e67e22"

    fig, ax = plt.subplots(figsize=(12, 11.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(cx, cy, w, h, text, color, fontsize=8.8, tc="white"):
        ax.add_patch(FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h,
            boxstyle="round,pad=0.4,rounding_size=1.5",
            linewidth=1.1, edgecolor="#2c3e50", facecolor=color, zorder=2))
        ax.text(cx, cy, text, ha="center", va="center",
                fontsize=fontsize, color=tc, zorder=3)

    def arrow(p1, p2, color="#2c3e50", style="-|>", lw=1.3, ls="-", rad=0.0):
        ax.add_patch(FancyArrowPatch(
            p1, p2, arrowstyle=style, mutation_scale=13, linewidth=lw,
            color=color, zorder=1, linestyle=ls,
            connectionstyle=f"arc3,rad={rad}"))

    ax.text(50, 98.5, "Arsitektur Pipeline Sistem Penguji Skripsi",
            ha="center", fontsize=15, fontweight="bold")

    # ===================== FASE INDEXING =====================
    ax.add_patch(mpatches.Rectangle((1, 75), 98, 21, linewidth=1.1,
                 edgecolor="#95a5a6", facecolor="#ecf0f1", linestyle="--", zorder=0))
    ax.text(2.5, 93.5, "FASE INDEXING (sekali, saat dokumen diunggah)",
            fontsize=9.5, fontweight="bold", color="#7f8c8d")

    idx_y, w, h = 88, 12.3, 6.2
    xs = [8, 21.5, 35, 48.5, 62, 75.5, 89]
    idx = [
        ("PDF\nSkripsi", DARK), ("Ekstraksi\nTeks", GREEN),
        ("Hapus\nPustaka", GREEN), ("Cleaning &\nCase Folding", GREEN),
        ("Chunking\n200/50", GREEN), ("Embedding\nMiniLM 384-d", BLUE),
        ("ChromaDB\n(vektor)", PURPLE),
    ]
    for (t, c), x in zip(idx, xs):
        box(x, idx_y, w, h, t, c)
    for x1, x2 in zip(xs, xs[1:]):
        arrow((x1 + w / 2, idx_y), (x2 - w / 2, idx_y))

    # cabang SNA dari Cleaning
    box(48.5, 79.5, w, h, "TF-IDF\ntop-50 keyword", ORANGE, fontsize=8.2)
    box(62, 79.5, w, h, "Graf SNA\nJaccard≥0,15", RED, fontsize=8.2)
    arrow((48.5, idx_y - h / 2), (48.5, 79.5 + h / 2), color=ORANGE)
    arrow((48.5 + w / 2, 79.5), (62 - w / 2, 79.5), color=RED)

    # ---- bus "sumber retrieval bersama" ----
    ax.add_patch(mpatches.Rectangle((1, 69.5), 98, 3.6, linewidth=0,
                 facecolor="#dfe6e9", zorder=0))
    ax.text(50, 71.3, "Sumber retrieval bersama  →  ChromaDB (pencarian vektor "
            "cosine)   •   Graf SNA (query expansion)", ha="center",
            fontsize=8.6, fontweight="bold", color="#636e72")
    arrow((89, idx_y - h / 2), (89, 73.1), color=PURPLE, ls=":", lw=1.4)
    arrow((62, 79.5 - h / 2), (62, 73.1), color=RED, ls=":", lw=1.4)

    # ===================== DUA CABANG MODE =====================
    def vpipe(cx, items, top, step, w, h, fs=8.4):
        ys = [top - i * step for i in range(len(items))]
        for (t, c), y in zip(items, ys):
            box(cx, y, w, h, t, c, fontsize=fs)
        for y1, y2 in zip(ys, ys[1:]):
            arrow((cx, y1 - h / 2), (cx, y2 + h / 2))
        return ys

    # ---- MODE QA (kiri) ----
    ax.add_patch(mpatches.Rectangle((2, 2), 44, 64.5, linewidth=1.1,
                 edgecolor=BLUE, facecolor="#eaf2f8", linestyle="--", zorder=0))
    ax.text(24, 64.5, "MODE QA  (pengguna bertanya → sistem menjawab)",
            ha="center", fontsize=9.2, fontweight="bold", color=BLUE)
    qa_items = [
        ("Pertanyaan Pengguna", DARK),
        ("Query Expansion (SNA)", RED),
        ("Embedding Kueri", BLUE),
        ("Cosine Search (ChromaDB)", PURPLE),
        ("Top-k Chunk", BLUE),
        ("LLM (Gemini): jawab\ndari konteks", GREEN_DK),
        ("Jawaban (grounded)", GREEN_DK),
    ]
    vpipe(24, qa_items, top=58, step=8.7, w=34, h=6.0)

    # ---- MODE SIDANG (kanan) ----
    ax.add_patch(mpatches.Rectangle((52, 2), 46, 64.5, linewidth=1.1,
                 edgecolor=ORANGE, facecolor="#fdf2e9", linestyle="--", zorder=0))
    ax.text(75, 64.5, "MODE SIDANG  (sistem menguji → menilai mahasiswa)",
            ha="center", fontsize=9.2, fontweight="bold", color=ORANGE)
    sd_items = [
        ("LLM-Penguji: Ajukan Pertanyaan", GREEN_DK),
        ("Mahasiswa Menjawab", DARK),
        ("Query Expansion (SNA)", RED),
        ("Embedding Kueri", BLUE),
        ("Cosine Search (ChromaDB)", PURPLE),
        ("Top-k Chunk", BLUE),
        ("LLM (Gemini): tanggapan +\npertanyaan berikutnya", GREEN_DK),
        ("Evaluasi Hybrid (cosine + LLM-judge)", ORANGE),
        ("Rapor Akhir (bintang 0-5 → 0-100)", ORANGE),
    ]
    ys = vpipe(75, sd_items, top=58, step=7.0, w=40, h=5.2, fs=8.0)

    # loop "tiap giliran": dari LLM-tanggapan (idx 6) balik ke Mahasiswa (idx 1)
    arrow((75 + 40 / 2, ys[6]), (75 + 40 / 2, ys[1]),
          color="#7f8c8d", ls="--", lw=1.2, rad=-0.55)
    ax.text(98.4, (ys[1] + ys[6]) / 2, "ulang\ntiap giliran", fontsize=7.2,
            color="#7f8c8d", rotation=90, ha="center", va="center")

    fig.savefig(os.path.join(OUTDIR, "gambar1_arsitektur.png"))
    plt.close(fig)
    print("OK  gambar1_arsitektur.png")


# ---------------------------------------------------------------------------
def gambar4_hitk_mrr():
    """Grouped bar: Hit@1, Hit@3, Hit@5, MRR (Tabel 1)."""
    labels = ["Hit@1", "Hit@3", "Hit@5", "MRR"]
    tanpa = [0.60, 0.90, 0.90, 0.762]
    dengan = [0.70, 0.90, 1.00, 0.803]
    x = range(len(labels))
    w = 0.36

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    b1 = ax.bar([i - w / 2 for i in x], tanpa, w, label="Tanpa SNA",
                color=C_NO, edgecolor="white")
    b2 = ax.bar([i + w / 2 for i in x], dengan, w, label="Dengan SNA",
                color=C_YES, edgecolor="white")

    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                    f"{bar.get_height():.3f}".rstrip("0").rstrip(".") if bar.get_height() != round(bar.get_height(), 2) else f"{bar.get_height():.2f}",
                    ha="center", va="bottom", fontsize=9)

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Skor")
    ax.set_ylim(0, 1.12)
    ax.set_title("Perbandingan Metrik Retrieval QA (n = 10)")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines[["top", "right"]].set_visible(False)

    fig.savefig(os.path.join(OUTDIR, "gambar4_hitk_mrr.png"))
    plt.close(fig)
    print("OK  gambar4_hitk_mrr.png")


# ---------------------------------------------------------------------------
def gambar5_threshold():
    """Dual-axis: jumlah edge (bar) & komponen terpisah (line) vs min_assoc."""
    # Angka diselaraskan dengan hasil_analisis/eksperimen1_asosiasi_sna.csv.
    assoc = [0.05, 0.10, 0.15, 0.20, 0.30]
    edges = [357, 136, 52, 20, 9]
    comps = [2, 3, 10, 24, 32]
    xs = [str(a).replace(".", ",") for a in assoc]

    fig, ax1 = plt.subplots(figsize=(7.5, 4.6))
    bars = ax1.bar(xs, edges, color=C_EDGE, alpha=0.85, label="Jumlah Edge",
                   edgecolor="white", width=0.6)
    ax1.set_xlabel("Ambang Asosiasi Jaccard (min_assoc)")
    ax1.set_ylabel("Jumlah Edge", color=C_EDGE)
    ax1.tick_params(axis="y", labelcolor=C_EDGE)
    for bar in bars:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                 f"{int(bar.get_height())}", ha="center", va="bottom",
                 fontsize=9, color=C_EDGE)

    ax2 = ax1.twinx()
    ax2.plot(xs, comps, color=C_COMP, marker="o", linewidth=2.2,
             label="Komponen Terpisah")
    ax2.set_ylabel("Jumlah Komponen Terpisah", color=C_COMP)
    ax2.tick_params(axis="y", labelcolor=C_COMP)
    for xi, c in zip(xs, comps):
        ax2.text(xi, c + 0.6, str(c), ha="center", va="bottom",
                 fontsize=9, color=C_COMP)

    # tandai nilai terpilih 0,15
    ax1.axvline(2, color=C_ACCENT, linestyle="--", linewidth=1.4, alpha=0.8)
    ax1.text(2, max(edges) * 0.92, "  dipilih\n  (0,15)", color=C_ACCENT,
             fontsize=9, fontweight="bold")

    ax1.set_title("Pengaruh Ambang Jaccard terhadap Struktur Graf SNA")
    ax1.spines[["top"]].set_visible(False)
    ax2.spines[["top"]].set_visible(False)
    fig.savefig(os.path.join(OUTDIR, "gambar5_threshold.png"))
    plt.close(fig)
    print("OK  gambar5_threshold.png")


# ---------------------------------------------------------------------------
def gambar6_relevansi_sna():
    """Bar: rata-rata relevansi kosinus Tanpa vs Dengan SNA (Tabel 4)."""
    labels = ["Tanpa SNA", "Dengan SNA"]
    vals = [0.403, 0.462]
    colors = [C_NO, C_YES]

    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    bars = ax.bar(labels, vals, color=colors, width=0.55, edgecolor="white")
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.006,
                f"{bar.get_height():.3f}", ha="center", va="bottom",
                fontsize=11, fontweight="bold")

    # anotasi peningkatan
    ax.annotate("", xy=(1, 0.462), xytext=(1, 0.403),
                arrowprops=dict(arrowstyle="<->", color=C_ACCENT, lw=1.6))
    ax.text(1.12, (0.403 + 0.462) / 2, "+14,6%", color=C_ACCENT,
            fontsize=10, fontweight="bold", va="center")

    ax.set_ylabel("Rata-rata Relevansi (Cosine)")
    ax.set_ylim(0, 0.55)
    ax.set_title("Relevansi Retrieval: Query Expansion SNA")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines[["top", "right"]].set_visible(False)

    fig.savefig(os.path.join(OUTDIR, "gambar6_relevansi_sna.png"))
    plt.close(fig)
    print("OK  gambar6_relevansi_sna.png")


if __name__ == "__main__":
    gambar1_arsitektur()
    gambar4_hitk_mrr()
    gambar5_threshold()
    gambar6_relevansi_sna()
    print(f"\nSelesai. Semua gambar tersimpan di: {OUTDIR}")
