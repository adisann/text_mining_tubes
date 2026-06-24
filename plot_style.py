"""plot_style.py — panduan visual bersama untuk SELURUH grafik analisis.

Prinsip desain (informatif, bagus, TIDAK menyesatkan):
1.  Bar chart SELALU mulai dari y = 0 (tidak memotong sumbu) supaya tinggi
    bar sebanding dengan nilainya.
2.  Line chart untuk metrik berskala kecil: rentang y dimulai dari 0 (atau
    diberi anotasi delta) agar selisih kecil tidak terlihat dramatis.
3.  Metrik dengan skala/satuan berbeda TIDAK ditumpuk pada satu sumbu —
    gunakan subplot terpisah (small multiples) atau twin-axis berlabel jelas.
4.  Setiap titik/bar diberi label nilai; judul informatif; label sumbu
    bersatuan; grid halus; spine atas-kanan dihapus; palet & font konsisten.

Dipakai oleh: analisis_pengujian.py, analisis_summarization.py, evaluasi_qa.py.
"""

import matplotlib.pyplot as plt

# Palet warna konsisten lintas grafik (buta-warna friendly).
PALETTE = {
    "baseline": "#95a5a6",   # abu-abu : kondisi dasar / "tanpa"
    "primary":  "#2980b9",   # biru    : kondisi utama / "dengan"
    "accent":   "#27ae60",   # hijau   : penanda / peningkatan
    "warn":     "#e74c3c",   # merah   : redundancy / komponen terpisah
    "edge":     "#3498db",   # biru muda
    "extra":    "#e67e22",   # oranye
}


def apply_style() -> None:
    """Menerapkan rcParams konsisten untuk seluruh grafik."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.grid": True,
        "grid.linestyle": ":",
        "grid.alpha": 0.45,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })


def clean_axes(ax) -> None:
    """Menghapus spine atas & kanan agar plot lebih bersih."""
    ax.spines[["top", "right"]].set_visible(False)


def label_bars(ax, bars, fmt: str = "{:.3f}", pad_frac: float = 0.01) -> None:
    """Menambahkan label nilai di atas tiap bar.

    pad_frac: jarak label dari ujung bar sebagai fraksi tinggi sumbu.
    """
    ymin, ymax = ax.get_ylim()
    pad = (ymax - ymin) * pad_frac
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height + pad,
                fmt.format(height), ha="center", va="bottom", fontsize=9)


def headroom(values, frac: float = 0.18, floor_zero: bool = True) -> tuple:
    """Menghitung (ymin, ymax) dengan ruang kepala di atas nilai tertinggi.

    floor_zero=True memaksa ymin=0 (anti truncated-axis untuk bar chart).
    """
    vmax = max(values) if values else 1.0
    ymin = 0.0 if floor_zero else min(values)
    return ymin, vmax * (1 + frac) if vmax > 0 else 1.0
