"""Modul preprocessor.

Bertanggung jawab atas ekstraksi teks dari PDF dan pembersihan/normalisasi
teks Bahasa Indonesia sebelum diproses lebih lanjut, mencakup:
- ekstraksi teks PDF (PyMuPDF/fitz),
- pembersihan karakter & case folding,
- tokenisasi,
- penghapusan stopword Bahasa Indonesia (Sastrawi),
- stemming Bahasa Indonesia (Sastrawi).
"""

import re
import unicodedata

import fitz  # PyMuPDF
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# Inisialisasi objek Sastrawi sekali saja di level modul.
# Pembuatan stemmer cukup mahal, jadi di-cache sebagai singleton sederhana.
_stemmer = StemmerFactory().create_stemmer()

# Himpunan stopword Bahasa Indonesia (gunakan set agar lookup O(1)).
_stopwords = set(StopWordRemoverFactory().get_stop_words())


def extract_text_from_pdf(pdf_file) -> str:
    """Mengekstrak seluruh teks dari file PDF menggunakan PyMuPDF.

    Parameter `pdf_file` dapat berupa path string maupun file-like object
    (mis. hasil st.file_uploader). Semua halaman digabung menjadi satu
    string dan whitespace berlebih dirapikan.
    """
    # Tentukan cara membuka dokumen berdasarkan tipe input.
    if isinstance(pdf_file, str):
        # Input berupa path file di disk.
        document = fitz.open(pdf_file)
    else:
        # Input berupa file-like object (mis. UploadedFile dari Streamlit).
        # Baca bytes-nya lalu buka sebagai stream PDF.
        file_bytes = pdf_file.read()
        document = fitz.open(stream=file_bytes, filetype="pdf")

    # Kumpulkan teks dari setiap halaman.
    pages = []
    for page in document:
        pages.append(page.get_text())
    document.close()

    # Gabungkan seluruh halaman menjadi satu string.
    full_text = "\n".join(pages)

    # Normalisasi Unicode di AWAL: ligatur & bentuk kompatibilitas dirapikan
    # (mis. "ﬁ" -> "fi", "ﬀ" -> "ff", spasi non-breaking -> spasi biasa).
    full_text = unicodedata.normalize("NFKC", full_text)

    # Rapikan whitespace berlebih (spasi, tab, newline beruntun) menjadi
    # satu spasi tunggal.
    full_text = re.sub(r"\s+", " ", full_text).strip()

    return full_text


def remove_references(text: str) -> str:
    """Memotong bagian daftar pustaka/referensi dari teks.

    Daftar pustaka pada skripsi sangat panjang dan tidak berguna untuk QA;
    bila tidak dibuang, ia mencemari korpus chunk dan keyword SNA sehingga
    retrieval sering salah menarik entri sitasi alih-alih isi pembahasan.

    Strategi: cari heading daftar pustaka (case-insensitive) yang muncul di
    PARUH AKHIR dokumen, lalu potong teks mulai dari situ. Bila tidak ada
    heading yang ditemukan, teks dikembalikan apa adanya (aman).
    """
    lower_text = text.lower()
    half = len(text) * 0.5
    positions = []

    # Cari kemunculan TERAKHIR (rfind) tiap heading. Ini penting: heading juga
    # muncul sebagai entri di Daftar Isi pada awal dokumen, sedangkan bagian
    # yang sesungguhnya ada di akhir. Memotong di kemunculan pertama (entri
    # Daftar Isi) akan keliru membuang hampir seluruh isi dokumen.
    for heading in ("daftar pustaka", "daftar referensi", "daftar rujukan",
                    "daftar acuan", "references", "bibliography"):
        idx = lower_text.rfind(heading)
        # Hanya potong bila heading berada di paruh akhir dokumen (pengaman
        # tambahan agar entri Daftar Isi di awal tidak ikut terpotong).
        if idx != -1 and idx > half:
            positions.append(idx)

    if not positions:
        return text

    return text[:min(positions)].strip()


def clean_text(text: str) -> str:
    """Membersihkan teks dari karakter non-alfanumerik dan meng-lowercase-kan.

    Karakter yang dipertahankan: huruf, angka, spasi, serta tanda baca
    titik (.), koma (,), dan tanda tanya (?).
    """
    # Hapus semua karakter selain alfanumerik, spasi, dan . , ?
    cleaned = re.sub(r"[^a-zA-Z0-9\s.,?]", " ", text)

    # Rapikan kembali spasi berlebih akibat penghapusan karakter.
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    # Ubah menjadi huruf kecil.
    return cleaned.lower()


def tokenize(text: str) -> list[str]:
    """Memecah teks menjadi token per kata menggunakan split sederhana."""
    # Split berdasarkan whitespace; buang token kosong.
    return text.split()


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Menghapus stopword Bahasa Indonesia dari daftar token (Sastrawi)."""
    return [token for token in tokens if token not in _stopwords]


def stem_tokens(tokens: list[str]) -> list[str]:
    """Melakukan stemming Bahasa Indonesia pada tiap token (Sastrawi)."""
    return [_stemmer.stem(token) for token in tokens]


if __name__ == "__main__":
    # Contoh penggunaan sederhana (tanpa PDF) untuk menguji pipeline teks.
    sample_text = (
        "Penelitian ini bertujuan untuk menganalisis metode "
        "pembelajaran! Metode tersebut sangat efektif (terbukti) "
        "dalam meningkatkan pemahaman mahasiswa."
    )

    print("Teks asli:")
    print(sample_text)

    cleaned = clean_text(sample_text)
    print("\nSetelah clean_text:")
    print(cleaned)

    tokens = tokenize(cleaned)
    print("\nSetelah tokenize:")
    print(tokens)

    no_stop = remove_stopwords(tokens)
    print("\nSetelah remove_stopwords:")
    print(no_stop)

    stemmed = stem_tokens(no_stop)
    print("\nSetelah stem_tokens:")
    print(stemmed)
