"""Modul chunker.

Mengimplementasikan Contextual Chunking untuk dokumen skripsi.

Konsep:
Contextual Chunking = chunk biasa (sliding window) yang setiap potongannya
diberi awalan (prepend) konteks global dokumen SEBELUM proses embedding.

Tujuan:
Menyelesaikan anaphoric reference problem, yaitu hilangnya makna kata ganti
seperti "ini", "tersebut", atau "metode itu" ketika sebuah chunk dipisahkan
dari konteks dokumen aslinya. Dengan menyisipkan ringkasan/konteks dokumen,
embedding tiap chunk menjadi lebih kaya makna dan lebih akurat saat retrieval.
"""

import re


def split_into_chunks(text: str, chunk_size: int = 200, overlap: int = 50) -> list[str]:
    """Memecah teks menjadi chunk dengan sliding window berbasis jumlah kata.

    - chunk_size : jumlah kata maksimal per chunk.
    - overlap    : jumlah kata yang tumpang tindih antar chunk berurutan,
                   berguna untuk menjaga kontinuitas konteks.
    """
    # Validasi sederhana agar window selalu bergerak maju.
    if overlap >= chunk_size:
        raise ValueError("overlap harus lebih kecil daripada chunk_size.")

    # Pecah teks menjadi daftar kata.
    words = text.split()

    # Jika teks kosong, kembalikan list kosong.
    if not words:
        return []

    chunks = []
    # Langkah pergeseran window: maju (chunk_size - overlap) kata setiap iterasi.
    step = chunk_size - overlap

    for start in range(0, len(words), step):
        # Ambil potongan kata sepanjang chunk_size.
        window = words[start:start + chunk_size]
        chunks.append(" ".join(window))

        # Jika window sudah mencapai akhir teks, hentikan agar tidak
        # menghasilkan chunk ekor yang redundan.
        if start + chunk_size >= len(words):
            break

    return chunks


def generate_document_context(text: str, title: str = "") -> str:
    """Membuat konteks global dokumen dari 3 kalimat pertama.

    Konteks ini dipakai sebagai ringkasan dokumen yang akan disisipkan
    ke setiap chunk. Format keluaran: "[KONTEKS DOKUMEN: {ringkasan}]".
    """
    # Pisahkan teks menjadi kalimat berdasarkan tanda akhir kalimat (. ! ?).
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())

    # Buang kalimat kosong, lalu ambil maksimal 3 kalimat pertama.
    sentences = [s.strip() for s in sentences if s.strip()]
    first_three = sentences[:3]
    summary = " ".join(first_three)

    # Sertakan judul di depan ringkasan bila tersedia.
    if title:
        summary = f"{title}. {summary}"

    return f"[KONTEKS DOKUMEN: {summary}]"


def apply_contextual_chunking(chunks: list[str], doc_context: str) -> list[dict]:
    """Menyisipkan konteks dokumen ke setiap chunk.

    Mengembalikan daftar dict dengan struktur:
    - 'original' : teks chunk asli (untuk ditampilkan ke pengguna).
    - 'enhanced' : doc_context + " " + chunk asli (untuk diembedding).
    - 'index'    : nomor urut chunk (mulai dari 0).
    """
    enriched_chunks = []

    for index, chunk in enumerate(chunks):
        enriched_chunks.append({
            "original": chunk,
            "enhanced": f"{doc_context} {chunk}",
            "index": index,
        })

    return enriched_chunks


if __name__ == "__main__":
    # Contoh penggunaan: simulasikan pipeline contextual chunking.
    sample_text = (
        "Penelitian ini membahas sistem rekomendasi berbasis machine learning. "
        "Sistem tersebut dirancang untuk membantu mahasiswa memilih mata kuliah. "
        "Metode yang digunakan adalah collaborative filtering. "
        "Pendekatan ini terbukti mampu meningkatkan akurasi rekomendasi "
        "dibandingkan metode konvensional. Hasil pengujian menunjukkan "
        "peningkatan akurasi sebesar sepuluh persen pada dataset uji."
    )

    # 1) Pecah teks menjadi chunk kecil (gunakan ukuran kecil untuk demo).
    raw_chunks = split_into_chunks(sample_text, chunk_size=15, overlap=5)
    print(f"Jumlah chunk: {len(raw_chunks)}\n")

    # 2) Bangun konteks global dokumen.
    context = generate_document_context(sample_text, title="Sistem Rekomendasi MK")
    print("Konteks dokumen:")
    print(context, "\n")

    # 3) Terapkan contextual chunking.
    contextual = apply_contextual_chunking(raw_chunks, context)
    for item in contextual:
        print(f"--- Chunk #{item['index']} ---")
        print("Original:", item["original"])
        print("Enhanced:", item["enhanced"])
        print()
