"""tutor_chromadb.py.

SKRIP TUTORIAL ChromaDB untuk project "Penguji Skripsi AI".

Tujuan: memahami cara kerja vector store persisten.
Cara pakai: JALANKAN DUA KALI.
    python tutor_chromadb.py     # run ke-1: menghitung & menyimpan embedding
    python tutor_chromadb.py     # run ke-2: LANGSUNG memuat dari disk (tanpa hitung ulang)

Pada run ke-2 kamu akan lihat pesan "Index sudah ada di disk" — inilah inti
manfaat ChromaDB: embedding tidak dihitung ulang.

Catatan: hapus folder 'chroma_db' bila ingin mengulang dari nol.
"""

from modules import chunker
from modules.embedder import ChunkEmbedder
from modules.vector_store import ChromaVectorStore

# Teks sample (3 paragraf metodologi penelitian).
SAMPLE_TEXT = (
    "Penelitian ini menggunakan pendekatan kuantitatif untuk menganalisis "
    "pengaruh metode pembelajaran daring terhadap hasil belajar mahasiswa. "
    "Metode tersebut dipilih karena mampu mengukur variabel secara objektif. "
    "Populasi penelitian adalah seluruh mahasiswa tingkat akhir. "
    "Teknik pengumpulan data dilakukan melalui kuesioner dan wawancara "
    "terstruktur. Instrumen telah diuji validitas dan reliabilitasnya. "
    "Analisis data menggunakan regresi linier berganda. Hasil menunjukkan "
    "metode pembelajaran daring berpengaruh signifikan terhadap hasil belajar."
)


def main() -> None:
    """Mendemonstrasikan alur simpan & muat ChromaDB."""
    print("=" * 60)
    print("TUTORIAL CHROMADB — VECTOR STORE PERSISTEN")
    print("=" * 60)

    # 1) Buka/buat database di folder 'chroma_db'.
    store = ChromaVectorStore(persist_dir="chroma_db", collection_name="skripsi_chunks")

    # 2) Cek apakah index sudah pernah dibuat sebelumnya.
    if store.is_populated():
        # --- SKENARIO: data sudah ada (run ke-2 dan seterusnya) ---
        print(f"\n[LOAD] Index sudah ada di disk! Berisi {store.count()} chunk.")
        print("        -> Embedding TIDAK dihitung ulang (hemat waktu & biaya).")
    else:
        # --- SKENARIO: pertama kali, perlu hitung embedding ---
        print("\n[BUILD] Index belum ada. Menghitung embedding pertama kali...")

        # Pecah teks menjadi chunk + contextual chunking.
        raw_chunks = chunker.split_into_chunks(SAMPLE_TEXT, chunk_size=20, overlap=5)
        doc_context = chunker.generate_document_context(SAMPLE_TEXT, title="Metodologi")
        contextual = chunker.apply_contextual_chunking(raw_chunks, doc_context)

        # Embed (bagian yang mahal — inilah yang ingin kita cache).
        embedder = ChunkEmbedder()
        embedded = embedder.embed_chunks(contextual)

        # Simpan ke ChromaDB (persisten ke disk).
        store.add_chunks(embedded)
        print(f"        -> {store.count()} chunk berhasil disimpan ke folder 'chroma_db/'.")

    # 3) Lakukan pencarian (selalu butuh embedder untuk meng-embed kueri).
    print("\n[QUERY] Mencari chunk relevan untuk sebuah pertanyaan...")
    embedder = ChunkEmbedder()
    query = "apa metode penelitian yang digunakan?"
    query_vec = embedder.embed_query(query)

    results = store.query(query_vec, top_k=3)
    print(f"        Query: {query}\n")
    for rank, item in enumerate(results, start=1):
        print(f"  #{rank} (index={item['index']}, score={item['score']:.4f})")
        print("     ", item["original"][:100], "...")

    print("\n" + "=" * 60)
    print("Selesai. Jalankan sekali lagi untuk melihat mode LOAD dari disk.")
    print("=" * 60)


if __name__ == "__main__":
    main()
