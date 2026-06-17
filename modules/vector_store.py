"""Modul vector_store.

Pembungkus (wrapper) ChromaDB untuk menyimpan embedding chunk secara
PERSISTEN ke disk. Dengan ini, embedding tidak perlu dihitung ulang
setiap kali aplikasi dibuka — cukup dimuat kembali dari folder database.

Konsep penting:
- Kita memakai embedding BUATAN SENDIRI (dari ChunkEmbedder / model
  multilingual MiniLM), bukan embedding bawaan ChromaDB. Jadi vektor
  di-passing langsung agar konsisten dengan SNA dan retrieval.
- Jarak (distance) dihitung dengan metrik "cosine". ChromaDB
  mengembalikan distance, sehingga similarity = 1 - distance.
"""

import chromadb
import numpy as np


class ChromaVectorStore:
    """Penyimpan vektor chunk berbasis ChromaDB (persisten di disk)."""

    def __init__(self, persist_dir: str = "chroma_db", collection_name: str = "skripsi_chunks"):
        """Membuka/membuat database ChromaDB di folder `persist_dir`.

        - persist_dir     : folder tempat data disimpan di disk.
        - collection_name  : nama koleksi (mirip "tabel" pada database).
        """
        # PersistentClient menyimpan data ke disk (bukan hanya di memori).
        self.client = chromadb.PersistentClient(path=persist_dir)

        # get_or_create_collection: buka koleksi jika sudah ada, atau buat baru.
        # metadata hnsw:space="cosine" -> gunakan cosine similarity.
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self.collection_name = collection_name

    def is_populated(self) -> bool:
        """Mengembalikan True bila koleksi sudah berisi data (≥ 1 chunk)."""
        return self.collection.count() > 0

    def count(self) -> int:
        """Mengembalikan jumlah chunk yang tersimpan di koleksi."""
        return self.collection.count()

    def add_chunks(self, chunks: list[dict]) -> None:
        """Menyimpan daftar chunk (beserta embedding) ke ChromaDB.

        Setiap chunk wajib punya key: 'index', 'embedding', 'original'.
        Memakai upsert agar aman dijalankan ulang (id yang sama ditimpa,
        bukan menimbulkan error duplikat).
        """
        # ChromaDB mewajibkan id berupa string yang unik.
        ids = [str(chunk["index"]) for chunk in chunks]

        # Embedding harus berupa list Python (bukan numpy array).
        embeddings = [np.asarray(chunk["embedding"]).tolist() for chunk in chunks]

        # 'documents' = teks yang disimpan (di sini: teks asli untuk ditampilkan).
        documents = [chunk["original"] for chunk in chunks]

        # 'metadatas' = data tambahan; simpan nomor index asli chunk.
        metadatas = [{"index": int(chunk["index"])} for chunk in chunks]

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def query(self, query_vec: np.ndarray, top_k: int = 3) -> list[dict]:
        """Mencari top-k chunk paling mirip dengan vektor kueri.

        Mengembalikan list dict berisi key 'original', 'score', 'index'
        (format yang SAMA dengan DocumentRetriever lama, agar drop-in).
        """
        result = self.collection.query(
            query_embeddings=[np.asarray(query_vec).tolist()],
            n_results=top_k,
        )

        # Hasil ChromaDB dibungkus per-kueri, jadi ambil indeks [0].
        documents = result["documents"][0]
        metadatas = result["metadatas"][0]
        distances = result["distances"][0]

        results = []
        for document, metadata, distance in zip(documents, metadatas, distances):
            results.append({
                "original": document,
                # Untuk metrik cosine: similarity = 1 - distance.
                "score": 1.0 - float(distance),
                "index": metadata["index"],
            })
        return results

    def reset(self) -> None:
        """Mengosongkan koleksi (hapus semua chunk lalu buat ulang kosong)."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
