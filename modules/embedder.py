"""Modul embedder.

Membungkus model sentence-transformers
(paraphrase-multilingual-MiniLM-L12-v2) ke dalam class ChunkEmbedder untuk:
- membangkitkan embedding dari chunk (memakai field 'enhanced'),
- membangkitkan embedding dari kueri pengguna,
- menghitung cosine similarity antar vektor.
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class ChunkEmbedder:
    """Pembungkus model embedding multilingual untuk chunk dan kueri."""

    def __init__(self, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        """Memuat model SentenceTransformer dan menyimpannya di self.model."""
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def embed_chunks(self, contextual_chunks: list[dict]) -> list[dict]:
        """Membangkitkan embedding untuk setiap chunk.

        Yang di-encode adalah field 'original' (teks chunk apa adanya).

        Catatan empiris: semula sistem meng-encode field 'enhanced' (chunk +
        konteks dokumen global). Namun pengujian pada dokumen nyata menunjukkan
        konteks global yang sama di setiap chunk justru MENYERAGAMKAN embedding
        dan menurunkan kualitas retrieval (skor top turun ~0.79 -> ~0.57).
        Karena itu retrieval kini memakai 'original'. Field 'enhanced' tetap
        tersedia untuk keperluan analisis/perbandingan.
        """
        # Encode teks original seluruh chunk sekaligus (batch lebih cepat).
        original_texts = [chunk["original"] for chunk in contextual_chunks]
        embeddings = self.model.encode(original_texts, show_progress_bar=False)

        # Tempelkan vektor embedding ke masing-masing chunk.
        for chunk, vector in zip(contextual_chunks, embeddings):
            chunk["embedding"] = vector

        return contextual_chunks

    def embed_query(self, query: str) -> np.ndarray:
        """Mengubah satu kueri menjadi vektor embedding numpy."""
        return self.model.encode(query)

    def compute_similarity(self, query_vec: np.ndarray, chunk_vecs: np.ndarray) -> np.ndarray:
        """Menghitung cosine similarity kueri terhadap banyak vektor chunk.

        Mengembalikan array 1 dimensi berisi skor similarity untuk tiap chunk.
        """
        # Pastikan kueri berbentuk 2D (1, dim) agar kompatibel dengan sklearn.
        query_vec = np.asarray(query_vec).reshape(1, -1)
        chunk_vecs = np.asarray(chunk_vecs)

        # cosine_similarity mengembalikan matriks (1, n); ambil baris pertama.
        return cosine_similarity(query_vec, chunk_vecs)[0]


if __name__ == "__main__":
    # Contoh penggunaan singkat.
    embedder = ChunkEmbedder()

    demo_chunks = [
        {"original": "Metode tersebut dipilih.", "enhanced": "[KONTEKS] Metode tersebut dipilih.", "index": 0},
        {"original": "Hasil pengujian akurat.", "enhanced": "[KONTEKS] Hasil pengujian akurat.", "index": 1},
    ]
    embedded = embedder.embed_chunks(demo_chunks)
    print("Shape embedding chunk-0:", embedded[0]["embedding"].shape)

    q_vec = embedder.embed_query("metode penelitian")
    chunk_matrix = np.array([c["embedding"] for c in embedded])
    print("Skor similarity:", embedder.compute_similarity(q_vec, chunk_matrix))
