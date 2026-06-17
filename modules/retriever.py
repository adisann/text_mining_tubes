"""Modul retriever.

Melakukan retrieval chunk relevan dengan dukungan query expansion (SNA).

Alur retrieval:
1. Perluas kueri pengguna melalui graf SNA.
2. Embed kueri yang telah diperluas.
3. Cari chunk paling mirip — lewat ChromaDB (jika tersedia) atau hitung
   cosine similarity di memori (fallback).
4. Ambil top-k chunk dengan skor tertinggi.
"""

import numpy as np

from modules.embedder import ChunkEmbedder
from modules.sna_builder import SNABuilder
from modules.vector_store import ChromaVectorStore


class DocumentRetriever:
    """Pencari chunk relevan berbasis embedding + ekspansi kueri SNA."""

    def __init__(
        self,
        embedder: ChunkEmbedder,
        sna_builder: SNABuilder,
        vector_store: ChromaVectorStore | None = None,
    ):
        """Inisialisasi dengan embedder, pembangun graf SNA, dan vector store.

        Bila `vector_store` diberikan, pencarian similarity dilakukan oleh
        ChromaDB (persisten). Bila None, fallback ke pencarian di memori.
        """
        self.embedder = embedder
        self.sna_builder = sna_builder
        self.vector_store = vector_store

    def retrieve(self, query: str, chunks: list[dict] | None = None, top_k: int = 3) -> list[dict]:
        """Mengambil top-k chunk paling relevan terhadap kueri.

        Mengembalikan list dict berisi key 'original', 'score', dan 'index'.
        Parameter `chunks` hanya dipakai pada mode fallback (tanpa ChromaDB).
        """
        # a. Perluas kueri melalui graf SNA.
        expanded_query = self.sna_builder.expand_query(query)

        # b. Embed kueri yang sudah diperluas.
        query_vec = self.embedder.embed_query(expanded_query)

        # c. Jika ChromaDB tersedia, biarkan ia yang melakukan pencarian.
        if self.vector_store is not None:
            return self.vector_store.query(query_vec, top_k=top_k)

        # c-fallback. Hitung cosine similarity manual di memori.
        chunk_vecs = np.array([chunk["embedding"] for chunk in chunks])
        scores = self.embedder.compute_similarity(query_vec, chunk_vecs)

        # d. Ambil indeks top-k skor tertinggi (urut menurun).
        top_indices = np.argsort(scores)[::-1][:top_k]

        # e. Susun hasil.
        results = []
        for idx in top_indices:
            chunk = chunks[int(idx)]
            results.append({
                "original": chunk["original"],
                "score": float(scores[idx]),
                "index": chunk["index"],
            })
        return results
