"""Modul sna_builder.

Membangun graf Social Network Analysis (SNA) dari keyword dokumen
berbasis KO-OKURENSI (co-occurrence) — pendekatan klasik text mining.

Konsep:
- Node  = keyword penting dari dokumen (diekstrak via TF-IDF).
- Edge  = dua keyword MUNCUL BERSAMA dalam kalimat yang sama. Bobot edge
          memakai koefisien Jaccard (0-1) sebagai kekuatan asosiasi, dan
          edge hanya dibuat bila jumlah ko-okurensi >= min_cooccur.

Berbeda dari pendekatan kemiripan-embedding (yang hanya menghubungkan kata
bermakna mirip seperti tesaurus), ko-okurensi mencerminkan RELASI NYATA
pemakaian kata di dalam dokumen, sehingga graf membentuk klaster topik yang
bermakna dan lebih layak dianalisis (centrality, komunitas).

Kegunaan: query expansion (memperluas kueri dengan keyword yang sering
muncul bersama) + visualisasi peta konsep dokumen.
"""

import re
from collections import Counter
from itertools import combinations

import networkx as nx
import networkx.algorithms.community as nx_comm
import numpy as np
from pyvis.network import Network
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

from modules.embedder import ChunkEmbedder

# Palet warna untuk membedakan komunitas/klaster pada visualisasi.
_COMMUNITY_COLORS = [
    "#e74c3c", "#3498db", "#2ecc71", "#f1c40f", "#9b59b6",
    "#1abc9c", "#e67e22", "#fd79a8", "#00cec9", "#a29bfe",
]


class SNABuilder:
    """Pembangun graf keyword berbasis ko-okurensi (co-occurrence)."""

    def __init__(self, embedder: ChunkEmbedder, min_assoc: float = 0.15,
                 min_cooccur: int = 2):
        """Inisialisasi dengan embedder dan parameter penyaring edge.

        - min_assoc   : ambang kekuatan asosiasi (Jaccard, 0-1). Edge dibuat
                        hanya bila Jaccard >= nilai ini. Knob utama untuk
                        mengatur kepadatan graf.
        - min_cooccur : jumlah minimum ko-okurensi (hard floor) untuk membuang
                        pasangan yang hanya kebetulan muncul sekali bersama.
        """
        self.embedder = embedder
        self.min_assoc = min_assoc
        self.min_cooccur = min_cooccur
        self.graph = nx.Graph()
        # Embedding keyword di-cache; dipakai HANYA untuk menambatkan kueri
        # ke node terdekat saat query expansion (bukan untuk membuat edge).
        self.keyword_embeddings: dict[str, np.ndarray] = {}
        # Daftar stopword Bahasa Indonesia untuk filter TF-IDF.
        self._stopwords = StopWordRemoverFactory().get_stop_words()

    def extract_keywords(self, text: str, top_n: int = 50) -> list[str]:
        """Mengekstrak top-N keyword dari teks menggunakan TF-IDF.

        Teks dipecah menjadi kalimat sebagai "dokumen" agar nilai IDF
        bermakna (jika seluruh teks dianggap satu dokumen, IDF menjadi
        seragam dan TF-IDF kehilangan daya pembeda).
        """
        sentences = self._split_sentences(text)
        if not sentences:
            return []

        vectorizer = TfidfVectorizer(
            stop_words=self._stopwords,
            token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",
        )
        tfidf_matrix = vectorizer.fit_transform(sentences)

        scores = np.asarray(tfidf_matrix.sum(axis=0)).ravel()
        terms = vectorizer.get_feature_names_out()

        ranked = sorted(zip(terms, scores), key=lambda pair: pair[1], reverse=True)
        return [term for term, _ in ranked[:top_n]]

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """Memecah teks menjadi daftar kalimat (unit ko-okurensi)."""
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        return [s for s in sentences if s.strip()]

    def build_graph(self, keywords: list[str], text: str) -> nx.Graph:
        """Membangun graf ko-okurensi keyword dari teks.

        Untuk tiap kalimat, dicatat keyword apa saja yang muncul. Dua keyword
        yang muncul pada kalimat yang sama dihitung ko-okurensinya. Edge dibuat
        bila ko-okurensi >= min_cooccur, dengan bobot = koefisien Jaccard.
        """
        self.graph = nx.Graph()
        self.keyword_embeddings = {}

        # Tambahkan node + cache embedding (untuk penambatan kueri nanti).
        for keyword in keywords:
            self.graph.add_node(keyword)
            self.keyword_embeddings[keyword] = self.embedder.embed_query(keyword)

        keyword_set = set(keywords)
        sentences = self._split_sentences(text)

        # Hitung frekuensi kemunculan tiap keyword (df) dan ko-okurensi pasangan.
        doc_freq = Counter()
        pair_freq = Counter()
        for sentence in sentences:
            tokens = set(re.findall(r"[a-zA-Z]{3,}", sentence.lower()))
            present = sorted(keyword_set & tokens)
            for keyword in present:
                doc_freq[keyword] += 1
            for kw_a, kw_b in combinations(present, 2):
                pair_freq[(kw_a, kw_b)] += 1

        # Buat edge untuk pasangan yang lolos DUA syarat: ko-okurensi minimum
        # (buang kebetulan) DAN kekuatan asosiasi Jaccard minimum (kontrol
        # kepadatan agar graf tidak menjadi 'hairball').
        for (kw_a, kw_b), count in pair_freq.items():
            if count < self.min_cooccur:
                continue
            # Jaccard = |kalimat memuat keduanya| / |kalimat memuat salah satu|.
            union = doc_freq[kw_a] + doc_freq[kw_b] - count
            jaccard = count / union if union > 0 else 0.0
            if jaccard < self.min_assoc:
                continue
            self.graph.add_edge(kw_a, kw_b, weight=round(jaccard, 4), count=count)

        return self.graph

    def get_centrality_stats(self) -> dict:
        """Menghitung degree & betweenness centrality tiap node.

        Mengembalikan dict berformat:
        {keyword: {"degree": float, "betweenness": float}}.
        """
        degree = nx.degree_centrality(self.graph)
        betweenness = nx.betweenness_centrality(self.graph)

        stats = {}
        for node in self.graph.nodes():
            stats[node] = {
                "degree": degree.get(node, 0.0),
                "betweenness": betweenness.get(node, 0.0),
            }
        return stats

    def detect_communities(self) -> list[set]:
        """Mendeteksi komunitas/klaster topik via modularitas greedy.

        Mengembalikan list berisi set node per komunitas. Bila graf tidak
        punya edge, tiap node menjadi komunitasnya sendiri.
        """
        if self.graph.number_of_edges() == 0:
            return [{node} for node in self.graph.nodes()]
        return list(nx_comm.greedy_modularity_communities(self.graph))

    def expand_query(self, query: str, top_k: int = 3) -> str:
        """Memperluas kueri dengan keyword yang sering muncul bersama.

        Alur:
        1. Embed kueri lalu temukan node keyword paling mirip (penambatan).
        2. Ambil tetangga keyword tersebut di graf ko-okurensi (top_k,
           terurut kekuatan asosiasi/bobot Jaccard).
        3. Kembalikan: kueri asli + keyword hasil ekspansi.
        """
        if self.graph.number_of_nodes() == 0:
            return query

        query_vec = self.embedder.embed_query(query).reshape(1, -1)

        keywords = list(self.keyword_embeddings.keys())
        similarities = [
            float(cosine_similarity(query_vec, self.keyword_embeddings[kw].reshape(1, -1))[0][0])
            for kw in keywords
        ]
        best_keyword = keywords[int(np.argmax(similarities))]

        neighbors = sorted(
            self.graph.neighbors(best_keyword),
            key=lambda n: self.graph[best_keyword][n]["weight"],
            reverse=True,
        )[:top_k]

        expansion_terms = list(dict.fromkeys([best_keyword] + neighbors))
        return f"{query} {' '.join(expansion_terms)}"

    def visualize_graph(self, output_path: str = "sna_graph.html") -> str:
        """Merender graf menjadi HTML interaktif (pyvis).

        Ukuran node proporsional terhadap degree centrality; warna node
        menandai komunitas/klaster topik. Mengembalikan path file HTML.
        """
        net = Network(
            height="500px",
            width="100%",
            bgcolor="#222222",
            font_color="white",
        )

        centrality = nx.degree_centrality(self.graph)

        # Petakan tiap node ke warna komunitasnya.
        communities = self.detect_communities()
        node_color = {}
        for idx, community in enumerate(communities):
            color = _COMMUNITY_COLORS[idx % len(_COMMUNITY_COLORS)]
            for node in community:
                node_color[node] = color

        for node in self.graph.nodes():
            score = centrality.get(node, 0.0)
            net.add_node(
                node,
                label=node,
                size=10 + score * 50,
                color=node_color.get(node, "#3498db"),
                title=f"{node} (degree: {score:.3f})",
            )

        for source, target, data in self.graph.edges(data=True):
            net.add_edge(
                source, target,
                value=data.get("weight", 0.0),
                title=f"co-occur: {data.get('count', 0)}x (Jaccard {data.get('weight', 0):.2f})",
            )

        net.save_graph(output_path)
        return output_path
