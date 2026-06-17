"""Modul cluster_summarizer.

Text Summarization dengan bantuan KLUSTERISASI TEKS (Topik 7).

Pendekatan ini mengadaptasi (membalik arah) gagasan Amoli & Sojoodi (2015),
"Scientific Documents Clustering Based on Text Summarization": di sini
KLUSTERISASI dipakai sebagai ALAT BANTU untuk text summarization, bukan
sebaliknya. Tujuan akhirnya adalah RINGKASAN ekstraktif yang mencakup seluruh
sub-topik dokumen dan minim redundansi.

Alur (single-document, dinamis per dokumen):
1. Pecah dokumen menjadi kalimat (sentence splitter Bahasa Indonesia).
2. Embed SETIAP KALIMAT dengan SBERT (kalimat mentah/natural, TANPA stopword
   removal — penghapusan stopword justru menurunkan kualitas embedding SBERT).
3. Klusterisasi kalimat dengan K-Means (k = jumlah sub-topik = panjang ringkasan).
4. Dari tiap klaster, pilih 1 kalimat REPRESENTATIF = terdekat ke centroid.
5. Urutkan kalimat terpilih sesuai POSISI ASLI di dokumen → ringkasan final.

Metrik kualitas yang dihitung:
- silhouette         : sklearn.metrics.silhouette_score pada embedding + label.
- compression_ratio  : jumlah kata ringkasan / jumlah kata dokumen.
- redundancy         : rata-rata cosine similarity ANTAR kalimat terpilih
                       (makin RENDAH makin baik — bukti clustering menekan
                       pengulangan).

REPRODUCIBILITY: seluruh K-Means memakai `random_state=42` dan `n_init=10`
secara eksplisit sehingga hasil deterministik untuk dokumen yang sama.
"""

import re
import unicodedata

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

# Seed deterministik default untuk seluruh modul.
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Konstanta lapisan filter kalimat (mudah di-tuning, deterministik).
# ---------------------------------------------------------------------------
# Jumlah kata minimal agar sebuah baris dianggap kalimat utuh.
FILTER_MIN_WORDS = 6
# Ambang rasio digit: bila > nilai ini, baris dianggap nomor halaman/tabel.
FILTER_MAX_DIGIT_RATIO = 0.30
# Jumlah minimal kata alfabetik (>= 3 huruf) agar dianggap kalimat.
FILTER_MIN_ALPHA_WORDS = 4
# Ambang cosine similarity untuk membuang near-duplicate (mis. abstrak ID/EN).
DEDUP_THRESHOLD = 0.95
# Fraksi awal dokumen tempat penanda awal konten dicari (front matter).
FRONT_MATTER_SEARCH_FRAC = 0.40
# Rasio maksimal token satu-huruf; di atas ini kalimat dianggap artefak
# teks ter-spasi per huruf ("D e n g a n b a n y a k ...").
SPACED_CHAR_RATIO_MAX = 0.40
# Rasio maksimal karakter non-alfabetik (di luar spasi). Di atas ini baris
# dianggap rumus/tabel/heading-gabungan, bukan kalimat prosa.
NON_ALPHA_RATIO_MAX = 0.40
# Ambang rasio penanda Inggris untuk heuristik filter bahasa (fallback).
EN_RATIO_MIN = 0.15

# Karakter bullet & simbol rumus yang menandai baris non-kalimat.
_BULLET_CHARS = "•·▪◦‣●○∙"
_FORMULA_CHARS = "=×∑∫∏√≈≤≥≠±"

# Penanda AWAL KONTEN: trimming front matter dimulai dari kemunculan pertama
# salah satu pola ini (case-insensitive) di bagian awal dokumen.
_CONTENT_START_MARKERS = (
    r"\babstrak\b",
    r"\bbab\s+i\b",
    r"\bpendahuluan\b",
)

# Frasa khas FRONT MATTER / daftar isi / kata pengantar yang harus dibuang
# walau muncul di tengah (mis. Kata Pengantar berada setelah Abstrak).
_FRONTMATTER_PHRASES = (
    r"\bkata pengantar\b",
    r"\blembar pengesahan\b",
    r"\bhalaman pernyataan\b",
    r"\bdaftar isi\b",
    r"\bdaftar gambar\b",
    r"\bdaftar tabel\b",
    r"\bdaftar lampiran\b",
    r"\bucapan terima kasih\b",
    r"\bpuji syukur\b",
    r"\bpuji dan syukur\b",
    r"\bsegala puji\b",
    r"\bterima kasih kepada\b",
)

# Penanda kata umum Bahasa Inggris untuk heuristik filter bahasa (fallback
# bila langdetect tak tersedia). Berisi stopword & kata fungsi Inggris yang
# nyaris tak pernah muncul di kalimat Bahasa Indonesia.
_EN_MARKERS = frozenset({
    "the", "of", "and", "to", "in", "is", "this", "that", "for", "with",
    "are", "was", "were", "based", "using", "used", "method", "methods",
    "results", "result", "paper", "study", "propose", "proposed", "detection",
    "model", "models", "which", "we", "our", "an", "on", "by", "as", "from",
    "these", "those", "their", "have", "has", "had", "been", "but", "not",
    "isn", "aren", "doesn", "don", "can", "will", "would", "should", "could",
    "such", "each", "when", "where", "how", "what", "why", "about", "into",
    "between", "than", "then", "they", "them", "its", "it", "be", "or",
    "question", "answer", "entity", "sequence", "also", "however", "because",
})

# langdetect bersifat opsional. Bila ada, seed-nya dikunci agar deterministik.
try:
    from langdetect import detect as _lang_detect, DetectorFactory as _DetFactory
    _DetFactory.seed = 0
    _HAS_LANGDETECT = True
except ImportError:  # pragma: no cover - tergantung lingkungan
    _HAS_LANGDETECT = False

# Cache stopword Bahasa Indonesia (di-load lazy agar import modul tetap ringan).
_ID_STOPWORDS_CACHE = None


def _id_stopwords() -> set:
    """Mengembalikan himpunan stopword Bahasa Indonesia (lazy load Sastrawi)."""
    global _ID_STOPWORDS_CACHE
    if _ID_STOPWORDS_CACHE is None:
        from modules.preprocessor import _stopwords
        _ID_STOPWORDS_CACHE = _stopwords
    return _ID_STOPWORDS_CACHE

# Singkatan Bahasa Indonesia & gelar yang TIDAK boleh dianggap akhir kalimat.
# Disimpan tanpa titik; pencocokan dilakukan case-insensitive saat melindungi
# titik internalnya (lihat _protect_dots).
_ABBREVIATIONS = (
    "dll", "dsb", "dst", "tsb", "yg", "tdk", "sbb", "hlm", "no", "vol",
    "yth", "an", "ub", "up", "kk", "sdr", "spt", "krn", "pd",
    # gelar akademik / sapaan
    "dr", "prof", "ir", "drs", "dra", "hj", "kom", "mt", "st", "se",
    "si", "sos", "kes", "ak", "ph", "msc", "med",
)


def _protect_dots(text: str) -> str:
    """Mengganti titik yang BUKAN akhir kalimat dengan placeholder sementara.

    Melindungi: angka desimal (mis. "3.14"), inisial satu huruf (mis. "S."
    pada "S.Kom."), dan singkatan umum ("dll.", "dsb.", "Dr.", "S.Kom.").
    Placeholder akan dikembalikan menjadi titik setelah pemecahan kalimat.
    """
    # Satukan tanda hubung patah-baris hasil ekstraksi PDF ("me- trik" -> "metrik").
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text)

    # Angka desimal: titik di antara dua digit (3.14, 0.05).
    text = re.sub(r"(\d)\.(\d)", r"\1<PRD>\2", text)

    # Inisial satu huruf diikuti titik (S., M., A.) — termasuk komponen gelar
    # seperti "S.Kom." -> "S<PRD>Kom.".
    text = re.sub(r"\b([A-Za-z])\.", r"\1<PRD>", text)

    # Singkatan/gelar berbasis daftar (case-insensitive).
    for abbr in _ABBREVIATIONS:
        text = re.sub(
            rf"\b({re.escape(abbr)})\.",
            lambda m: m.group(1) + "<PRD>",
            text,
            flags=re.IGNORECASE,
        )
    return text


def split_into_sentences(text: str, min_words: int = 5) -> list[str]:
    """Memecah teks menjadi daftar kalimat (sentence splitter Bahasa Indonesia).

    Menangani singkatan umum ("dll.", "dsb."), gelar ("Dr.", "S.Kom."), dan
    angka desimal sehingga tidak memotong kalimat pada titik-titik tersebut.
    Kalimat yang lebih pendek dari `min_words` kata dibuang (membersihkan
    artefak seperti nomor bab, judul, atau dot-leader daftar isi).

    Args:
        text: teks dokumen mentah.
        min_words: ambang minimal jumlah kata agar sebuah kalimat dipertahankan.

    Returns:
        Daftar kalimat terurut sesuai kemunculannya di dokumen.
    """
    if not text or not text.strip():
        return []

    # Normalisasi Unicode (idempoten): ligatur "ﬁ"->"fi" dll. dirapikan walau
    # teks tidak datang dari extract_text_from_pdf (mis. dipakai di pengujian).
    text = unicodedata.normalize("NFKC", text)

    protected = _protect_dots(text)

    # Pecah pada batas kalimat: setelah . ! ? yang diikuti spasi.
    raw_parts = re.split(r"(?<=[.!?])\s+", protected.strip())

    sentences = []
    for part in raw_parts:
        # Kembalikan placeholder titik yang tadi dilindungi.
        sentence = part.replace("<PRD>", ".").strip()
        if len(sentence.split()) >= min_words:
            sentences.append(sentence)
    return sentences


# ---------------------------------------------------------------------------
# Lapisan filter kalimat (pembersihan noise SEBELUM embedding)
# ---------------------------------------------------------------------------
def _trim_front_matter(sentences: list[str]) -> list[str]:
    """Membuang front matter: mulai konten dari penanda awal yang pertama.

    Mencari kemunculan PERTAMA "abstrak"/"bab i"/"pendahuluan" pada bagian awal
    dokumen (FRONT_MATTER_SEARCH_FRAC). Semua kalimat sebelumnya (sampul,
    pengesahan, dst.) dibuang. Bila tak ada penanda, daftar dikembalikan apa
    adanya (aman — tidak over-trim).
    """
    if not sentences:
        return sentences
    search_upto = max(1, int(len(sentences) * FRONT_MATTER_SEARCH_FRAC))
    for i in range(min(search_upto, len(sentences))):
        low = sentences[i].lower()
        if any(re.search(pat, low) for pat in _CONTENT_START_MARKERS):
            return sentences[i:]
    return sentences


def _heuristic_english(sentence: str) -> bool:
    """Heuristik ringan: True bila kalimat tampak Bahasa Inggris.

    Memakai rasio kata penanda Inggris vs rasio stopword Indonesia. Konservatif
    (butuh sinyal Inggris kuat DAN dominan atas sinyal Indonesia) agar tidak
    salah membuang kalimat Indonesia teknis. Token satu huruf diabaikan karena
    "a"/"i" tumpang-tindih antara stopword ID dan kata Inggris.
    """
    tokens = [t for t in re.findall(r"[a-z]+", sentence.lower()) if len(t) >= 2]
    if len(tokens) < 5:  # terlalu pendek untuk dinilai — pertahankan.
        return False
    ids = _id_stopwords()
    id_ratio = sum(t in ids for t in tokens) / len(tokens)
    en_ratio = sum(t in _EN_MARKERS for t in tokens) / len(tokens)
    # Inggris bila penanda EN cukup banyak DAN jelas mengungguli stopword ID.
    return en_ratio >= EN_RATIO_MIN and en_ratio > 2 * id_ratio


def _spaced_char_ratio(sentence: str) -> float:
    """Rasio token satu-huruf terhadap total token (deteksi teks ter-spasi)."""
    tokens = sentence.split()
    if not tokens:
        return 0.0
    single = sum(1 for t in tokens if len(t) == 1 and t.isalpha())
    return single / len(tokens)


def _non_alpha_ratio(sentence: str) -> float:
    """Rasio karakter non-alfabetik di antara karakter non-spasi."""
    non_space = [c for c in sentence if not c.isspace()]
    if not non_space:
        return 0.0
    non_alpha = sum(1 for c in non_space if not c.isalpha())
    return non_alpha / len(non_space)


def _is_spaced_artifact(sentence: str) -> bool:
    """True bila kalimat adalah artefak teks ter-spasi ("D e n g a n ...")."""
    # Pola run karakter tunggal berpisah spasi, mis. "D e n g a n b a n".
    if re.search(r"(?:\b\w\s){4,}", sentence) and \
            _spaced_char_ratio(sentence) > SPACED_CHAR_RATIO_MAX:
        return True
    return False


def _is_reference(sentence: str) -> bool:
    """True bila kalimat tampak entri daftar pustaka / daftar nama penulis.

    Sinyal: banyak inisial bertitik (mis. "M., M. Eckert, D. Evans"), pola
    "Surname, X." di awal, atau gabungan nama dengan "&" tanpa kata fungsi ID.
    """
    # >= 2 inisial bertitik → daftar penulis.
    initials = re.findall(r"\b[A-Z]\.", sentence)
    if len(initials) >= 2:
        return True

    # Pola entri pustaka "Surname, X." di awal kalimat.
    if re.match(r"^[A-Z][a-zA-Z]+,\s+[A-Z]\.", sentence):
        return True

    # Nama dirangkai "&" (mis. "Daniel Jurafsky & James H. Martin.") dengan
    # inisial dan nyaris tanpa kata fungsi Bahasa Indonesia.
    if " & " in sentence and initials:
        tokens = [t for t in re.findall(r"[a-z]+", sentence.lower()) if len(t) >= 2]
        ids = _id_stopwords()
        if tokens and sum(t in ids for t in tokens) / len(tokens) < 0.10:
            return True

    return False


def _is_formula_or_bullet(sentence: str) -> bool:
    """True bila baris adalah rumus/bullet/heading-gabungan, bukan kalimat."""
    # Mengandung karakter bullet.
    if any(ch in sentence for ch in _BULLET_CHARS):
        return True
    # Mengandung simbol rumus dominan (jarang muncul di prosa).
    if any(ch in sentence for ch in _FORMULA_CHARS):
        return True
    # Terlalu banyak karakter non-alfabetik (rumus/tabel/daftar simbol).
    if _non_alpha_ratio(sentence) > NON_ALPHA_RATIO_MAX:
        return True
    return False


def _is_english(sentence: str) -> bool:
    """Menentukan apakah kalimat berbahasa Inggris (untuk filter bahasa).

    Memakai langdetect (deterministik, seed=0) bila tersedia; jika tidak,
    memakai heuristik. Bila ragu, kalimat DIPERTAHANKAN (jangan over-filter).
    """
    if not _HAS_LANGDETECT:
        return _heuristic_english(sentence)
    try:
        return _lang_detect(sentence) == "en"
    except Exception:  # noqa: BLE001 - langdetect gagal pada teks pendek/aneh.
        return _heuristic_english(sentence)


def _is_noise(sentence: str) -> bool:
    """True bila baris BUKAN kalimat isi yang sah (ToC/heading/fragmen/dll.)."""
    s = sentence.strip()
    low = s.lower()

    # Rule 3a: terlalu pendek.
    if len(s.split()) < FILTER_MIN_WORDS:
        return True

    # Artefak teks ter-spasi per huruf ("D e n g a n b a n y a k ...").
    if _is_spaced_artifact(s):
        return True

    # Rumus / bullet / heading-gabungan (•, =, ×, ∑, rasio non-alfabetik tinggi).
    if _is_formula_or_bullet(s):
        return True

    # Entri daftar pustaka / daftar nama penulis (inisial bertitik dll.).
    if _is_reference(s):
        return True

    # Rule 1/2: frasa khas front matter / daftar isi / kata pengantar.
    if any(re.search(pat, low) for pat in _FRONTMATTER_PHRASES):
        return True

    # Rule 2: diawali nomor bab/sub-bab (opsional roman), mis. "2.2.3 ", "15 ".
    if re.match(r"^\s*[ivxlc]*\s*\d+(\.\d+)*\s", low):
        return True

    # Rule 2: dotted leader daftar isi.
    if re.search(r"\.{4,}", s):
        return True

    # Rule 2: rasio digit tinggi (nomor halaman/tabel).
    non_space = [c for c in s if not c.isspace()]
    if non_space:
        digit_ratio = sum(c.isdigit() for c in non_space) / len(non_space)
        if digit_ratio > FILTER_MAX_DIGIT_RATIO:
            return True

    # Rule 3b: diawali penanda list/sitasi: "(a)"/"a)", "(2015)", "1. ".
    if re.match(r"^\(?[a-z]\)", low):
        return True
    if re.match(r"^\(\d{4}\)", s):
        return True
    if re.match(r"^\d+\.\s", s):
        return True

    # Rule 3c: minimal 4 kata alfabetik (>= 3 huruf).
    alpha_words = re.findall(r"[A-Za-z]{3,}", s)
    if len(alpha_words) < FILTER_MIN_ALPHA_WORDS:
        return True

    return False


def filter_sentences(sentences: list[str], language_filter: bool = True) -> list[str]:
    """Menyaring kalimat dari noise sebelum embedding (deterministik).

    Tahapan (semua case-insensitive, berbasis regex):
    1. Buang front matter (sampul/pengesahan) — mulai dari penanda awal konten.
    2. Buang baris Daftar Isi/Gambar/Tabel & heading (nomor bab, dotted leader,
       rasio digit tinggi) serta frasa kata pengantar.
    3. Buang non-kalimat: terlalu pendek, artefak teks ter-spasi ("D e n g a n"),
       rumus/bullet/heading-gabungan (•, =, ×, ∑, rasio non-alfabetik tinggi),
       entri daftar pustaka/nama penulis, penanda list/sitasi, < 4 kata alfabetik.
    4. (opsional) Filter bahasa: buang kalimat Bahasa Inggris (mis. Abstract /
       materi bilingual), pertahankan Bahasa Indonesia. Bila ragu, dipertahankan.

    Catatan: dedup near-duplicate dilakukan TERPISAH (dedup_by_similarity)
    karena memerlukan embedding.

    Args:
        sentences: daftar kalimat hasil split_into_sentences.
        language_filter: aktifkan filter bahasa Inggris (default True).

    Returns:
        Daftar kalimat bersih, terurut posisi asli.
    """
    sentences = _trim_front_matter(sentences)
    kept = []
    for sentence in sentences:
        if _is_noise(sentence):
            continue
        if language_filter and _is_english(sentence):
            continue
        kept.append(sentence)
    return kept


def dedup_by_similarity(
    sentences: list[str], embeddings: np.ndarray, threshold: float = DEDUP_THRESHOLD
) -> tuple[list[str], np.ndarray]:
    """Membuang kalimat near-duplicate berdasarkan cosine similarity embedding.

    Greedy & deterministik: kalimat ditelusuri urut posisi asli; sebuah kalimat
    dibuang bila similarity-nya terhadap kalimat yang SUDAH disimpan melebihi
    `threshold`. Berguna untuk menghapus pasangan kalimat kembar (mis. abstrak
    Indonesia vs Inggris yang lolos filter bahasa).

    Returns:
        Tuple (sentences_bersih, embeddings_bersih) yang selaras.
    """
    embeddings = np.asarray(embeddings)
    if len(sentences) <= 1:
        return sentences, embeddings

    kept_idx: list[int] = []
    for i in range(len(sentences)):
        if kept_idx:
            sims = cosine_similarity(
                embeddings[i].reshape(1, -1), embeddings[kept_idx]
            ).ravel()
            if float(np.max(sims)) > threshold:
                continue
        kept_idx.append(i)

    return [sentences[i] for i in kept_idx], embeddings[kept_idx]


def prepare_corpus(
    text: str,
    embedder,
    apply_filter: bool = True,
    language_filter: bool = True,
    dedup: bool = True,
) -> tuple[list[str], np.ndarray | None]:
    """Pipeline lengkap teks → kalimat bersih + embedding (siap diklusterkan).

    Alur: split kalimat → (opsional) filter_sentences → embed SBERT (kalimat
    mentah) → (opsional) dedup_by_similarity. Dipakai bersama oleh aplikasi
    Streamlit dan skrip analisis offline agar logikanya identik.

    Args:
        text: teks dokumen (idealnya sudah dibuang daftar pustakanya).
        embedder: objek embedder ber-atribut `.model.encode`.
        apply_filter: aktifkan lapisan filter kalimat (rules 1-4).
        language_filter: aktifkan filter bahasa Inggris (bagian dari filter).
        dedup: aktifkan pembuangan near-duplicate pasca-embedding.

    Returns:
        Tuple (sentences, embeddings); embeddings None bila tak ada kalimat.
    """
    sentences = split_into_sentences(text)
    if apply_filter:
        sentences = filter_sentences(sentences, language_filter=language_filter)
    if not sentences:
        return [], None

    embeddings = np.asarray(embedder.model.encode(sentences, show_progress_bar=False))
    if dedup:
        sentences, embeddings = dedup_by_similarity(sentences, embeddings)
    return sentences, embeddings


def cluster_sentences(
    embeddings: np.ndarray, k: int, random_state: int = RANDOM_STATE
) -> tuple[np.ndarray, KMeans]:
    """Mengelompokkan embedding kalimat menjadi k klaster dengan K-Means.

    K-Means memakai `n_init=10` eksplisit agar hasil deterministik dan stabil.

    Args:
        embeddings: matriks (n_kalimat, dim) embedding kalimat.
        k: jumlah klaster (= jumlah sub-topik = panjang ringkasan).
        random_state: seed determinisme (default 42).

    Returns:
        Tuple (labels, kmeans): array label klaster tiap kalimat dan objek
        KMeans yang sudah di-fit (berisi cluster_centers_).
    """
    embeddings = np.asarray(embeddings)
    kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(embeddings)
    return labels, kmeans


def select_representatives(
    sentences: list[str],
    embeddings: np.ndarray,
    labels: np.ndarray,
    kmeans: KMeans,
) -> list[int]:
    """Memilih satu kalimat representatif per klaster (terdekat ke centroid).

    Untuk tiap klaster, kalimat dengan cosine similarity TERTINGGI terhadap
    centroid klaster dipilih sebagai wakil. Indeks yang dikembalikan sudah
    DIURUTKAN sesuai posisi asli kalimat di dokumen agar ringkasan mengalir
    sesuai alur tulisan.

    Args:
        sentences: daftar kalimat dokumen (untuk acuan jumlah/posisi).
        embeddings: matriks embedding (n_kalimat, dim).
        labels: label klaster tiap kalimat.
        kmeans: objek KMeans hasil fit (sumber centroid).

    Returns:
        Daftar indeks kalimat terpilih, terurut posisi asli.
    """
    embeddings = np.asarray(embeddings)
    centroids = kmeans.cluster_centers_

    selected = []
    for cluster_id in range(kmeans.n_clusters):
        member_idx = np.where(labels == cluster_id)[0]
        if member_idx.size == 0:
            # Klaster kosong (jarang terjadi pada K-Means) — lewati.
            continue
        member_vecs = embeddings[member_idx]
        centroid = centroids[cluster_id].reshape(1, -1)
        sims = cosine_similarity(member_vecs, centroid).ravel()
        selected.append(int(member_idx[int(np.argmax(sims))]))

    # Urutkan sesuai posisi asli kalimat di dokumen.
    return sorted(selected)


def compute_metrics(
    embeddings: np.ndarray,
    labels: np.ndarray,
    selected_indices: list[int],
    sentences: list[str],
) -> dict:
    """Menghitung tiga metrik kualitas ringkasan berbasis klusterisasi.

    Args:
        embeddings: matriks embedding seluruh kalimat (n_kalimat, dim).
        labels: label klaster tiap kalimat.
        selected_indices: indeks kalimat terpilih untuk ringkasan.
        sentences: daftar seluruh kalimat dokumen.

    Returns:
        Dict berisi:
        - 'silhouette'        : rata-rata silhouette score klaster (-1..1);
                                None bila tidak terdefinisi (k<2 atau k>=n).
        - 'compression_ratio' : jumlah kata ringkasan / jumlah kata dokumen.
        - 'redundancy'        : rata-rata cosine similarity antar kalimat
                                terpilih (0 bila ringkasan <2 kalimat).
    """
    embeddings = np.asarray(embeddings)
    n_samples = embeddings.shape[0]
    n_labels = len(np.unique(labels))

    # Silhouette hanya terdefinisi untuk 2 <= jumlah_klaster <= n-1.
    if 2 <= n_labels <= n_samples - 1:
        silhouette = float(silhouette_score(embeddings, labels))
    else:
        silhouette = None

    # Compression ratio: kata ringkasan vs kata dokumen.
    total_words = sum(len(s.split()) for s in sentences) or 1
    summary_words = sum(len(sentences[i].split()) for i in selected_indices)
    compression_ratio = summary_words / total_words

    # Redundancy: rata-rata cosine similarity antar kalimat terpilih
    # (hanya pasangan unik, di luar diagonal).
    if len(selected_indices) >= 2:
        sel_vecs = embeddings[selected_indices]
        sim_matrix = cosine_similarity(sel_vecs)
        iu = np.triu_indices(len(selected_indices), k=1)
        redundancy = float(np.mean(sim_matrix[iu]))
    else:
        redundancy = 0.0

    return {
        "silhouette": silhouette,
        "compression_ratio": compression_ratio,
        "redundancy": redundancy,
    }


def summarize(
    sentences: list[str],
    embeddings: np.ndarray,
    k: int,
    random_state: int = RANDOM_STATE,
) -> dict:
    """Menghasilkan ringkasan ekstraktif berbasis klusterisasi kalimat.

    Embedding kalimat dihitung di luar fungsi ini (agar mudah di-cache dan
    di-reuse). Fungsi ini hanya melakukan klusterisasi + pemilihan wakil.

    Args:
        sentences: daftar kalimat dokumen.
        embeddings: matriks embedding (n_kalimat, dim), selaras `sentences`.
        k: jumlah klaster / panjang ringkasan.
        random_state: seed determinisme (default 42).

    Returns:
        Dict berisi:
        - 'summary'          : list kalimat ringkasan (urut posisi asli),
        - 'selected_indices' : indeks kalimat terpilih,
        - 'labels'           : label klaster tiap kalimat,
        - 'clusters'         : {cluster_id: [kalimat,...]} isi tiap klaster,
        - 'metrics'          : hasil compute_metrics,
        - 'n_sentences'      : jumlah kalimat dokumen,
        - 'k'                : jumlah klaster yang dipakai.
    """
    embeddings = np.asarray(embeddings)
    labels, kmeans = cluster_sentences(embeddings, k, random_state=random_state)
    selected_indices = select_representatives(sentences, embeddings, labels, kmeans)

    summary = [sentences[i] for i in selected_indices]
    metrics = compute_metrics(embeddings, labels, selected_indices, sentences)

    # Susun isi tiap klaster (untuk transparansi/ekspander di UI).
    clusters: dict[int, list[str]] = {}
    for idx, lbl in enumerate(labels):
        clusters.setdefault(int(lbl), []).append(sentences[idx])

    return {
        "summary": summary,
        "selected_indices": selected_indices,
        "labels": labels,
        "clusters": clusters,
        "metrics": metrics,
        "n_sentences": len(sentences),
        "k": k,
    }


def find_optimal_k(
    embeddings: np.ndarray,
    sentences: list[str],
    k_min: int = 2,
    k_max: int = 15,
    random_state: int = RANDOM_STATE,
) -> dict:
    """Mencari jumlah klaster optimal k* via sweep silhouette score.

    Untuk tiap k pada rentang [k_min, k_max], dilakukan klusterisasi +
    pemilihan wakil, lalu metrik (silhouette, compression, redundancy)
    dihitung. k* dipilih sebagai k dengan silhouette TERTINGGI. Karena seluruh
    K-Means deterministik (random_state, n_init=10), hasilnya identik tiap
    dijalankan untuk dokumen yang sama.

    Args:
        embeddings: matriks embedding (n_kalimat, dim).
        sentences: daftar kalimat dokumen (untuk metrik compression).
        k_min: batas bawah sweep (minimal 2).
        k_max: batas atas sweep.
        random_state: seed determinisme (default 42).

    Returns:
        Dict berisi:
        - 'best_k' : k* dengan silhouette tertinggi (None bila sweep kosong),
        - 'sweep'  : list [{k, silhouette, compression, redundancy}, ...].
    """
    embeddings = np.asarray(embeddings)
    n_samples = embeddings.shape[0]

    # Batasi k_max agar valid: maksimal n-1 (syarat silhouette).
    k_min = max(2, k_min)
    k_max = min(k_max, n_samples - 1)

    sweep = []
    for k in range(k_min, k_max + 1):
        labels, kmeans = cluster_sentences(embeddings, k, random_state=random_state)
        selected = select_representatives(sentences, embeddings, labels, kmeans)
        metrics = compute_metrics(embeddings, labels, selected, sentences)
        sweep.append({
            "k": k,
            "silhouette": metrics["silhouette"],
            "compression": metrics["compression_ratio"],
            "redundancy": metrics["redundancy"],
        })

    # Pilih k dengan silhouette tertinggi (abaikan entri silhouette None).
    valid = [row for row in sweep if row["silhouette"] is not None]
    best_k = max(valid, key=lambda r: r["silhouette"])["k"] if valid else None

    return {"best_k": best_k, "sweep": sweep}


def refine_with_llm(client, summary_sentences: list[str]) -> str:
    """Memperhalus ringkasan ekstraktif menjadi paragraf mengalir (abstraktif).

    LLM HANYA merangkai ulang kalimat inti agar koheren — dilarang menambah
    informasi/fakta baru di luar kalimat yang diberikan. Import LLM dilakukan
    secara lazy agar modul tetap ringan untuk pemakaian offline tanpa LLM.

    Args:
        client: client LLM aktif (Groq/Gemini).
        summary_sentences: kalimat ringkasan ekstraktif.

    Returns:
        Ringkasan paragraf hasil penghalusan LLM.
    """
    from modules.llm import get_model, complete

    bullet_text = "\n".join(f"- {s}" for s in summary_sentences)
    messages = [
        {"role": "system", "content": (
            "Anda merangkai poin-poin inti menjadi satu ringkasan yang "
            "mengalir, koheren, dan padat dalam Bahasa Indonesia. JANGAN "
            "menambah informasi atau fakta baru di luar poin yang diberikan; "
            "cukup susun ulang dan haluskan."
        )},
        {"role": "user", "content": (
            f"Poin-poin inti hasil ekstraksi:\n{bullet_text}\n\n"
            "Tuliskan sebagai ringkasan paragraf yang rapi."
        )},
    ]
    response = complete(client, model=get_model(), messages=messages, temperature=0.4)
    return response.choices[0].message.content


if __name__ == "__main__":
    # Contoh penggunaan singkat memakai embedder yang sudah ada.
    from modules.embedder import ChunkEmbedder

    demo = (
        "Penelitian ini mendeteksi shoplifting dari video CCTV. Dataset diambil "
        "dari rekaman nyata tanpa rekayasa. Preprocessing memakai ekstraksi frame "
        "pada 15 fps. Setiap frame diproses YOLOv8 untuk keypoint pose. Tracking "
        "antar objek memakai ByteTrack. Model sekuens temporal dilatih secara "
        "weakly supervised. Evaluasi memakai akurasi dan waktu inferensi. "
        "Representasi pose terbukti lebih ringan dibanding fitur citra I3D."
    )
    embedder = ChunkEmbedder()
    sents = split_into_sentences(demo, min_words=4)
    vecs = embedder.model.encode(sents, show_progress_bar=False)

    result = summarize(sents, vecs, k=3)
    print("k* sweep:", find_optimal_k(vecs, sents, k_min=2, k_max=5)["best_k"])
    print("metrik:", result["metrics"])
    for i, s in enumerate(result["summary"], 1):
        print(f"{i}. {s}")
