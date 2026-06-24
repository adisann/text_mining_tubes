"""evaluasi_qa.py.

Evaluasi AKURASI sistem Question Answering secara DINAMIS untuk dokumen
apa pun (PDF yang diunggah berbeda-beda).

Masalah: evaluasi QA butuh set uji (pertanyaan + jawaban benar), tetapi
membuatnya manual untuk tiap dokumen mahal. Solusi: SYNTHETIC QA GENERATION
(teknik baku evaluasi RAG, mis. RAGAS / LlamaIndex). LLM membaca potongan
(chunk) dokumen lalu membuat pasangan (pertanyaan, jawaban) yang jawabannya
PASTI ada di chunk tersebut. Chunk itu menjadi "ground-truth" sumber.

Metrik yang diukur:
  - Hit@k : apakah chunk sumber muncul di antara k teratas hasil retrieval.
  - MRR   : Mean Reciprocal Rank (1/peringkat chunk sumber).
  - Answer match : apakah jawaban sistem memuat inti jawaban kunci.
Dibandingkan untuk retrieval TANPA vs DENGAN ekspansi SNA.

Cara pakai:
  python evaluasi_qa.py "path/ke/dokumen.pdf"
  python evaluasi_qa.py "dokumen.pdf" 12     # jumlah pertanyaan uji = 12

Hasil (tabel CSV + grafik) disimpan ke folder 'hasil_analisis/'.
"""

import os
import re
import sys
import csv
import json
import time
import random

import numpy as np
from dotenv import load_dotenv

from modules import preprocessor, chunker
from modules.embedder import ChunkEmbedder
from modules.sna_builder import SNABuilder
from modules.retriever import DocumentRetriever
from modules.penguji import PengujiSkripsi
from modules.llm import get_client, get_gen_model

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_style import apply_style, clean_axes, label_bars, PALETTE
    apply_style()
    HAS_PLT = True
except ImportError:
    HAS_PLT = False

load_dotenv()
OUTPUT_DIR = "hasil_analisis"

# Model untuk MEMBUAT soal uji memakai model ringan (get_gen_model) yang
# rate limit-nya longgar — pembuatan soal faktual sederhana tidak butuh model
# besar. Penilaian jawaban tetap memakai model utama app (get_model).

# Teks sample bila tidak ada PDF (agar skrip tetap bisa dijalankan).
SAMPLE_TEXT = (
    "Penelitian ini menggunakan dataset UCF-Crime dari rekaman CCTV asli. "
    "Video di-resample menjadi 15 frame per detik untuk menyeragamkan resolusi "
    "temporal. Estimasi pose memakai YOLOv8 dengan 17 titik keypoint COCO. "
    "Tracking antar individu menggunakan ByteTrack. Fitur pose disusun menjadi "
    "data deret waktu multivariat. Pelabelan dilakukan secara weakly supervised "
    "pada tingkat video. Model klasifikasi utama adalah XceptionTime yang "
    "memakai depthwise separable convolution, dibandingkan dengan InceptionTime. "
    "Evaluasi memakai metrik akurasi dan waktu inferensi."
)


def print_header(title: str) -> None:
    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)


def load_text(path: str | None) -> str:
    """Memuat teks dari PDF (jika ada) atau memakai teks sample."""
    if path and os.path.exists(path):
        print(f"Dokumen uji: {path}")
        raw = preprocessor.extract_text_from_pdf(path)
        return preprocessor.remove_references(raw)
    print("Tidak ada PDF valid — memakai teks sample bawaan.")
    return SAMPLE_TEXT


def is_informative_chunk(text: str) -> bool:
    """Menyaring chunk yang layak dijadikan sumber soal.

    Membuang chunk terlalu pendek dan chunk mirip Daftar Isi (banyak titik
    sebagai 'dot leader') yang tidak memuat informasi naratif.
    """
    if len(text) < 250:
        return False
    # Daftar isi: rasio karakter titik sangat tinggi.
    if text.count(".") > len(text) * 0.12:
        return False
    return True


def build_pipeline(text: str):
    """Membangun embedder, chunk+embedding, SNA, retriever, dan penguji."""
    embedder = ChunkEmbedder()

    raw_chunks = chunker.split_into_chunks(text, chunk_size=200, overlap=50)
    doc_context = chunker.generate_document_context(text, title="Dokumen Uji")
    chunks = chunker.apply_contextual_chunking(raw_chunks, doc_context)
    chunks = embedder.embed_chunks(chunks)

    sna = SNABuilder(embedder, min_assoc=0.15)
    sna.build_graph(sna.extract_keywords(text, top_n=50), text)

    retriever = DocumentRetriever(embedder, sna, vector_store=None)
    client = get_client()
    penguji = PengujiSkripsi(client, retriever, embedder, chunks)
    return embedder, chunks, sna, penguji, client


def generate_eval_set(client, chunks: list[dict], n_questions: int) -> list[dict]:
    """Membuat set uji (pertanyaan, jawaban, chunk sumber) via LLM.

    Untuk tiap chunk informatif yang dipilih, LLM membuat satu pasangan
    pertanyaan-jawaban yang jawabannya ada di chunk itu.
    """
    candidates = [c for c in chunks if is_informative_chunk(c["original"])]
    random.seed(42)
    random.shuffle(candidates)

    eval_set = []
    for chunk in candidates:
        if len(eval_set) >= n_questions:
            break

        messages = [
            {"role": "system", "content": (
                "Anda membuat soal evaluasi pemahaman bacaan. Berdasarkan kutipan, "
                "buat SATU pertanyaan faktual yang jawabannya jelas-jelas ada di "
                "kutipan, beserta jawaban singkatnya. Balas JSON valid saja."
            )},
            {"role": "user", "content": (
                f"Kutipan:\n{chunk['original']}\n\n"
                'Balas JSON: {"question": "<pertanyaan Bahasa Indonesia>", '
                '"answer": "<jawaban singkat>"}. Pertanyaan harus spesifik dan '
                "hanya dapat dijawab dari kutipan di atas."
            )},
        ]
        item = None
        for attempt in range(4):
            try:
                resp = client.chat.completions.create(
                    model=get_gen_model(), messages=messages, temperature=0.3,
                    response_format={"type": "json_object"},
                )
                data = json.loads(resp.choices[0].message.content)
                if data.get("question") and data.get("answer"):
                    item = {
                        "question": data["question"].strip(),
                        "answer": data["answer"].strip(),
                        "source_index": chunk["index"],
                    }
                break
            except Exception:  # noqa: BLE001 - umumnya rate limit (429)
                time.sleep(3 * (attempt + 1))
                continue
        if item:
            eval_set.append(item)

    return eval_set


def _content_tokens(text: str) -> set:
    """Token konten (>=3 huruf/angka) untuk pengukuran kecocokan jawaban."""
    return {t for t in re.findall(r"[a-zA-Z0-9]+", text.lower()) if len(t) >= 3}


def evaluate(embedder, chunks, sna, penguji, eval_set: list[dict]) -> dict:
    """Menghitung metrik retrieval (TANPA vs DENGAN SNA) dan answer match.

    Relevansi berbasis KONTEN (standar RAGAS): sebuah chunk dianggap relevan
    bila memuat sebagian besar token jawaban kunci (>=60%). Chunk sumber soal
    selalu dianggap relevan. Ini lebih adil daripada hanya mencocokkan chunk
    sumber persis, karena chunk yang overlap/berdekatan juga memuat jawaban.
    """
    chunk_vecs = np.array([c["embedding"] for c in chunks])
    chunk_tokens = [_content_tokens(c["original"]) for c in chunks]

    def relevant_set(item: dict) -> set:
        """Indeks chunk yang relevan terhadap satu soal (berbasis konten)."""
        answer_tok = _content_tokens(item["answer"])
        relevant = {item["source_index"]}
        if answer_tok:
            for i, toks in enumerate(chunk_tokens):
                if len(answer_tok & toks) / len(answer_tok) >= 0.6:
                    relevant.add(i)
        return relevant

    def rank_first_relevant(query: str, relevant: set) -> int:
        """Peringkat (1=teratas) chunk relevan PERTAMA untuk sebuah kueri."""
        query_vec = embedder.embed_query(query)
        sims = embedder.compute_similarity(query_vec, chunk_vecs)
        order = np.argsort(sims)[::-1]
        for pos, idx in enumerate(order):
            if int(idx) in relevant:
                return pos + 1
        return len(order) + 1  # tak ditemukan

    metrics = {"Tanpa SNA": [], "Dengan SNA": []}
    answer_hits = 0
    answered = 0

    for item in eval_set:
        relevant = relevant_set(item)
        metrics["Tanpa SNA"].append(rank_first_relevant(item["question"], relevant))
        metrics["Dengan SNA"].append(rank_first_relevant(sna.expand_query(item["question"]), relevant))

        # Akurasi jawaban end-to-end: apakah jawaban sistem memuat inti kunci.
        # Retry + backoff agar tidak gagal hanya karena rate limit Groq.
        answer = None
        for attempt in range(4):
            try:
                answer, _ = penguji.answer_question(item["question"])
                break
            except Exception:  # noqa: BLE001 - umumnya rate limit (429)
                time.sleep(3 * (attempt + 1))

        if answer is not None:
            answered += 1
            expected = _content_tokens(item["answer"])
            got = _content_tokens(answer)
            overlap = len(expected & got) / len(expected) if expected else 0.0
            if overlap >= 0.5:
                answer_hits += 1
        time.sleep(1)  # jeda kecil antar panggilan untuk meredakan rate limit

    def summarize(ranks: list[int]) -> dict:
        n = len(ranks)
        return {
            "Hit@1": round(sum(r <= 1 for r in ranks) / n, 3),
            "Hit@3": round(sum(r <= 3 for r in ranks) / n, 3),
            "Hit@5": round(sum(r <= 5 for r in ranks) / n, 3),
            "MRR": round(sum(1 / r for r in ranks) / n, 3),
        }

    return {
        "retrieval": {mode: summarize(ranks) for mode, ranks in metrics.items()},
        "answer_match_rate": round(answer_hits / answered, 3) if answered else 0.0,
        "answered": answered,
        "n": len(eval_set),
    }


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else None
    n_questions = int(sys.argv[2]) if len(sys.argv) > 2 else 10

    print_header("EVALUASI AKURASI SISTEM QUESTION ANSWERING (DINAMIS)")
    text = load_text(pdf_path)

    print("Membangun pipeline (embedding, SNA, retriever)...")
    embedder, chunks, sna, penguji, client = build_pipeline(text)
    print(f"Total chunk: {len(chunks)}")

    print(f"Membuat {n_questions} pasang soal uji dari dokumen (LLM)...")
    eval_set = generate_eval_set(client, chunks, n_questions)
    print(f"Berhasil membuat {len(eval_set)} soal uji.\n")
    for i, item in enumerate(eval_set, 1):
        print(f"  {i}. {item['question']}  (sumber: chunk #{item['source_index']})")

    print("\nMengukur metrik retrieval & akurasi jawaban...")
    result = evaluate(embedder, chunks, sna, penguji, eval_set)

    # --- Tampilkan hasil ---
    print_header(f"HASIL EVALUASI (n={result['n']} pertanyaan)")
    print(f"{'Mode':>12} {'Hit@1':>7} {'Hit@3':>7} {'Hit@5':>7} {'MRR':>7}")
    rows = []
    for mode, m in result["retrieval"].items():
        print(f"{mode:>12} {m['Hit@1']:>7} {m['Hit@3']:>7} {m['Hit@5']:>7} {m['MRR']:>7}")
        rows.append({"mode": mode, **m})
    print(f"\nAnswer match rate (jawaban sistem memuat kunci): "
          f"{result['answer_match_rate']*100:.1f}%  "
          f"(dari {result['answered']}/{result['n']} pertanyaan terjawab)")

    # --- Simpan CSV ---
    path = os.path.join(OUTPUT_DIR, "evaluasi_qa.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["mode", "Hit@1", "Hit@3", "Hit@5", "MRR"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"[tersimpan] {path}")

    # --- Grafik perbandingan ---
    if HAS_PLT:
        labels = ["Hit@1", "Hit@3", "Hit@5", "MRR"]
        tanpa = [result["retrieval"]["Tanpa SNA"][k] for k in labels]
        dengan = [result["retrieval"]["Dengan SNA"][k] for k in labels]
        x = np.arange(len(labels))
        w = 0.36
        fig, ax = plt.subplots(figsize=(7.4, 4.4))
        b1 = ax.bar(x - w / 2, tanpa, w, label="Tanpa SNA", color=PALETTE["baseline"])
        b2 = ax.bar(x + w / 2, dengan, w, label="Dengan SNA", color=PALETTE["primary"])
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Skor")
        ax.set_ylim(0, 1.12)  # skor 0..1, sumbu mulai 0 (jujur)
        ax.set_title(f"Akurasi Retrieval QA (n={result['n']})")
        label_bars(ax, b1, fmt="{:.2f}")
        label_bars(ax, b2, fmt="{:.2f}")
        ax.legend(loc="lower right")
        clean_axes(ax)
        fig.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "evaluasi_qa.png"))
        plt.close()
        print(f"[grafik]    {os.path.join(OUTPUT_DIR, 'evaluasi_qa.png')}")

    print_header("SELESAI")


if __name__ == "__main__":
    main()
