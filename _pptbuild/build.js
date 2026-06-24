const pptxgen = require("pptxgenjs");

const DIR = "D:/Users/adisan/Documents/00_Kuliah/Semester 6/Penambangan Teks/Tugas BESAR/penguji-skripsi";
const IMG = DIR + "/gambar_laporan/";

// ---- Palet (Telkom-inspired) ----
const NAVY = "16233A", NAVY2 = "1F2D4D", RED = "C8102E", REDDK = "9E0C24";
const INK = "1F2733", MUTED = "667085", LIGHT = "FFFFFF";
const PANEL = "F2F4F8", PANELRED = "FBE9EC", ICE = "CADCFC";
const HEAD = "Cambria", BODY = "Calibri";

const p = new pptxgen();
p.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
p.author = "I Made Wisnu Sanjaya";
p.title = "Penambangan Teks — QA & Peringkasan";

const W = 13.33, H = 7.5;
const mkShadow = () => ({ type: "outer", color: "000000", blur: 7, offset: 3, angle: 90, opacity: 0.13 });

function header(slide, title, sub) {
  slide.addShape(p.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 0.52, w: 0.28, h: 0.28, fill: { color: RED }, rectRadius: 0.06 });
  slide.addText(title, { x: 1.0, y: 0.4, w: 11.7, h: 0.55, fontFace: HEAD, fontSize: 27, bold: true, color: NAVY, margin: 0, valign: "middle" });
  if (sub) slide.addText(sub, { x: 1.0, y: 0.98, w: 11.7, h: 0.32, fontFace: BODY, fontSize: 13, italic: true, color: MUTED, margin: 0 });
}

function card(slide, x, y, w, h, fill) {
  slide.addShape(p.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill || LIGHT }, rectRadius: 0.08, shadow: mkShadow() });
}

function img(slide, file, x, y, w, h) {
  slide.addImage({ path: IMG + file, x, y, sizing: { type: "contain", w, h } });
}

function numBadge(slide, n, x, y, d) {
  d = d || 0.42;
  slide.addShape(p.shapes.OVAL, { x, y, w: d, h: d, fill: { color: RED } });
  slide.addText(String(n), { x, y, w: d, h: d, align: "center", valign: "middle", fontFace: BODY, fontSize: 14, bold: true, color: LIGHT, margin: 0 });
}

function stat(slide, x, y, w, big, label, color) {
  slide.addText(big, { x, y, w, h: 0.6, fontFace: HEAD, fontSize: 30, bold: true, color: color || RED, align: "center", margin: 0 });
  slide.addText(label, { x, y: y + 0.62, w, h: 0.55, fontFace: BODY, fontSize: 12.5, color: MUTED, align: "center", margin: 0 });
}

// ============================ SLIDE 1 — TITLE ============================
(() => {
  const s = p.addSlide();
  s.background = { color: NAVY };
  s.addShape(p.shapes.ROUNDED_RECTANGLE, { x: 0.9, y: 1.05, w: 0.5, h: 0.5, fill: { color: RED }, rectRadius: 0.08 });
  s.addText("TUGAS BESAR · PENAMBANGAN TEKS", { x: 1.55, y: 1.12, w: 9, h: 0.4, fontFace: BODY, fontSize: 14, bold: true, color: ICE, charSpacing: 2, margin: 0, valign: "middle" });
  s.addText("Sistem Penambangan Teks Dokumen Bahasa Indonesia", { x: 0.9, y: 1.95, w: 11.5, h: 1.5, fontFace: HEAD, fontSize: 40, bold: true, color: LIGHT, margin: 0 });
  s.addText("Question Answering berbasis SNA  &  Peringkasan berbasis Klusterisasi", { x: 0.92, y: 3.45, w: 11.5, h: 0.6, fontFace: BODY, fontSize: 19, color: ICE, margin: 0 });
  // chips
  const chips = ["Topik #9 — Question Answering (RAG)", "Topik #7 — Text Summarization (Clustering)"];
  let cx = 0.92;
  chips.forEach((c) => {
    const w = 0.18 + c.length * 0.108;
    s.addShape(p.shapes.ROUNDED_RECTANGLE, { x: cx, y: 4.35, w, h: 0.46, fill: { color: NAVY2 }, line: { color: RED, width: 1 }, rectRadius: 0.1 });
    s.addText(c, { x: cx, y: 4.35, w, h: 0.46, align: "center", valign: "middle", fontFace: BODY, fontSize: 12.5, color: LIGHT, margin: 0 });
    cx += w + 0.3;
  });
  s.addText([
    { text: "I Made Wisnu Sanjaya  ·  Inaya Revalina Putri Mujana  ·  Ikhfan Putra", options: { breakLine: true, fontSize: 15, bold: true, color: LIGHT } },
    { text: "Telkom University Surabaya", options: { fontSize: 13, color: ICE } },
  ], { x: 0.92, y: 5.7, w: 11.5, h: 1.0, fontFace: BODY, margin: 0, lineSpacingMultiple: 1.3 });
  s.addNotes("Pembuka: ini Tugas Besar Penambangan Teks yang menggabungkan DUA topik dalam satu sistem — QA (Topik 9) dan Peringkasan via klusterisasi (Topik 7) untuk dokumen Bahasa Indonesia. Aplikasi: Streamlit 'Penguji Skripsi AI'. Kode utama: app.py.");
})();

// ============================ SLIDE 2 — LATAR BELAKANG ============================
(() => {
  const s = p.addSlide();
  s.background = { color: LIGHT };
  header(s, "Latar Belakang & Masalah");
  const items = [
    ["Dokumen akademik panjang", "Skripsi/tesis ratusan halaman; informasi padat dan tersebar."],
    ["Akses informasi lambat", "Mencari satu fakta spesifik memakan waktu, apalagi saat persiapan sidang."],
    ["Pencarian kata kunci lemah", "Pencarian leksikal tidak memahami konteks/semantik pertanyaan."],
  ];
  const cw = 3.9, gap = 0.35, x0 = 0.6, y0 = 1.65, ch = 3.0;
  items.forEach((it, i) => {
    const x = x0 + i * (cw + gap);
    card(s, x, y0, cw, ch, PANEL);
    numBadge(s, i + 1, x + 0.35, y0 + 0.35, 0.5);
    s.addText(it[0], { x: x + 0.35, y: y0 + 1.05, w: cw - 0.7, h: 0.6, fontFace: HEAD, fontSize: 18, bold: true, color: NAVY, margin: 0 });
    s.addText(it[1], { x: x + 0.35, y: y0 + 1.7, w: cw - 0.7, h: 1.1, fontFace: BODY, fontSize: 14, color: INK, margin: 0 });
  });
  card(s, 0.6, 5.1, 12.13, 1.4, PANELRED);
  s.addText([
    { text: "Solusi: ", options: { bold: true, color: RED } },
    { text: "satu sistem penambangan teks yang mampu MENJAWAB pertanyaan (QA) sekaligus MERINGKAS dokumen secara otomatis.", options: { color: INK } },
  ], { x: 1.0, y: 5.1, w: 11.4, h: 1.4, fontFace: BODY, fontSize: 16, valign: "middle", margin: 0 });
  s.addNotes("Motivasi: dokumen panjang sulit diakses cepat. Pencarian kata kunci biasa tidak paham konteks. Maka dibutuhkan QA (paham makna) + peringkasan otomatis.");
})();

// ============================ SLIDE 3 — TUJUAN & DUA TOPIK ============================
(() => {
  const s = p.addSlide();
  s.background = { color: LIGHT };
  header(s, "Tujuan & Dua Topik");
  const cw = 5.95, ch = 4.7, y0 = 1.6;
  // Card QA
  card(s, 0.6, y0, cw, ch, LIGHT);
  s.addShape(p.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: y0, w: cw, h: 0.85, fill: { color: NAVY }, rectRadius: 0.08 });
  s.addText("Topik #9 — Question Answering", { x: 0.95, y: y0, w: cw - 0.7, h: 0.85, fontFace: HEAD, fontSize: 18, bold: true, color: LIGHT, valign: "middle", margin: 0 });
  s.addText([
    { text: "Menjawab pertanyaan dari isi dokumen (RAG)", options: { bullet: true, breakLine: true } },
    { text: "Word embedding (Sentence-BERT) + cosine similarity", options: { bullet: true, breakLine: true } },
    { text: "SNA ko-okurensi untuk query expansion", options: { bullet: true, breakLine: true } },
    { text: "Vector store persisten (ChromaDB)", options: { bullet: true } },
  ], { x: 1.0, y: y0 + 1.1, w: cw - 0.8, h: ch - 1.3, fontFace: BODY, fontSize: 15, color: INK, margin: 0, paraSpaceAfter: 10 });
  // Card Ringkasan
  const x2 = 0.6 + cw + 0.33;
  card(s, x2, y0, cw, ch, LIGHT);
  s.addShape(p.shapes.ROUNDED_RECTANGLE, { x: x2, y: y0, w: cw, h: 0.85, fill: { color: RED }, rectRadius: 0.08 });
  s.addText("Topik #7 — Peringkasan (Klusterisasi)", { x: x2 + 0.35, y: y0, w: cw - 0.7, h: 0.85, fontFace: HEAD, fontSize: 18, bold: true, color: LIGHT, valign: "middle", margin: 0 });
  s.addText([
    { text: "Ringkasan ekstraktif berbasis K-Means", options: { bullet: true, breakLine: true } },
    { text: "Klaster kalimat = sub-topik; ambil wakil terdekat centroid", options: { bullet: true, breakLine: true } },
    { text: "Lapisan filter deterministik + dedup", options: { bullet: true, breakLine: true } },
    { text: "Metrik: silhouette, compression, redundancy", options: { bullet: true } },
  ], { x: x2 + 0.4, y: y0 + 1.1, w: cw - 0.8, h: ch - 1.3, fontFace: BODY, fontSize: 15, color: INK, margin: 0, paraSpaceAfter: 10 });
  s.addNotes("Tujuan: integrasi dua topik dalam satu pipeline. Klusterisasi di Topik 7 = ALAT BANTU untuk peringkasan (membalik arah paper Amoli & Sojoodi 2015). Kode: app.py (mode QA, Sidang, Ringkasan).");
})();

// ============================ SLIDE 4 — ARSITEKTUR ============================
(() => {
  const s = p.addSlide();
  s.background = { color: LIGHT };
  header(s, "Arsitektur Sistem");
  img(s, "01_arsitektur.png", 0.6, 1.45, 7.7, 5.7);
  const x = 8.6, w = 4.1;
  card(s, x, 1.55, w, 5.4, PANEL);
  s.addText("Dua fase utama", { x: x + 0.3, y: 1.75, w: w - 0.6, h: 0.5, fontFace: HEAD, fontSize: 17, bold: true, color: NAVY, margin: 0 });
  s.addText([
    { text: "FASE INDEXING (sekali per dokumen)", options: { bold: true, color: RED, breakLine: true, fontSize: 13 } },
    { text: "PDF → ekstraksi → hapus pustaka → cleaning → chunking → embedding → ChromaDB; cabang SNA via TF-IDF.", options: { breakLine: true, fontSize: 13.5 } },
    { text: "", options: { breakLine: true, fontSize: 6 } },
    { text: "FASE QUERY (tiap interaksi)", options: { bold: true, color: RED, breakLine: true, fontSize: 13 } },
    { text: "QA: query expansion SNA → cosine search → LLM grounded. Ringkasan: kalimat → klaster → wakil.", options: { fontSize: 13.5 } },
  ], { x: x + 0.3, y: 2.3, w: w - 0.6, h: 4.4, fontFace: BODY, color: INK, margin: 0, paraSpaceAfter: 8 });
  s.addNotes("Arsitektur: fase indexing membangun basis pengetahuan; fase query melayani QA & ringkasan. Kode: app.py -> process_document(); modules/chunker.py, embedder.py, vector_store.py, sna_builder.py.");
})();

// ============================ SLIDE 5 — TEKNIK ============================
(() => {
  const s = p.addSlide();
  s.background = { color: LIGHT };
  header(s, "Teknik Penambangan Teks yang Digunakan");
  const tek = [
    ["Sentence-BERT (MiniLM)", "Embedding kalimat multilingual 384-dim untuk makna."],
    ["Cosine Similarity", "Mengukur kemiripan vektor untuk retrieval & evaluasi."],
    ["TF-IDF", "Pembobotan kata untuk ekstraksi kata kunci & strategi wakil."],
    ["SNA Ko-okurensi", "Graf kata kunci (Jaccard) untuk query expansion."],
    ["K-Means Clustering", "Mengelompokkan kalimat per sub-topik (ringkasan)."],
    ["Silhouette & Metrik", "Validasi kualitas klaster & redundansi ringkasan."],
  ];
  const cw = 3.9, ch = 2.35, gx = 0.35, gy = 0.3, x0 = 0.6, y0 = 1.55;
  tek.forEach((t, i) => {
    const col = i % 3, row = Math.floor(i / 3);
    const x = x0 + col * (cw + gx), y = y0 + row * (ch + gy);
    card(s, x, y, cw, ch, PANEL);
    s.addShape(p.shapes.ROUNDED_RECTANGLE, { x: x + 0.3, y: y + 0.3, w: 0.22, h: 0.22, fill: { color: RED }, rectRadius: 0.05 });
    s.addText(t[0], { x: x + 0.62, y: y + 0.22, w: cw - 0.9, h: 0.5, fontFace: HEAD, fontSize: 15.5, bold: true, color: NAVY, margin: 0, valign: "middle" });
    s.addText(t[1], { x: x + 0.3, y: y + 0.85, w: cw - 0.6, h: 1.3, fontFace: BODY, fontSize: 13.5, color: INK, margin: 0 });
  });
  s.addNotes("Enam teknik inti. Embedding & cosine dipakai kedua topik. SNA hanya untuk QA. K-Means & silhouette untuk ringkasan. Kode: modules/embedder.py, sna_builder.py, cluster_summarizer.py.");
})();

// ============================ SLIDE 6 — METODE QA ============================
(() => {
  const s = p.addSlide();
  s.background = { color: LIGHT };
  header(s, "Metode 1 — Question Answering (RAG)");
  const steps = [
    "Chunking sliding-window (200 kata, overlap 50)",
    "Embedding chunk (SBERT) → simpan di ChromaDB",
    "Query expansion: kueri diperluas via tetangga SNA",
    "Cosine similarity → ambil Top-k chunk relevan",
    "LLM menjawab GROUNDED pada chunk (anti-halusinasi)",
  ];
  const y0 = 1.7;
  steps.forEach((t, i) => {
    const y = y0 + i * 0.92;
    numBadge(s, i + 1, 0.7, y, 0.5);
    card(s, 1.4, y - 0.04, 7.0, 0.72, PANEL);
    s.addText(t, { x: 1.65, y: y - 0.04, w: 6.6, h: 0.72, fontFace: BODY, fontSize: 14.5, color: INK, valign: "middle", margin: 0 });
  });
  card(s, 8.8, 1.7, 3.9, 4.2, PANELRED);
  s.addText("Catatan penting", { x: 9.1, y: 1.9, w: 3.3, h: 0.5, fontFace: HEAD, fontSize: 16, bold: true, color: RED, margin: 0 });
  s.addText([
    { text: "Chunking dipakai DI SINI (QA), ", options: { bold: true } },
    { text: "karena retrieval butuh potongan berkonteks. Komponen ", options: {} },
    { text: "ringkasan TIDAK memakai chunking", options: { bold: true } },
    { text: " — bekerja per kalimat.", options: {} },
  ], { x: 9.1, y: 2.5, w: 3.35, h: 3.2, fontFace: BODY, fontSize: 14.5, color: INK, margin: 0 });
  s.addNotes("Pipeline RAG. Kode: modules/retriever.py (retrieve), vector_store.py (ChromaDB), sna_builder.expand_query, penguji.py (answer_question). Chunking di app.py process_document via chunker.split_into_chunks.");
})();

// ============================ SLIDE 7 — METODE RINGKASAN ============================
(() => {
  const s = p.addSlide();
  s.background = { color: LIGHT };
  header(s, "Metode 2 — Peringkasan via Klusterisasi", "Klusterisasi sebagai ALAT BANTU peringkasan ekstraktif");
  const steps = [
    ["Pecah kalimat", "Splitter Bahasa Indonesia (lindungi 'dll.', 'Dr.', desimal)"],
    ["Filter + dedup", "Buang noise (pustaka, daftar isi, EN, rumus) + near-duplicate"],
    ["Embed kalimat", "SBERT pada kalimat mentah (tanpa stopword removal)"],
    ["K-Means", "Kelompokkan kalimat → tiap klaster = sub-topik"],
    ["Pilih wakil", "Kalimat terdekat ke centroid tiap klaster"],
    ["Urutkan", "Susun wakil sesuai posisi asli → ringkasan"],
  ];
  const cw = 3.9, ch = 1.55, gx = 0.33, gy = 0.3, x0 = 0.6, y0 = 1.75;
  steps.forEach((t, i) => {
    const col = i % 3, row = Math.floor(i / 3);
    const x = x0 + col * (cw + gx), y = y0 + row * (ch + gy);
    card(s, x, y, cw, ch, PANEL);
    numBadge(s, i + 1, x + 0.28, y + 0.28, 0.42);
    s.addText(t[0], { x: x + 0.85, y: y + 0.22, w: cw - 1.1, h: 0.45, fontFace: HEAD, fontSize: 15, bold: true, color: NAVY, margin: 0, valign: "middle" });
    s.addText(t[1], { x: x + 0.3, y: y + 0.78, w: cw - 0.55, h: 0.7, fontFace: BODY, fontSize: 12.5, color: INK, margin: 0 });
  });
  card(s, 0.6, 5.55, 12.13, 1.0, NAVY);
  s.addText([
    { text: "Unit dasar = KALIMAT (bukan chunk).  ", options: { bold: true, color: ICE } },
    { text: "Mengadaptasi & membalik arah paper Amoli & Sojoodi (2015).", options: { color: LIGHT } },
  ], { x: 1.0, y: 5.55, w: 11.4, h: 1.0, fontFace: BODY, fontSize: 15, valign: "middle", margin: 0 });
  s.addNotes("Pipeline ringkasan. Kode: modules/cluster_summarizer.py -> split_into_sentences, filter_sentences, prepare_corpus, cluster_sentences, select_representatives, summarize. Reuse embedder dari modules/embedder.py.");
})();

// ============================ SLIDE 8 — LAPISAN FILTER ============================
(() => {
  const s = p.addSlide();
  s.background = { color: LIGHT };
  header(s, "Lapisan Filter Deterministik", "Kebersihan data sebelum klasterisasi = kunci kualitas");
  card(s, 0.6, 1.65, 6.7, 5.0, PANEL);
  s.addText("Yang dibuang sebelum embedding:", { x: 0.9, y: 1.85, w: 6.1, h: 0.5, fontFace: HEAD, fontSize: 16, bold: true, color: NAVY, margin: 0 });
  s.addText([
    { text: "Front matter (sampul, kata pengantar, pengesahan)", options: { bullet: true, breakLine: true } },
    { text: "Daftar Isi / Gambar / Tabel & heading bernomor", options: { bullet: true, breakLine: true } },
    { text: "Entri daftar pustaka & daftar nama penulis", options: { bullet: true, breakLine: true } },
    { text: "Kalimat berbahasa Inggris (langdetect, seed=0)", options: { bullet: true, breakLine: true } },
    { text: "Teks ter-spasi OCR & ligatur (normalisasi NFKC)", options: { bullet: true, breakLine: true } },
    { text: "Rumus / bullet / fragmen list & sitasi", options: { bullet: true, breakLine: true } },
    { text: "Near-duplicate (cosine > 0,95) — mis. abstrak ID/EN", options: { bullet: true } },
  ], { x: 0.95, y: 2.45, w: 6.1, h: 4.0, fontFace: BODY, fontSize: 14.5, color: INK, margin: 0, paraSpaceAfter: 9 });
  const x = 7.65;
  card(s, x, 1.65, 5.08, 5.0, LIGHT);
  s.addText("Dampak (data asli):", { x: x + 0.3, y: 1.85, w: 4.5, h: 0.5, fontFace: HEAD, fontSize: 16, bold: true, color: NAVY, margin: 0 });
  stat(s, x + 0.2, 2.55, 4.7, "643 → 433", "Jumlah kalimat (noise dibuang)", NAVY);
  stat(s, x + 0.2, 3.95, 2.3, "0,061→0,073", "Silhouette ↑", RED);
  stat(s, x + 2.55, 3.95, 2.3, "0,316→0,309", "Redundancy ↓", RED);
  s.addText("Filter menaikkan kualitas klaster & menekan pengulangan.", { x: x + 0.3, y: 5.6, w: 4.5, h: 0.8, fontFace: BODY, fontSize: 13.5, italic: true, color: MUTED, align: "center", margin: 0 });
  s.addNotes("Filter deterministik. Kode: cluster_summarizer.py -> filter_sentences, _is_noise, _is_reference, _is_english, _is_formula_or_bullet, dedup_by_similarity; NFKC di preprocessor.extract_text_from_pdf & split_into_sentences.");
})();

// ============================ SLIDE 9 — HASIL QA ============================
(() => {
  const s = p.addSlide();
  s.background = { color: LIGHT };
  header(s, "Hasil — Question Answering (n = 10)");
  const rows = [
    [{ text: "Metrik", options: { bold: true, color: LIGHT, fill: { color: NAVY } } },
     { text: "Tanpa SNA", options: { bold: true, color: LIGHT, fill: { color: NAVY } } },
     { text: "Dengan SNA", options: { bold: true, color: LIGHT, fill: { color: NAVY } } }],
    ["Hit@1", "0,60", "0,70"], ["Hit@3", "0,90", "0,90"],
    ["Hit@5", "0,90", "1,00"], ["MRR", "0,762", "0,803"],
  ];
  s.addTable(rows, { x: 0.6, y: 1.7, w: 6.0, h: 3.2, colW: [2.4, 1.8, 1.8], fontFace: BODY, fontSize: 15, color: INK, align: "center", valign: "middle", border: { pt: 0.5, color: "D5D9E0" }, fill: { color: PANEL } });
  img(s, "02_qa_hitk_mrr.png", 6.95, 1.6, 5.8, 3.7);
  stat(s, 0.7, 5.4, 3.0, "0,762 → 0,803", "MRR naik dengan SNA", RED);
  stat(s, 3.9, 5.4, 2.7, "1,00", "Hit@5 (selalu di Top-5)", NAVY);
  card(s, 6.95, 5.5, 5.8, 1.1, PANELRED);
  s.addText("SNA mendorong chunk benar ke peringkat atas (presisi di top rank).", { x: 7.2, y: 5.5, w: 5.3, h: 1.1, fontFace: BODY, fontSize: 14, color: INK, valign: "middle", margin: 0 });
  s.addNotes("Hit@k = % pertanyaan yang chunk benarnya masuk Top-k. MRR = rata-rata 1/peringkat. SNA menaikkan Hit@1 & MRR. Kode: evaluasi_qa.py; generate_figures.gambar4.");
})();

// ============================ SLIDE 10 — HASIL SNA ============================
(() => {
  const s = p.addSlide();
  s.background = { color: LIGHT };
  header(s, "Hasil — Pengaruh SNA Ko-okurensi");
  img(s, "03_sna_threshold.png", 0.6, 1.55, 6.1, 4.0);
  img(s, "04_sna_relevansi.png", 6.95, 1.55, 5.8, 4.0);
  s.addText("Ambang Jaccard 0,15 = keseimbangan edge vs komunitas bermakna", { x: 0.6, y: 5.65, w: 6.1, h: 0.5, fontFace: BODY, fontSize: 12.5, italic: true, color: MUTED, align: "center", margin: 0 });
  card(s, 6.95, 5.7, 5.8, 1.05, PANELRED);
  s.addText([
    { text: "Relevansi +14,6% ", options: { bold: true, color: RED } },
    { text: "(0,403 → 0,462). Relasi ko-okurensi lebih tepat daripada kemiripan makna untuk query expansion.", options: { color: INK } },
  ], { x: 7.2, y: 5.7, w: 5.3, h: 1.05, fontFace: BODY, fontSize: 13.5, valign: "middle", margin: 0 });
  s.addNotes("Threshold rendah = graf padat tak diskriminatif; tinggi = terlalu terfragmentasi. 0,15 dipilih. SNA expansion naikkan relevansi 14,6%. Kode: analisis_pengujian.py (exp_threshold, exp_sna_expansion); sna_builder.py.");
})();

// ============================ SLIDE 11 — PEMILIHAN k ============================
(() => {
  const s = p.addSlide();
  s.background = { color: LIGHT };
  header(s, "Hasil Ringkasan — Pemilihan Jumlah Klaster (k)");
  img(s, "07_silhouette_k.png", 0.6, 1.55, 5.7, 4.5);
  img(s, "11_validasi_internal.png", 6.7, 1.55, 6.0, 4.5);
  card(s, 0.6, 6.15, 12.13, 0.95, PANEL);
  s.addText([
    { text: "Silhouette ~0,07 wajar ", options: { bold: true, color: RED } },
    { text: "untuk embedding kalimat berdimensi tinggi yang temanya tumpang-tindih. k* hanya DIAGNOSTIK — panjang ringkasan dikendalikan pengguna.", options: { color: INK } },
  ], { x: 1.0, y: 6.15, w: 11.4, h: 0.95, fontFace: BODY, fontSize: 14, valign: "middle", margin: 0 });
  s.addNotes("Studi parameter k + validasi internal (silhouette/Davies-Bouldin/Calinski-Harabasz/inertia). Indeks tidak sepakat -> struktur klaster lemah, tak ada k dominan (jujur). Kode: analisis_summarization.py (exp_sweep_k, find_optimal_k, exp_internal_validation).");
})();

// ============================ SLIDE 12 — VISUALISASI KLASTER ============================
(() => {
  const s = p.addSlide();
  s.background = { color: LIGHT };
  header(s, "Visualisasi Klaster Kalimat (t-SNE)");
  img(s, "10_proyeksi_klaster.png", 0.6, 1.5, 7.6, 5.6);
  const x = 8.5, w = 4.2;
  card(s, x, 1.65, w, 5.2, PANEL);
  s.addText("Cara baca", { x: x + 0.3, y: 1.85, w: w - 0.6, h: 0.5, fontFace: HEAD, fontSize: 17, bold: true, color: NAVY, margin: 0 });
  s.addText([
    { text: "Tiap warna = satu klaster (sub-topik)", options: { bullet: true, breakLine: true } },
    { text: "X hitam = pusat klaster", options: { bullet: true, breakLine: true } },
    { text: "Bintang emas = kalimat wakil (masuk ringkasan)", options: { bullet: true, breakLine: true } },
    { text: "Wakil tersebar ke banyak region → ringkasan mencakup beragam sub-topik", options: { bullet: true, breakLine: true } },
    { text: "Klaster sedikit tumpang-tindih → konsisten dengan silhouette rendah (jujur, bukan cacat)", options: { bullet: true } },
  ], { x: x + 0.32, y: 2.45, w: w - 0.62, h: 4.2, fontFace: BODY, fontSize: 14, color: INK, margin: 0, paraSpaceAfter: 10 });
  s.addNotes("Figur unggulan klaster, dari DATA ASLI proposal. t-SNE dipakai karena PCA 2D cuma 15,8% variansi. Kode: analisis_summarization.py -> fig_cluster_projection (TSNE, random_state=42).");
})();

// ============================ SLIDE 13 — STRATEGI & FILTER ============================
(() => {
  const s = p.addSlide();
  s.background = { color: LIGHT };
  header(s, "Strategi Wakil & Dampak Filter");
  img(s, "09_strategi_wakil.png", 0.6, 1.55, 5.9, 4.3);
  img(s, "08_filter_impact.png", 6.8, 1.55, 5.9, 4.3);
  card(s, 0.6, 6.0, 5.9, 1.05, PANELRED);
  s.addText([
    { text: "Centroid-nearest menang: ", options: { bold: true, color: RED } },
    { text: "redundancy 0,309 < TF-IDF 0,339.", options: { color: INK } },
  ], { x: 0.85, y: 6.0, w: 5.4, h: 1.05, fontFace: BODY, fontSize: 13.5, valign: "middle", margin: 0 });
  card(s, 6.8, 6.0, 5.9, 1.05, PANEL);
  s.addText([
    { text: "Filtering menaikkan silhouette ", options: { bold: true, color: NAVY } },
    { text: "(0,061→0,073) & menekan redundancy.", options: { color: INK } },
  ], { x: 7.05, y: 6.0, w: 5.4, h: 1.05, fontFace: BODY, fontSize: 13.5, valign: "middle", margin: 0 });
  s.addNotes("Strategi pemilihan wakil & dampak filter (BEFORE vs AFTER). Kode: analisis_summarization.py -> exp_strategy_comparison, exp_filtering_comparison; cluster_summarizer.compute_metrics (redundancy).");
})();

// ============================ SLIDE 14 — TEMUAN UTAMA ============================
(() => {
  const s = p.addSlide();
  s.background = { color: LIGHT };
  header(s, "Temuan Utama");
  const find = [
    ["SNA ko-okurensi memperbaiki retrieval", "MRR 0,762 → 0,803; relevansi +14,6%. Ko-okurensi > kemiripan makna."],
    ["Contextual chunking tidak selalu lebih baik", "Pada dokumen tunggal relevansi turun 0,640 → 0,403 (homogenisasi vektor)."],
    ["Cosine ≠ kebenaran/kedalaman", "Maka evaluasi mode Sidang hybrid: cosine + LLM-as-judge."],
    ["Kebersihan data krusial", "Lapisan filter menaikkan silhouette & menekan redundansi."],
    ["Klusterisasi menekan redundansi ringkasan", "Redundancy turun 0,52 → 0,31 seiring bertambahnya k."],
  ];
  const y0 = 1.6, rh = 1.02;
  find.forEach((f, i) => {
    const y = y0 + i * rh;
    numBadge(s, i + 1, 0.7, y + 0.12, 0.5);
    s.addText(f[0], { x: 1.45, y: y, w: 11.2, h: 0.45, fontFace: HEAD, fontSize: 16, bold: true, color: NAVY, margin: 0 });
    s.addText(f[1], { x: 1.45, y: y + 0.42, w: 11.2, h: 0.5, fontFace: BODY, fontSize: 13.5, color: INK, margin: 0 });
  });
  s.addNotes("Lima temuan lintas eksperimen. Ini poin diskusi terkuat saat tanya-jawab. Detail di laporan §4.10.");
})();

// ============================ SLIDE 15 — KESIMPULAN ============================
(() => {
  const s = p.addSlide();
  s.background = { color: NAVY };
  s.addShape(p.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 0.55, w: 0.28, h: 0.28, fill: { color: RED }, rectRadius: 0.06 });
  s.addText("Kesimpulan", { x: 1.0, y: 0.42, w: 11, h: 0.6, fontFace: HEAD, fontSize: 30, bold: true, color: LIGHT, margin: 0, valign: "middle" });
  s.addText([
    { text: "Sistem berhasil mengintegrasikan dua topik (QA + Peringkasan) dalam satu pipeline kohesif untuk dokumen Bahasa Indonesia.", options: { bullet: true, breakLine: true } },
    { text: "SNA ko-okurensi konsisten meningkatkan kualitas retrieval (MRR & relevansi).", options: { bullet: true, breakLine: true } },
    { text: "Klusterisasi K-Means efektif menekan redundansi ringkasan; strategi centroid-nearest terbaik.", options: { bullet: true, breakLine: true } },
    { text: "Lapisan filter deterministik terbukti menaikkan kualitas klaster (silhouette 0,061→0,073).", options: { bullet: true, breakLine: true } },
    { text: "Reproducible: seed 42, n_init=10, versi paket ter-pin.", options: { bullet: true } },
  ], { x: 1.0, y: 1.5, w: 11.3, h: 3.6, fontFace: BODY, fontSize: 17, color: ICE, margin: 0, paraSpaceAfter: 13 });
  card(s, 1.0, 5.55, 11.3, 1.1, NAVY2);
  s.addText("Saran lanjutan: korpus lebih besar & multi-domain · re-ranking berbasis LLM · evaluasi human judges.", { x: 1.3, y: 5.55, w: 10.7, h: 1.1, fontFace: BODY, fontSize: 14.5, italic: true, color: LIGHT, valign: "middle", margin: 0 });
  s.addNotes("Tutup dengan kontribusi & keterbatasan (1 dokumen uji -> generalisasi perlu korpus lebih luas).");
})();

// ============================ SLIDE 16 — PENUTUP ============================
(() => {
  const s = p.addSlide();
  s.background = { color: NAVY };
  s.addShape(p.shapes.ROUNDED_RECTANGLE, { x: 5.4, y: 2.0, w: 0.55, h: 0.55, fill: { color: RED }, rectRadius: 0.1 });
  s.addText("Terima Kasih", { x: 1, y: 2.8, w: 11.33, h: 1.0, fontFace: HEAD, fontSize: 46, bold: true, color: LIGHT, align: "center", margin: 0 });
  s.addText("Sesi tanya-jawab", { x: 1, y: 3.85, w: 11.33, h: 0.5, fontFace: BODY, fontSize: 18, color: ICE, align: "center", margin: 0 });
  s.addText("I Made Wisnu Sanjaya  ·  Inaya Revalina Putri Mujana  ·  Ikhfan Putra   —   Telkom University Surabaya", { x: 1, y: 5.6, w: 11.33, h: 0.5, fontFace: BODY, fontSize: 13.5, color: LIGHT, align: "center", margin: 0 });
  s.addNotes("Penutup. Siapkan demo aplikasi Streamlit (streamlit run app.py) bila penguji ingin melihat mode QA, Sidang, dan Ringkasan langsung.");
})();

p.writeFile({ fileName: DIR + "/Presentasi_Penguji_Skripsi.pptx" }).then((f) => console.log("WROTE:", f));
