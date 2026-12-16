#!/usr/bin/env python3
"""
extract_iterasi1.py - Pipeline Ekstraksi & Preprocessing Korpus BPJS/DJSN
                      (Tahap 4, Iterasi 1) - Arsitektur MVP v4

Alur:
  Docling CPU (do_ocr=False) -> deteksi blok Text / Table / Picture-Chart
  - TEXT          -> markdown biasa
  - TABLE         -> header-preserving chunking (judul tabel + baris header
                     kolom diulang di setiap potongan, dipisah delimiter
                     <!-- CHUNK_BOUNDARY --> supaya Tahap 5 tidak perlu
                     memotong ulang header tabel)
  - PICTURE/CHART -> HANYA blok grafik yang di-crop (bukan seluruh halaman)
                     -> VLM (Gemini atau NVIDIA/Qwen;atur VLM_PROVIDER di .env)
                        dengan prompt terstruktur
                        + exponential backoff 429/503 + cache per hash gambar
                        -> deskripsi disisipkan kembali di posisi aslinya

Mode:
  probe : cek docling/pypdfium2, hitung halaman semua PDF korpus, scan marker
          halaman Permenkes 3/2023 (cari awal Lampiran Regional 1)
  test  : 1 file kecil (penuh) + halaman grafik DJSN + 3 halaman tabel
          Permenkes 3/2023 -> verifikasi sebelum batch penuh
  run   : batch penuh Iterasi 1 -> data/processed/<slug>.md
          + batch_manifest.json + benchmark_tahap4.md

Pakai (dari folder 06_lightrag-bpjs-mvp, .venv aktif):
  python scripts/extract_iterasi1.py probe
  python scripts/extract_iterasi1.py test
  python scripts/extract_iterasi1.py run
"""
import argparse
import hashlib
import json
import logging
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

NL = chr(10)
BASE = Path(__file__).resolve().parent.parent
CORPUS = BASE.parent / "03_Korpus_BPJS_dan_Eksperimen" / "Dokumen Asli"
OUT = BASE / "data" / "processed"
FIGDIR = OUT / "figures"
CACHEDIR = OUT / ".vlm_cache"
MANIFEST_PATH = OUT / "batch_manifest.json"
BENCH_PATH = OUT / "benchmark_tahap4.md"
ENV_PATH = BASE / ".env"

CHUNK_BOUNDARY = "<!-- CHUNK_BOUNDARY -->"
TABLE_ROWS_PER_CHUNK = 20

PERMENKES_FILE = "Permenkes Nomor 3 Tahun 2023.pdf"
LAMPIRAN_PAGES_DEFAULT = 50
MARKER_SCAN_PAGES = 150
BODY_PAGES_MAX = 120

FULL_SCOPE_FILES = [
    "Perpres Nomor 59 Tahun 2024.pdf",
    "peraturan-bpjs-kesehatan-no-1-tahun-2024.pdf",
    "Monthly_Report_JKN_12_2024.pdf",
    "lap_Q1-2025.pdf",
    "lap_Q2-2025.pdf",
    "lap_Q3-2025.pdf",
    "lap_Q4-2025.pdf",
]

TEST_SMALL_FILE = "peraturan-bpjs-kesehatan-no-1-tahun-2024.pdf"
# Pindai 3 halaman awal laporan triwulanan untuk menemukan blok chart;
# halaman tanpa chart tidak memicu panggilan VLM (kuota aman).
TEST_CHART_FILE = "lap_Q1-2025.pdf"
TEST_CHART_PAGES = (1, 3)


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print("[" + now() + "] " + str(msg), flush=True)


def load_env():
    try:
        from dotenv import load_dotenv
        load_dotenv(ENV_PATH)
    except Exception as e:
        log("[warn] dotenv gagal: " + str(e))


def ensure_dirs():
    for d in (OUT, FIGDIR, CACHEDIR):
        d.mkdir(parents=True, exist_ok=True)


def slugify(name):
    s = str(name).lower().replace(".pdf", "")
    out = []
    for ch in s:
        out.append(ch if (ch.isalnum() or ch in "-_") else "_")
    s = "".join(out)
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_")


def quiet_docling_logs():
    logging.getLogger("docling").setLevel(logging.ERROR)


def pdf_page_count(pdf_path):
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(str(pdf_path))
    return len(pdf)


def scan_markers(pdf_path, max_pages):
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(str(pdf_path))
    hits = []
    limit = min(len(pdf), max_pages)
    for i in range(limit):
        try:
            t = pdf[i].get_textpage().get_text_range().upper()
        except Exception:
            continue
        kinds = []
        if "LAMPIRAN" in t:
            kinds.append("LAMPIRAN")
        if "REGIONAL" in t:
            kinds.append("REGIONAL")
        if kinds:
            hits.append({"halaman": i + 1, "marker": "+".join(kinds)})
    return hits, len(pdf)


def pick_lampiran_start(hits, manual=None):
    if manual:
        return int(manual), "manual (--lampiran-start)"
    both = [h["halaman"] for h in hits if ("LAMPIRAN" in h["marker"] and "REGIONAL" in h["marker"])]
    strong = [p for p in both if p > 15]
    if strong:
        return strong[0], "otomatis (halaman > 15, hindari false positive daftar isi)"
    if both:
        return both[0], "otomatis"
    only_reg = [h["halaman"] for h in hits if "REGIONAL" in h["marker"]]
    if only_reg:
        return only_reg[0], "otomatis (marker REGIONAL saja)"
    return None, "tidak terdeteksi"


def make_converter():
    from docling.document_converter import DocumentConverter
    from docling.datamodel.base_models import InputFormat
    opts = None
    try:
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        opts = PdfPipelineOptions()
        targets = (("do_ocr", False), ("do_table_structure", True), ("generate_picture_images", True), ("generate_page_images", False), ("generate_table_images", False))
        for attr, val in targets:
            if hasattr(opts, attr):
                setattr(opts, attr, val)
        log("PdfPipelineOptions: do_ocr=False, do_table_structure=True, generate_picture_images=True")
    except Exception as e:
        log("[warn] PdfPipelineOptions tidak terbaca: " + str(e))
    fmt = None
    if opts is not None:
        for modname in ("docling.document_converter", "docling.datamodel.pipeline_options", "docling.datamodel.base_models"):
            try:
                mod = __import__(modname, fromlist=["PdfFormatOption"])
                fmt = mod.PdfFormatOption(pipeline_options=opts)
                break
            except Exception:
                continue
    if fmt is not None:
        log("Converter: PDF-only format options terpasang")
        return DocumentConverter(format_options={InputFormat.PDF: fmt})
    log("[warn] Converter default dipakai - periksa log docling untuk memastikan do_ocr=False")
    return DocumentConverter()


def convert_pages(converter, pdf_path, page_range=None):
    if page_range is not None:
        try:
            res = converter.convert(str(pdf_path), page_range=page_range)
            log("Konversi rentang halaman " + str(page_range[0]) + "-" + str(page_range[1]))
            return res
        except TypeError:
            log("[warn] docling versi ini tidak menerima page_range - seluruh file dikonversi")
        except Exception as e:
            log("[warn] page_range gagal (" + str(e)[:120] + ") - seluruh file dikonversi")
    return converter.convert(str(pdf_path))


def label_of(item):
    try:
        return str(item.label).split(".")[-1].upper()
    except Exception:
        return type(item).__name__.upper()


VISUAL_LABELS = ("PICTURE", "CHART", "GRAPH", "FIGURE")
TABLE_LABELS = ("TABLE", "KEY_VALUE_AREA")
CAPTION_LABEL = "CAPTION"


def item_page(item):
    try:
        prov = getattr(item, "prov", None)
        if prov:
            p0 = prov[0]
            for attr in ("page_no", "page"):
                val = getattr(p0, attr, None)
                if val is not None:
                    return int(val)
    except Exception:
        pass
    return 0


def iter_items(doc):
    if hasattr(doc, "iterate_items"):
        for it in doc.iterate_items():
            yield it
        return

    def key(it):
        try:
            return (int(it.prov[0].page), 0)
        except Exception:
            return (0, 0)
    groups = []
    for coll in ("texts", "tables", "pictures"):
        for it in (getattr(doc, coll, None) or []):
            groups.append(it)
    for it in sorted(groups, key=key):
        yield (it, 0)


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    for r in rows:
        cells = list(r) + [""] * (len(header) - len(r))
        cells = cells[:len(header)]
        lines.append("| " + " | ".join(cells) + " |")
    return NL.join(lines)


def gabung_baris_lanjutan(rows):
    """Gabungkan baris lanjutan (sel multi-baris: 2 kolom pertama kosong) ke baris
    induknya, supaya potongan tabel tidak memutus satu baris logis di batas chunk."""
    if not rows:
        return rows
    out = [list(rows[0])]
    for r in rows[1:]:
        r = list(r)
        if len(r) >= 2 and r[0] == "" and r[1] == "":
            induk = out[-1]
            for i in range(len(r)):
                if i < len(induk) and r[i]:
                    induk[i] = (induk[i] + " " + r[i]).strip() if induk[i] else r[i]
        else:
            out.append(r)
    return out

def table_chunks_markdown(item, doc, caption, rows_per_chunk):
    df = None
    try:
        df = item.export_to_dataframe()
    except Exception:
        df = None
    if df is None:
        try:
            mdtext = item.export_to_markdown(doc)
            if mdtext and mdtext.strip():
                head = []
                if caption:
                    head.append("**" + caption + "**")
                head.append(mdtext.strip())
                return [NL.join(head)], True
        except Exception:
            pass
        return ["**" + (caption or "Tabel") + "** (gagal ekstrak tabel)"], False

    header = [str(c) for c in df.columns]
    rows = []
    for rec in df.itertuples(index=False, name=None):
        cells = []
        for v in rec:
            if v is None:
                cells.append("")
            else:
                s = str(v)
                if s == "nan":
                    s = ""
                cells.append(s.replace("|", "/"))
        rows.append(cells)
    if not rows:
        return [md_table(header, [])], True
    rows = gabung_baris_lanjutan(rows)
    chunks = []
    total_parts = (len(rows) + rows_per_chunk - 1) // rows_per_chunk
    part_no = 0
    i = 0
    while i < len(rows):
        part_no += 1
        part = rows[i:i + rows_per_chunk]
        block = []
        if caption:
            tail = "" if part_no == 1 else " (lanjutan " + str(part_no) + "/" + str(total_parts) + ")"
            block.append("**" + caption + tail + "**")
        block.append(md_table(header, part))
        chunks.append(NL.join(block))
        i += rows_per_chunk
    return chunks, True


def genai_client():
    from google import genai
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY kosong di .env")
    return genai.Client(api_key=key)


def vlm_prompt(context_text, page_no):
    lines = [
        "Anda adalah analis data yang membaca GRAFIK/TABEL visual pada dokumen resmi BPJS Kesehatan/DJSN.",
        "ATURAN KETAT: jangan mengarang atau memperkirakan angka. Jika sebuah nilai tidak terbaca jelas, tulis 'tidak terbaca'.",
        "Deskripsikan secara terstruktur dengan format berikut:",
        "1. Judul grafik/tabel (atau 'tanpa judul')",
        "2. Jenis visual (grafik batang/garis/pie/tabel/diagram lain)",
        "3. Sumbu X dan Y beserta satuannya",
        "4. Semua nilai angka yang terbaca (urutkan mengikuti label, pisahkan dengan koma)",
        "5. Legenda/kategori",
        "6. Ringkasan tren atau temuan utama (2-3 kalimat)",
        "Konteks dokumen: " + str(context_text) + ", halaman " + str(page_no) + ".",
        "Jawab dalam Bahasa Indonesia.",
    ]
    return NL.join(lines)


def vlm_describe(client, png_path, page_no, context_text, model, max_attempts=6):
    from google.genai import types
    data = Path(png_path).read_bytes()
    h = vlm_cache_key(data, "gemini", model)
    cache_file = CACHEDIR / (h + ".json")
    if cache_file.exists():
        try:
            t = json.loads(cache_file.read_text(encoding="utf-8")).get("text", "")
            if t:
                return t, True
        except Exception:
            pass
    prompt = vlm_prompt(context_text, page_no)
    last_err = ""
    for attempt in range(1, max_attempts + 1):
        try:
            part = types.Part.from_bytes(data=data, mime_type="image/png")
            resp = client.models.generate_content(model=model, contents=[prompt, part])
            text = (getattr(resp, "text", "") or "").strip()
            cache_file.write_text(json.dumps({"hash": h, "model": model, "page": page_no, "text": text, "at": now()}, ensure_ascii=False, indent=2), encoding="utf-8")
            return text, False
        except Exception as e:
            last_err = type(e).__name__ + ": " + str(e)[:180]
            retryable = ("429" in last_err) or ("503" in last_err) or ("UNAVAILABLE" in last_err) or ("RESOURCE" in last_err.upper())
            if (not retryable) or attempt == max_attempts:
                log("  [vlm-gagal] " + last_err)
                return "", False
            wait = min(2 ** attempt * 2 + random.randint(1, 4), 60)
            log("  [vlm-retry " + str(attempt) + "/" + str(max_attempts) + "] tunggu " + str(wait) + " detik - " + last_err[:90])
            time.sleep(wait)
    return "", False


def vlm_cache_key(data, provider, model):
    """Kunci cache = hash(provider + model + isi gambar) supaya ganti model/provider"""
    # tidak memakai hasil cache model lama.
    return hashlib.sha256((provider + "|" + model + "|").encode("utf-8") + data).hexdigest()


def _http_post_json(url, headers, payload, timeout=240):
    body = json.dumps(payload).encode("utf-8")
    try:
        import httpx
        with httpx.Client(timeout=timeout) as cli:
            resp = cli.post(url, headers=headers, content=body)
            resp.raise_for_status()
            return resp.json()
    except ImportError:
        import urllib.request
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))


def _http_post_stream_text(url, headers, payload, timeout=300):
    """POST streaming (SSE) ke endpoint OpenAI-compatible; kumpulkan potongan teks.
    Streaming membuat panggilan tetap 'hidup' selama model menyusun jawaban."""
    import json as _json
    body = _json.dumps(payload).encode("utf-8")
    potongan = []
    alasan = []
    try:
        import httpx
        with httpx.Client(timeout=timeout) as cli:
            with cli.stream("POST", url, headers=headers, content=body) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        js = _json.loads(data)
                    except Exception:
                        continue
                    for ch in (js.get("choices") or []):
                        delta = ch.get("delta") or {}
                        isi = delta.get("content")
                        al = delta.get("reasoning_content") or delta.get("reasoning")
                        if isi:
                            potongan.append(isi)
                        if al:
                            alasan.append(al)
        utama = "".join(potongan)
        if utama.strip():
            return utama
        return "".join(alasan)
    except ImportError:
        import urllib.request
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    js = _json.loads(data)
                except Exception:
                    continue
                for ch in (js.get("choices") or []):
                    delta = ch.get("delta") or {}
                    isi = delta.get("content")
                    al = delta.get("reasoning_content") or delta.get("reasoning")
                    if isi:
                        potongan.append(isi)
                    if al:
                        alasan.append(al)
        utama = "".join(potongan)
        if utama.strip():
            return utama
        return "".join(alasan)


def _kecilkan_gambar(data, max_sisi=1568):
    """Perkecil crop sebelum dikirim ke API (payload ringan -> inferensi cepat,
    risiko timeout turun). Kalau gagal, gambar asli dipakai."""
    try:
        import io
        from PIL import Image
        img = Image.open(io.BytesIO(data))
        m = max(img.size)
        if m <= max_sisi:
            return data
        skala = max_sisi / float(m)
        baru = (max(1, int(img.size[0] * skala)), max(1, int(img.size[1] * skala)))
        img2 = img.convert("RGB").resize(baru)
        buf = io.BytesIO()
        img2.save(buf, format="PNG", optimize=True)
        return buf.getvalue()
    except Exception:
        return data

def nvidia_vlm_describe(png_path, page_no, context_text, model, max_attempts=6):
    """Deskripsi gambar via NVIDIA build API (OpenAI-compatible; model Qwen dll.).
    Key & endpoint dari .env: NVIDIA_API_KEY, NVIDIA_BASE_URL."""
    data = Path(png_path).read_bytes()
    h = vlm_cache_key(data, "nvidia", model)
    cache_file = CACHEDIR / (h + ".json")
    if cache_file.exists():
        try:
            t = json.loads(cache_file.read_text(encoding="utf-8")).get("text", "")
            if t:
                return t, True
        except Exception:
            pass
    api_key = os.getenv("NVIDIA_API_KEY", "").strip()
    if not api_key:
        log("  [nvidia-vlm] NVIDIA_API_KEY kosong di .env")
        return "", False
    import base64
    b64 = base64.b64encode(_kecilkan_gambar(data)).decode("ascii")
    base_url = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/")
    url = base_url + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": vlm_prompt(context_text, page_no)},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
        ]}],
        "temperature": 0.1,
        "max_tokens": 16384,
        "stream": False,
    }
    headers = {"Authorization": "Bearer " + api_key, "Content-Type": "application/json", "Accept": "application/json"}
    for attempt in range(1, max_attempts + 1):
        try:
            payload["stream"] = True
            text = _http_post_stream_text(url, headers, payload).strip()
            if not text:
                raise RuntimeError("respons streaming kosong")
            cache_file.write_text(json.dumps({"hash": h, "provider": "nvidia", "model": model, "page": page_no, "text": text, "at": now()}, ensure_ascii=False, indent=2), encoding="utf-8")
            return text, False
        except Exception as e:
            last_err = type(e).__name__ + ": " + str(e)[:200]
            retryable = ("429" in last_err) or ("503" in last_err) or ("UNAVAILABLE" in last_err) or ("timeout" in last_err.lower()) or ("timed out" in last_err.lower())
            if (not retryable) or attempt == max_attempts:
                log("  [nvidia-vlm-gagal] " + last_err)
                return "", False
            wait = min(2 ** attempt * 2 + random.randint(1, 4), 60)
            log("  [nvidia-vlm-retry " + str(attempt) + "/" + str(max_attempts) + "] tunggu " + str(wait) + "s - " + last_err[:90])
            time.sleep(wait)
    return "", False


def doc_header_block(pdf_name, page_range, vlm_model, rows_per_chunk):
    if page_range:
        rentang = str(page_range[0]) + "-" + str(page_range[1])
    else:
        rentang = "semua halaman"
    lines = [
        "<!--",
        "SUMBER        : " + str(pdf_name),
        "DIEKSTRAK     : " + now(),
        "TOOL          : docling CPU (do_ocr=False) + VLM selektif " + str(vlm_model),
        "RENTANG HAL   : " + rentang,
        "TABEL CHUNK   : maksimal " + str(rows_per_chunk) + " baris data per potongan, header kolom diulang",
        "DELIMITER     : " + CHUNK_BOUNDARY,
        "-->",
        "",
    ]
    return NL.join(lines)


def extract_document(converter, pdf_path, page_range, doc_slug, doc_name, rows_per_chunk, use_vlm=True):
    stats = {"teks": 0, "tabel": 0, "visual": 0, "vlm": 0, "vlm_cache": 0, "vlm_gagal": 0, "chunk_tabel": 0}
    t0 = time.time()
    log("  [doc] mulai ekstraksi " + doc_name + " ...")
    result = convert_pages(converter, pdf_path, page_range)
    doc = result.document
    log("  [doc] konversi Docling selesai (" + str(round(time.time() - t0, 1)) + "s), mulai iterasi blok ...")
    vlm_model = os.getenv("VLM_MODEL", "").strip() or "gemini-3.5-flash-lite"
    md = [doc_header_block(doc_name, page_range, vlm_model, rows_per_chunk)]
    last_caption = ""
    client = None
    provider = (os.getenv("VLM_PROVIDER", "") or "gemini").strip().lower()
    if use_vlm:
        if provider == "nvidia":
            if os.getenv("NVIDIA_API_KEY", "").strip():
                client = "nvidia"
            else:
                log("[warn] VLM_PROVIDER=nvidia tetapi NVIDIA_API_KEY masih kosong di .env")
        else:
            try:
                client = genai_client()
            except Exception as e:
                log("[warn] client VLM tidak terbentuk: " + str(e))
    n_item = 0
    for item, level in iter_items(doc):
        n_item += 1
        if n_item % 25 == 0:
            log("  [doc] blok ke-" + str(n_item) + " (halaman " + str(item_page(item)) + ") ...")
        lab = label_of(item)
        page_no = item_page(item)
        if lab in VISUAL_LABELS:
            stats["visual"] += 1
            img = None
            try:
                img = item.get_image(doc)
            except Exception:
                img = None
            if img is None:
                md.append(CHUNK_BOUNDARY + NL + "<!-- FIGURE halaman " + str(page_no) + " (crop gagal diekstrak) -->")
                continue
            fig_name = doc_slug + "_p" + str(page_no).zfill(3) + "_" + hashlib.sha256(img.tobytes()).hexdigest()[:10] + ".png"
            try:
                img.save(FIGDIR / fig_name)
            except Exception as e:
                md.append(CHUNK_BOUNDARY + NL + "<!-- FIGURE halaman " + str(page_no) + " (simpan crop gagal: " + str(e)[:80] + ") -->")
                continue
            desc = ""
            cached = False
            model_dipakai = ""
            t_vlm = time.time()
            daftar_model = [vlm_model]
            model_cadangan = os.getenv("VLM_MODEL_FALLBACK", "").strip()
            if model_cadangan and model_cadangan != vlm_model:
                daftar_model.append(model_cadangan)
            try:
                ukuran_kb = round(len(Path(FIGDIR / fig_name).read_bytes()) / 1024, 1)
            except Exception:
                ukuran_kb = "?"
            log("  [vlm] hal " + str(page_no) + " -> kirim " + fig_name + " (" + str(ukuran_kb) + " KB) ke " + ", ".join(daftar_model) + " ...")
            if client == "nvidia" or client is not None:
                for idx, m in enumerate(daftar_model):
                    attempts = 3 if idx == 0 else 4
                    if client == "nvidia":
                        d, c = nvidia_vlm_describe(FIGDIR / fig_name, page_no, doc_name, m, attempts)
                    else:
                        d, c = vlm_describe(client, FIGDIR / fig_name, page_no, doc_name, m, attempts)
                    if d:
                        desc = d
                        cached = c
                        model_dipakai = m
                        if idx > 0:
                            log("  [vlm-fallback] model utama gagal, pakai cadangan: " + m)
                        break
                if desc:
                    log("  [vlm] hal " + str(page_no) + " <- selesai via " + str(model_dipakai) + " (" + str(round(time.time() - t_vlm, 1)) + "s, " + str(len(desc)) + " karakter" + (", cache" if cached else "") + ")")
                    if cached:
                        stats["vlm_cache"] += 1
                    else:
                        stats["vlm"] += 1
                else:
                    stats["vlm_gagal"] += 1
            if desc:
                md.append(CHUNK_BOUNDARY + NL + "<!-- FIGURE " + fig_name + " | halaman " + str(page_no) + " -->" + NL + "**Deskripsi VLM (" + (model_dipakai or vlm_model) + "):**" + NL + desc)
            else:
                md.append(CHUNK_BOUNDARY + NL + "<!-- FIGURE " + fig_name + " | halaman " + str(page_no) + " | deskripsi VLM tidak tersedia -->")
            last_caption = ""
        elif lab in TABLE_LABELS:
            stats["tabel"] += 1
            caption = last_caption
            last_caption = ""
            chunks, ok = table_chunks_markdown(item, doc, caption, rows_per_chunk)
            if not ok:
                stats["tabel_gagal"] = stats.get("tabel_gagal", 0) + 1
            for c in chunks:
                stats["chunk_tabel"] += 1
                md.append(CHUNK_BOUNDARY + NL + c)
        else:
            try:
                t = (item.text or "").strip()
            except Exception:
                t = ""
            if not t:
                continue
            stats["teks"] += 1
            md.append(t)
            if lab == CAPTION_LABEL:
                last_caption = t
    dt = round(time.time() - t0, 1)
    out_path = OUT / (doc_slug + ".md")
    out_path.write_text(NL.join(md), encoding="utf-8")
    stats["detik"] = dt
    stats["output"] = str(out_path.relative_to(BASE))
    log("  -> " + str(out_path.name) + " (" + str(stats["teks"]) + " teks, " + str(stats["tabel"]) + " tabel/" + str(stats["chunk_tabel"]) + " potongan, " + str(stats["visual"]) + " visual, VLM " + str(stats["vlm"]) + "+" + str(stats["vlm_cache"]) + " cache, " + str(dt) + "s)")
    return stats


def load_manifest():
    if MANIFEST_PATH.exists():
        try:
            return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"iterasi": 1, "dibuat": now(), "catatan": "EXTRACTED = diproses; QUEUED_NEXT_BATCH = menunggu batch berikutnya (Iterasi 2)", "dokumen": []}


def save_manifest(m):
    MANIFEST_PATH.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")


def upsert(manifest, rec):
    manifest["dokumen"] = [d for d in manifest["dokumen"] if d.get("file") != rec["file"]]
    manifest["dokumen"].append(rec)
    manifest["diperbarui"] = now()


def bench_table(rows):
    head = "| Dokumen | Rentang hal | Halaman | Detik | Blok teks | Tabel | Potongan tabel | Visual | VLM | Cache | Output |"
    sep = "|---|---|---|---|---|---|---|---|---|---|---|"
    lines = [head, sep]
    for r in rows:
        lines.append("| " + " | ".join([str(x) for x in r]) + " |")
    return NL.join(lines)


def write_benchmark(rows, extra):
    rows2 = []
    for r in rows:
        rows2.append(tuple([preview(str(x), 40) for x in r]))
    lines = [
        "# Benchmark Ekstraksi Tahap 4 (Iterasi 1)",
        "",
        "Dijalankan: " + now(),
        "Tools: Docling CPU (do_ocr=False) + VLM selektif (" + (os.getenv("VLM_MODEL", "").strip() or "gemini-3.5-flash-lite") + ")",
        "",
        bench_table(rows2),
        "",
        "Catatan:",
        "- 'Potongan tabel' = jumlah chunk setelah header-preserving chunking (header kolom diulang di tiap potongan).",
        "- 'Visual' = blok Picture/Chart yang di-crop; 'VLM' = panggilan Gemini baru; 'Cache' = hasil dari cache hash gambar.",
        "- Waktu bersifat indikatif pada ThinkPad T470s (CPU-only).",
        "",
    ] + extra
    BENCH_PATH.write_text(NL.join(lines), encoding="utf-8")


def preview(text, n=400):
    t = (text or "").replace(NL, " / ")
    t = t.encode("ascii", "replace").decode("ascii")
    return t[:n]


def show_output(rel_path, grab_vlm=True):
    p = BASE / rel_path
    if not p.exists():
        return
    t = p.read_text(encoding="utf-8")
    print(NL + "===== Cuplikan: " + rel_path + " (" + str(len(t)) + " karakter) =====")
    print(preview(t, 650))
    if grab_vlm:
        idx = t.find("**Deskripsi VLM")
        if idx >= 0:
            print(NL + "----- Deskripsi VLM pertama -----")
            print(preview(t[idx:idx + 550]))
    print("")


def cmd_probe(args):
    log("PROBE: memeriksa docling & pypdfium2")
    try:
        import docling
        log("docling terpasang, versi " + str(getattr(docling, "__version__", "?")))
    except Exception:
        log("GAGAL: docling belum terpasang. Jalankan dulu: pip install docling")
        return 2
    try:
        import pypdfium2
        log("pypdfium2 OK")
    except Exception as e:
        log("pypdfium2 tidak ada: " + str(e))
    ensure_dirs()
    log("Menghitung halaman semua PDF korpus ...")
    for f in sorted(os.listdir(CORPUS)):
        if not f.lower().endswith(".pdf"):
            continue
        n = pdf_page_count(CORPUS / f)
        log("  " + f.ljust(52) + " hal: " + str(n).rjust(4))
    pm = CORPUS / PERMENKES_FILE
    if pm.exists():
        log("Scan marker halaman " + PERMENKES_FILE + " (maksimal " + str(MARKER_SCAN_PAGES) + " halaman pertama) ...")
        hits, total = scan_markers(pm, MARKER_SCAN_PAGES)
        start, how = pick_lampiran_start(hits, args.lampiran_start)
        (OUT / "permenkes_structure_scan.json").write_text(json.dumps({"file": PERMENKES_FILE, "halaman_total": total, "halaman_scan": MARKER_SCAN_PAGES, "hits": hits, "lampiran_start": start, "cara_deteksi": how}, ensure_ascii=False, indent=2), encoding="utf-8")
        for h in hits:
            log("  hal " + str(h["halaman"]).rjust(4) + " : " + h["marker"])
        if start:
            log("Awal Lampiran Regional 1 terdeteksi: halaman " + str(start) + " (" + how + ")")
        else:
            log("Awal Lampiran Regional 1 tidak terdeteksi otomatis - pakai --lampiran-start <halaman>")
    log("PROBE selesai.")
    return 0


def cmd_test(args):
    ensure_dirs()
    converter = make_converter()
    use_vlm = not args.no_vlm
    rows = []
    log("TEST 1/3: file kecil penuh - " + TEST_SMALL_FILE)
    p = CORPUS / TEST_SMALL_FILE
    if not p.exists():
        log("File test tidak ditemukan: " + str(p))
        return 1
    s = extract_document(converter, p, None, slugify(TEST_SMALL_FILE), TEST_SMALL_FILE, args.table_rows, use_vlm)
    rows.append((TEST_SMALL_FILE, "semua", "-", s["detik"], s["teks"], s["tabel"], s["chunk_tabel"], s["visual"], s["vlm"], s["vlm_cache"], s["output"]))

    log("TEST 2/3: halaman grafik DJSN - " + TEST_CHART_FILE + " hal " + str(TEST_CHART_PAGES[0]) + "-" + str(TEST_CHART_PAGES[1]))
    p = CORPUS / TEST_CHART_FILE
    s2 = extract_document(converter, p, TEST_CHART_PAGES, slugify(TEST_CHART_FILE) + "_grafik", TEST_CHART_FILE, args.table_rows, use_vlm)
    rows.append((TEST_CHART_FILE, str(TEST_CHART_PAGES[0]) + "-" + str(TEST_CHART_PAGES[1]), TEST_CHART_PAGES[1] - TEST_CHART_PAGES[0] + 1, s2["detik"], s2["teks"], s2["tabel"], s2["chunk_tabel"], s2["visual"], s2["vlm"], s2["vlm_cache"], s2["output"]))

    pm = CORPUS / PERMENKES_FILE
    hits, total = scan_markers(pm, MARKER_SCAN_PAGES)
    start, how = pick_lampiran_start(hits, args.lampiran_start)
    if not start:
        log("TEST 3/3 DILEWATI: awal Lampiran Regional 1 tidak terdeteksi. Jalankan 'probe' dulu atau pakai --lampiran-start.")
    else:
        rng = (start, start + args.permenkes_test_pages - 1)
        log("TEST 3/3: " + str(args.permenkes_test_pages) + " halaman tabel Permenkes - hal " + str(rng[0]) + "-" + str(rng[1]) + " (" + how + ")")
        s3 = extract_document(converter, pm, rng, slugify(PERMENKES_FILE) + "_tabel", PERMENKES_FILE, args.table_rows, use_vlm)
        rows.append((PERMENKES_FILE, str(rng[0]) + "-" + str(rng[1]), rng[1] - rng[0] + 1, s3["detik"], s3["teks"], s3["tabel"], s3["chunk_tabel"], s3["visual"], s3["vlm"], s3["vlm_cache"], s3["output"]))
    write_benchmark(rows, ["Mode: TEST (verifikasi pra-batch)."])
    log("TEST selesai. Benchmark: data/processed/benchmark_tahap4.md")
    for r in rows:
        show_output(r[10])
    return 0


def cmd_run(args):
    ensure_dirs()
    converter = make_converter()
    use_vlm = not args.no_vlm
    manifest = load_manifest()
    rows = []
    t_all = time.time()
    log("Urutan ekstraksi: 7 dokumen ringan dulu; Permenkes 3/2023 (Batang Tubuh + Lampiran Regional 1) diproses TERAKHIR sesuai arahan Falah.")
    only = (getattr(args, "only", "") or "").strip()
    for f in FULL_SCOPE_FILES:
        if only and only.lower() not in f.lower():
            continue
        p = CORPUS / f
        if not p.exists():
            log("LEWAT (tidak ada): " + f)
            continue
        total_pages = pdf_page_count(p)
        log("EKSTRAK (penuh): " + f + " (" + str(total_pages) + " hal)")
        s = extract_document(converter, p, None, slugify(f), f, args.table_rows, use_vlm)
        rec = {
            "file": f,
            "halaman_total": total_pages,
            "halaman_diproses": total_pages,
            "rentang": "1-" + str(total_pages),
            "status": "EXTRACTED",
            "sisa": None,
            "output_md": s["output"],
            "statistik": s,
            "waktu_detik": s["detik"],
            "diekstrak": now(),
        }
        upsert(manifest, rec)
        rows.append((f, "1-" + str(total_pages), total_pages, s["detik"], s["teks"], s["tabel"], s["chunk_tabel"], s["visual"], s["vlm"], s["vlm_cache"], s["output"]))
        save_manifest(manifest)
    pm = CORPUS / PERMENKES_FILE
    if pm.exists() and (not only or only.lower() in PERMENKES_FILE.lower()):
        hits, total = scan_markers(pm, MARKER_SCAN_PAGES)
        start, how = pick_lampiran_start(hits, args.lampiran_start)
        if not start:
            log("PERINGATAN: awal Lampiran Regional 1 tidak terdeteksi. Permenkes DILEWATI - jalankan probe lalu pakai --lampiran-start.")
            rec = {"file": PERMENKES_FILE, "halaman_total": total, "halaman_diproses": 0, "status": "QUEUED_NEXT_BATCH", "catatan": "batas Lampiran Regional 1 belum terdeteksi", "diekstrak": now()}
            upsert(manifest, rec)
            save_manifest(manifest)
        else:
            body_end = min(start - 1, args.body_max)
            rng1 = (1, body_end)
            rng2 = (start, start + args.lampiran_pages - 1)
            log("EKSTRAK Permenkes Batang Tubuh hal 1-" + str(body_end) + " + Lampiran Regional 1 hal " + str(start) + "-" + str(rng2[1]))
            s1 = extract_document(converter, pm, rng1, slugify(PERMENKES_FILE) + "_batang_tubuh", PERMENKES_FILE, args.table_rows, use_vlm)
            s2 = extract_document(converter, pm, rng2, slugify(PERMENKES_FILE) + "_lampiran_regional_1", PERMENKES_FILE, args.table_rows, use_vlm)
            diproses = body_end + (rng2[1] - start + 1)
            rec = {
                "file": PERMENKES_FILE,
                "halaman_total": total,
                "halaman_diproses": diproses,
                "rentang": "batang tubuh 1-" + str(body_end) + "; lampiran regional 1 " + str(start) + "-" + str(rng2[1]),
                "status": "PARTIAL_EXTRACTED",
                "sisa": "hal " + str(rng2[1] + 1) + "-" + str(total) + " QUEUED_NEXT_BATCH (Iterasi 2)",
                "output_md": s1["output"] + " ; " + s2["output"],
                "statistik": {"batang_tubuh": s1, "lampiran_regional_1": s2},
                "waktu_detik": round(s1["detik"] + s2["detik"], 1),
                "deteksi_batas": how,
                "diekstrak": now(),
            }
            upsert(manifest, rec)
            rows.append((PERMENKES_FILE + " (batang tubuh)", "1-" + str(body_end), body_end, s1["detik"], s1["teks"], s1["tabel"], s1["chunk_tabel"], s1["visual"], s1["vlm"], s1["vlm_cache"], s1["output"]))
            rows.append((PERMENKES_FILE + " (lampiran reg. 1)", str(start) + "-" + str(rng2[1]), rng2[1] - start + 1, s2["detik"], s2["teks"], s2["tabel"], s2["chunk_tabel"], s2["visual"], s2["vlm"], s2["vlm_cache"], s2["output"]))
    save_manifest(manifest)
    total_time = round(time.time() - t_all, 1)
    extra = [
        "Mode: RUN (batch penuh Iterasi 1). Total waktu " + str(total_time) + " detik.",
        "Cakupan korpus: Perpres 59/2024, PerBPJS 1/2024, Lap. Bulanan DJSN 12/2024, Lap. Triwulanan DJSN 2025 Q1-Q4, Permenkes 3/2023 (Batang Tubuh + " + str(args.lampiran_pages) + " hal pertama Lampiran Regional 1).",
    ]
    write_benchmark(rows, extra)
    log("RUN selesai dalam " + str(total_time) + " detik.")
    print(NL + "===== RINGKASAN MANIFEST =====")
    for d in manifest["dokumen"]:
        extra_s = ""
        if d.get("sisa"):
            extra_s = " | sisa: " + str(d.get("sisa"))
        print(" - " + str(d.get("file")).ljust(46) + " | " + str(d.get("status")).ljust(18) + " | " + str(d.get("halaman_diproses")) + "/" + str(d.get("halaman_total")) + " hal" + extra_s)
    return 0


def main():
    quiet_docling_logs()
    load_env()
    ap = argparse.ArgumentParser(description="Ekstraksi korpus BPJS/DJSN - Tahap 4 Iterasi 1")
    ap.add_argument("mode", choices=["probe", "test", "run"])
    ap.add_argument("--lampiran-start", type=int, default=None, help="nomor halaman awal Lampiran Regional 1 (override deteksi otomatis)")
    ap.add_argument("--lampiran-pages", type=int, default=LAMPIRAN_PAGES_DEFAULT, help="jumlah halaman Lampiran Regional 1 yang diproses (default 50)")
    ap.add_argument("--body-max", type=int, default=BODY_PAGES_MAX, help="batas aman halaman Batang Tubuh Permenkes (default 120)")
    ap.add_argument("--table-rows", type=int, default=TABLE_ROWS_PER_CHUNK, help="maksimal baris data per potongan tabel (default 20)")
    ap.add_argument("--permenkes-test-pages", type=int, default=3)
    ap.add_argument("--only", default="", help="proses satu dokumen saja (cocokkan sebagian nama file), mis. --only lap_Q1")
    ap.add_argument("--no-vlm", action="store_true", help="lewati pemanggilan VLM (debug saja)")
    args = ap.parse_args()
    log("Mode: " + args.mode + " | Batch: Iterasi 1 | Working dir: " + str(BASE))
    if args.mode == "probe":
        return cmd_probe(args)
    if args.mode == "test":
        return cmd_test(args)
    return cmd_run(args)


if __name__ == "__main__":
    sys.exit(main())
