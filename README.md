# LightRAG BPJS MVP

MVP sistem **LightRAG** untuk korpus regulasi & laporan **BPJS Kesehatan / DJSN**
- proyek magang Data Scientist, Tim Agentic AI (eksekusi di Lenovo ThinkPad T470s, CPU-only).

![Blueprint Pipeline LightRAG v4](docs/03_Blueprint_Pipeline_LightRAG_Minimalis_v4.png)

## Arsitektur (v4, disetujui mentor)

- Satu pipeline `LightRAG.ainsert()` : **Full Knowledge Graph + Vector** (tanpa bypass Vector-Only).
- PostgreSQL 16 + pgvector (Docker, TANPA Apache AGE) untuk `PGKVStorage`, `PGVectorStorage`,
  dan `PGDocStatusStorage` -> mendukung mekanisme **Checkpoint & Resume** antar batch.
- Graph storage memakai **NetworkXStorage** lokal (`rag_storage/`) - ringan untuk CPU-only,
  dan bisa dibuka di WebUI LightRAG port `9621`.
- LLM & Embedding: **Google Gemini API** (AI Studio), mode hemat kuota
  (`entity_extract_max_gleaning=0`, konkurensi rendah 1-2, exponential backoff untuk error 429).
- Pipeline ekstraksi (Tahap 4): **Docling CPU** (`do_ocr=False`) + deteksi layout/chart/figure
  + VLM selektif + header-preserving table chunking (delimiter `<!-- CHUNK_BOUNDARY -->`).

## Isi repositori

| Path | Isi |
|---|---|
| `docker-compose.yml` | Service PostgreSQL 16 + pgvector (port host **5433** -> container 5432) |
| `requirements.txt` | Dependensi inti LightRAG (versi dipin; `lightrag-hku==1.5.8`, `google-genai==2.34.0`) |
| `requirements-extraction.txt` | Dependensi tambahan Tahap 4 (`docling==2.159.0`, `torch==2.15.0+cpu`, `pypdfium2`, `pillow`, `pandas`, `httpx`) - dipisah agar pengguna LightRAG saja tidak perlu mengunduh Torch |
| `.env.example` | Template konfigurasi. Kredensial asli ada di `.env` (tidak di-commit ke Git) |
| `docs/` | Gambar blueprint pipeline |
| `scripts/check_env.py` | Verifikasi koneksi: PostgreSQL, ekstensi vector, Gemini LLM & Embedding |
| `src/rag_engine.py` | Mesin inti Tahap 5: `create_rag()` (3 storage PG + NetworkX), wrapper Gemini (LLM `gemini-3.5-flash-lite`, embedding `gemini-embedding-001` 1536d + L2), key-pool 3 API key rotasi + cooling 429, TPM guard & pacing, prompt domain + `STRICT_GROUNDING_PROMPT` |
| `src/ingest_iter1.py` | Indexing penuh Iterasi 1 (`LightRAG.ainsert()`), resumable, doc-id = md5(nama file), rebalance tabel berheader |
| `src/recover_tahap5.py` | Pemulihan bila run terputus: hapus penanda `dup-*`, reset failed/processing -> pending, lalu jalankan pipeline (tanpa insert ulang) |
| `src/verify_tahap5.py` | Verifikasi Tahap 5: statistik PG (tabel + dimensi vektor), statistik graf `.graphml`, 3 query uji (hybrid & mix) + laporan markdown |
| `scripts/extract_iterasi1.py` | Pipeline ekstraksi & preprocessing korpus - mode `probe` / `test` / `run` |
| `scripts/download_docling_models.py` | Unduh model AI Docling (retry + resume progres) |
| `scripts/benchmark_vlm.py`, `scripts/probe_vlm_model.py` | Uji banding kualitas & latency model VLM |
| `data/processed/` | Output Tahap 4 (markdown bersih, `batch_manifest.json`, `figures/`) - terisi saat pipeline dijalankan |
| `data/raw/` | Salinan dokumen PDF mentah (bila diperlukan) |
| `rag_storage/` | Working dir LightRAG: graf NetworkX (`.graphml`) + anchor konfigurasi (KV/Vector/DocStatus disimpan di PostgreSQL) - terisi mulai Tahap 5 |

## Setup (urutan)

**1) Konfigurasi** - salin template, lalu isi kredensial:

```
cp .env.example .env
# isi GEMINI_API_KEY (https://aistudio.google.com/apikey) dan kredensial PostgreSQL
```

**2) Nyalakan database PostgreSQL** (pastikan Docker Desktop berjalan):

```
docker compose up -d
docker compose exec postgres psql -U lightrag_user -d lightrag_bpjs -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

> Catatan: port host dipetakan ke **5433** karena 5432 sudah dipakai PostgreSQL lain
> pada mesin pengembangan (solusi mengikuti tabel troubleshooting modul proyek).

**3) Buat virtual environment & instal dependensi:**

```
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt              # inti LightRAG (wajib)
pip install "lightrag-hku[api]==1.5.8"   # hanya bila ingin WebUI :9621 (atau pasang manual: fastapi uvicorn python-multipart pyjwt bcrypt aiofiles)
pip install torch --index-url https://download.pytorch.org/whl/cpu   # hemat ~2 GB: versi CPU
pip install -r requirements-extraction.txt  # khusus pipeline ekstraksi Tahap 4
```

**4) Verifikasi koneksi** (PostgreSQL, pgvector, Gemini LLM & Embedding):

```
python scripts/check_env.py
```

**5) Pipeline ekstraksi Tahap 4** (butuh kredensial + model Docling terunduh):

```
python scripts/download_docling_models.py
python scripts/extract_iterasi1.py probe     # inventaris korpus + deteksi batas dokumen
python scripts/extract_iterasi1.py test      # uji pra-batch (file kecil + chart + tabel)
python scripts/extract_iterasi1.py run       # batch penuh sesuai cakupan Iterasi 1
```

## Status

- **Tahap 1-3** (environment, database, verifikasi koneksi): SELESAI - check_env 6/6 tes hijau.
- **Tahap 4** (ekstraksi & preprocessing korpus Iterasi 1): SELESAI - 7/8 dokumen `EXTRACTED`
  + Permenkes 3/2023 `PARTIAL_EXTRACTED` (81/721 halaman; sisa dicatat `QUEUED_NEXT_BATCH`).
- **Tahap 5** (indexing LightRAG Iterasi 1): SELESAI - **9/9 dokumen PROCESSED** (37 menit, runtime 17 Des 2026),
  graf NetworkX 1.329 node / 1.397 edge, semua vektor 1536d, 0 baris `dup-*`.
  Catatan audit 17 Des: penolakan query di `verify_tahap5.py` sebelumnya disebabkan oleh parameter `system_prompt=STRICT_GROUNDING_PROMPT`
  yang menimpa placeholder `{context_data}`/`{content_data}`; sudah diperbaiki ke `QueryParam(..., user_prompt=STRICT_GROUNDING_PROMPT)`
  (menunggu verifikasi ulang setelah Docker dinyalakan). Verifikasi sebelumnya: `DOKUMENTASI/LAPORAN_VERIFIKASI_TAHAP_5_2026-12-17.md`.

---

> Korpus PDF, laporan progres, dan modul belajar **tidak disertakan** di repositori ini
> (berada di workspace lokal: ukuran besar dan memuat dokumen berhak cipta).

