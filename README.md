# LightRAG BPJS MVP

MVP sistem **LightRAG** untuk korpus regulasi & laporan **BPJS Kesehatan / DJSN**.
Proyek magang Data Scientist - Tim Agentic AI.

## Struktur folder (rapi: kode vs dokumentasi dipisah)

| Path | Isi |
|---|---|
| `.env` | Konfigurasi rahasia & koneksi (Gemini API key, PostgreSQL). Tidak di-commit ke Git. |
| `.gitignore` | Mengabaikan `.env`, `.venv/`, `pgdata/`, cache Python, output pipeline. |
| `docker-compose.yml` | Menjalankan PostgreSQL 16 + pgvector lewat Docker. |
| `requirements.txt` | Daftar dependensi Python (dipin versinya). |
| `scripts/` | Kode bantu (`check_env.py`, ...). |
| `data/raw/` | Salinan dokumen PDF mentah korpus BPJS/DJSN (bila diperlukan). |
| `data/processed/` | TARGET output Tahap 4 (dipakai mulai Tahap 4). |
| `rag_storage/` | Output LightRAG: graph NetworkX, KV store, dll. |
| `tmp/` | File kerja sementara (gitignored, aman dihapus). |
| `DOKUMENTASI/` | **Semua materi belajar, catatan, laporan & modul** - lihat `DOKUMENTASI/README.md` |

## Mulai belajar

- Modul interaktif (HTML): `DOKUMENTASI/MODUL_BELAJAR/index.html` - buka di browser, offline.
- Modul versi Markdown: `DOKUMENTASI/MODUL_MARKDOWN/README.md` - lengkap, Level 0-4 + glosarium + kuis.
- Versi ringkas satu file: `DOKUMENTASI/MODUL_BELAJAR_LIGHTRAG.html` - untuk dilihat cepat.

## Arsitektur (v4, disetujui mentor)

- Satu pipeline `LightRAG.ainsert()` : **Full Knowledge Graph + Vector** (tanpa bypass Vector-Only).
- PostgreSQL 16 + pgvector (Docker) untuk `PGKVStorage`, `PGVectorStorage`, `PGDocStatusStorage`
  -> mendukung mekanisme **Checkpoint & Resume** antar batch.
- Graph storage lokal **NetworkXStorage** (ringan untuk CPU-only; bisa dibuka di WebUI LightRAG port 9621).
- LLM & Embedding: **Google Gemini API** (AI Studio), mode hemat kuota
  (`entity_extract_max_gleaning=0`, konkurensi rendah 1-2, exponential backoff untuk error 429).

## Langkah setup (dijalankan dari folder ini)

**1) Isi API key Gemini** di file `.env` (dapatkan di https://aistudio.google.com/apikey).

**2) Nyalakan database PostgreSQL** (pastikan Docker Desktop sudah berjalan).
Catatan: port 5432 di Windows sudah dipakai PostgreSQL 17 lokal (MagangHub),
jadi container Docker dipetakan ke port host **5433** (di dalam container tetap 5432).

```
docker compose up -d
docker compose exec postgres psql -U lightrag_user -d lightrag_bpjs -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

**3) Buat virtual environment Python & instal dependensi:**

```
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**4) Verifikasi koneksi (PostgreSQL, pgvector, Gemini LLM & Embedding):**

```
python scripts/check_env.py
```

## Status & tahap berikutnya

- **Tahap 3** (setup environment & verifikasi koneksi): SELESAI - check_env 6/6 tes hijau.
- **Tahap 4** (SELESAI Selasa 16 Des 2026): extraction layer - Docling CPU (do_ocr=False) +
  layout/chart detection + VLM selektif (gemini-3.5-flash-lite, cadangan 3.1-flash-lite) + header-preserving
  table chunking. Hasil: 7/8 dokumen EXTRACTED + Permenkes PARTIAL_EXTRACTED (81/721 hal, sisa
  QUEUED_NEXT_BATCH). Detail: data/processed/batch_manifest.json + benchmark_tahap4.md + DOKUMENTASI/LAPORAN_PENGEMBANGAN_2026-12-16.md.
- **Kamis 17 Des**: integrasi LightRAG + 4 storage, indeks penuh Iterasi 1, uji mode hybrid/mix di WebUI 9621.
- **Jumat 18 Des (Checkpoint 1)**: Golden QA 15-20 soal, evaluasi 5 mode query, laporan ke mentor.
