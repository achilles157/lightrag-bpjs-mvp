#!/usr/bin/env python3
"""
ingest_iter1.py - Indexing penuh Iterasi 1 (Tahap 5).

- Resumable : dokumen yang sudah PROCESSED di PGDocStatusStorage di-skip.
- ID stabil  : doc-id = md5(nama file) -> aman untuk re-run.
- Delimiter  : hormati <!-- CHUNK_BOUNDARY --> (split_by_character) + rebalance
              potongan tabel berheader agar tidak terpotus di tengah.
- Waktu     : dicatat per dokumen ke data/processed/ingest_tahap5.json.

Pakai (folder 06_lightrag-bpjs-mvp, .venv aktif):
    python src/ingest_iter1.py
"""
import asyncio
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import psycopg2

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.rag_engine import CHUNK_BOUNDARY, create_rag, pg_conn_kwargs

BASE = Path(__file__).resolve().parent.parent
LOG = BASE / "data" / "processed" / "ingest_tahap5.json"

DOCS = [
    "peraturan-bpjs-kesehatan-no-1-tahun-2024.md",
    "perpres_nomor_59_tahun_2024.md",
    "monthly_report_jkn_12_2024.md",
    "lap_q1-2025.md",
    "lap_q2-2025.md",
    "lap_q3-2025.md",
    "lap_q4-2025.md",
    "permenkes_nomor_3_tahun_2023_batang_tubuh.md",
    "permenkes_nomor_3_tahun_2023_lampiran_regional_1.md",
]


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def doc_id_for(name: str) -> str:
    return "doc-" + hashlib.md5(name.encode("utf-8")).hexdigest()


def est_tokens(s: str) -> int:
    return len(s) // 4


def rebalance_chunks(text: str, max_tokens: int = 1100) -> str:
    """Pecah potongan delimiter yang terlalu panjang (tabel berheader) menjadi
    sub-potongan dengan header kolom yang DIULANG, supaya F-chunker LightRAG
    tidak memutus tabel di tengah dan header tetap ada di setiap bagian."""
    parts = text.split(CHUNK_BOUNDARY)
    hasil = []
    for part in parts:
        s = part.strip(chr(10))
        if not s.strip():
            continue
        if est_tokens(s) <= max_tokens or not s.lstrip().startswith("|"):
            hasil.append(s)
            continue
        lines = s.split(chr(10))
        idx = 0
        while idx < len(lines) and not lines[idx].lstrip().startswith("|"):
            idx += 1
        pre = lines[:idx]
        header = []
        j = idx
        while j < len(lines):
            header.append(lines[j])
            polos = lines[j].replace("|", "").replace("-", "").replace(":", "").replace(" ", "")
            if polos == "":
                j += 1
                break
            j += 1
        data = lines[j:]
        cur = []
        for row in data:
            cur.append(row)
            if est_tokens(chr(10).join(pre + header + cur)) >= max_tokens:
                hasil.append(chr(10).join(pre + header + cur))
                cur = []
        if cur:
            hasil.append(chr(10).join(pre + header + cur))
    return (chr(10) + CHUNK_BOUNDARY + chr(10)).join(hasil)


def load_log() -> dict:
    if LOG.exists():
        try:
            return json.loads(LOG.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_log(d: dict) -> None:
    LOG.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")


def processed_ids() -> set:
    conn = psycopg2.connect(**pg_conn_kwargs())
    cur = conn.cursor()
    cur.execute("SELECT id FROM LIGHTRAG_DOC_STATUS WHERE status = 'processed'")
    ids = {r[0] for r in cur.fetchall()}
    conn.close()
    return ids


async def main() -> None:
    print("=== INDEXING PENUH ITERASI 1 (Tahap 5) ===", flush=True)
    log = load_log()
    t_all = time.time()
    rag = create_rag()
    await rag.initialize_storages()   # tabel PG dibuat di sini -> baru cek status
    sudah = processed_ids()
    try:
        for name in DOCS:
            p = BASE / "data" / "processed" / name
            doc_id = doc_id_for(name)
            if doc_id in sudah:
                print(f"SKIP (sudah PROCESSED): {name}", flush=True)
                log[doc_id] = {**log.get(doc_id, {}), "file": name, "status": "done"}
                save_log(log)
                continue
            text = p.read_text(encoding="utf-8")
            t0 = time.time()
            print(f"MULAI: {name} ({len(text)} karakter)", flush=True)
            await rag.ainsert(
                rebalance_chunks(text),
                split_by_character=CHUNK_BOUNDARY,
                split_by_character_only=False,
                ids=[doc_id],
                file_paths=[str(p)],
            )
            dt = time.time() - t0
            counts = await rag.get_processing_status()
            log[doc_id] = {"file": name, "detik": round(dt, 1), "status": "done", "waktu": now(), "status_counts": counts}
            save_log(log)
            print(f"SELESAI: {name} dalam {dt:.1f}s | counts={counts}", flush=True)
        counts = await rag.get_processing_status()
        print(f"Status akhir: {counts}", flush=True)
    finally:
        await rag.finalize_storages()
    print(f"=== TOTAL {time.time() - t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    asyncio.run(main())

