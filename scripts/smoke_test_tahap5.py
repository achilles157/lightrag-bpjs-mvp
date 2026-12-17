#!/usr/bin/env python3
"""
smoke_test_tahap5.py - Uji indeks 1 dokumen terkecil sebelum batch penuh (Tahap 5).

Target verifikasi (menurut handoff lead):
- 0 error dimensi pgvector (tabel vektor dibuat 1536d)
- 1 dokumen berstatus PROCESSED di PGDocStatusStorage
- file .graphml terbentuk di rag_storage/
"""
import asyncio
import hashlib
import sys
import time
from pathlib import Path

import psycopg2

BASE = Path(__file__).resolve().parent.parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from src.rag_engine import CHUNK_BOUNDARY, create_rag, pg_conn_kwargs

DOC = BASE / "data" / "processed" / "peraturan-bpjs-kesehatan-no-1-tahun-2024.md"


async def main() -> None:
    print("=== SMOKE TEST TAHAP 5: indeks 1 dokumen terkecil ===")
    text = DOC.read_text(encoding="utf-8")
    print(f"Dokumen : {DOC}")
    print(f"Panjang : {len(text)} karakter, penanda chunk: {text.count(CHUNK_BOUNDARY)}")

    rag = create_rag()
    await rag.initialize_storages()
    try:
        t0 = time.time()
        doc_id = "doc-" + hashlib.md5(DOC.name.encode("utf-8")).hexdigest()
        await rag.ainsert(
            text,
            split_by_character=CHUNK_BOUNDARY,
            split_by_character_only=False,
            ids=[doc_id],
            file_paths=[str(DOC)],
        )
        dt = time.time() - t0
        print(f"[1] Indexing selesai dalam {dt:.1f}s")
        counts = await rag.get_processing_status()
        print(f"[2] get_processing_status(): {counts}")
    finally:
        await rag.finalize_storages()

    print("[3] Verifikasi langsung ke PostgreSQL :5433 ...")
    conn = psycopg2.connect(**pg_conn_kwargs())
    cur = conn.cursor()
    cur.execute("SELECT id, status FROM LIGHTRAG_DOC_STATUS")
    print("    LIGHTRAG_DOC_STATUS:", cur.fetchall() or "(kosong)")
    cur.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE 'LIGHTRAG_%' ORDER BY 1")
    tables = [r[0] for r in cur.fetchall()]
    for t in tables:
        cur.execute(f"SELECT count(*) FROM {t}")
        print(f"    {t}: {cur.fetchone()[0]} baris")
    for t in tables:
        cur.execute("SELECT column_name FROM information_schema.columns WHERE table_name = %s AND udt_name = 'vector'", (t,))
        col = cur.fetchone()
        if col:
            cur.execute(f"SELECT vector_dims({col[0]}) FROM {t} LIMIT 1")
            dim = cur.fetchone()
            print(f"    {t}: kolom {col[0]} -> dimensi vektor = {dim[0] if dim else '(belum ada baris)'}")
    conn.close()

    graphs = sorted((BASE / "rag_storage").glob("*.graphml"))
    print(f"[4] File .graphml di rag_storage/: {[g.name for g in graphs] or '(belum ada)'}")


if __name__ == "__main__":
    asyncio.run(main())

