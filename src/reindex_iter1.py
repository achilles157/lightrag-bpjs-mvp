#!/usr/bin/env python3
"""
reindex_iter1.py - Re-index Iterasi 1 dengan chunking yang sudah diperbaiki (Q2 lead).

Kenapa hapus + insert ulang (bukan reset -> pending): pipeline resume membaca konten dari
doc_full di PG, jadi chunking baru tidak terpakai. Jalur yang benar = hapus dokumen
(purge chunk + KG) lalu insert ulang dari markdown dengan rebalance_chunks terbaru.

Langkah 1 (script ini): catat baseline + hapus 9 dokumen Iterasi 1.
Langkah 2 (setelah ini): python src/ingest_iter1.py   (insert ulang dari markdown)
"""
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
import psycopg2                                    # noqa: E402
from src.ingest_iter1 import DOCS, doc_id_for      # noqa: E402
from src.rag_engine import create_rag, pg_conn_kwargs  # noqa: E402

RINGKAS = BASE / "data" / "processed" / "reindex_tahap5.json"


def hitung_baseline() -> dict:
    conn = psycopg2.connect(**pg_conn_kwargs())
    cur = conn.cursor()
    cur.execute("SELECT status, count(*) FROM LIGHTRAG_DOC_STATUS GROUP BY status")
    status = dict(cur.fetchall())
    angka = {}
    for t in ("LIGHTRAG_DOC_CHUNKS", "LIGHTRAG_LLM_CACHE",
              "LIGHTRAG_VDB_ENTITY_gemini_embedding_001_1536d",
              "LIGHTRAG_VDB_RELATION_gemini_embedding_001_1536d",
              "LIGHTRAG_VDB_CHUNKS_gemini_embedding_001_1536d"):
        cur.execute(f"SELECT count(*) FROM {t}")
        angka[t.replace("gemini_embedding_001_1536d", "").lower()] = cur.fetchone()[0]
    conn.close()
    return {"status": status, "angka": angka}


async def main() -> None:
    print("=== RE-INDEX ITERASI 1 - LANGKAH 1 (baseline + hapus dokumen) ===", flush=True)
    baseline = hitung_baseline()
    print("[baseline]", baseline, flush=True)

    rag = create_rag()
    await rag.initialize_storages()
    dihapus = []
    try:
        sudah = set()
        conn = psycopg2.connect(**pg_conn_kwargs()); cur = conn.cursor()
        cur.execute("SELECT id, status FROM LIGHTRAG_DOC_STATUS")
        sudah = dict(cur.fetchall()); conn.close()
        for name in DOCS:
            did = doc_id_for(name)
            if did not in sudah:
                print(f"  (skip) {name} - baris status tidak ada", flush=True)
                continue
            try:
                res = await rag.adelete_by_doc_id(did)
                status = getattr(res, "status", None) or getattr(res, "status", "")
                print(f"  HAPUS {name} ({did[:18]}) -> {status}", flush=True)
                dihapus.append(name)
            except Exception as e:
                print(f"  GAGAL hapus {name}: {type(e).__name__}: {str(e)[:160]}", flush=True)
        counts = await rag.get_processing_status()
        print("[setelah hapus]", counts, flush=True)
    finally:
        await rag.finalize_storages()

    RINGKAS.write_text(json.dumps({
        "waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "baseline_sebelum_reindex": baseline,
        "dokumen_dihapus": dihapus,
        "status_setelah_hapus": dict(counts) if "counts" in dir() else {},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== LANGKAH 1 SELESAI ({len(dihapus)} dokumen dihapus) -> {RINGKAS.name} ===", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
