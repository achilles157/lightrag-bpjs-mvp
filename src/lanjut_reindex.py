#!/usr/bin/env python3
"""
lanjut_reindex.py - Lanjutkan re-index Iterasi 1 yang terputus oleh kuota harian.

Latar (17 Des 2026 ~22.20 WIB): re-index (Q2 lead) terhenti karena kuota embedding
HARIAN ketiga project Gemini habis (1000 permintaan/hari/project; reset ~14.40 WIB
18 Des). Status DB saat berhenti: peraturan & perpres PROCESSED (chunking baru),
monthly_report FAILED (gagal saat flush vektor), lap_q1 PROCESSING (terputus),
dan 6 dokumen lain belum di-insert.

Urutan kerja script ini:
  1. reset dokumen status failed/processing -> pending (dedup LightRAG menolak insert
     ulang nama file yang barisnya sudah ada, jadi dokumen lama HARUS lewat reset),
  2. insert dokumen yang belum punya baris (ainsert + rebalance_chunks terbaru),
  3. jalankan pipeline sampai semua PENDING selesai.

Pakai (setelah kuota harian pulih):
    python src/lanjut_reindex.py
"""
import asyncio
import sys
from datetime import datetime
from pathlib import Path

import psycopg2

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from src.ingest_iter1 import (            # noqa: E402
    CHUNK_BOUNDARY,
    DOCS,
    doc_id_for,
    rebalance_chunks,
)
from src.rag_engine import create_rag, pg_conn_kwargs   # noqa: E402

RINGKAS = BASE / "data" / "processed" / "lanjut_reindex.json"


def reset_dan_jaminkan(target_ids):
    """Reset dokumen non-processed ke pending; kembalikan (id_baris, status_sebelum)."""
    conn = psycopg2.connect(**pg_conn_kwargs())
    cur = conn.cursor()
    cur.execute("SELECT id, status FROM LIGHTRAG_DOC_STATUS")
    sebelum = dict(cur.fetchall())
    cur.execute(
        """UPDATE LIGHTRAG_DOC_STATUS SET status = %s, error_msg = %s
           WHERE id = ANY(%s) AND status <> %s""",
        ("pending", "", target_ids, "processed"),
    )
    n_reset = cur.rowcount
    conn.commit()
    cur.execute("SELECT id, status FROM LIGHTRAG_DOC_STATUS")
    sesudah = dict(cur.fetchall())
    conn.close()
    print(f"[lanjut] reset {n_reset} dokumen ke pending", flush=True)
    for i, s in sesudah.items():
        print(f"        {s:11} {i}", flush=True)
    return sebelum, sesudah


async def main():
    print("=== LANJUT RE-INDEX ITERASI 1 ===", flush=True)
    target = [doc_id_for(n) for n in DOCS]
    sebelum, sesudah = reset_dan_jaminkan(target)

    rag = create_rag()
    await rag.initialize_storages()
    masuk = 0
    try:
        sudah = set(sesudah.keys())
        for name in DOCS:
            did = doc_id_for(name)
            p = BASE / "data" / "processed" / name
            if did in sudah:
                print(f"SKIP (baris sudah ada, diproses pipeline): {name}", flush=True)
                continue
            text = rebalance_chunks(p.read_text(encoding="utf-8"))
            print(f"MULAI: {name} ({len(text)} karakter)", flush=True)
            await rag.ainsert(
                text,
                split_by_character=CHUNK_BOUNDARY,
                split_by_character_only=False,
                ids=[did],
                file_paths=[str(p)],
            )
            masuk += 1
            print(f"SELESAI insert: {name}", flush=True)
        await rag.apipeline_process_enqueue_documents()
        counts = await rag.get_processing_status()
        print(f"[lanjut] status akhir: {counts}", flush=True)
    finally:
        await rag.finalize_storages()

    RINGKAS.write_text(
        "{" + f"\"waktu\": \"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\", \"insert_baru\": {masuk}, \"status_akhir\": {dict(counts)}" + "}",
        encoding="utf-8",
    )


if __name__ == "__main__":
    asyncio.run(main())