#!/usr/bin/env python3
"""
recover_tahap5.py - Pemulihan ingest Tahap 5 (lanjutan dari run yang terputus).

Kenapa perlu script ini (bukan sekadar python src/ingest_iter1.py):
LightRAG 1.5.8 memperlakukan insert ulang file yang baris doc_status-nya SUDAH ada
(apa pun statusnya, termasuk 'failed') sebagai duplikat nama file -> hanya membuat
baris penanda 'dup-*' yang gagal ("File name already exists"), dokumen TIDAK diproses.
Jalur resmi LightRAG untuk mencoba lagi dokumen gagal/terputus adalah:
  (1) hapus baris penanda 'dup-*' (artefak, tanpa data),
  (2) reset status failed/processing/parsing/analyzing -> pending untuk 9 dokumen
      Iterasi 1 (sambil menyimpan chunks_list lama supaya pipeline purge dulu),
  (3) jalankan pipeline (auto-resume membaca status PENDING dari storage).
Dokumen yang sudah PROCESSED tidak disentuh; doc-id stabil = md5(nama file).

Pakai:  python src/recover_tahap5.py            (jalankan dari folder repo)
"""
import asyncio
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import psycopg2

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from src.rag_engine import create_rag, pg_conn_kwargs          # noqa: E402
from src.ingest_iter1 import DOCS, doc_id_for                  # noqa: E402

RINGKAS = BASE / "data" / "processed" / "recover_tahap5.json"


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def bersihkan_dan_reset() -> dict:
    """Hapus penanda dup-* dan reset dokumen Iterasi 1 yang belum PROCESSED."""
    conn = psycopg2.connect(**pg_conn_kwargs())
    cur = conn.cursor()
    cur.execute("SELECT id, status FROM LIGHTRAG_DOC_STATUS ORDER BY id")
    sebelum = dict(cur.fetchall())

    target = [doc_id_for(n) for n in DOCS]
    dup = [i for i in sebelum if i.startswith("dup-")]

    cur.execute("DELETE FROM LIGHTRAG_DOC_STATUS WHERE id LIKE 'dup-%'")
    n_status = cur.rowcount
    for tbl in ("LIGHTRAG_DOC_FULL", "LIGHTRAG_DOC_CHUNKS"):
        try:
            col = "id" if tbl == "LIGHTRAG_DOC_FULL" else "full_doc_id"
            cur.execute(f"DELETE FROM {tbl} WHERE {col} LIKE 'dup-%'")
        except psycopg2.errors.UndefinedColumn:
            conn.rollback()
            cur = conn.cursor()

    # reset hanya dokumen milik batch Iterasi 1 yang belum processed
    cur.execute(
        """UPDATE LIGHTRAG_DOC_STATUS
           SET status = 'pending', error_msg = ''
           WHERE id = ANY(%s) AND status <> 'processed'""",
        (target,),
    )
    n_reset = cur.rowcount
    conn.commit()

    cur.execute("SELECT id, status FROM LIGHTRAG_DOC_STATUS ORDER BY id")
    sesudah = dict(cur.fetchall())
    conn.close()

    print(f"[recover] {len(dup)} baris penanda dup-* dihapus (doc_status: {n_status})", flush=True)
    for d in dup:
        print(f"           - {d} (sebelumnya: {sebelum.get(d)})", flush=True)
    print(f"[recover] {n_reset} dokumen direset ke pending untuk diproses ulang", flush=True)
    print("[recover] status sekarang:", flush=True)
    for i, s in sesudah.items():
        print(f"           {s:11} {i}", flush=True)
    return {"sebelum": sebelum, "sesudah": sesudah, "dup_dihapus": dup, "n_reset": n_reset}


async def main() -> None:
    t0 = time.time()
    print("=== RECOVERY INDEXING ITERASI 1 (Tahap 5) ===", flush=True)
    info = bersihkan_dan_reset()

    rag = create_rag()
    await rag.initialize_storages()
    try:
        # auto-resume: pipeline membaca status PENDING dari storage
        await rag.apipeline_process_enqueue_documents()
        counts = await rag.get_processing_status()
        print(f"[recover] status akhir: {counts}", flush=True)
    finally:
        await rag.finalize_storages()

    durasi = round(time.time() - t0, 1)
    ringkas = {
        "waktu": now(),
        "detik": durasi,
        "n_reset": info["n_reset"],
        "dup_dihapus": info["dup_dihapus"],
        "status_akhir": counts,
    }
    RINGKAS.write_text(json.dumps(ringkas, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== RECOVERY SELESAI {durations_str(durasi)} | ringkasan -> {RINGKAS.name} ===", flush=True)


def durations_str(s: float) -> str:
    return f"{s:.1f}s ({s / 60:.1f} menit)"


if __name__ == "__main__":
    asyncio.run(main())
