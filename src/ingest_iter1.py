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


_TOKENIZER = None


def _get_tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        try:
            from lightrag.utils import TiktokenTokenizer
            _TOKENIZER = TiktokenTokenizer()
        except Exception:
            _TOKENIZER = False
    return _TOKENIZER


def est_tokens(s: str) -> int:
    """Hitung token akurat memakai TiktokenTokenizer LightRAG (fallback: len // 2)."""
    tok = _get_tokenizer()
    if tok:
        return len(tok.encode(s))
    return len(s) // 2


def _is_table_sep(line: str) -> bool:
    s = line.strip()
    if "|" not in s:
        return False
    polos = s.replace("|", "").replace("-", "").replace(":", "").replace(" ", "")
    return polos == "" and "-" in s


def rebalance_chunks(text: str, max_tokens: int = 950) -> str:
    """Pecah potongan delimiter tabel berheader yang melebihi max_tokens (tiktoken)
    menjadi sub-potongan dengan caption + header kolom DIULANG, sambil memisahkan
    teks narasi sesudah tabel agar tidak pernah tertempeli header tabel."""
    parts = text.split(CHUNK_BOUNDARY)
    hasil = []
    for part in parts:
        s = part.strip(chr(10))
        if not s.strip():
            continue
        lines = s.split(chr(10))
        idx = 0
        while idx < len(lines) and not lines[idx].lstrip().startswith("|"):
            idx += 1
        # Hanya proses sebagai tabel bila benar-benar ada baris | + separator |---|
        if idx + 1 >= len(lines) or not _is_table_sep(lines[idx + 1]):
            hasil.append(s)
            continue
        t_end = idx + 2
        while t_end < len(lines) and lines[t_end].lstrip().startswith("|"):
            t_end += 1
        pre = lines[:idx]
        header = lines[idx : idx + 2]
        data = lines[idx + 2 : t_end]
        post = lines[t_end:]

        table_block = chr(10).join(pre + header + data)
        if est_tokens(table_block) <= max_tokens or not data:
            hasil.append(table_block)
        else:
            cur: list[str] = []
            for row in data:
                candidate = chr(10).join(pre + header + cur + [row])
                if cur and est_tokens(candidate) > max_tokens:
                    hasil.append(chr(10).join(pre + header + cur))
                    cur = [row]
                else:
                    cur.append(row)
            if cur:
                hasil.append(chr(10).join(pre + header + cur))

        post_text = chr(10).join(post).strip()
        if post_text:
            hasil.append(post_text)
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

