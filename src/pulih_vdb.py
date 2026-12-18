#!/usr/bin/env python3
"""
pulih_vdb.py - Pemulihan vektor DB setelah rebuild gagal karena kuota harian (18 Des).

Latar belakang: re-index Iterasi 1 selesai mengekstrak & merge (graf 1.508 node / 2.008 edge,
365 chunk di KV), tetapi rebuild vektor DB (lightrag-rebuild-vdb) drop tabel lalu gagal karena
kuota embedding HARIAN habis -> entities/relationships/chunks vdb KOSONG (bisa dipulihkan,
karena sumber = graf + text_chunks KV yang utuh).

Urutan:
  1. Tunggu kuota harian pulih (probe 1 panggilan embedding per key, tiap 5 menit, maks ~3 jam).
  2. Pilih key yang masih punya kuota -> jalankan lightrag-rebuild-vdb (opsi 4 = ALL).
  3. Consistency check -> harus semua "consistent".
  4. Tandai dokumen lampiran (status processing) -> processed (data sudah lengkap).
  5. Jalankan verify_tahap5.py untuk angka & query final.
  6. Tulis ringkasan ke data/processed/pemulihan_vdb.json.
"""
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
import psycopg2                                    # noqa: E402
from src.ingest_iter1 import DOCS, doc_id_for      # noqa: E402
from src.rag_engine import pg_conn_kwargs          # noqa: E402

RINGKAS = BASE / "data" / "processed" / "pemulihan_vdb.json"
VENV = BASE / ".venv" / "Scripts"
LOG = BASE / "tmp" / ("pulih_vdb_" + datetime.now().strftime("%H%M%S") + ".log")


def log(pesan: str) -> None:
    baris = datetime.now().strftime("%H:%M:%S") + " | " + pesan
    print(baris, flush=True)
    try:
        with LOG.open("a", encoding="utf-8") as f:
            f.write(baris + "\n")
    except Exception:
        pass


def baca_env() -> dict:
    env = {}
    for baris in (BASE / ".env").read_text(encoding="utf-8").splitlines():
        m = baris.strip()
        if not m or m.startswith("#") or "=" not in m:
            continue
        k, v = m.split("=", 1)
        v = v.split("#")[0].strip().strip('"').strip("'")
        env[k.strip()] = v
    return env


def probe_kuota(env: dict) -> str | None:
    """Kembalikan key pertama yang masih punya kuota embedding harian."""
    from google.genai import types
    import asyncio

    async def cek(kunci: str) -> bool:
        from google import genai
        c = genai.Client(api_key=kunci)
        try:
            await c.aio.models.embed_content(
                model=env.get("EMBEDDING_MODEL", "gemini-embedding-001"),
                contents=["cek kuota"],
                config=types.EmbedContentConfig(output_dimensionality=int(env.get("EMBEDDING_DIM", "1536"))),
            )
            return True
        except Exception as e:
            if "per day" in str(e) or "PerDay" in str(e):
                return False
            return True   # 503/429 menit: anggap bisa dicoba
    for nama in ("GEMINI_API_KEY", "GEMINI_API_KEY_2", "GEMINI_API_KEY_3"):
        k = env.get(nama, "").strip()
        if not k:
            continue
        if asyncio.run(cek(k)):
            return k
        log("  kuota HARIAN masih habis untuk " + nama)
    return None


def env_subprocess(env: dict, key: str) -> dict:
    e = dict(os.environ)
    e.update({k: v for k, v in env.items() if k.isupper()})
    e["EMBEDDING_BINDING_API_KEY"] = key
    e["LLM_BINDING_API_KEY"] = key
    e["EMBEDDING_BINDING"] = "gemini"
    e["LLM_BINDING"] = "gemini"
    e["EMBEDDING_DIM"] = env.get("EMBEDDING_DIM", "1536")
    e["LIGHTRAG_CONFIG_STORAGE"] = "PGKVStorage"
    e["LIGHTRAG_KV_STORAGE"] = "PGKVStorage"
    e["LIGHTRAG_VECTOR_STORAGE"] = "PGVectorStorage"
    e["LIGHTRAG_DOC_STATUS_STORAGE"] = "PGDocStatusStorage"
    e["LIGHTRAG_GRAPH_STORAGE"] = "NetworkXStorage"
    e["PYTHONIOENCODING"] = "utf-8"
    e["PYTHONUTF8"] = "1"
    return e


def jalankan_rebuild(env: dict, key: str) -> bool:
    exe = str(VENV / "lightrag-rebuild-vdb.exe")
    masukan = "yes\n4\nyes\n0\n"        # server berhenti -> pilih 4 (ALL) -> konfirmasi -> keluar
    log("menjalankan rebuild-vdb (opsi 4 = ALL) ...")
    r = subprocess.run([exe], input=masukan, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env_subprocess(env, key), cwd=str(BASE))
    teks = (r.stdout or "") + (r.stderr or "")
    (BASE / "tmp" / "rebuild_pemulihan.log").write_text(teks, encoding="utf-8")
    sukses = ("Failed batches:  0" in teks) or ("Rebuilt:" in teks and "Failed batches" not in teks)
    log("rebuild selesai (returncode=" + str(r.returncode) + ")")
    if "Failed batches:  0" in teks:
        log("  rebuild: 0 batch gagal ✓")
    elif "Failed batches" in teks:
        log("  rebuild: ADA batch gagal ✗")
    return sukses and "Failed batches:  0" in teks


def consistency_check(env: dict, key: str) -> bool:
    exe = str(VENV / "lightrag-rebuild-vdb.exe")
    masukan = "yes\n1\n0\n"
    r = subprocess.run([exe], input=masukan, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env_subprocess(env, key), cwd=str(BASE))
    teks = (r.stdout or "") + (r.stderr or "")
    bersih = "Every applicable target is consistent" in teks
    for label in ("entities:", "relationships:", "chunks:"):
        for l in teks.splitlines():
            if l.strip().startswith("- " + label):
                log("  " + l.strip())
    return bersih


def tandai_selesai() -> int:
    conn = psycopg2.connect(**pg_conn_kwargs()); cur = conn.cursor()
    cur.execute("UPDATE LIGHTRAG_DOC_STATUS SET status = %s WHERE status = %s", ("processed", "processing"))
    n = cur.rowcount
    conn.commit()
    cur.execute("SELECT status, count(*) FROM LIGHTRAG_DOC_STATUS GROUP BY status")
    log("  status dokumen: " + str(dict(cur.fetchall())))
    conn.close()
    return n


def main() -> None:
    log("=== PEMULIHAN VEKTOR DB (rebuild-vdb) ===")
    env = baca_env()
    key = None
    for percobaan in range(1, 37):        # sampai ~3 jam, tiap 5 menit
        key = probe_kuota(env)
        if key:
            log("kuota embedding tersedia (key ..." + key[-6:] + ")")
            break
        log("kuota harian masih habis; tunggu 5 menit (percobaan " + str(percobaan) + "/36)")
        time.sleep(300)
    if not key:
        log("GAGAL: kuota tidak pulih dalam 3 jam. Jalankan ulang nanti.")
        return

    ok = jalankan_rebuild(env, key)
    konsisten = consistency_check(env, key) if ok else False
    n_doc = tandai_selesai() if konsisten else 0

    log("menjalankan verify_tahap5.py ...")
    r = subprocess.run([str(VENV / "python.exe"), "-u", "src/verify_tahap5.py"],
                       cwd=str(BASE), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env_subprocess(env, key), timeout=2400)
    (BASE / "tmp" / "verify_pemulihan.log").write_text((r.stdout or "") + (r.stderr or ""), encoding="utf-8")
    log("verify selesai (returncode=" + str(r.returncode) + ")")

    RINGKAS.write_text(json.dumps({
        "waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "rebuild_sukses": ok,
        "konsisten": konsisten,
        "dokumen_ditandai_processed": n_doc,
        "verify_returncode": r.returncode,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    log("=== PEMULIHAN SELESAI -> " + RINGKAS.name + " ===")


if __name__ == "__main__":
    main()