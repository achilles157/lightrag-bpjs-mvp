import os
import sys
import time
from pathlib import Path
from datetime import datetime

# Muat .env dari folder induk skrip ini (06_lightrag-bpjs-mvp/.env),
# supaya tetap menemukan konfigurasi walau skrip dipanggil dari direktori lain.
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
if not ENV_PATH.exists():
    print("[SETUP] File .env tidak ditemukan di " + str(ENV_PATH.parent))
    sys.exit(2)
try:
    from dotenv import load_dotenv
    load_dotenv(ENV_PATH)
except ImportError:
    print("[SETUP] python-dotenv belum terpasang. Jalankan: pip install -r requirements.txt")
    sys.exit(2)

HASIL = []

def lapor(nama, sukses, detail):
    tanda = "[OK]   " if sukses else "[GAGAL]"
    print("  " + tanda + nama + ": " + detail)
    HASIL.append((nama, sukses))

def cetak_daftar_model(client):
    try:
        names = [str(m.name) for m in client.models.list()]
        kandidat = [n for n in names if ("flash" in n or "embedding" in n or "vision" in n)]
        print("         Daftar model di API key Anda (kandidat flash/embedding/vision):")
        for n in kandidat[:25]:
            print("           - " + n)
    except Exception as e2:
        print("         (gagal mengambil daftar model: " + str(e2)[:100] + ")")

print("=" * 64)
print(" VERIFIKASI LINGKUNGAN LIGHTRAG BPJS MVP (TAHAP 3)")
print(" Waktu: " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
print("=" * 64)
print()
print("[1/3] Koneksi PostgreSQL (Docker) + ekstensi pgvector")
try:
    import psycopg2

    host = os.getenv("POSTGRES_HOST", "localhost")
    port = int(os.getenv("POSTGRES_PORT", "5433"))
    dbname = os.getenv("POSTGRES_DATABASE") or os.getenv("POSTGRES_DB", "lightrag_bpjs")
    user = os.getenv("POSTGRES_USER", "lightrag_user")
    password = os.getenv("POSTGRES_PASSWORD", "lightrag_pass")

    t0 = time.time()
    conn = psycopg2.connect(host=host, port=port, dbname=dbname, user=user, password=password, connect_timeout=10)
    dt = time.time() - t0
    with conn.cursor() as cur:
        cur.execute("SELECT version();")
        versi = cur.fetchone()[0].split(",")[0]
        lapor("PostgreSQL", True, host + ":" + str(port) + "/" + dbname + " (" + versi + ", " + ("%.2fs" % dt) + ")")
        cur.execute("SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';")
        baris = cur.fetchone()
        if baris:
            lapor("pgvector", True, "ekstensi " + baris[0] + " v" + baris[1] + " aktif")
        else:
            lapor("pgvector", False, "ekstensi vector tidak ada; jalankan CREATE EXTENSION IF NOT EXISTS vector; di database lightrag_bpjs")
    conn.close()
except Exception as e:
    lapor("PostgreSQL", False, "tidak bisa konek (" + type(e).__name__ + ": " + str(e) + ")")
    print("         Petunjuk: pastikan container jalan -> docker compose ps (status healthy)")

print()
print("[2/3 + 3/3] Ping Gemini LLM + Gemini Embedding")
api_key = os.getenv("GEMINI_API_KEY", "").strip()
pool_keys = [
    os.getenv(k, "").strip()
    for k in ("GEMINI_API_KEY", "GEMINI_API_KEY_2", "GEMINI_API_KEY_3")
    if os.getenv(k, "").strip()
]
if pool_keys:
    unik = len(set(pool_keys))
    print(f"         [info] key-pool Gemini terkonfigurasi: {len(pool_keys)} slot ({unik} unik)")
client = None
if not api_key:
    lapor("GEMINI_API_KEY", False, "belum diisi di .env - ambil di https://aistudio.google.com/apikey")
    lapor("Gemini LLM", False, "dilewati (API key kosong)")
    lapor("Gemini Embedding", False, "dilewati (API key kosong)")
else:
    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        lapor("google-genai SDK", True, "client Gemini siap")
    except Exception as e:
        lapor("google-genai SDK", False, type(e).__name__ + ": " + str(e))

if client is not None:
    try:
        model_llm = os.getenv("LLM_MODEL", "").strip() or "gemini-3.5-flash-lite"
        t0 = time.time()
        resp = client.models.generate_content(model=model_llm, contents="Jawab satu kata: OK")
        dt = time.time() - t0
        teks = (getattr(resp, "text", "") or "").strip()
        lapor("Gemini LLM", True, "model " + model_llm + " menjawab: " + teks[:60] + " (" + ("%.2fs" % dt) + ")")
    except Exception as e:
        lapor("Gemini LLM", False, type(e).__name__ + ": " + str(e)[:200])
        cetak_daftar_model(client)
        print("         Petunjuk: 429/RESOURCE_EXHAUSTED = kuota/rate limit; tunggu 1-2 menit lalu ulangi")
    try:
        from google.genai import types
        model_emb = os.getenv("EMBEDDING_MODEL", "").strip() or "gemini-embedding-001"
        emb_dim = int(os.getenv("EMBEDDING_DIM", "1536"))
        t0 = time.time()
        resp = client.models.embed_content(
            model=model_emb,
            contents="Tes koneksi embedding LightRAG BPJS",
            config=types.EmbedContentConfig(output_dimensionality=emb_dim),
        )
        dt = time.time() - t0
        vektor = resp.embeddings[0].values
        lapor("Gemini Embedding", True, "model " + model_emb + " OK, dimensi vektor = " + str(len(vektor)) + " (" + ("%.2fs" % dt) + ")")
        print("         Catatan: embedding_dim di EmbeddingFunc (Tahap 5) = " + str(len(vektor)) + " (harus konsisten dengan kolom pgvector)")
    except Exception as e:
        lapor("Gemini Embedding", False, type(e).__name__ + ": " + str(e)[:200])
        cetak_daftar_model(client)

print()
print("[BONUS] Paket lightrag-hku terpasang di venv")
try:
    import importlib.metadata as md
    lapor("lightrag-hku", True, "versi " + md.version("lightrag-hku"))
except Exception as e:
    lapor("lightrag-hku", False, str(e))

jumlah_ok = sum(1 for _, s in HASIL if s)
print()
print("=" * 64)
print(" RINGKASAN: " + str(jumlah_ok) + "/" + str(len(HASIL)) + " tes HIJAU")
for nama, sukses in HASIL:
    tanda = "   [OK]   " if sukses else "   [GAGAL] "
    print(tanda + nama)
print("=" * 64)
if jumlah_ok == len(HASIL):
    print(" TAHAP 3 SELESAI - semua jalur komunikasi hidup.")
    print(" Berhenti di sini; lanjut ke Tahap 4 (ekstraksi dokumen) setelah arahan Anda.")
    sys.exit(0)
else:
    print(" Masih ada tes GAGAL - perbaiki dulu sebelum lanjut ke Tahap 4.")
    sys.exit(1)
