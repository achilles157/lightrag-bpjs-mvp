#!/usr/bin/env python3
"""
rag_engine.py - Mesin inti LightRAG Tahap 5 (MVP LightRAG BPJS/DJSN).

Isi modul:
1. Factory create_rag() -> LightRAG (lightrag-hku 1.5.8) dengan:
   - PGKVStorage, PGVectorStorage, PGDocStatusStorage (PostgreSQL 16 + pgvector di Docker :5433)
   - NetworkXStorage (graph lokal .graphml di rag_storage/)
2. Wrapper Gemini (google-genai 2.34.0):
   - LLM      : gemini-3.5-flash-lite, retry 429/503 dengan exponential backoff + jitter
   - Embedding: gemini-embedding-001, Matryoshka output_dimensionality=1536 + normalisasi L2
               (1536d: aman dari batas indeks 2000d pgvector, hemat ~50% memori vs 3072d)
3. Prompt:
   - ENTITY_TYPES_GUIDANCE   : 7 tipe entitas domain BPJS (via addon_params)
   - STRICT_GROUNDING_PROMPT : aturan jawaban query (verbatim, hirarki kebenaran, tolak out-of-scope)

Catatan API (diverifikasi ke source .venv/Lib/site-packages/lightrag/):
- EmbeddingFunc = dataclass di lightrag.utils: EmbeddingFunc(embedding_dim, func, model_name);
  func WAJIB mengembalikan numpy 2D bentuk (n_teks, embedding_dim).
- LightRAG(kv_storage=..., vector_storage=..., doc_status_storage=..., graph_storage=...)
- LightRAG.ainsert(text, split_by_character=..., split_by_character_only=False, file_paths=[...])
  -> chunker F: pecah by-delimiter dulu, baru by-token bila chunk > token limit.
- LightRAG.query(q, param, system_prompt=...) menerima system prompt kustom.
- Storage PG membaca env POSTGRES_USER/PASSWORD/DATABASE (BUKAN POSTGRES_DB) + HOST/PORT.
"""
from __future__ import annotations

import asyncio
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from lightrag import LightRAG
from lightrag.utils import EmbeddingFunc

# ------------------------------------------------------------------ konfigurasi
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# Storage PG LightRAG membaca POSTGRES_DATABASE (bukan POSTGRES_DB) -> pastikan ada
os.environ.setdefault("POSTGRES_DATABASE", os.getenv("POSTGRES_DB", "lightrag_bpjs"))

CHUNK_BOUNDARY = "<!-- CHUNK_BOUNDARY -->"
EMBEDDING_DIM = 1536
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001").strip() or "gemini-embedding-001"
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
EMBED_BATCH = 4           # potongan kecil per panggilan (aman dari TPM 30K/menit)
MAX_RETRIES = 8

_llm_lock = asyncio.Lock()      # pacing LLM: jarak minimal antar-panggilan (RPM 15)
_llm_last = [0.0]
LLM_MIN_INTERVAL = 4.2        # detik -> maksimal ~14 panggilan/menit per key (aman di bawah 15 RPM)

# --- Pool API key: kuota Gemini dihitung per-project, jadi key dari project
#     berbeda punya bucket kuota sendiri. Rotasi round-robin + cooling saat 429.
GEMINI_KEYS = [
    k.strip()
    for k in (
        os.getenv("GEMINI_API_KEY", ""),
        os.getenv("GEMINI_API_KEY_2", ""),
        os.getenv("GEMINI_API_KEY_3", ""),
    )
    if k.strip()
]
if not GEMINI_KEYS:
    raise RuntimeError("Minimal satu GEMINI_API_KEY harus diisi di .env")

_clients: dict[str, genai.Client] = {}
_key_idx = [0]
_key_cool_until: dict[str, float] = {}


def get_client(key: str) -> genai.Client:
    if key not in _clients:
        _clients[key] = genai.Client(api_key=key)
    return _clients[key]


def next_key() -> str:
    """Round-robin antar key, lewati key yang sedang 'cooling' (kena 429)."""
    now = time.time()
    for _ in range(len(GEMINI_KEYS)):
        k = GEMINI_KEYS[_key_idx[0] % len(GEMINI_KEYS)]
        _key_idx[0] += 1
        if _key_cool_until.get(k, 0.0) <= now:
            return k
    return GEMINI_KEYS[0]


def cool_key(key: str, seconds: float = 65.0) -> None:
    _key_cool_until[key] = time.time() + seconds
    print(f"  [key-pool] key ...{key[-6:]} cooling {seconds:.0f}s (429)", flush=True)


# --- TPM guard untuk embedding: kuota free tier = 30K token/menit per project.
#     Chunk tabel bisa ~1100 token; tanpa guard, burst mudah melewati TPM walau
#     jumlah request di bawah RPM. Kita batasi ~25K token per jendela 60 detik.
_emb_win: list[list[float]] = []      # [waktu_mulai, perkiraan_token]
_emb_last = [0.0]
EMB_TPM_LIMIT = 25000
EMB_MIN_INTERVAL = 1.2                # detik antar-panggilan (jaga RPM)


async def _pace_embed(tokens: int) -> None:
    now = time.time()
    _emb_win[:] = [w for w in _emb_win if now - w[0] < 62.0]
    used = 0.0
    for w in _emb_win:
        used += w[1]
    if _emb_win and used + tokens > EMB_TPM_LIMIT:
        oldest = 0.0
        for w in _emb_win:
            if oldest == 0.0 or w[0] < oldest:
                oldest = w[0]
        wait = 62.0 - (time.time() - oldest)
        if wait > 0:
            print(f"  [embed-pace] TPM guard: tunggu {wait:.0f}s", flush=True)
            await asyncio.sleep(wait)
        _emb_win[:] = [w for w in _emb_win if time.time() - w[0] < 62.0]
    gap = time.time() - _emb_last[0]
    if gap < EMB_MIN_INTERVAL:
        await asyncio.sleep(EMB_MIN_INTERVAL - gap)
    _emb_last[0] = time.time()
    _emb_win.append([time.time(), float(tokens)])


def _is_retryable(msg: str) -> bool:
    m = msg.upper()
    return ("429" in m or "503" in m or "UNAVAILABLE" in m
            or "RESOURCE" in m or "TIMEOUT" in m or "TIMED OUT" in m)


async def _backoff(attempt: int) -> None:
    wait = min(2 ** attempt * 3 + random.randint(1, 4), 120)   # 6s -> 12s -> 24s -> 48s -> 96s -> 120s (RPM pulih per menit)
    print(f"  [retry {attempt}/{MAX_RETRIES}] tunggu {wait}s ...", flush=True)
    await asyncio.sleep(wait)


# ------------------------------------------------------------------ wrapper LLM
async def gemini_llm_model(prompt: str, system_prompt: str = "", **kwargs: Any) -> str:
    """LLM function untuk LightRAG (gemini-3.5-flash-lite) dengan backoff 429/503."""
    for attempt in range(1, MAX_RETRIES + 1):
        key = next_key()
        client = get_client(key)
        async with _llm_lock:
            elapsed = time.time() - _llm_last[0]
            if elapsed < LLM_MIN_INTERVAL:
                await asyncio.sleep(LLM_MIN_INTERVAL - elapsed)
            _llm_last[0] = time.time()
        try:
            resp = await client.aio.models.generate_content(
                model=LLM_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    max_output_tokens=8192,
                    system_instruction=system_prompt or None,
                ),
            )
            text = (getattr(resp, "text", "") or "").strip()
            if text:
                return text
            raise RuntimeError("respons kosong dari model")
        except Exception as e:
            msg = f"{type(e).__name__}: {str(e)[:200]}"
            if "429" in msg or "RESOURCE" in msg.upper():
                cool_key(key)
            if attempt >= MAX_RETRIES or not _is_retryable(msg):
                print(f"  [llm-gagal] {msg}", flush=True)
                raise
            print(f"  [llm-retry] {msg}", flush=True)
            await _backoff(attempt)
    raise RuntimeError("LLM gagal setelah semua retry")


# ------------------------------------------------------------ wrapper embedding
async def gemini_embed_texts(texts: list[str]) -> np.ndarray:
    """Embedding function untuk LightRAG: gemini-embedding-001, 1536 dimensi + L2.
    Mengembalikan numpy 2D (n_teks, 1536)."""
    if not texts:
        return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
    rows: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH):
        batch = texts[start : start + EMBED_BATCH]
        vecs = None
        est = 0
        for t in batch:
            est += len(t) // 4
        await _pace_embed(est)
        for attempt in range(1, MAX_RETRIES + 1):
            key = next_key()
            client = get_client(key)
            try:
                resp = await client.aio.models.embed_content(
                    model=EMBEDDING_MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIM),
                )
                vecs = np.asarray([list(e.values) for e in resp.embeddings], dtype=np.float32)
                break
            except Exception as e:
                msg = f"{type(e).__name__}: {str(e)[:200]}"
                if "429" in msg or "RESOURCE" in msg.upper():
                    cool_key(key)
                if attempt >= MAX_RETRIES or not _is_retryable(msg):
                    print(f"  [embed-gagal] {msg}", flush=True)
                    raise
                print(f"  [embed-retry] {msg}", flush=True)
                await _backoff(attempt)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)   # normalisasi L2 per baris
        norms[norms == 0] = 1.0
        rows.extend((vecs / norms).tolist())
    out = np.asarray(rows, dtype=np.float32)
    if out.ndim != 2 or out.shape[1] != EMBEDDING_DIM:
        raise ValueError(f"Dimensi embedding salah: {out.shape}, harus (n, {EMBEDDING_DIM})")
    return out


# ------------------------------------------------------------------ prompt domain
ENTITY_TYPES_GUIDANCE = """Classify each entity using one of the following types. If no type fits, use `Other`.

- Regulasi: Peraturan perundang-undangan (Perpres, Peraturan BPJS, Permenkes) beserta nomor dan tahun
- Pasal_Ayat: Pasal atau ayat tertentu beserta nomornya
- Kode_INACBG: Kode INA-CBG, Special CMG, atau kode diagnosis/prosedur terkait
- Tarif_Nominal: Nominal tarif rupiah beserta satuan, kelas, dan wilayah/regional
- Layanan_Faskes: Jenis layanan kesehatan, fasilitas kesehatan, atau segmen peserta JKN
- Indikator_DJSN: Indikator kinerja/capaian laporan monitoring JKN (persentase, realisasi, target, skor)
- Periode_Wilayah: Rentang waktu (bulan/kuartal/tahun) atau wilayah/regional administratif"""

STRICT_GROUNDING_PROMPT = """Anda adalah analis data korpus regulasi BPJS Kesehatan/DJSN.

ATURAN KETAT:
1. Kutip nominal tarif (rupiah) dan persentase secara VERBATIM dari chunk sumber. Dilarang membulatkan, memperkirakan, atau mengarang angka.
2. Hirarki kebenaran angka: jika deskripsi VLM terhadap grafik berkonflik dengan teks narasi atau tabel pada dokumen yang sama, WAJIB utamakan teks narasi/tabel sebagai sumber kebenaran.
3. Jika jawaban tidak tersedia pada konteks, katakan jujur bahwa informasi belum tercakup pada batch indeks Iterasi 1. Jangan menduga.
4. Jika pertanyaan menyangkut tarif Regional 2-5 Permenkes 3/2023 atau topik di luar korpus Iterasi 1, tolak dengan sopan karena data tersebut belum diindeks pada batch ini.
5. Jawab dalam Bahasa Indonesia, ringkas, dan sebutkan dokumen sumber bila tersedia."""


# ------------------------------------------------------------------ factory
def create_rag(working_dir: str | None = None) -> LightRAG:
    """Bikin instance LightRAG: 3 storage PostgreSQL + NetworkX + wrapper Gemini."""
    wd = working_dir or os.getenv("WORKING_DIR", "rag_storage")
    return LightRAG(
        working_dir=wd,
        default_embedding_timeout=int(os.getenv("EMBEDDING_TIMEOUT", "300")),
        llm_model_func=gemini_llm_model,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMBEDDING_DIM,
            func=gemini_embed_texts,
            model_name=EMBEDDING_MODEL,
        ),
        kv_storage="PGKVStorage",
        vector_storage="PGVectorStorage",
        doc_status_storage="PGDocStatusStorage",
        graph_storage="NetworkXStorage",
        addon_params={
            "language": "Indonesian",
            "entity_types_guidance": ENTITY_TYPES_GUIDANCE,
        },
    )


def pg_conn_kwargs() -> dict:
    """Koneksi psycopg2 ke PostgreSQL LightRAG (dari .env)."""
    return {
        "host": os.getenv("POSTGRES_HOST", "localhost"),
        "port": int(os.getenv("POSTGRES_PORT", "5433")),
        "dbname": os.getenv("POSTGRES_DATABASE", os.getenv("POSTGRES_DB", "lightrag_bpjs")),
        "user": os.getenv("POSTGRES_USER", "lightrag_user"),
        "password": os.getenv("POSTGRES_PASSWORD", "lightrag_pass"),
        "connect_timeout": 10,
    }

