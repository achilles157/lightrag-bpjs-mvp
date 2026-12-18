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
- LightRAG.aquery(q, param=QueryParam(mode=..., user_prompt=...)) menyuntikkan aturan
  kustom ke slot {user_prompt} pada template rag_response/naive_rag_response TANPA
  menghapus {context_data}/{content_data}. (Mengoper system_prompt=... tanpa
  placeholder {context_data}/{content_data} akan membuang konteks retrieval!)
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

_llm_locks: dict[asyncio.AbstractEventLoop, asyncio.Lock] = {}
_llm_last_by_key: dict[str, float] = {}
_llm_global_last = [0.0]
LLM_MIN_INTERVAL = 4.2        # detik per key -> <=14 RPM per project (aman di bawah 15 RPM)
LLM_GLOBAL_GAP = 0.5          # jeda minimal antar panggilan lintas key


def _get_lock(pool: dict[asyncio.AbstractEventLoop, asyncio.Lock]) -> asyncio.Lock:
    """Ambil/buat asyncio.Lock terikat event loop aktif agar aman lintas asyncio.run()."""
    loop = asyncio.get_running_loop()
    lock = pool.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        pool[loop] = lock
    return lock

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
    return min(GEMINI_KEYS, key=lambda k: _key_cool_until.get(k, 0.0))


def cool_key(key: str, seconds: float = 65.0) -> None:
    _key_cool_until[key] = time.time() + seconds
    print(f"  [key-pool] key ...{key[-6:]} cooling {seconds:.0f}s (429)", flush=True)


# --- TPM guard untuk embedding: kuota free tier = 30K token/menit per project.
#     Chunk tabel bisa ~1100 token; tanpa guard, burst mudah melewati TPM walau
#     jumlah request di bawah RPM. Kita batasi ~25K token per jendela 60 detik.
_emb_locks: dict[asyncio.AbstractEventLoop, asyncio.Lock] = {}
_emb_win: list[list[float]] = []      # [waktu_mulai, perkiraan_token]
_emb_last = [0.0]
EMB_TPM_LIMIT = 25000
EMB_MIN_INTERVAL = 1.2                # detik antar-panggilan (jaga RPM)


async def _pace_embed(tokens: int) -> None:
    async with _get_lock(_emb_locks):
        now = time.time()
        _emb_win[:] = [w for w in _emb_win if now - w[0] < 62.0]
        used = sum(w[1] for w in _emb_win)
        if _emb_win and used + tokens > EMB_TPM_LIMIT:
            oldest = min(w[0] for w in _emb_win)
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


def _build_contents(prompt: str, history_messages: list[dict[str, Any]] | None) -> str:
    if not history_messages:
        return prompt
    lines = [
        f"[{m.get('role', 'user')}] {m.get('content', '')}"
        for m in history_messages
    ]
    lines.append(f"[user] {prompt}")
    return "\n".join(lines)


# ------------------------------------------------------------------ wrapper LLM
async def gemini_llm_model(prompt: str, system_prompt: str = "", **kwargs: Any) -> str:
    """LLM function untuk LightRAG (gemini-3.5-flash-lite) dengan backoff 429/503."""
    contents = _build_contents(prompt, kwargs.get("history_messages"))
    resp_fmt = kwargs.get("response_format")
    mime = "application/json" if isinstance(resp_fmt, dict) and resp_fmt.get("type") in ("json_object", "json_schema") else None
    cfg_kwargs: dict[str, Any] = {
        "temperature": 0.1,
        "max_output_tokens": 8192,
        "system_instruction": system_prompt or None,
    }
    if mime:
        cfg_kwargs["response_mime_type"] = mime

    for attempt in range(1, MAX_RETRIES + 1):
        key = next_key()
        client = get_client(key)
        async with _get_lock(_llm_locks):
            now = time.time()
            wait_key = LLM_MIN_INTERVAL - (now - _llm_last_by_key.get(key, 0.0))
            wait_global = LLM_GLOBAL_GAP - (now - _llm_global_last[0])
            wait = max(wait_key, wait_global, 0.0)
            if wait > 0:
                await asyncio.sleep(wait)
            ts = time.time()
            _llm_last_by_key[key] = ts
            _llm_global_last[0] = ts
        try:
            resp = await client.aio.models.generate_content(
                model=LLM_MODEL,
                contents=contents,
                config=types.GenerateContentConfig(**cfg_kwargs),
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

# CATATAN AUDIT 17 Des 2026:
# - Gunakan lewat QueryParam(mode=..., user_prompt=STRICT_GROUNDING_PROMPT), JANGAN
#   lewat parameter system_prompt= (yang menimpa {context_data}/{content_data} bawaan).
# - Aturan #4: hal 32-81 Permenkes yang sudah diindeks ternyata memuat Special CMG
#   Regional 2-5; penyesuaian kebijakan aturan #4 menunggu arahan mentor.
STRICT_GROUNDING_PROMPT = """Anda adalah analis data korpus regulasi BPJS Kesehatan/DJSN.

ATURAN KETAT:
1. Kutip nominal tarif (rupiah) dan persentase secara VERBATIM dari chunk sumber. Dilarang membulatkan, memperkirakan, atau mengarang angka.
2. Hirarki kebenaran angka: jika deskripsi VLM terhadap grafik berkonflik dengan teks narasi atau tabel pada dokumen yang sama, WAJIB utamakan teks narasi/tabel sebagai sumber kebenaran.
3. Jika jawaban tidak tersedia pada konteks, katakan jujur bahwa informasi belum tercakup pada batch indeks Iterasi 1. Jangan menduga.
4. Cakupan tarif Permenkes 3/2023 pada batch Iterasi 1 (yang diindeks: lampiran hal. 32-81):
   - BOLEH dijawab: tabel **Special CMG / top up** yang memang berlabel Regional 1-5 pada
     lampiran hal. 32-81 - kutip nominal verbatim beserta label regional & kelasnya.
   - WAJIB ditolak dengan jujur: **tarif utama INA-CBG** (baik per kelas 3/2/1 maupun per
     Regional) karena halaman tarif utama belum diindeks pada batch Iterasi 1 ini.
   - Untuk topik di luar korpus Iterasi 1, tolak dengan sopan dan sebutkan alasannya.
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

