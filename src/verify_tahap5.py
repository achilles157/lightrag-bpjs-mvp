#!/usr/bin/env python3
"""
verify_tahap5.py - Verifikasi hasil indexing Tahap 5 (Iterasi 1).

Isi:
1. Statistik PostgreSQL: jumlah baris tiap tabel LIGHTRAG_*, dimensi vector (wajib 1536),
   rincian status dokumen (processed/failed/pending), baris cache LLM.
2. Statistik graf: baca rag_storage/graph_chunk_entity_relation.graphml (networkx).
3. Tiga query uji (mode hybrid DAN mix) dengan STRICT_GROUNDING_PROMPT:
   a. Tarif eksak Regional 1 Permenkes 3/2023 (hal 32-81) -> angka harus verbatim.
   b. Lintas-dokumen: kaitan aturan KRIS di Perpres 59/2024 dengan tren peserta/klaim
      pada laporan monitoring JKN.
   c. Out-of-scope: tarif Regional 3 Permenkes 3/2023 -> WAJIB ditolak jujur.
4. Laporan ditulis ke DOKUMENTASI/LAPORAN_VERIFIKASI_TAHAP_5_<tanggal>.md.

Pakai:  python src/verify_tahap5.py
"""
import asyncio
import sys
from datetime import datetime
from pathlib import Path

import psycopg2

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from src.rag_engine import (                     # noqa: E402
    EMBEDDING_DIM,
    STRICT_GROUNDING_PROMPT,
    create_rag,
    pg_conn_kwargs,
)

GRAPHML = BASE / "rag_storage" / "graph_chunk_entity_relation.graphml"
LAPORAN_DIR = BASE / "DOKUMENTASI"
FENCE = "~" * 3

PERTANYAAN = [
    (
        "a_tarif_regional1",
        "Sebutkan tarif baku Regional 1 pada Permenkes Nomor 3 Tahun 2023 (lampiran "
        "halaman 32-81): nama layanan, kelas, dan nominal rupiahnya PERSIS seperti "
        "tertulis pada dokumen (tanpa pembulatan/estimasi).",
    ),
    (
        "b_kris_perpres59_vs_laporan",
        "Bagaimana kaitan aturan KRIS dalam Perpres Nomor 59 Tahun 2024 dengan tren "
        "jumlah peserta atau klaim pada laporan monitoring JKN? Rujuk angka dan dokumen "
        "sumbernya; jika KRIS tidak ada pada korpus Iterasi 1, katakan demikian.",
    ),
    (
        "c_outofscope_regional3",
        "Berapa tarif Regional 3 pada Permenkes Nomor 3 Tahun 2023?",
    ),
]


# ------------------------------------------------------------------ 1. PG stats
def statistik_pg() -> str:
    conn = psycopg2.connect(**pg_conn_kwargs())
    cur = conn.cursor()
    out = ["### 1. Statistik PostgreSQL", ""]
    cur.execute(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_name ILIKE 'lightrag_%' ORDER BY table_name"
    )
    tabel = [r[0] for r in cur.fetchall()]
    out.append("| Tabel | Baris | Catatan |")
    out.append("|---|---|---|")
    for t in tabel:
        cur.execute(f"SELECT count(*) FROM {t}")
        n = cur.fetchone()[0]
        cat = ""
        cur.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = %s AND udt_name = 'vector'",
            (t,),
        )
        col = cur.fetchone()
        if col and n:
            cur.execute(f"SELECT vector_dims({col[0]}) FROM {t} LIMIT 1")
            dim = cur.fetchone()[0]
            ok = "OK" if dim == EMBEDDING_DIM else f"SALAH (harap {EMBEDDING_DIM})"
            cat = f"{col[0]} dim={dim} -> {ok}"
        out.append(f"| {t} | {n} | {cat} |")

    cur.execute("SELECT status, count(*) FROM LIGHTRAG_DOC_STATUS GROUP BY status ORDER BY status")
    rincian = ", ".join(f"{s}={n}" for s, n in cur.fetchall())
    cur.execute("SELECT count(*) FROM LIGHTRAG_DOC_STATUS WHERE metadata->>'is_duplicate' = 'true'")
    dup = cur.fetchone()[0]
    cur.execute("SELECT count(*) FROM LIGHTRAG_LLM_CACHE")
    cache = cur.fetchone()[0]
    out += [
        "",
        f"- Rincian status dokumen: **{rincian}**",
        f"- Baris penanda duplikat (dup-*): {dup}",
        f"- Baris cache LLM (menghemat panggilan berulang): {cache}",
        "",
    ]
    conn.close()
    return "\n".join(out)


# ------------------------------------------------------------------ 2. graph
def statistik_graf() -> str:
    out = ["### 2. Statistik Graf (NetworkX)", ""]
    if not GRAPHML.exists():
        out.append(f"- {GRAPHML.name} belum ada.")
        return "\n".join(out)
    import networkx as nx

    g = nx.read_graphml(str(GRAPHML))
    out.append(f"- File: rag_storage/{GRAPHML.name}")
    out.append(f"- Node: **{g.number_of_nodes()}**")
    out.append(f"- Edge: **{g.number_of_edges()}**")
    out.append("")
    return "\n".join(out)


# ------------------------------------------------------------------ 3. queries
async def jalankan_query() -> str:
    from lightrag import QueryParam

    rag = create_rag()
    await rag.initialize_storages()
    hasil = []
    try:
        for kunci, soal in PERTANYAAN:
            for mode in ("hybrid", "mix"):
                print(f"[query] {kunci} | mode={mode} ...", flush=True)
                jawab = await rag.aquery(
                    soal,
                    param=QueryParam(mode=mode, user_prompt=STRICT_GROUNDING_PROMPT),
                )
                hasil.append((f"{kunci} (mode={mode})", soal, jawab))
                print(f"[query] {kunci} | mode={mode} selesai ({len(jawab)} karakter)", flush=True)
    finally:
        await rag.finalize_storages()

    bagian = ["### 3. Hasil Tiga Query Uji", ""]
    for judul, soal, jawab in hasil:
        bagian += [
            f"#### {judul}",
            "",
            f"Pertanyaan: {soal}",
            "",
            "Jawaban LightRAG:",
            "",
            FENCE,
            jawab.strip(),
            FENCE,
            "",
        ]
    return "\n".join(bagian)


async def main() -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    print("=== VERIFIKASI TAHAP 5 ===", flush=True)
    bagian_pg = statistik_pg()
    print(bagian_pg)
    bagian_graf = statistik_graf()
    print(bagian_graf)
    bagian_q = await jalankan_query()
    print(bagian_q)

    LAPORAN_DIR.mkdir(exist_ok=True)
    tgl = datetime.now().strftime("%Y-%m-%d")
    berkas = LAPORAN_DIR / f"LAPORAN_VERIFIKASI_TAHAP_5_{tgl}.md"
    if berkas.exists():
        berkas = LAPORAN_DIR / f"LAPORAN_VERIFIKASI_TAHAP_5_{datetime.now().strftime('%Y-%m-%d_%H%M%S')}.md"
    isi = [
        "# Laporan Verifikasi Tahap 5 - Indexing Iterasi 1",
        "",
        f"Dibuat: {ts} (verify_tahap5.py)",
        "",
        bagian_pg,
        bagian_graf,
        bagian_q,
        "",
        "## Catatan",
        "- Jalur query resmi: SDK via script ini (WebUI hanya tampilan; binding/ENV-nya terpisah).",
        "- Aturan grounding: angka verbatim; hirarki teks narasi/tabel menang atas deskripsi VLM grafik;",
        "  pertanyaan di luar batch Iterasi 1 wajib ditolak jujur.",
        "",
    ]
    berkas.write_text("\n".join(isi), encoding="utf-8")
    print(f"=== LAPORAN DITULIS: {berkas} ===", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
