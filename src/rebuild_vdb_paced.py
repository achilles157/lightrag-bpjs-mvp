#!/usr/bin/env python3
"""
rebuild_vdb_paced.py - Rebuild vektor DB memakai fungsi rebuild RESMI LightRAG +
mesin embedding kita (pacing + rotasi 3 key + backoff), dan HANYA membangun target
yang belum konsisten (hemat kuota harian).

Kenapa perlu: lightrag-rebuild-vdb (CLI) memakai binding Gemini langsung tanpa pacing ->
burst > 100 permintaan/menit -> 429 RPM. Dengan gemini_embed_texts (src/rag_engine.py),
embedding berjalan ~50 panggilan/menit dan berotasi antar key.

Pakai:  python src/rebuild_vdb_paced.py
"""
import asyncio
import json
import os
import sys
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

for baris in (BASE / ".env").read_text(encoding="utf-8").splitlines():
    s = baris.strip()
    if not s or s.startswith("#") or "=" not in s:
        continue
    k, v = s.split("=", 1)
    os.environ.setdefault(k.strip(), v.split("#")[0].strip().strip(chr(34)).strip(chr(39)))

import src.rag_engine as RE                                          # noqa: E402
from lightrag.kg.shared_storage import (                            # noqa: E402
    initialize_share_data, finalize_share_data,
)
from lightrag.tools.rebuild_vdb import (                             # noqa: E402
    RebuildTool,
    check_vdb_consistency,
    rebuild_entities_vdb,
    rebuild_relationships_vdb,
    rebuild_chunks_vdb,
)
from lightrag.utils import EmbeddingFunc                              # noqa: E402

RE.EMBED_BATCH = 8   # separuh jumlah panggilan; aman di bawah TPM 30K/menit


class ToolBerpacing(RebuildTool):
    def build_embedding_func(self):
        return EmbeddingFunc(
            embedding_dim=RE.EMBEDDING_DIM,
            func=RE.gemini_embed_texts,
            model_name=RE.EMBEDDING_MODEL,
        )


async def main() -> None:
    t0 = datetime.now()
    print("=== REBUILD VEKTOR DB (pacing + hanya target belum konsisten) " + t0.strftime("%H:%M:%S") + " ===", flush=True)
    initialize_share_data(workers=1)
    tool = ToolBerpacing(workspace=None)
    if not await tool.setup_storages():
        print("setup storages GAGAL", flush=True)
        return

    async def laporan_konsistensi():
        return await check_vdb_consistency(
            tool.graph, tool.entities_vdb, tool.relationships_vdb,
            text_chunks_kv=tool.text_chunks, chunks_vdb=tool.chunks_vdb,
            batch_size=tool.batch_size, incompatible=tool.incompatible_vdbs,
        )

    lap = await laporan_konsistensi()
    status = {lab: (info.get("status") if isinstance(info, dict) else info) for lab, info in (lap.get("targets") or {}).items()}
    print("status awal:", status, flush=True)

    selesai, gagal = [], []
    try:
        if status.get("entities") != "consistent":
            st = await rebuild_entities_vdb(tool.graph, tool.entities_vdb, tool.global_config,
                                            batch_size=tool.batch_size, progress_callback=tool.make_progress_printer("entities"),
                                            before_drop=tool._recovery_before_drop("entities"))
            await tool.commit_baseline("entities", st)
            (selesai if not st["errors"] else gagal).append("entities")
            print("  entities:", "OK" if not st["errors"] else "GAGAL", flush=True)
        else:
            print("  entities: sudah konsisten - dilewati (hemat kuota)", flush=True)

        if status.get("relationships") != "consistent":
            st = await rebuild_relationships_vdb(tool.graph, tool.relationships_vdb, tool.global_config,
                                                 batch_size=tool.batch_size, progress_callback=tool.make_progress_printer("relationships"),
                                                 before_drop=tool._recovery_before_drop("relationships"))
            await tool.commit_baseline("relationships", st)
            (selesai if not st["errors"] else gagal).append("relationships")
            print("  relationships:", "OK" if not st["errors"] else "GAGAL", flush=True)
        else:
            print("  relationships: sudah konsisten - dilewati", flush=True)

        if status.get("chunks") != "consistent":
            st = await rebuild_chunks_vdb(tool.text_chunks, tool.chunks_vdb, batch_size=tool.batch_size,
                                        progress_callback=tool.make_progress_printer("chunks"),
                                        before_drop=tool._recovery_before_drop("chunks"))
            await tool.commit_baseline("chunks", st)
            (selesai if not st["errors"] else gagal).append("chunks")
            print("  chunks:", "OK" if not st["errors"] else "GAGAL", flush=True)
        else:
            print("  chunks: sudah konsisten - dilewati", flush=True)
    finally:
        for storage in tool.all_storages():
            try:
                await storage.finalize()
            except Exception:
                pass
        finalize_share_data()

    lap2 = await laporan_konsistensi()
    print("status akhir:", {lab: (info.get("status") if isinstance(info, dict) else info) for lab, info in (lap2.get("targets") or {}).items()}, flush=True)
    print("konsisten semua:", bool(lap2.get("consistent")), flush=True)
    print("(total " + str(round((datetime.now() - t0).total_seconds(), 1)) + "s)", flush=True)

    (BASE / "data" / "processed" / "rebuild_paced.json").write_text(json.dumps({
        "waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "selesai": selesai, "gagal": gagal,
        "konsisten": bool(lap2.get("consistent")),
        "detik": round((datetime.now() - t0).total_seconds(), 1),
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())