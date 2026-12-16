#!/usr/bin/env python3
"""
download_docling_models.py - Unduh model AI Docling (layout + tabel) ke cache HF.

Kenapa ada skrip terpisah: saat koneksi ke HuggingFace ngadat, unduhan bisa
menggantung tanpa pesan error. Skrip ini memakai timeout + retry + resume,
jadi progres yang sudah terunduh TIDAK hilang saat gagal.

Pakai (dari folder 06_lightrag-bpjs-mvp, .venv aktif):
    python scripts/download_docling_models.py

Sukses kalau muncul "SEMUA MODEL SIAP".
"""
import sys
import time

# Repo model untuk pipeline PDF standar Docling 2.159 (CPU):
#   - layout-heron : model deteksi layout (teks/tabel/gambar/tajuk)
#   - docling-models: berisi model struktur tabel (tableformer)
REPOS = [
    "docling-project/docling-layout-heron",
    "docling-project/docling-models",
]


def main():
    from huggingface_hub import snapshot_download

    semua_ok = True
    for repo in REPOS:
        sukses = False
        for attempt in range(1, 4):
            print("[unduh] " + repo + " (percobaan " + str(attempt) + "/3)", flush=True)
            try:
                path = snapshot_download(repo_id=repo, max_workers=1)
                print("[selesai] " + repo + " -> " + str(path), flush=True)
                sukses = True
                break
            except Exception as e:
                print("[gagal] " + type(e).__name__ + ": " + str(e)[:200], flush=True)
                if attempt < 3:
                    print("  menunggu 3 detik lalu melanjutkan (file terunduh tetap dipakai/resume)...", flush=True)
                    time.sleep(3)
        if not sukses:
            semua_ok = False
    if semua_ok:
        print("SEMUA MODEL SIAP")
        return 0
    print("ADA MODEL GAGAL - jalankan ulang perintah ini untuk melanjutkan unduhan (resume)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
