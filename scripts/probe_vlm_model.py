#!/usr/bin/env python3
"""
probe_vlm_model.py - Uji 1 model VLM NVIDIA pada sampel gambar chart DJSN.
Mengukur: latency, panjang content vs reasoning, cuplikan jawaban.
Berguna untuk membandingkan model Kandidat DAN membandingkan latency
antar jalur jaringan (mis. terminal pengguna vs sesi asisten).

Pakai (venv aktif, folder proyek):
    python scripts/probe_vlm_model.py --model nvidia/nemotron-3-nano-omni-30b-a3b-reasoning --samples 2
    python scripts/probe_vlm_model.py --model thinkingmachines/inkling-2-small --samples 2
"""
import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "scripts"))
from extract_iterasi1 import vlm_prompt, _http_post_stream_text, _kecilkan_gambar
from dotenv import load_dotenv

load_dotenv(BASE / ".env")


def gambar_contoh(n):
    fig = BASE / "data" / "processed" / "figures"
    semua = sorted(fig.glob("*.png"), key=lambda p: p.name)
    utama = [p for p in semua if ("lap_" in p.name or "monthly" in p.name)]
    return utama[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=8192)
    args = ap.parse_args()

    key = os.getenv("NVIDIA_API_KEY", "").strip()
    url = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/") + "/chat/completions"
    sampel = gambar_contoh(args.samples)
    if not sampel:
        print("Tidak ada gambar sampel di data/processed/figures")
        return 1
    print("Model: " + args.model + " | sampel: " + str(len(sampel)))
    for p in sampel:
        data = _kecilkan_gambar(p.read_bytes())
        b64 = base64.b64encode(data).decode("ascii")
        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": vlm_prompt(p.name, 1)},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
            ]}],
            "temperature": 0.1,
            "max_tokens": args.max_tokens,
            "stream": True,
        }
        headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json", "Accept": "application/json"}
        t0 = time.time()
        try:
            teks = _http_post_stream_text(url, headers, payload).strip()
            dt = time.time() - t0
            print("--- " + p.name + " | %.1fs | %d karakter" % (dt, len(teks)))
            print(" ".join(teks.split())[:2400])
        except Exception as e:
            dt = time.time() - t0
            print("--- " + p.name + " | GAGAL setelah %.1fs | %s: %s" % (dt, type(e).__name__, str(e)[:150]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

