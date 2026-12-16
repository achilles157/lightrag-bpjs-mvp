#!/usr/bin/env python3
"""
benchmark_vlm.py - Uji banding kualitas deskripsi VLM: Gemini flash-lite vs
NVIDIA inkling-2-small, pada sampel gambar chart/figure hasil ekstraksi Tahap 4.

Pakai (dari folder 06_lightrag-bpjs-mvp, .venv aktif):
    python scripts/benchmark_vlm.py --samples 5

Output:
    data/processed/benchmark_vlm_gemini_vs_inkling.md   (laporan lengkap)
    data/processed/benchmark_vlm_gemini_vs_inkling.json (data mentah)
"""
import argparse
import base64
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from extract_iterasi1 import vlm_prompt, _http_post_stream_text, _kecilkan_gambar

BASE = Path(__file__).resolve().parent.parent
FIGDIR = BASE / "data" / "processed" / "figures"
OUT = BASE / "data" / "processed"
ENV_PATH = BASE / ".env"


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print("[" + now() + "] " + str(msg), flush=True)


def load_env():
    try:
        from dotenv import load_dotenv
        load_dotenv(ENV_PATH)
    except Exception as e:
        log("[warn] dotenv gagal: " + str(e))


def pilih_sampel(n):
    semua = sorted(FIGDIR.glob("*.png"), key=lambda p: p.name)
    utama = [p for p in semua if ("lap_" in p.name or "monthly" in p.name)]
    tepas = [p for p in semua if p not in utama]
    pilihan = utama[:n]
    if len(utama) < n and tepas:
        pilihan = pilihan + tepas[: n - len(utama)]
    return pilihan[:n]


def panggil_gemini(png_path, model):
    from google import genai
    from google.genai import types
    key = os.getenv("GEMINI_API_KEY", "").strip()
    client = genai.Client(api_key=key)
    data = Path(png_path).read_bytes()
    t0 = time.time()
    resp = client.models.generate_content(model=model, contents=[vlm_prompt(png_path.name, 1), types.Part.from_bytes(data=data, mime_type="image/png")])
    dt = time.time() - t0
    return (getattr(resp, "text", "") or "").strip(), dt


def panggil_nvidia(png_path, model):
    key = os.getenv("NVIDIA_API_KEY", "").strip()
    base_url = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/")
    data = _kecilkan_gambar(Path(png_path).read_bytes())
    b64 = base64.b64encode(data).decode("ascii")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": vlm_prompt(png_path.name, 1)},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
        ]}],
        "temperature": 0.1,
        "max_tokens": 8192,
        "stream": True,
    }
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json", "Accept": "application/json"}
    t0 = time.time()
    text = _http_post_stream_text(base_url + "/chat/completions", headers, payload).strip()
    return text, time.time() - t0


def panggil_dengan_retry(fn, nama, max_attempts=3):
    """Panggil model dengan retry untuk 429/503/timeout (beban sesaat)."""
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as e:
            msg = type(e).__name__ + ": " + str(e)[:150]
            retryable = ("429" in msg) or ("503" in msg) or ("UNAVAILABLE" in msg) or ("timeout" in msg.lower()) or ("timed out" in msg.lower())
            log("  [" + nama + " percobaan " + str(attempt) + "] " + msg[:110])
            if (not retryable) or attempt == max_attempts:
                raise
            tunggu = min(2 ** attempt * 10, 60)
            log("  menunggu " + str(tunggu) + "s lalu mencoba lagi...")
            time.sleep(tunggu)
    raise RuntimeError("retry habis")


def main():
    load_env()
    ap = argparse.ArgumentParser(description="Benchmark VLM Gemini vs inkling")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--gemini-model", default="gemini-3.5-flash-lite")
    ap.add_argument("--nvidia-model", default="thinkingmachines/inkling-2-small")
    args = ap.parse_args()

    sampel = pilih_sampel(args.samples)
    log("Sampel: " + str(len(sampel)) + " gambar")
    hasil = []
    for p in sampel:
        log("UJI: " + p.name)
        baris = {"gambar": p.name, "ukuran_kb": round(p.stat().st_size / 1024, 1)}
        try:
            teks, dt = panggil_dengan_retry(lambda: panggil_gemini(p, args.gemini_model), "gemini")
            baris["gemini"] = {"teks": teks, "detik": round(dt, 1), "karakter": len(teks)}
            log("  gemini  : %.1fs, %d karakter" % (dt, len(teks)))
        except Exception as e:
            baris["gemini"] = {"teks": "", "detik": 0, "karakter": 0, "error": type(e).__name__ + ": " + str(e)[:150]}
            log("  gemini  : GAGAL " + baris["gemini"]["error"])
        try:
            teks, dt = panggil_dengan_retry(lambda: panggil_nvidia(p, args.nvidia_model), "inkling")
            baris["inkling"] = {"teks": teks, "detik": round(dt, 1), "karakter": len(teks)}
            log("  inkling : %.1fs, %d karakter" % (dt, len(teks)))
        except Exception as e:
            baris["inkling"] = {"teks": "", "detik": 0, "karakter": 0, "error": type(e).__name__ + ": " + str(e)[:150]}
            log("  inkling : GAGAL " + baris["inkling"]["error"])
        hasil.append(baris)

    (OUT / "benchmark_vlm_gemini_vs_inkling.json").write_text(json.dumps({"dijalankan": now(), "hasil": hasil}, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Benchmark VLM: Gemini flash-lite vs NVIDIA inkling-2-small",
        "",
        "Dijalankan: " + now(),
        "Sampel: gambar chart/figure asli hasil ekstraksi Tahap 4 (folder data/processed/figures).",
        "Prompt identik untuk kedua model (6 bagian: judul, jenis, sumbu, angka, legenda, tren).",
        "",
        "| Gambar | Ukuran | Gemini (karakter/detik) | inkling (karakter/detik) |",
        "|---|---|---|---|",
    ]
    for h in hasil:
        g = h.get("gemini", {})
        i = h.get("inkling", {})
        lines.append("| " + h["gambar"] + " | " + str(h["ukuran_kb"]) + " KB | " + str(g.get("karakter", 0)) + " / " + str(g.get("detik", 0)) + "s" + ((" (" + g["error"][:40] + ")") if g.get("error") else "") + " | " + str(i.get("karakter", 0)) + " / " + str(i.get("detik", 0)) + "s" + ((" (" + i["error"][:40] + ")") if i.get("error") else "") + " |")
    for h in hasil:
        lines.append("")
        lines.append("---")
        lines.append("## " + h["gambar"] + " (" + str(h["ukuran_kb"]) + " KB)")
        for nama, kunci in (("Gemini flash-lite", "gemini"), ("inkling-2-small", "inkling")):
            d = h.get(kunci, {})
            lines.append("")
            lines.append("### " + nama + " - " + str(d.get("karakter", 0)) + " karakter, " + str(d.get("detik", 0)) + " detik")
            if d.get("error"):
                lines.append("GAGAL: " + d["error"])
            else:
                lines.append("")
                lines.append(d.get("teks", ""))
    (OUT / "benchmark_vlm_gemini_vs_inkling.md").write_text(NL.join(lines), encoding="utf-8")
    log("Laporan: data/processed/benchmark_vlm_gemini_vs_inkling.md")


NL = chr(10)

if __name__ == "__main__":
    sys.exit(main())

