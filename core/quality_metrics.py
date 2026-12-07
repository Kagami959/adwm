#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Audio quality metrics on watermarked audio: PESQ / STOI (torchmetrics+pesq).
Compares clean original (mod-4 only) vs watermarked (v2 wm) for each set.
Usage: python quality_metrics.py --orig_dir <mod4> --wm_dir <wm> --csv out.csv
"""
import argparse
import csv
import glob
import os

import numpy as np
import torch
import torchaudio

from pesq import pesq as pesq_fn


def load_16k(path):
    w, sr = torchaudio.load(path)
    if sr != 16000:
        w = torchaudio.functional.resample(w, sr, 16000)
    return w[0].numpy(), 16000


def stoi(ref, deg, sr=16000):
    # torchmetrics STOI needs torch tensors [..., time]
    from torchmetrics.functional.audio.stoi import short_time_objective_intelligibility
    r = torch.tensor(ref).unsqueeze(0)
    d = torch.tensor(deg).unsqueeze(0)
    n = min(r.shape[-1], d.shape[-1])
    return short_time_objective_intelligibility(r[..., :n], d[..., :n], sr).item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--orig_dir", required=True, help="clean original audio dir (mod-4 only)")
    p.add_argument("--wm_dir", required=True, help="watermarked audio dir")
    p.add_argument("--csv", default="")
    p.add_argument("--limit", type=int, default=200)
    args = p.parse_args()

    rows = []
    files = sorted(glob.glob(os.path.join(args.wm_dir, "*.wav")))[: args.limit]
    for wm_path in files:
        name = os.path.basename(wm_path)
        orig_path = os.path.join(args.orig_dir, name)
        if not os.path.exists(orig_path):
            continue
        ref, _ = load_16k(orig_path)
        deg, _ = load_16k(wm_path)
        n = min(len(ref), len(deg))
        ref, deg = ref[:n], deg[:n]
        try:
            p_score = pesq_fn(16000, ref, deg, "wb")
        except Exception:
            p_score = float("nan")
        try:
            s_score = stoi(ref, deg)
        except Exception:
            s_score = float("nan")
        # SNR
        snr = 10 * np.log10((ref ** 2).sum() / ((ref - deg) ** 2).sum() + 1e-8)
        rows.append({"file": name, "pesq": round(float(p_score), 4),
                     "stoi": round(float(s_score), 4), "snr_db": round(float(snr), 2)})
        if len(rows) % 50 == 0:
            print(f"[{len(rows)}] {name} PESQ={p_score:.3f} STOI={s_score:.3f} SNR={snr:.1f}dB", flush=True)

    if rows:
        pesqs = [r["pesq"] for r in rows if not np.isnan(r["pesq"])]
        stois = [r["stoi"] for r in rows if not np.isnan(r["stoi"])]
        snrs = [r["snr_db"] for r in rows]
        print(f"QUALITY n={len(rows)} mean PESQ={np.mean(pesqs):.3f} "
              f"mean STOI={np.mean(stois):.4f} mean SNR={np.mean(snrs):.2f}dB")
    if args.csv and rows:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
