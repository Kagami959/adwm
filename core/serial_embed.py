#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Cross-modulation embedding: VM message derived from mod-4 business message P.

Channel 1 (mod-4 duration): carries P (8 bits), already embedded by DuraMark.
Channel 2 (VoiceMark residual): carries 16 bits = [CRC8(P) | P].

This ties the two channels to the SAME business message with a checksum,
enabling cross-validation at detection time (splice/replace detection).
"""
import argparse
import csv
import os

import soundfile as sf
import torch
import torchaudio

from receiver import encode_payload
from runtime import DATA_DIR, load_voicemark


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", default=f"{DATA_DIR}/results/output_wm_mod4")
    p.add_argument("--output_dir", default=f"{DATA_DIR}/results/serial_wm")
    p.add_argument("--meta", default=f"{DATA_DIR}/results/serial_embed_meta.csv")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    m, string_to_message = load_voicemark(device)

    os.makedirs(args.output_dir, exist_ok=True)
    rows = []
    for name in sorted(os.listdir(args.input_dir)):
        if not name.endswith(".wav"):
            continue
        uid, P = os.path.splitext(name)[0].split("_")
        msg16 = encode_payload(P)
        audio_path = os.path.join(args.input_dir, name)
        samples, sr = sf.read(audio_path, dtype="float32", always_2d=True)
        wav = torch.from_numpy(samples[:, :1].T.copy())
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)
        wav = wav[:1].to(device).unsqueeze(1)
        msg = string_to_message(msg16, 1).to(device)
        with torch.no_grad():
            out = m(wav, message=msg)
        wm = out["recon_wm"][..., : wav.shape[-1]]
        sf.write(os.path.join(args.output_dir, name), wm[0, 0].cpu().numpy(), 16000)
        row = {"file": name, "uid": uid, "P_mod4": P, "msg_vm16": msg16, "crc8": msg16[:8]}
        rows.append(row)
        print(row, flush=True)
    if not rows:
        p.error("input_dir contains no .wav recordings")
    os.makedirs(os.path.dirname(os.path.abspath(args.meta)), exist_ok=True)
    with open(args.meta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("SERIAL_EMBED_DONE")


if __name__ == "__main__":
    main()
