#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""DuraMark no-ref embedding for N Chinese texts with FIXED per-file watermark bits.

Emulates cli/embed.py no-ref mode but assigns each utterance a fixed 8-bit P
(cycled through a set of legal messages) so the filename carries the true bits.
"""
import argparse
import os
from pathlib import Path

import huggingface_hub
if not hasattr(huggingface_hub, "cached_download"):
    huggingface_hub.cached_download = huggingface_hub.hf_hub_download
    import diffusers.utils  # noqa
    if not hasattr(diffusers.utils, "cached_download"):
        diffusers.utils.cached_download = huggingface_hub.hf_hub_download

import torch
import torchaudio
from torchaudio.transforms import Resample

from runtime import DATA_DIR, DURATION_TTS_DIR, configure_duration_imports, require_file

configure_duration_imports()

LEGAL_P = ["00000101", "00101010", "11101100", "01110110", "00100111",
           "10101100", "11010010", "01010101", "11110000", "00001111"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--text_scp", default=f"{DATA_DIR}/results/serial200_text.scp")
    p.add_argument("--output_dir", default=f"{DATA_DIR}/results/serial200_mod4")
    p.add_argument("--model_dir", default=str(DURATION_TTS_DIR))
    p.add_argument("--n", type=int, default=200)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    # mod-4 duration encoding is selected via env var (default is mod-2!)
    os.environ["DURAMARK_MOD"] = "4"
    print("[duramark_noref] DURAMARK_MOD=4 (mod-4 duration encoding)", flush=True)
    lines = open(args.text_scp, encoding="utf-8").read().strip().splitlines()
    lines = lines[: args.n]

    from duramark.tts.cosyvoice import CosyVoice
    require_file(Path(args.model_dir) / 'cosyvoice.yaml')
    cosyvoice = CosyVoice(args.model_dir, load_jit=False, load_onnx=False)
    resampler = Resample(orig_freq=22050, new_freq=16000)

    rows = []
    for i, line in enumerate(lines):
        uid, text = line.split(maxsplit=1)
        P = LEGAL_P[i % len(LEGAL_P)]
        out_path = os.path.join(args.output_dir, f"{uid}_{P}.wav")
        if os.path.exists(out_path):
            rows.append((uid, P, "exists")); continue
        with torch.inference_mode():
            gen = cosyvoice.inference_no_ref(text, stream=False, watermark_bits=[int(b) for b in P])
            for j in gen:
                wav = resampler(j["tts_speech"])
                torchaudio.save(out_path, wav, 16000)
        rows.append((uid, P, "ok"))
        if (i + 1) % 20 == 0:
            print(f"[{i+1}/{len(lines)}] {uid} P={P}", flush=True)
    print(f"DURAMARK_NO_REF_DONE total={len(rows)} out={args.output_dir}")


if __name__ == "__main__":
    main()
