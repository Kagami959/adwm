#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Plain (no watermark) host synthesis for carrier controls.

Same CosyVoice no-ref backend as duramark_noref_embed.py but watermark_bits=None
(DURAMARK_MOD left untouched; no mod-4 constraint applied). Writes uid_P.wav so
the downstream VoiceMark embed step can read P from the filename, matching the
old pipeline layout; truth is only used by the embedder, never by inference.

Args: --text_scp, --output_dir, --model_dir, --payloads (default LEGAL list)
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

from runtime import DURATION_TTS_DIR, configure_duration_imports, require_file

configure_duration_imports()

LEGAL_P = ["00000101", "00101010", "11101100", "01110110", "00100111",
           "10101100", "11010010", "01010101", "11110000", "00001111"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--text_scp", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--model_dir", default=str(DURATION_TTS_DIR))
    p.add_argument("--n", type=int, default=10**6)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    lines = open(args.text_scp, encoding="utf-8").read().strip().splitlines()
    lines = lines[: args.n]

    from duramark.tts.cosyvoice import CosyVoice
    require_file(Path(args.model_dir) / 'cosyvoice.yaml')
    cosyvoice = CosyVoice(args.model_dir, load_jit=False, load_onnx=False)
    resampler = Resample(orig_freq=22050, new_freq=16000)

    done = 0
    for i, line in enumerate(lines):
        if "\t" in line:
            uid, text = line.split("\t", 1)
        else:
            uid, text = line.split(" ", 1)
        text = text.strip()
        P = LEGAL_P[(i + args.seed) % len(LEGAL_P)]
        out_path = os.path.join(args.output_dir, f"{uid}_{P}.wav")
        if os.path.exists(out_path):
            continue
        with torch.inference_mode():
            for j in cosyvoice.inference_no_ref(text, stream=False):  # no bits -> plain
                wav = resampler(j["tts_speech"])
                torchaudio.save(out_path, wav, 16000)
                break  # single segment expected
        done += 1
        print(f"[{i+1}/{len(lines)}] {uid} ok", flush=True)
    print(f"SYNTH_PLAIN_DONE done={done} out={args.output_dir}")


if __name__ == "__main__":
    main()
