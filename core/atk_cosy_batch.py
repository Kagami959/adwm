#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Batched CosyVoice-300M zero-shot attack (E02, TTS-cloning condition).

Loads the model once; for each job line "<out>\t<prompt_wav>\t<prompt_text>\t<target_text>"
runs inference_zero_shot(target_text, prompt_text, prompt_wav) and saves a 16k mono wav.
Target text == prompt text in our protocol design (content-preserving re-render of the
source text by a clone model). Resumable: skips existing outputs. Failure -> writes the
line to a .fail file (never silently removed).
"""
import argparse
import os
import sys

import huggingface_hub
if not hasattr(huggingface_hub, "cached_download"):
    huggingface_hub.cached_download = huggingface_hub.hf_hub_download

import torch
import torchaudio
from torchaudio.transforms import Resample

sys.path.insert(0, "/root/autodl-tmp/selfvc_test/third_party/CosyVoiceOriginal")
from cosyvoice.cli.cosyvoice import CosyVoice  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--model_dir", default="/root/autodl-tmp/selfvc_test/models/cosyvoice_300m")
    ap.add_argument("--fails", default="")
    args = ap.parse_args()

    jobs = []
    for line in open(args.jobs, encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) == 4:
            jobs.append(parts)
    print(f"cosy jobs={len(jobs)}")
    model = CosyVoice(args.model_dir, load_jit=False, fp16=False)
    resampler = Resample(orig_freq=model.sample_rate, new_freq=16000)
    fails = open(args.fails, "a", encoding="utf-8") if args.fails else None
    n_ok = 0
    for i, (out, prompt_wav, prompt_text, target_text) in enumerate(jobs, 1):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if os.path.exists(out):
            n_ok += 1
            continue
        try:
            with torch.inference_mode():
                for item in model.inference_zero_shot(
                        target_text, prompt_text, prompt_wav, stream=False):
                    wav = item["tts_speech"]
                    break
            wav = resampler(wav.cpu())
            if wav.dim() == 2:
                wav = wav[0]
            torchaudio.save(out, wav.unsqueeze(0), 16000)
            n_ok += 1
        except Exception as e:
            if fails:
                fails.write(f"{out}\t{prompt_wav}\tERR:{e}\n")
                fails.flush()
            print(f"ERR {out}: {e}", flush=True)
        if i % 20 == 0:
            print(f"[cosy {i}/{len(jobs)}]", flush=True)
    if fails:
        fails.close()
    print(f"COSY_BATCH_DONE ok={n_ok}/{len(jobs)}")


if __name__ == "__main__":
    main()
