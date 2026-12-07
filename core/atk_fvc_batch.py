#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Batched FreeVC attack (E02, VC condition). Content preserved; voice converted
to the fixed reference. Loads the FreeVC model once. Job lines "<out>\t<source>".
Output: 16k mono. Resumable; failures appended to --fails.
"""
import argparse
import os
import sys

import torch
import torchaudio

FVC = "/root/autodl-tmp/selfvc_test/third_party/FreeVC"
REF = "/root/autodl-tmp/selfvc_test/third_party/DuraMark/test_data/audio/SSB17110455.wav"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--reference", default=REF)
    ap.add_argument("--fails", default="")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    jobs = []
    for line in open(args.jobs, encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) == 2:
            jobs.append(parts)
    print(f"fvc jobs={len(jobs)}")

    os.chdir(FVC)
    sys.path.insert(0, FVC)
    import utils
    from models import SynthesizerTrn
    from mel_processing import mel_spectrogram_torch

    hps = utils.get_hparams_from_file(f"{FVC}/configs/freevc-s.json")
    net_g = SynthesizerTrn(
        hps.data.filter_length // 2 + 1,
        hps.train.segment_size // hps.data.hop_length,
        **hps.model,
    ).to(args.device)
    net_g.eval()
    utils.load_checkpoint(f"{FVC}/checkpoints/freevc-s.pth", net_g, None, True)
    cmodel = utils.get_cmodel(0)

    def load_mono(path):
        wav, sr = torchaudio.load(path)
        if wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)
        if sr != hps.data.sampling_rate:
            wav = torchaudio.functional.resample(wav, sr, hps.data.sampling_rate)
        return wav.to(args.device)

    with torch.no_grad():
        wav_tgt = load_mono(args.reference)
        mel_tgt = mel_spectrogram_torch(
            wav_tgt, hps.data.filter_length, hps.data.n_mel_channels,
            hps.data.sampling_rate, hps.data.hop_length, hps.data.win_length,
            hps.data.mel_fmin, hps.data.mel_fmax)

    fails = open(args.fails, "a", encoding="utf-8") if args.fails else None
    n_ok = 0
    for i, (out, source) in enumerate(jobs, 1):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if os.path.exists(out):
            n_ok += 1
            continue
        try:
            with torch.no_grad():
                wav_src = load_mono(source)
                c = utils.get_content(cmodel, wav_src)
                audio = net_g.infer(c, mel=mel_tgt)
                audio = audio[0][0].data.cpu().float()
            if hps.data.sampling_rate != 16000:
                audio = torchaudio.functional.resample(audio, hps.data.sampling_rate, 16000)
            torchaudio.save(out, audio.unsqueeze(0), 16000)
            n_ok += 1
        except Exception as e:
            if fails:
                fails.write(f"{out}\t{source}\tERR:{e}\n")
                fails.flush()
            print(f"ERR {out}: {e}", flush=True)
        if i % 50 == 0:
            print(f"[fvc {i}/{len(jobs)}]", flush=True)
    if fails:
        fails.close()
    print(f"FVC_BATCH_DONE ok={n_ok}/{len(jobs)}")


if __name__ == "__main__":
    main()
