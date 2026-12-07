#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E03 residual-detector fine-tuning (manifest driven, protocol-conformant).

Configuration `residual_matched` trains on R-only audio; `dual` on dual audio.
Only WMDetector is trained; SpeechTokenizer + message processor frozen.
Supervision: 4x16 chunk cross-entropy of [CRC8(P)|P] targets (no presence
loss, no negatives). Random distortion augmentation p=0.7 (mp3/aac/resample/
noise/lowpass/extra-resample), following the audited legacy distribution.
Adam lr 3e-5 wd0 clip 1.0, batch=1 utterance, fixed 3200 optimizer updates.
Checkpoints saved at updates 800/1600/2400/3200.

Args:
  --config dual|residual      audio root subfolder to read from
  --seed 0|1|2
  --train_list json: list of {"audio": path, "P": "00000101", "host": uid}
  --init_detector path        official detector state dict (init weights)
  --out_dir dir               checkpoints written here
  --device cuda:0
No MaskGCT / test / calibration data enters training. Truth (P) comes from the
train list only; inference-style code paths never read truth from filenames.
"""
import argparse
import json
import math
import os
import random
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

from runtime import AUGMENTATION_DIR, load_voicemark

SR = 16000
TMP = str(AUGMENTATION_DIR / "message")
CRCPOLY = 0x07


def crc8(data: bytes, poly=CRCPOLY) -> int:
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ poly) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def msg16_from_P(P: str) -> str:
    return f"{crc8(bytes([int(P, 2)])):08b}" + P


def chunk_targets(msg16: str):
    syms = []
    for c in range(4):
        bits = msg16[c * 4:(c + 1) * 4]
        val = 0
        for b, ch in enumerate(bits):
            val += int(ch) << b  # little-endian per chunk (matches embedder)
        syms.append(val)
    return syms


def load_audio(path, device):
    w, sr = torchaudio.load(path)
    if sr != SR:
        w = torchaudio.functional.resample(w, sr, SR)
    return w[:1].to(device).unsqueeze(1)


def _save_wav(wav_np, path):
    from scipy.io import wavfile
    a = np.asarray(wav_np, dtype=np.float32).reshape(-1)
    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.clip(a * 32767, -32768, 32767).astype(np.int16)
    wavfile.write(path, SR, x)


def distort_mp3(wav_np, bitrate):
    os.makedirs(TMP, exist_ok=True)
    p = os.path.join(TMP, "d")
    _save_wav(wav_np, p + ".wav")
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", p + ".wav",
                        "-b:a", f"{bitrate}k", p + ".mp3"])
    if r.returncode != 0:
        return wav_np
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", p + ".mp3", p + ".wav"])
    if r.returncode != 0:
        return wav_np
    w, _ = torchaudio.load(p + ".wav")
    return w[0].numpy()


def distort_aac(wav_np, bitrate):
    os.makedirs(TMP, exist_ok=True)
    p = os.path.join(TMP, "d")
    _save_wav(wav_np, p + ".wav")
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", p + ".wav",
                        "-c:a", "aac", "-b:a", f"{bitrate}k", p + ".aac"])
    if r.returncode != 0:
        return wav_np
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", p + ".aac", p + ".wav"])
    if r.returncode != 0:
        return wav_np
    w, _ = torchaudio.load(p + ".wav")
    return w[0].numpy()


def distort_resample(wav_np, sr_new):
    w = torch.from_numpy(wav_np).unsqueeze(0)
    w = torchaudio.functional.resample(w, SR, sr_new)
    w = torchaudio.functional.resample(w, sr_new, SR)
    return w[0].numpy()


def distort_noise(wav_np, snr_db):
    sig = wav_np
    noise = np.random.randn(len(sig)).astype(np.float32)
    sig_p = np.sum(sig ** 2) / len(sig)
    noise_p = np.sum(noise ** 2) / len(noise)
    scale = np.sqrt(sig_p / (noise_p * 10 ** (snr_db / 10)))
    return sig + scale * noise


def distort_lowpass(wav_np, cutoff_hz):
    w = torch.from_numpy(wav_np).unsqueeze(0)
    from torchaudio.functional import lowpass_biquad
    w = lowpass_biquad(w, SR, cutoff_hz)
    return w[0].numpy()


def distort_speed(wav_np, rate):
    w = torch.from_numpy(wav_np)
    w = torchaudio.functional.resample(w, SR, int(SR * rate))
    w = torchaudio.functional.resample(w, int(SR * rate), SR)
    return w[0].numpy()


def random_distort(wav_np, rng):
    r = rng.random()
    if r < 0.20:
        return distort_mp3(wav_np, rng.choice([64, 96, 128]))
    elif r < 0.35:
        return distort_aac(wav_np, rng.choice([64, 96, 128]))
    elif r < 0.55:
        return distort_resample(wav_np, rng.choice([8000, 11025, 22050, 32000]))
    elif r < 0.75:
        return distort_noise(wav_np, rng.uniform(10, 30))
    elif r < 0.88:
        return distort_lowpass(wav_np, rng.choice([3000, 5000, 7000]))
    else:
        return distort_speed(wav_np, rng.uniform(0.9, 1.1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=["dual", "residual"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--train_list", required=True)
    ap.add_argument("--init_detector", help="Optional detector state dict. Defaults to VoiceMark weights.")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--updates", type=int, default=3200)
    ap.add_argument("--save_every", type=int, default=800)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    data = json.load(open(args.train_list, encoding="utf-8"))
    pairs = []
    for d in data:
        pairs.append((d["audio"], torch.tensor([chunk_targets(msg16_from_P(d["P"]))],
                                               dtype=torch.long)))
    print(f"[train {args.config} seed{args.seed}] samples={len(pairs)} "
          f"updates={args.updates} init={args.init_detector or 'VoiceMark'}")

    model, _ = load_voicemark(args.device)
    model.eval()
    for p in model.st_model.parameters():
        p.requires_grad = False
    for p in model.msg_processor.parameters():
        p.requires_grad = False
    for p in model.detector.parameters():
        p.requires_grad = True
    if args.init_detector:
        detector_state = torch.load(args.init_detector, map_location="cpu", weights_only=True)
        model.detector.load_state_dict(detector_state)

    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)
    # deterministic epoch ordering: shuffle indices once per epoch from a per-epoch rng
    idx = list(range(len(pairs)))
    epoch_rng = random.Random(args.seed * 1000 + 0)
    epoch_rng.shuffle(idx)
    order = idx * (args.updates // len(idx) + 2)  # long cyclic schedule
    # rebuild per-epoch reshuffle: we emulate by cycling shuffled epochs below

    opt = torch.optim.Adam(model.detector.parameters(), lr=3e-5,
                           betas=(0.9, 0.999), weight_decay=0.0)
    step = 0
    t0 = time.time()
    ep = 0
    loss_acc = 0.0
    while step < args.updates:
        # reshuffle this epoch deterministically
        erng = random.Random(args.seed * 1000 + ep)
        perm = list(range(len(pairs)))
        erng.shuffle(perm)
        for k in perm:
            if step >= args.updates:
                break
            f, tgt = pairs[k]
            x = load_audio(f, args.device)
            if erng.random() < 0.7:
                x = torch.from_numpy(random_distort(x.squeeze().cpu().numpy(), erng)
                                     ).to(args.device).view(1, 1, -1)
            with torch.no_grad():
                emb = model.st_model.forward_feature(x)
            _, cl = model.detector(emb)
            loss = F.cross_entropy(cl.reshape(-1, 16),
                                   tgt.to(args.device).reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.detector.parameters(), 1.0)
            opt.step()
            step += 1
            loss_acc += loss.item()
            if step % 100 == 0:
                print(f"[{args.config} s{args.seed}] step={step} "
                      f"loss={loss_acc / min(step, 100):.4f} "
                      f"elapsed={(time.time() - t0) / 60:.1f}min", flush=True)
                loss_acc = 0.0
            if step % args.save_every == 0:
                out = os.path.join(args.out_dir,
                                   f"det_{args.config}_seed{args.seed}_up{step}.pt")
                torch.save(model.detector.state_dict(), out)
                print(f"SAVED {out}", flush=True)
        ep += 1
    # final save if not already at last boundary
    out = os.path.join(args.out_dir, f"det_{args.config}_seed{args.seed}_up{args.updates}.pt")
    if not os.path.exists(out):
        torch.save(model.detector.state_dict(), out)
    print(f"TRAIN_DONE {args.config} seed={args.seed} "
          f"elapsed={(time.time() - t0) / 60:.1f}min")


if __name__ == "__main__":
    main()
