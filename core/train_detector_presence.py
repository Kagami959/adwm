#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E03-presence-v2: retrain WMDetector with chunk CE + presence BCE (pos->1, neg->0).

Residual input = Ecodec(x) - z1. Message heads init from existing fine-tuned
detector; presence head trained toward 1 on watermarked audio and 0 on
unwatermarked (residual-absent) negatives.

Args:
  --config dual|residual  --seed 0|1|2
  --train_list json [{audio,P,host}]
  --neg_dir dir           unwatermarked negatives (glob **/*.wav)
  --init_detector path    existing det_*.pt
  --out_dir dir  --updates int  --lambda_pres float  --neg_prob float
  --save_every int  --smoke N
"""
import argparse, glob, json, os, random, subprocess, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from runtime import AUGMENTATION_DIR, SPEECH_CONFIG, SPEECH_CHECKPOINT, VOICEMARK_DIR

sys.path.insert(0, str(VOICEMARK_DIR))
from speechtokenizer import SpeechTokenizer  # noqa: E402

ST_CFG = str(SPEECH_CONFIG)
ST_CKPT = str(SPEECH_CHECKPOINT)
SR = 16000
TMP = str(AUGMENTATION_DIR / "presence")
CRCPOLY = 0x07


def crc8(data, poly=CRCPOLY):
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ poly) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def msg16_from_P(P):
    return f"{crc8(bytes([int(P, 2)])):08b}" + P


def chunk_targets(msg16):
    syms = []
    for c in range(4):
        bits = msg16[c * 4:(c + 1) * 4]
        val = 0
        for b, ch in enumerate(bits):
            val += int(ch) << b
        syms.append(val)
    return syms


class WMDetector(nn.Module):
    def __init__(self, input_channels=1024, nbits=16, nchunk_size=4, d_model=512):
        super().__init__()
        self.nchunk_size = nchunk_size
        self.nbits = nbits
        self.d_model = d_model
        self.nchunks = nbits // nchunk_size
        self.embedding = nn.Conv1d(input_channels, d_model, kernel_size=1)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=d_model, nhead=1, dim_feedforward=d_model * 2,
                                       activation="gelu", batch_first=True), num_layers=8)
        self.watermark_head = nn.Linear(d_model, 1)
        self.message_heads = nn.ModuleList(nn.Linear(d_model, 2 ** nchunk_size) for _ in range(self.nchunks))
        self.nchunk_embeddings = nn.Parameter(torch.randn(self.nchunks, d_model))

    def forward(self, x):
        batch_size, input_channels, time_steps = x.shape
        x = self.embedding(x).permute(0, 2, 1)
        nchunk_embeds = self.nchunk_embeddings.unsqueeze(0).expand(batch_size, -1, -1)
        x = torch.cat([nchunk_embeds, x], dim=1)
        x = self.transformer(x)
        logits = self.watermark_head(x[:, self.nchunks:]).squeeze(-1)
        msg = x[:, :self.nchunks]
        chunk_logits = torch.cat([h(msg[:, i, :]).unsqueeze(1) for i, h in enumerate(self.message_heads)], dim=1)
        return logits, chunk_logits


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


def _ffmpeg_codec(wav_np, out_ext, codec_args):
    os.makedirs(TMP, exist_ok=True)
    p = os.path.join(TMP, "d")
    _save_wav(wav_np, p + ".wav")
    out = p + out_ext
    if subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", p + ".wav"] + codec_args + [out]).returncode != 0:
        return wav_np
    if subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", out, p + ".wav"]).returncode != 0:
        return wav_np
    w, _ = torchaudio.load(p + ".wav")
    return w[0].numpy()


def distort_mp3(wav_np, br):
    return _ffmpeg_codec(wav_np, ".mp3", ["-b:a", f"{br}k"])


def distort_aac(wav_np, br):
    return _ffmpeg_codec(wav_np, ".aac", ["-c:a", "aac", "-b:a", f"{br}k"])


def distort_resample(wav_np, sr_new):
    w = torch.from_numpy(wav_np).unsqueeze(0)
    w = torchaudio.functional.resample(w, SR, sr_new)
    w = torchaudio.functional.resample(w, sr_new, SR)
    return w[0].numpy()


def distort_noise(wav_np, snr_db):
    sig = wav_np
    noise = np.random.randn(len(sig)).astype(np.float32)
    sp = np.sum(sig ** 2) / len(sig)
    np_ = np.sum(noise ** 2) / len(noise)
    scale = np.sqrt(sp / (np_ * 10 ** (snr_db / 10)))
    return sig + scale * noise


def distort_lowpass(wav_np, cutoff):
    from torchaudio.functional import lowpass_biquad
    w = torch.from_numpy(wav_np).unsqueeze(0)
    return lowpass_biquad(w, SR, cutoff)[0].numpy()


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


def residual(st, x, n_q):
    with torch.no_grad():
        e = st.encoder(x)
        _, _, _, q_list = st.quantizer(e, layers=list(range(n_q)))
        return (e - q_list[0]).contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=["dual", "residual"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--train_list", required=True)
    ap.add_argument("--neg_dir", default="")
    ap.add_argument("--init_detector", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--updates", type=int, default=3200)
    ap.add_argument("--lambda_pres", type=float, default=0.5)
    ap.add_argument("--neg_prob", type=float, default=0.5)
    ap.add_argument("--save_every", type=int, default=800)
    ap.add_argument("--smoke", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)

    data = json.load(open(args.train_list, encoding="utf-8"))
    pairs = [(d["audio"], torch.tensor([chunk_targets(msg16_from_P(d["P"]))], dtype=torch.long)) for d in data]
    neg_files = sorted(glob.glob(os.path.join(args.neg_dir, "**", "*.wav"), recursive=True)) if args.neg_dir else []
    print(f"[pres-v2 {args.config} s{args.seed}] pos={len(pairs)} neg={len(neg_files)} updates={args.updates} "
          f"lambda_pres={args.lambda_pres} neg_prob={args.neg_prob}")

    dev = torch.device(args.device)
    st = SpeechTokenizer.load_from_checkpoint(ST_CFG, ST_CKPT).to(dev).eval()
    for p in st.parameters():
        p.requires_grad = False
    det = WMDetector().to(dev)
    det.load_state_dict(torch.load(args.init_detector, map_location="cpu", weights_only=False))
    print("init detector loaded:", os.path.basename(args.init_detector))
    for p in det.parameters():
        p.requires_grad = True

    os.makedirs(args.out_dir, exist_ok=True)
    opt = torch.optim.Adam(det.parameters(), lr=3e-5, betas=(0.9, 0.999), weight_decay=0.0)
    n_q = st.n_q
    step = 0; ep = 0; t0 = time.time(); loss_acc = 0.0
    ones = torch.ones(1, 1).to(dev)
    zeros = torch.zeros(1, 1).to(dev)

    while step < args.updates:
        erng = random.Random(args.seed * 1000 + ep)
        perm = list(range(len(pairs))); erng.shuffle(perm)
        for k in perm:
            if step >= args.updates:
                break
            f, tgt = pairs[k]
            x = load_audio(f, dev)
            if erng.random() < 0.7:
                x = torch.from_numpy(random_distort(x.squeeze().cpu().numpy(), erng)).to(dev).view(1, 1, -1)
            emb = residual(st, x, n_q)
            logits, cl = det(emb)
            ce = F.cross_entropy(cl.reshape(-1, 16), tgt.to(dev).reshape(-1))
            # presence on positive -> 1 (per-frame BCE then mean over frames)
            pres_pos = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
            loss = ce + args.lambda_pres * pres_pos
            # negative sample -> presence 0
            if neg_files and erng.random() < args.neg_prob:
                nx = load_audio(erng.choice(neg_files), dev)
                nemb = residual(st, nx, n_q)
                nlogits, _ = det(nemb)
                pres_neg = F.binary_cross_entropy_with_logits(nlogits, torch.zeros_like(nlogits))
                loss = loss + args.lambda_pres * pres_neg
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(det.parameters(), 1.0)
            opt.step()
            step += 1; loss_acc += loss.item()
            if step % 50 == 0:
                print(f"[{args.config} s{args.seed}] step={step} loss={loss_acc/min(step,50):.4f} "
                      f"ce={ce.item():.4f} pres_pos={pres_pos.item():.4f} el={(time.time()-t0)/60:.1f}min", flush=True)
                loss_acc = 0.0
            if args.save_every and step % args.save_every == 0:
                torch.save(det.state_dict(), os.path.join(args.out_dir, f"det_{args.config}_seed{args.seed}_up{step}.pt"))
            if args.smoke and step >= args.smoke:
                print("SMOKE_DONE"); return
        ep += 1
    out = os.path.join(args.out_dir, f"det_{args.config}_seed{args.seed}_up{args.updates}.pt")
    if not os.path.exists(out):
        torch.save(det.state_dict(), out)
    print(f"TRAIN_DONE {args.config} s{args.seed} elapsed={(time.time()-t0)/60:.1f}min")


if __name__ == "__main__":
    main()
