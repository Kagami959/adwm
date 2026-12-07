#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E6.1 signal-level attack battery applied to already-watermarked audio.

The training augmentation used these distortions, but training on an augmentation
is not evidence of test-time robustness. This applies a fixed, seeded attack set
at test time so the claim can actually be measured.
"""
import argparse, json, os, sys

import numpy as np
import soundfile as sf

sys.path.insert(0, '/root/selfvc_test')
import train_detector_presence as T  # noqa: E402

ATTACKS = []
for br in (64, 96, 128):
    ATTACKS.append((f'mp3_{br}k', lambda x, r, br=br: T.distort_mp3(x, br)))
for br in (64, 128):
    ATTACKS.append((f'aac_{br}k', lambda x, r, br=br: T.distort_aac(x, br)))
for sr in (8000, 16000, 22050, 32000):
    ATTACKS.append((f'resample_{sr}', lambda x, r, sr=sr: T.distort_resample(x, sr)))
for snr in (10, 20, 30):
    ATTACKS.append((f'noise_{snr}db', lambda x, r, snr=snr: T.distort_noise(x, snr)))
for co in (3000, 5000, 7000):
    ATTACKS.append((f'lowpass_{co}', lambda x, r, co=co: T.distort_lowpass(x, co)))
for rate in (0.9, 0.95, 1.05, 1.1):
    ATTACKS.append((f'speed_{rate}', lambda x, r, rate=rate: T.distort_speed(x, rate)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in_dir', required=True)
    ap.add_argument('--out_root', required=True)
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--only', default='', help='comma list of attack names to run')
    args = ap.parse_args()

    want = set(args.only.split(',')) if args.only else None
    files = sorted(f for f in os.listdir(args.in_dir) if f.endswith('.wav'))[:args.n]
    print(f'signal attacks: {len(files)} inputs x {len(ATTACKS)} attacks', flush=True)

    for name, fn in ATTACKS:
        if want and name not in want:
            continue
        od = os.path.join(args.out_root, name)
        os.makedirs(od, exist_ok=True)
        ok = 0
        for i, f in enumerate(files, 1):
            out = os.path.join(od, f)
            if os.path.exists(out):
                ok += 1; continue
            try:
                x, sr = sf.read(os.path.join(args.in_dir, f), dtype='float32')
                if x.ndim > 1:
                    x = x.mean(1)
                if sr != 16000:
                    continue
                y = fn(x, None)
                y = np.asarray(y, dtype=np.float32)
                sf.write(out, y, 16000)
                ok += 1
            except Exception as e:
                print(f'ERR {name} {f}: {e}', flush=True)
            if i % 50 == 0:
                print(f'[{name} {i}/{len(files)}]', flush=True)
        print(f'ATTACK_DONE {name} ok={ok}/{len(files)}', flush=True)


if __name__ == '__main__':
    main()
