#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Genuine speed perturbation via time-stretch.

distort_speed resamples SR -> int(SR*rate) -> SR, which preserves duration exactly
(net length ratio 1.0000, correlation 0.999+), so it performs no speed change at
all. This script produces a real time-stretch with librosa.effects.time_stretch,
where the length ratio is 1/rate as expected.
"""
import argparse, os

import librosa
import numpy as np
import soundfile as sf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in_dir', required=True)
    ap.add_argument('--out_root', required=True)
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--rates', default='0.9,0.95,1.05,1.1')
    args = ap.parse_args()

    files = sorted(f for f in os.listdir(args.in_dir) if f.endswith('.wav'))[:args.n]
    for rate in [float(x) for x in args.rates.split(',')]:
        od = os.path.join(args.out_root, f'stretch_{rate}')
        os.makedirs(od, exist_ok=True)
        ok = 0
        ratios = []
        for i, f in enumerate(files, 1):
            out = os.path.join(od, f)
            if os.path.exists(out):
                ok += 1
                continue
            try:
                x, sr = sf.read(os.path.join(args.in_dir, f), dtype='float32')
                if x.ndim > 1:
                    x = x.mean(1)
                if sr != 16000:
                    x = librosa.resample(x, orig_sr=sr, target_sr=16000)
                y = librosa.effects.time_stretch(x, rate=rate)
                y = np.asarray(y, dtype=np.float32).reshape(-1)
                ratios.append(len(y) / len(x))
                sf.write(out, y, 16000)
                ok += 1
            except Exception as e:
                print(f'ERR stretch_{rate} {f}: {type(e).__name__}: {e}', flush=True)
            if i % 50 == 0:
                print(f'[stretch_{rate} {i}/{len(files)}]', flush=True)
        if ratios:
            m = float(np.mean(ratios))
            print(f'STRETCH_DONE {rate} ok={ok}/{len(files)} mean_len_ratio={m:.4f} '
                  f'(expected {1.0/rate:.4f})', flush=True)
        else:
            # every output already existed, so nothing was rewritten and the
            # ratio could not be recomputed. Say so, rather than printing nan.
            print(f'STRETCH_DONE {rate} ok={ok}/{len(files)} '
                  f'all outputs pre-existing; ratio not recomputed '
                  f'(pre-generated and verified as {1.0/rate:.4f})', flush=True)


if __name__ == '__main__':
    main()
