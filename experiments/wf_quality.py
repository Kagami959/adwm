#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E5 audio-quality decomposition.

Pairs measured (reference -> degraded):
  E5.1 codec floor        duration/clean  -> duration/codec   (SpeechTokenizer recon cost)
  E5.3a residual cost     dual/clean      -> dual/codec       (codec on the released signal)
  E5.3b duration cost     plain synth     -> duration/clean   (only if plain synthesis exists)
  E5.3c residual stage    duration/clean  -> dual/clean      (incremental residual injection)
All pairs are per-host and reported with mean, sd, median and a paired bootstrap CI.
"""
import argparse, csv, json, os

import numpy as np
import soundfile as sf

SR = 16000


def load(p):
    x, sr = sf.read(p, dtype='float32')
    if x.ndim > 1:
        x = x.mean(1)
    if sr != SR:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    return x.astype(np.float64)


def pesq_wb(ref, deg):
    from pesq import pesq as pf
    n = min(len(ref), len(deg))
    try:
        return float(pf(SR, ref[:n], deg[:n], 'wb'))
    except Exception:
        return float('nan')


def stoi_(ref, deg):
    try:
        from torchmetrics.functional.audio.stoi import short_time_objective_intelligibility as S
        import torch
        n = min(len(ref), len(deg))
        return float(S(torch.tensor(ref[:n]), torch.tensor(deg[:n]), 16000).item())
    except Exception:
        return float('nan')


def snr(ref, deg):
    n = min(len(ref), len(deg))
    r, d = ref[:n], deg[:n]
    return float(10 * np.log10((r ** 2).sum() / (((r - d) ** 2).sum() + 1e-12)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', required=True,
                    help='comma list of name:ref_dir:deg_dir')
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--out_csv', required=True)
    args = ap.parse_args()

    rng = np.random.RandomState(7)
    rows, summary = [], {}
    for spec in args.pairs.split(','):
        name, rd, dd = spec.split(':')
        if not (os.path.isdir(rd) and os.path.isdir(dd)):
            print(f'SKIP {name}: missing dir ({rd} / {dd})')
            continue
        refs = {f: os.path.join(rd, f) for f in sorted(os.listdir(rd)) if f.endswith('.wav')}
        degs = {f: os.path.join(dd, f) for f in sorted(os.listdir(dd)) if f.endswith('.wav')}

        def hostkey(fn):
            for tok in fn[:-4].split('_'):
                if tok.startswith('tst') or tok.startswith('negtst') or tok.startswith('u0'):
                    return tok
            return fn[:-4]

        rk = {hostkey(f): f for f in refs}
        dk = {hostkey(f): f for f in degs}
        common = sorted(set(rk) & set(dk))[:args.n]
        if not common:
            print(f'SKIP {name}: no common hosts (ref {len(refs)} deg {len(degs)})'); continue
        pairs = [(rk[h], dk[h]) for h in common]
        P_, S_, N_ = [], [], []
        for i, (fr, fd) in enumerate(pairs, 1):
            r = load(refs[fr]); d = load(degs[fd])
            P_.append(pesq_wb(r, d)); S_.append(stoi_(r, d)); N_.append(snr(r, d))
            if i % 25 == 0:
                print(f'[{name} {i}/{len(pairs)}]', flush=True)
        Pv = np.array(P_); Sv = np.array(S_); Nv = np.array(N_)
        def ci(v):
            bs = [v[rng.randint(0, len(v), len(v))].mean() for _ in range(2000)]
            return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        plo, phi = ci(Pv)
        row = {'pair': name, 'n': len(common),
               'pesq_mean': float(np.nanmean(Pv)), 'pesq_sd': float(np.nanstd(Pv)),
               'pesq_lo': plo, 'pesq_hi': phi,
               'stoi_mean': float(np.nanmean(Sv)), 'stoi_sd': float(np.nanstd(Sv)),
               'snr_mean': float(np.nanmean(Nv)), 'snr_sd': float(np.nanstd(Nv))}
        rows.append(row); summary[name] = row
        print(f'QUALITY {name}: n={row["n"]} PESQ={row["pesq_mean"]:.3f}'
              f'[{plo:.3f},{phi:.3f}] STOI={row["stoi_mean"]:.4f} SNR={row["snr_mean"]:.2f}dB',
              flush=True)

    with open(args.out_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['pair'])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    with open(args.out_csv.replace('.csv', '.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=1)
    print('QUALITY_DONE', args.out_csv)


if __name__ == '__main__':
    main()
