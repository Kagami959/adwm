#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""F2  Score a negative set with the residual branch and split calibration/test.

The point of 1000 negatives is not to lower the false-acceptance rate (more data
cannot do that) but to estimate it well enough to be useful, and to check whether it
is concentrated on particular speakers. We therefore report:
  * calibration half vs test half (the threshold is NOT tuned here; tau stays 0.73)
  * per-speaker acceptance, with the speaker-level rate alongside the utterance-level
    one, since utterances within a speaker are not independent
  * a cluster-robust interval obtained by bootstrapping SPEAKERS, not utterances
"""
import argparse, collections, csv, glob, json, os, sys

import numpy as np
import torch

sys.path.insert(0, '/root/selfvc_test')
import train_detector_presence as T  # noqa: E402

TAU = 0.73
DEV = torch.device('cuda:0')


def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--meta', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag', default='neg')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    spk = {}
    with open(args.meta, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            spk[f"{r['uid']}_{r['P']}.wav"] = int(r['spk'])

    st = T.SpeechTokenizer.load_from_checkpoint(T.ST_CFG, T.ST_CKPT).to(DEV).eval()
    det = T.WMDetector().to(DEV)
    det.load_state_dict(torch.load(
        f'/root/autodl-tmp/exp20260907/checkpoints/dets_pres/det_dual_seed{args.seed}_up3200.pt',
        map_location='cpu', weights_only=False))
    det.eval()

    files = sorted(glob.glob(f'{args.dir}/*.wav'))
    rows = []
    for i, fp in enumerate(files, 1):
        b = os.path.basename(fp)
        if b not in spk:
            continue
        try:
            x = T.load_audio(fp, DEV)
            with torch.no_grad():
                e = st.encoder(x)
                _, _, _, q = st.quantizer(e, layers=list(range(st.n_q)))
                logits, _ = det((e - q[0]).contiguous())
                p = float(torch.sigmoid(logits).mean().item())
        except Exception as ex:
            print('ERR', b, ex)
            continue
        rows.append({'file': b, 'spk': spk[b], 'presence': p, 'accept': int(p > TAU)})
        if i % 200 == 0:
            print(f'  {i}/{len(files)}', flush=True)

    n = len(rows)
    k = sum(r['accept'] for r in rows)
    lo, hi = wilson(k, n)
    per = collections.defaultdict(list)
    for r in rows:
        per[r['spk']].append(r['accept'])

    # cluster bootstrap over speakers
    rng = np.random.RandomState(7)
    keys = sorted(per)
    bs = []
    for _ in range(4000):
        pick = [keys[j] for j in rng.randint(0, len(keys), len(keys))]
        vals = [x for j in pick for x in per[j]]
        bs.append(np.mean(vals))
    clo, chi = 100 * np.percentile(bs, [2.5, 97.5])

    # split: first half of files = calibration, second half = test. The comment
    # used to ASSERT that synthesis order rotates speakers so each half covers
    # all 10 -- check it instead, because an unbalanced split would silently
    # make the two halves incomparable.
    half = n // 2
    cal, tst = rows[:half], rows[half:]
    spk_cal = {r['spk'] for r in cal}
    spk_tst = {r['spk'] for r in tst}
    spk_all = set(keys)
    split_balanced = (spk_cal == spk_all and spk_tst == spk_all)

    rep = []
    rep.append(f'=== {args.tag}  n={n}  detector seed {args.seed} ===')
    rep.append(f'  utterance-level  {100*k/n:6.2f}%  Wilson95 [{lo:.2f}, {hi:.2f}]'
               f'   cluster-bootstrap95 [{clo:.2f}, {chi:.2f}]')
    for nm, sub in (('calibration', cal), ('test', tst)):
        kk = sum(r['accept'] for r in sub)
        l2, h2 = wilson(kk, len(sub))
        rep.append(f'  {nm:12s} n={len(sub):4d}  {100*kk/len(sub):6.2f}%  '
                   f'Wilson95 [{l2:.2f}, {h2:.2f}]')
    # ---- calibration-derived working point (the point of the F2 design) ----
    cal_p = np.array([r['presence'] for r in cal])
    tst_p = np.array([r['presence'] for r in tst])
    working = {}
    for target in (0.01, 0.001):
        # largest threshold whose calibration-half FAR is still <= target
        cand = np.sort(cal_p)[::-1]
        k_allow = int(np.floor(target * len(cal_p)))
        tau = float(cand[k_allow]) if k_allow < len(cand) else 1.0
        far_test = 100.0 * float(np.mean(tst_p > tau)) if len(tst_p) else float('nan')
        far_cal = 100.0 * float(np.mean(cal_p > tau)) if len(cal_p) else float('nan')
        working[target] = {'tau': tau, 'far_cal_pct': far_cal, 'far_test_pct': far_test}
        rep.append(f'  calibrated @FAR<={100*target:.1f}%: tau={tau:.4f}  '
                   f'cal {far_cal:.2f}%  TEST {far_test:.2f}%   <- independent estimate')

    rep.append(f'  split covers all speakers: '
               f'cal={len(spk_cal)}/{len(spk_all)}  test={len(spk_tst)}/{len(spk_all)}'
               + ('' if split_balanced else '   *** UNBALANCED SPLIT ***'))
    rep.append(f'  per-speaker accepts: ' +
               ' '.join(f'{int(sum(per[s]))}/{len(per[s])}' for s in keys))
    rep.append(f'  speakers with >=1 accept: {sum(1 for s in keys if sum(per[s])>0)}/{len(keys)}')
    rep.append(f'  presence: mean {np.mean([r["presence"] for r in rows]):.4f}  '
               f'median {np.median([r["presence"] for r in rows]):.6f}')
    txt = '\n'.join(rep)
    print(txt, flush=True)
    with open(f'{args.out}/{args.tag}_report.txt', 'w', encoding='utf-8') as f:
        f.write(txt)
    with open(f'{args.out}/{args.tag}_results.json', 'w', encoding='utf-8') as f:
        json.dump({'n': n, 'accept_pct': 100 * k / n, 'wilson': [lo, hi],
                   'cluster_ci': [clo, chi],
                   'per_speaker': {str(s): [int(sum(per[s])), len(per[s])] for s in keys},
                   'cal_pct': 100 * sum(r['accept'] for r in cal) / max(1, len(cal)),
                   'test_pct': 100 * sum(r['accept'] for r in tst) / max(1, len(tst)),
                   'split_balanced': bool(split_balanced),
                   'calibrated_working_points': {str(k): v for k, v in working.items()}},
                  f, indent=1)
    with open(f'{args.out}/{args.tag}_perfile.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['file', 'spk', 'presence', 'accept'])
        w.writeheader()
        for r in rows:
            w.writerow(r)


if __name__ == '__main__':
    main()
