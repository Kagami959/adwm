#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E1.1 per-condition attribution table.

wf_eval_cond.py pools the four conditions into one number. For the manuscript we
need per-condition exact-message recovery for each ablation mode, plus the
pre-adaptation ("frozen") baseline that already exists in features/p1a.
"""
import csv, glob, json, os, collections

import numpy as np

EXP = '/root/autodl-tmp/exp20260907'
FEAT = f'{EXP}/features'
OUT = '/root/autodl-tmp/selfvc_test/results/wf'
CONDS = ['clean', 'cosyvoice', 'freevc', 'maskgct']
SEEDS = [0, 1, 2, 3, 4]
L = 8
TAU_R, TAU_D = 0.73, 0.30


def load_gt():
    gt = {}
    with open(f'{OUT}/../sota_v2/voicemark/wm/meta.csv', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            gt[r['host']] = [int(c) for c in r['P']]
    return gt


GT = load_gt()


def host_of(sid):
    for t in sid.split('_'):
        if t.startswith('tst'):
            return t
    return sid


def d0(d):
    return abs(d - 4.0 * round(d / 4.0))


def d1(d):
    return abs(d - (4.0 * round((d - 2.0) / 4.0) + 2.0))


def decode(dur):
    if not dur:
        return None, None
    di = dur.get('d_i')
    if not di or len(di) < L:
        return None, None
    s = np.asarray([d0(x) - d1(x) for x in di], dtype=float)
    b = []
    for j in range(L):
        idx = [i for i in range(len(s)) if (i % L) == j]
        b.append(1 if (len(idx) and s[idx].sum() > 0) else 0)
    return b, float(np.mean(np.abs(s)))


def emr(p, g):
    if p is None:
        return 0.0
    pb = [int(c) for c in p] if isinstance(p, str) else [int(v) for v in p]
    return 1.0 if pb == g else 0.0


def read_pair(durf, resf):
    """-> {(cond): {host: emr}} for the matcher rule"""
    D, R = {}, {}
    for fp, dst in ((durf, D), (resf, R)):
        if not fp or not os.path.exists(fp):
            continue
        for line in open(fp, encoding='utf-8'):
            r = json.loads(line)
            h = host_of(r['sample_id'])
            cond = r['sample_id'].split('_')[-1]
            dst.setdefault(cond, {})[h] = r
    out = collections.defaultdict(dict)
    for cond in CONDS:
        hosts = sorted(set(D.get(cond, {})) & set(R.get(cond, {})) & set(GT))
        for h in hosts:
            g = GT[h]
            rr = R[cond][h]['res']
            Pv = rr.get('P_v')
            aR = bool(rr.get('crc_ok')) and float(rr.get('presence', 0)) > TAU_R
            Pd, cD = decode(D[cond][h].get('dur'))
            aD = Pd is not None and cD is not None and cD > TAU_D
            pred = Pv if aR else (Pd if aD else None)
            out[cond][h] = emr(pred, g)
    return out


MODES = []
# frozen baseline = pre-adaptation checkpoints (features/p1a)
for s in SEEDS:
    MODES.append((f'frozen (pre-adapt, s{s})',
                  f'{FEAT}/p1a/test_dual_dur.jsonl',
                  f'{FEAT}/p1a/test_dual_res_s{s}.jsonl'))
# published checkpoints = dets_pres = the paper's own adapted detector.
# Control: our `full` retrain must reproduce this row.
for s in [0, 1, 2]:
    MODES.append((f'published dets_pres (s{s})',
                  f'{FEAT}/p1a/test_dual_dur.jsonl',
                  f'{FEAT}/p1a_v2/test_dual_res_s{s}.jsonl'))
for mode in ['presence_only', 'message_only', 'full']:
    for s in SEEDS:
        MODES.append((f'{mode} (s{s})',
                      f'{OUT}/E11/{mode}_s{s}_dur.jsonl',
                      f'{OUT}/E11/{mode}_s{s}_res.jsonl'))

rows = []
for name, df, rf in MODES:
    r = read_pair(df, rf)
    if not r:
        continue
    rec = {'mode': name}
    for c in CONDS:
        rec[c] = 100 * float(np.mean(list(r[c].values()))) if r.get(c) else None
    rec['mean_attacked'] = (np.mean([rec[c] for c in CONDS[1:]])
                            if all(rec[c] is not None for c in CONDS[1:]) else None)
    rows.append(rec)

print(f"{'mode':26s}" + ''.join(f'{c:>12s}' for c in CONDS) + f"{'mean(att)':>12s}")
print('-' * 90)
for rec in rows:
    line = f"{rec['mode']:26s}"
    for c in CONDS:
        line += f"{rec[c]:12.2f}" if rec[c] is not None else f"{'--':>12s}"
    line += f"{rec['mean_attacked']:12.2f}" if rec['mean_attacked'] is not None else f"{'--':>12s}"
    print(line)

# aggregate per mode (mean over seeds)
print('\n--- aggregated over seeds ---')
agg = collections.defaultdict(lambda: collections.defaultdict(list))
for rec in rows:
    base = rec['mode'].split(' (')[0]
    for c in CONDS:
        if rec[c] is not None:
            agg[base][c].append(rec[c])
print(f"{'mode':20s}" + ''.join(f'{c:>14s}' for c in CONDS))
for base, d in agg.items():
    line = f'{base:20s}'
    for c in CONDS:
        v = d.get(c, [])
        line += f"{np.mean(v):8.2f}±{np.std(v):4.2f}" if v else f"{'--':>14s}"
    print(line)

with open(f'{OUT}/E11_attribution_table.json', 'w', encoding='utf-8') as f:
    json.dump({'rows': rows,
               'agg': {k: {c: list(v) for c, v in d.items()} for k, d in agg.items()}},
              f, indent=1, ensure_ascii=False)
print(f'\nWROTE {OUT}/E11_attribution_table.json')
