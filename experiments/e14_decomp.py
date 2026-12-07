#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E1.4 decomposition: raw branch vs GATED branch EMR, over every config.

Reuses wf_eval_cond's exact decoding so numbers stay comparable, but also
reports the gated branch accuracies that the original script computed and
then dropped from its output.
"""
import csv, json, os
import numpy as np

L = 8
TAU_R, TAU_D = 0.73, 0.30
RES = '/root/autodl-tmp/selfvc_test/results'
E14 = f'{RES}/wf/E14'

NAMES = ['up800', 'up800_s1', 'up800_s2', 'up1600', 'up2400', 'up3200',
         'lam0.1', 'lam1.0', 'neg0.25', 'neg0.25_s1', 'neg0.25_s2', 'neg0.75']


def load_gt():
    gt = {}
    with open(f'{RES}/sota_v2/voicemark/wm/meta.csv', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            gt[row['host']] = [int(c) for c in row['P']]
    return gt


def host_of(sid):
    for tok in sid.split('_'):
        if tok.startswith('tst') or tok.startswith('u0') or tok.startswith('negtst'):
            return tok
    return sid


def d0(d):
    return abs(d - 4.0 * round(d / 4.0))


def d1(d):
    return abs(d - (4.0 * round((d - 2.0) / 4.0) + 2.0))


def decode_dur(dur):
    if not dur:
        return None, None
    di = dur.get('d_i')
    if not di or len(di) < L:
        return None, None
    s = np.asarray([d0(x) - d1(x) for x in di], dtype=float)
    bits = []
    for j in range(L):
        idx = [i for i in range(len(s)) if (i % L) == j]
        bits.append(1 if (len(idx) and s[idx].sum() > 0) else 0)
    return bits, float(np.mean(np.abs(s)))


def emr(p, g):
    if p is None:
        return 0.0
    pb = [int(c) for c in p] if isinstance(p, str) else [int(v) for v in p]
    return 1.0 if pb == g else 0.0


def run(name):
    df, rf = f'{E14}/{name}_dur.jsonl', f'{E14}/{name}_res.jsonl'
    if not (os.path.exists(df) or os.path.exists(rf)):
        return None
    gt = load_gt()
    durf, resf = {}, {}
    if os.path.exists(df):
        for line in open(df, encoding='utf-8'):
            r = json.loads(line)
            durf[r['sample_id']] = (r.get('dur'), r.get('dur_fail'))
    if os.path.exists(rf):
        for line in open(rf, encoding='utf-8'):
            r = json.loads(line)
            resf[r['sample_id']] = r['res']

    raw_r, raw_d, sel = [], [], []
    g_r, g_d = [], []
    n_res_pick, n_dur_pick, n_abst = 0, 0, 0
    # among samples routed to each branch, how often was that branch right?
    for sid in sorted(set(durf) | set(resf)):
        g = gt.get(host_of(sid))
        if g is None:
            continue
        rr = resf.get(sid)
        Pv = rr.get('P_v') if rr else None
        crc = bool(rr.get('crc_ok')) if rr else False
        pres = float(rr.get('presence', 0.0)) if rr else 0.0
        dv, dfail = durf.get(sid, (None, None))
        Pd, cD = decode_dur(dv) if dfail is None else (None, None)

        if rr:
            raw_r.append(emr(Pv, g))
        if Pd is not None:
            raw_d.append(emr(Pd, g))

        aR = bool(crc and pres > TAU_R)
        aD = bool(Pd is not None and cD is not None and cD > TAU_D)
        if aR:
            n_res_pick += 1; sel.append(emr(Pv, g)); g_r.append(emr(Pv, g))
        elif aD:
            n_dur_pick += 1; sel.append(emr(Pd, g)); g_d.append(emr(Pd, g))
        else:
            n_abst += 1; sel.append(0.0)

    return dict(
        name=name, n=len(sel),
        raw_res=100 * float(np.mean(raw_r)) if raw_r else None,
        raw_dur=100 * float(np.mean(raw_d)) if raw_d else None,
        gated_res=100 * float(np.mean(g_r)) if g_r else None,
        gated_dur=100 * float(np.mean(g_d)) if g_d else None,
        sel=100 * float(np.mean(sel)) if sel else None,
        n_res=n_res_pick, n_dur=n_dur_pick, n_abst=n_abst,
    )


rows = [r for r in (run(n) for n in NAMES) if r]
json.dump(rows, open(f'{RES}/wf/E14_decomposition.json', 'w', encoding='utf-8'),
          indent=1, ensure_ascii=False)

print('| config | n | raw res | gated res | raw dur | gated dur | selection | res/dur/abst |')
print('|---|---|---|---|---|---|---|---|')
for r in rows:
    f = lambda v: 'n/a' if v is None else f'{v:.2f}'
    print(f"| {r['name']} | {r['n']} | {f(r['raw_res'])} | {f(r['gated_res'])} | "
          f"{f(r['raw_dur'])} | {f(r['gated_dur'])} | {f(r['sel'])} | "
          f"{r['n_res']}/{r['n_dur']}/{r['n_abst']} |")

print()
print('=== branch EMR on the SUBSET each gate routes to it ===')
gr = [r['gated_res'] for r in rows if r['gated_res'] is not None]
gd = [r['gated_dur'] for r in rows if r['gated_dur'] is not None]
print(f'gated residual EMR: mean {np.mean(gr):.2f}  range {min(gr):.2f}-{max(gr):.2f}')
print(f'gated duration EMR: mean {np.mean(gd):.2f}  range {min(gd):.2f}-{max(gd):.2f}')
sr = [r['raw_res'] for r in rows]
sd = [r['raw_dur'] for r in rows]
print(f'raw   residual EMR: mean {np.mean(sr):.2f}  range {min(sr):.2f}-{max(sr):.2f}')
print(f'raw   duration EMR: mean {np.mean(sd):.2f}  range {min(sd):.2f}-{max(sd):.2f}')
