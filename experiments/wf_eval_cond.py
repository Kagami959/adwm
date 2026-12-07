#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate one new condition: branch accuracy, EMR, and the selection rule."""
import argparse, csv, json, os

import numpy as np

L = 8
TAU_R, TAU_D = 0.73, 0.30
RES = '/root/autodl-tmp/selfvc_test/results'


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


def acc(p, g):
    return float(np.mean([int(a) == int(b) for a, b in zip(p, g)])) if p is not None else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--dur', default='')
    ap.add_argument('--res', default='')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    gt = load_gt()
    durf = {}
    if args.dur and os.path.exists(args.dur):
        for line in open(args.dur, encoding='utf-8'):
            r = json.loads(line)
            durf[r['sample_id']] = (r.get('dur'), r.get('dur_fail'))
    resf = {}
    if args.res and os.path.exists(args.res):
        for line in open(args.res, encoding='utf-8'):
            r = json.loads(line)
            resf[r['sample_id']] = r['res']

    sids = sorted(set(durf) | set(resf))
    res_acc, res_emr, dur_acc, dur_emr = [], [], [], []
    sel_emr, res_gate_emr, dur_gate_emr = [], [], []
    pick = {'residual': 0, 'duration': 0, 'abstain': 0}
    for sid in sids:
        h = host_of(sid)
        g = gt.get(h)
        if g is None:
            continue
        rr = resf.get(sid)
        Pv = rr.get('P_v') if rr else None
        crc = bool(rr.get('crc_ok')) if rr else False
        pres = float(rr.get('presence', 0.0)) if rr else 0.0
        dv, _ = durf.get(sid, (None, None))
        durf_ok = durf.get(sid, (None, None))[1] is None
        Pd, cD = decode_dur(dv) if durf_ok else (None, None)

        if rr:
            res_acc.append(acc(Pv, g)); res_emr.append(emr(Pv, g))
        if Pd is not None:
            dur_acc.append(acc(Pd, g)); dur_emr.append(emr(Pd, g))

        aR = crc and pres > TAU_R
        aD = Pd is not None and cD is not None and cD > TAU_D
        if aR:
            pick['residual'] += 1; sel = Pv
        elif aD:
            pick['duration'] += 1; sel = Pd
        else:
            pick['abstain'] += 1; sel = None
        sel_emr.append(emr(sel, g))
        res_gate_emr.append(emr(Pv if aR else None, g))
        dur_gate_emr.append(emr(Pd if aD else None, g))

    out = {
        'name': args.name, 'n': len(sel_emr),
        'residual_branch_ACC': float(np.mean(res_acc)) if res_acc else None,
        'residual_branch_EMR_pct': 100 * float(np.mean(res_emr)) if res_emr else None,
        'duration_branch_ACC': float(np.mean(dur_acc)) if dur_acc else None,
        'duration_branch_EMR_pct': 100 * float(np.mean(dur_emr)) if dur_emr else None,
        'selection_EMR_pct': 100 * float(np.mean(sel_emr)) if sel_emr else None,
        'picked': pick,
    }
    print(json.dumps(out, ensure_ascii=False, indent=1), flush=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
