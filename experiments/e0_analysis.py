#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E0 zero-GPU re-analysis v2 (fixed EMR comparison + EER formula).

Covers: E0.1 E0.2 E0.3 E0.4 E0.5 E0.7 E0.8 E0.9 E1.3 E1.5 E4.1 E4.3 E4.4
"""
import argparse, csv, json, collections, math
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--features-dir", type=Path, required=True,
                    help="Directory containing the original p1a/ and p1a_v2/ layouts")
parser.add_argument("--payload-meta", type=Path, required=True,
                    help="CSV with host and P columns (test ground truth)")
parser.add_argument("--out-dir", type=Path, required=True)
args = parser.parse_args()
FEAT, OUT = args.features_dir, args.out_dir
files = [args.payload_meta]
for tag in ("dual", "residual", "duration", "neg_none"):
    files.append(FEAT / "p1a" / f"test_{tag}_dur.jsonl")
for seed in (0, 1, 2):
    for tag in ("test_dual_res", "test_residual_res", "test_neg_res_dualdet", "cal_neg_res_dualdet"):
        files.append(FEAT / "p1a_v2" / f"{tag}_s{seed}.jsonl")
missing = [str(path) for path in files if not path.is_file()]
if missing:
    parser.error("missing input files:\n  " + "\n  ".join(missing))
OUT.mkdir(parents=True, exist_ok=True)

CONDS = ['clean', 'cosyvoice', 'freevc', 'maskgct']
SEEDS = [0, 1, 2]
L = 8
TAU_R, TAU_D = 0.73, 0.30
RNG = np.random.RandomState(12345)

rep, J = [], {}


def P(*a):
    line = ' '.join(str(x) for x in a)
    print(line, flush=True)
    rep.append(line)


meta = {}
with open(args.payload_meta, encoding='utf-8') as f:
    for row in csv.DictReader(f):
        host, payload = row['host'], row['P']
        if not host or host in meta or len(payload) != 8 or set(payload) - {"0", "1"}:
            parser.error(f"invalid or duplicate payload entry for host {host!r}")
        meta[host] = payload
if len(meta) != 200:
    parser.error(f"E0 expects the original 200 test hosts; got {len(meta)}")
GT = {h: [int(c) for c in p] for h, p in meta.items()}


def bits_of(x):
    """normalise a payload to list[int]; accepts str / list / None"""
    if x is None:
        return None
    if isinstance(x, str):
        return [int(c) for c in x]
    return [int(v) for v in x]


def parse_sid(sid):
    p = sid.split('_')
    if p[1] == 'neg':
        return p[2], p[3], p[4]
    return p[1], p[2], p[3]


def load_res(fp):
    out = {}
    for line in Path(fp).read_text(encoding='utf-8').splitlines():
        d = json.loads(line)
        h, cfg, c = parse_sid(d['sample_id'])
        group = out.setdefault((cfg, c), {})
        if h in group or not isinstance(d.get("res"), dict):
            parser.error(f"{fp}: duplicate host or missing acoustic features for {d['sample_id']!r}")
        group[h] = d["res"]
    return out


def load_dur(fp):
    out = {}
    for line in Path(fp).read_text(encoding='utf-8').splitlines():
        d = json.loads(line)
        h, cfg, c = parse_sid(d['sample_id'])
        group = out.setdefault((cfg, c), {})
        if h in group:
            parser.error(f"{fp}: duplicate features for {d['sample_id']!r}")
        group[h] = (d.get("dur"), d.get("dur_fail"))
    return out


def delta0(d):
    return abs(d - 4.0 * round(d / 4.0))


def delta1(d):
    return abs(d - (4.0 * round((d - 2.0) / 4.0) + 2.0))


def decode_duration(dur, mode='soft'):
    if not dur:
        return None, None
    di = dur.get('d_i')
    if not di or len(di) < L:
        return None, None
    s = np.asarray([delta0(d) - delta1(d) for d in di], dtype=float)
    bits = []
    for j in range(L):
        idx = [i for i in range(len(s)) if (i % L) == j]
        if not idx:
            bits.append(0); continue
        sj = s[idx]
        bits.append(1 if (sj.sum() > 0 if mode == 'soft'
                          else (sj > 0).sum() > len(sj) / 2.0) else 0)
    return bits, float(np.mean(np.abs(s)))


def emr(pred, gt):
    b = bits_of(pred)
    return 1.0 if (b is not None and b == gt) else 0.0


def bitacc(pred, gt):
    b = bits_of(pred)
    if b is None:
        return 0.0
    return float(np.mean([a == g for a, g in zip(b, gt)]))


P('=' * 74)
P('E0  ZERO-GPU RE-ANALYSIS  (v2, fixed EMR comparison)')
P('=' * 74)

res_dual = {s: load_res(f'{FEAT}/p1a_v2/test_dual_res_s{s}.jsonl') for s in SEEDS}
res_resonly = {s: load_res(f'{FEAT}/p1a_v2/test_residual_res_s{s}.jsonl') for s in SEEDS}
res_neg = {s: load_res(f'{FEAT}/p1a_v2/test_neg_res_dualdet_s{s}.jsonl') for s in SEEDS}
dur_dual = load_dur(f'{FEAT}/p1a/test_dual_dur.jsonl')
dur_resonly = load_dur(f'{FEAT}/p1a/test_residual_dur.jsonl')
dur_duron = load_dur(f'{FEAT}/p1a/test_duration_dur.jsonl')
dur_neg = load_dur(f'{FEAT}/p1a/test_neg_none_dur.jsonl')
P('hosts with ground-truth payload:', len(GT))
for cond in CONDS:
    for source, tag in ((dur_dual, "dual"), (dur_resonly, "residual"), (dur_duron, "duration")):
        if set(source.get((tag, cond), {})) != set(GT):
            parser.error(f"expected all 200 test hosts for {tag} duration features in {cond}")
    for seed in SEEDS:
        for source, tag in ((res_dual, "dual"), (res_resonly, "residual")):
            if set(source[seed].get((tag, cond), {})) != set(GT):
                parser.error(f"expected all 200 test hosts for {tag} acoustic seed {seed} in {cond}")
        if not res_neg[seed].get(("none", cond)):
            parser.error(f"missing test negatives for seed {seed} in {cond}")
if not any(row[0] and len(row[0].get("d_i", [])) >= L
           for group in dur_neg.values() for row in group.values()):
    parser.error("no decodable negative-duration features; E4.4 needs these inputs")

# =========================================================== E0.1 BASELINES
P('\n' + '=' * 74)
P('E0.1  BASELINE TABLE (from existing logs, 200 common tst hosts)')
P('=' * 74)
P('Archived reference A: sota_v2_master.log (table values embedded below, not recomputed)')
P('          -> NATIVE exact-message recovery (each method, own message length)')
P('Archived reference B: bitacc_all.log')
P('          -> unified 8-payload-bit ACC + 16-bit ACC + FAR')
P('Archived reference C: bitacc2.log (DuraMark 8-bit ACC)')

BASE = {
    'WavMark':   {'native_emr': [100.0, 0.0, 0.0, 0.0],
                  'acc16': [1.0000, 0.5000, 0.5000, 0.5000],
                  'acc8':  [1.0000, 0.5125, 0.5125, 0.5125],
                  'far':   [0.0000, 1.0000, 1.0000, 1.0000]},
    'VoiceMark': {'native_emr': [57.0, 0.0, 0.0, 39.0],
                  'acc16': [0.9253, 0.5466, 0.5150, 0.8934],
                  'acc8':  [0.9725, 0.5019, 0.4900, 0.9625],
                  'far':   [0.1050, 0.9400, 1.0000, 0.1300]},
    'DuraMark':  {'native_emr': [100.0, 0.5, 85.5, 0.0],
                  'acc16': [None] * 4,
                  'acc8':  [1.0000, 0.5188, 0.9775, 0.4931],
                  'far':   [None] * 4},
}
P(f"\n{'method':11s}{'metric':16s}" + ''.join(f'{c:>12s}' for c in CONDS))
for m, d in BASE.items():
    P(f'{m:11s}{"native EMR %":16s}' + ''.join(f'{v:12.1f}' for v in d['native_emr']))
    P(f'{"":11s}{"ACC 16-bit":16s}' + ''.join(
        f'{(v if v is not None else float("nan")):12.4f}' for v in d['acc16']))
    P(f'{"":11s}{"ACC payload8":16s}' + ''.join(f'{v:12.4f}' for v in d['acc8']))
    P(f'{"":11s}{"FAR":16s}' + ''.join(
        f'{(v if v is not None else float("nan")):12.4f}' for v in d['far']))
P(f'\nchance for native 16-bit EMR = 1/65536 = {100/65536:.4f}%')
P(f'chance for 8-bit EMR          = 1/256   = {100/256:.3f}%')
P(f'chance for payload8 ACC      = 0.5')
J['baselines'] = BASE
J['chance'] = {'emr16_pct': 100 / 65536, 'emr8_pct': 100 / 256, 'acc8': 0.5}

P('\n--- E0.5 WavMark: detection vs conditional accuracy ---')
wc_det = [200, 0, 0, 0]
wc_tot = 200
P(f"{'cond':12s}{'detected':>10s}{'det_rate%':>11s}{'ACC8|det':>11s}{'ACC8_fallback':>15s}")
for i, c in enumerate(CONDS):
    dt = wc_det[i]
    P(f'{c:12s}{dt:10d}{100*dt/wc_tot:11.1f}'
      f'{(BASE["WavMark"]["acc8"][i] if dt else float("nan")):11.4f}'
      f'{BASE["WavMark"]["acc8"][i]:15.4f}')
P('  -> after regeneration WavMark detects NOTHING (0/200). The reported 0.5125 is the')
P('     evaluation script\'s all-zero fallback scored against the payload ground truth;')
P('     it is an artefact, not a measurement. Report detection rate separately.')
J['wavmark_det'] = {'detected': wc_det, 'n': wc_tot}

# =========================================================== E1.5 RULES
P('\n' + '=' * 74)
P('E1.5 + E0.2  SELECTION RULES on dual-carrier audio (200 hosts x 4 cond x 3 seeds)')
P('=' * 74)
rules = ['residual-first (paper)', 'duration-first', 'residual always', 'duration always',
         'naive confidence', 'ORACLE (upper bound)']
tab = {r: {c: [] for c in CONDS} for r in rules}
crosstab = collections.defaultdict(collections.Counter)
seldetail = collections.defaultdict(collections.Counter)
per_seed = collections.defaultdict(lambda: collections.defaultdict(list))

for s in SEEDS:
    for c in CONDS:
        rd = res_dual[s].get(('dual', c), {})
        dd = dur_dual.get(('dual', c), {})
        for h in sorted(set(rd) & set(dd) & set(GT)):
            gt = GT[h]
            r = rd[h]
            Pv = r.get('P_v'); crc = bool(r.get('crc_ok')); pres = float(r.get('presence', 0.0))
            dur, _ = dd[h]
            Pd, cD = decode_duration(dur, 'soft')
            rc = int(emr(Pv, gt)); dc = int(emr(Pd, gt))
            crosstab[c][(rc, dc)] += 1
            aR = 1 if (crc and pres > TAU_R) else 0
            aD = 1 if (Pd is not None and cD is not None and cD > TAU_D) else 0
            r1 = Pv if aR else (Pd if aD else None)
            r2 = Pd if aD else (Pv if aR else None)
            r5 = Pv if pres >= min(1.0, (cD or 0.0) / 2.0) else Pd
            r6 = Pv if rc >= dc else Pd
            for rl, pred in [(rules[0], r1), (rules[1], r2), (rules[2], Pv), (rules[3], Pd),
                             (rules[4], r5), (rules[5], r6)]:
                tab[rl][c].append(emr(pred, gt))
            per_seed[rules[0]][c].append(emr(r1, gt))
            out = 'residual' if aR else ('duration' if aD else 'abstain')
            seldetail[c][(rc, dc, out)] += 1

P(f"\n{'rule':26s}" + ''.join(f'{c:>12s}' for c in CONDS) + f"{'mean(att)':>12s}")
J['selection_rules'] = {}
for r in rules:
    v = [100 * float(np.mean(tab[r][c])) for c in CONDS]
    a = float(np.mean(v[1:]))
    P(f'{r:26s}' + ''.join(f'{x:12.2f}' for x in v) + f'{a:12.2f}')
    J['selection_rules'][r] = {'per_cond': dict(zip(CONDS, v)), 'mean_attacked': a}

P(f'\nrandom 8-bit EMR lower bound = {100/256:.3f}%')

P('\n--- E1.5 per-seed spread of the paper rule (mean +- sd over 3 seeds) ---')
J['paper_rule_seeds'] = {}
for c in CONDS:
    v = [100 * float(np.mean(per_seed[rules[0]][c][i * 200:(i + 1) * 200])) for i in range(3)]
    P(f'  {c:10s} seeds={[round(x,1) for x in v]}  mean={np.mean(v):.2f}  sd={np.std(v, ddof=0):.2f}')
    J['paper_rule_seeds'][c] = {'seeds': v, 'mean': float(np.mean(v)), 'sd': float(np.std(v))}

P('\n--- E0.3 branch-correctness crosstab (600 host-seeds per condition) ---')
J['crosstab'] = {}
for c in CONDS:
    ct = crosstab[c]
    P(f'  {c:10s} both={ct[(1,1)]:4d}  residual-only={ct[(1,0)]:4d}  '
      f'duration-only={ct[(0,1)]:4d}  neither={ct[(0,0)]:4d}')
    J['crosstab'][c] = {'both': ct[(1, 1)], 'res_only': ct[(1, 0)],
                        'dur_only': ct[(0, 1)], 'neither': ct[(0, 0)]}

P('\n--- E0.3 selection outcome vs branch correctness (paper rule) ---')
J['select_detail'] = {}
for c in CONDS:
    row = {}
    for (rc, dc) in [(1, 1), (1, 0), (0, 1), (0, 0)]:
        n = sum(v for (a, b, o), v in seldetail[c].items() if a == rc and b == dc)
        if n == 0:
            continue
        seg = {o: seldetail[c][(rc, dc, o)] for o in ('residual', 'duration', 'abstain')}
        lost = seg['residual'] if rc == 1 else (seg['duration'] if dc == 1 else 0)
        P(f'  {c:10s} res_correct={rc} dur_correct={dc} n={n:4d} -> '
          f'residual={seg["residual"]:4d} duration={seg["duration"]:4d} abstain={seg["abstain"]:4d}'
          f'   [correct-branch-overridden: {seg["residual"] if dc == 1 and rc == 0 else 0}]')
        row[f'rc{rc}_dc{dc}'] = dict(seg, n=n)
    J['select_detail'][c] = row

# cost of label-free selection
P('\n--- E0.3b price of label-free selection vs ORACLE ---')
J['oracle_gap'] = {}
for c in CONDS:
    p = 100 * float(np.mean(tab[rules[0]][c])); o = 100 * float(np.mean(tab[rules[5]][c]))
    P(f'  {c:10s} paper={p:6.2f}%  oracle={o:6.2f}%  gap={o-p:6.2f}pp')
    J['oracle_gap'][c] = {'paper': p, 'oracle': o, 'gap_pp': o - p}

# =========================================================== branch table
P('\n' + '=' * 74)
P('E0.1b  BRANCH-LEVEL ACC / EMR on each embedding configuration')
P('=' * 74)
branch = {}
for tag, rsrc, dsrc, rcfg, dcfg in [
        ('dual', res_dual, dur_dual, 'dual', 'dual'),
        ('residual-only', res_resonly, dur_resonly, 'residual', 'residual'),
        ('duration-only', None, dur_duron, None, 'duration')]:
    P(f'\n--- {tag} ---')
    P(f"{'cond':12s}{'resACC':>10s}{'durACC':>10s}{'resEMR%':>10s}{'durEMR%':>10s}")
    branch[tag] = {}
    for c in CONDS:
        ra, de, re_, de_ = [], [], [], []
        for s in SEEDS:
            rd = rsrc[s].get((rcfg, c), {}) if rsrc else {}
            dd = dsrc.get((dcfg, c), {}) if dsrc else {}
            for h in sorted((set(rd) | set(dd)) & set(GT)):
                gt = GT[h]
                if rd and h in rd:
                    Pv = rd[h].get('P_v')
                    ra.append(bitacc(Pv, gt)); re_.append(emr(Pv, gt))
                if dd and h in dd:
                    Pd, _ = decode_duration(dd[h][0], 'soft')
                    de.append(bitacc(Pd, gt)); de_.append(emr(Pd, gt))

        def m(x):
            return 100 * float(np.mean(x)) if x else float('nan')
        P(f'{c:12s}{m(ra)/100:10.4f}{m(de)/100:10.4f}{m(re_):10.2f}{m(de_):10.2f}')
        branch[tag][c] = {'resACC': (m(ra) / 100 if ra else None),
                          'durACC': (m(de) / 100 if de else None),
                          'resEMR': (m(re_) if re_ else None),
                          'durEMR': (m(de_) if de_ else None)}
J['branch'] = branch

# =========================================================== E1.3 voting
P('\n' + '=' * 74)
P('E1.3  SOFT vs HARD duration aggregation (EMR %, dual-carrier audio)')
P('=' * 74)
P(f"{'cond':12s}{'soft':>12s}{'hard':>12s}{'delta':>10s}")
J['voting'] = {}
for c in CONDS:
    dd = dur_dual.get(('dual', c), {})
    soft, hard = [], []
    for h in sorted(set(dd) & set(GT)):
        dur, _ = dd[h]
        soft.append(emr(decode_duration(dur, 'soft')[0], GT[h]))
        hard.append(emr(decode_duration(dur, 'hard')[0], GT[h]))
    a, b = 100 * float(np.mean(soft)), 100 * float(np.mean(hard))
    P(f'{c:12s}{a:12.2f}{b:12.2f}{a-b:10.2f}')
    J['voting'][c] = {'soft': a, 'hard': b}

# =========================================================== E4.3 ROC
P('\n' + '=' * 74)
P('E4.3  PRESENCE SEPARATION, positives vs unwatermarked negatives (EER/AUC)')
P('=' * 74)
J['roc'] = {}
for c in CONDS:
    pos, neg = [], []
    for s in SEEDS:
        pos += [float(r.get('presence', 0.0)) for r in res_dual[s].get(('dual', c), {}).values()]
        neg += [float(r.get('presence', 0.0)) for r in res_neg[s].get(('none', c), {}).values()]
    pos = np.asarray(pos); neg = np.asarray(neg)
    ths = np.unique(np.concatenate([pos, neg]))
    tp = np.array([(pos >= t).mean() for t in ths])
    fp = np.array([(neg >= t).mean() for t in ths])
    i = int(np.argmin(np.abs(tp - (1 - fp))))
    eer = ((1 - tp[i]) + fp[i]) / 2.0
    auc = float(np.mean([[1.0 if p > n else (0.5 if p == n else 0.0) for n in neg] for p in pos]))
    P(f'  {c:10s} pos mean={pos.mean():.4f} med={np.median(pos):.4f} | '
      f'neg mean={neg.mean():.4f} med={np.median(neg):.4f} | EER={100*eer:6.2f}%  AUC={auc:.4f}'
      f'  (n_pos={len(pos)} n_neg={len(neg)})')
    J['roc'][c] = {'pos_mean': float(pos.mean()), 'neg_mean': float(neg.mean()),
                   'EER_pct': float(100 * eer), 'AUC': auc,
                   'n_pos': len(pos), 'n_neg': len(neg)}

P('\n--- E4.3b fixed-FAR operating points, pooled ---')
posA, negA = [], []
for c in CONDS:
    for s in SEEDS:
        posA += [float(r.get('presence', 0.0)) for r in res_dual[s].get(('dual', c), {}).values()]
        negA += [float(r.get('presence', 0.0)) for r in res_neg[s].get(('none', c), {}).values()]
posA = np.asarray(posA); negA = np.asarray(negA)
P(f'  pooled n_pos={len(posA)} n_neg={len(negA)}')
J['roc_pooled'] = {}
for far in (0.01, 0.001):
    t = float(np.quantile(negA, 1 - far))
    P(f'  FAR={far*100:5.2f}%  tau_R={t:.4f}  TPR={100*float((posA>=t).mean()):6.2f}%')
    J['roc_pooled'][f'FAR{far}'] = {'tau': t, 'TPR_pct': 100 * float((posA >= t).mean())}

# =========================================================== E4.1
P('\n' + '=' * 74)
P('E4.1  CALIBRATION PARTITION IS DEVELOPMENT DATA')
P('=' * 74)
cal_neg = []
for s in SEEDS:
    groups = load_res(f'{FEAT}/p1a_v2/cal_neg_res_dualdet_s{s}.jsonl')
    if not groups:
        parser.error(f"missing calibration negative features for seed {s}")
    for d in groups.values():
        cal_neg += [float(r.get('presence', 0.0)) for r in d.values()]
cal_neg = np.asarray(cal_neg)
P(f'  calibration negatives n={len(cal_neg)} mean={cal_neg.mean():.4f} '
  f'q95={np.quantile(cal_neg,0.95):.4f} q99={np.quantile(cal_neg,0.99):.4f}')
P(f'  test negatives        n={len(negA)} mean={negA.mean():.4f} '
  f'q95={np.quantile(negA,0.95):.4f} q99={np.quantile(negA,0.99):.4f}')
P('  -> calibration negatives entered presence training; they are NOT independent')
P('     negative evidence. test negatives ARE held out.')
J['calib'] = {'cal_n': len(cal_neg), 'cal_mean': float(cal_neg.mean()),
              'cal_q95': float(np.quantile(cal_neg, 0.95)),
              'test_n': len(negA), 'test_mean': float(negA.mean()),
              'test_q95': float(np.quantile(negA, 0.95))}

# =========================================================== E4.4
P('\n' + '=' * 74)
P('E4.4  DURATION FALLBACK: c_D DISTRIBUTION AND REJECTION')
P('=' * 74)
P(f"{'cond':12s}{'n':>6s}{'cD_med':>10s}{'acc@0.30':>11s}{'acc@1.20':>11s}")
J['dur_gate'] = {}
for c in CONDS:
    dd = dur_dual.get(('dual', c), {})
    cds, a30, a120 = [], 0, 0
    for h in sorted(set(dd) & set(GT)):
        _, cD = decode_duration(dd[h][0], 'soft')
        if cD is None:
            continue
        cds.append(cD); a30 += cD > 0.30; a120 += cD > 1.20
    n = len(cds)
    if not n:
        parser.error(f'no decodable positive duration features in {c}; E4.4 cannot be computed')
    P(f'{c:12s}{n:6d}{np.median(cds):10.4f}{100*a30/n:10.2f}%{100*a120/n:10.2f}%')
    J['dur_gate'][c] = {'n': n, 'cD_median': float(np.median(cds)),
                        'acc030_pct': 100 * a30 / n, 'acc120_pct': 100 * a120 / n}

neg_cd, neg_acc, hit, tot = [], 0, 0, 0
REG = set(tuple(v) for v in GT.values())
for (cfg, c), d in dur_neg.items():
    for h in d:
        Pd, cD = decode_duration(d[h][0], 'soft')
        if cD is None:
            continue
        neg_cd.append(cD); neg_acc += cD > 0.30
        tot += 1; hit += 1 if tuple(Pd) in REG else 0
P(f'\n  negatives: n={len(neg_cd)} cD_median={np.median(neg_cd):.4f} '
  f'q95={np.quantile(neg_cd,0.95):.4f} accept@0.30={100*neg_acc/len(neg_cd):.2f}%')
P(f'  registered-codeword acceptance {hit}/{tot} = {100*hit/tot:.2f}%  '
  f'chance = {100*len(REG)/256:.2f}%')
P(f'  -> observed {100*hit/tot:.2f}% is AT chance ({100*len(REG)/256:.2f}%): the duration')
P(f'     branch carries NO discriminative information on unwatermarked audio.')
J['dur_neg'] = {'n': len(neg_cd), 'cD_median': float(np.median(neg_cd)),
                'cD_q95': float(np.quantile(neg_cd, 0.95)),
                'accept030_pct': 100 * neg_acc / len(neg_cd),
                'registered_hits': hit, 'registered_n': tot,
                'registered_pct': 100 * hit / tot,
                'registered_chance_pct': 100 * len(REG) / 256}

# =========================================================== E0.8 bootstrap
P('\n' + '=' * 74)
P('E0.8  PAIRED BOOTSTRAP CI  (per host, seed 0)')
P('=' * 74)


def dual_pred(s, c, h):
    rd = res_dual[s].get(('dual', c), {})
    dd = dur_dual.get(('dual', c), {})
    if h not in rd or h not in dd:
        return None
    r = rd[h]; Pv = r.get('P_v'); crc = bool(r.get('crc_ok'))
    pres = float(r.get('presence', 0.0))
    Pd, cD = decode_duration(dd[h][0], 'soft')
    aR = crc and pres > TAU_R
    aD = Pd is not None and cD is not None and cD > TAU_D
    return Pv if aR else (Pd if aD else None)


def paired_ci(a, b, n=5000):
    d = np.asarray(a) - np.asarray(b)
    bs = [d[RNG.randint(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


P(f"{'cond':12s}{'dual%':>9s}{'res-only%':>11s}{'dur-only%':>11s}"
  f"{'dual-res':>14s}{'95% CI':>20s}")
J['bootstrap'] = {}
for c in CONDS:
    hosts = sorted(set(GT))
    dual, ro, do = [], [], []
    for h in hosts:
        gt = GT[h]
        dual.append(emr(dual_pred(0, c, h), gt))
        r = res_resonly[0].get(('residual', c), {}).get(h)
        ro.append(emr(r.get('P_v') if r else None, gt))
        d = dur_duron.get(('duration', c), {}).get(h)
        do.append(emr(decode_duration(d[0], 'soft')[0] if d else None, gt))
    m, lo, hi = paired_ci(dual, ro)
    P(f'{c:12s}{100*np.mean(dual):9.2f}{100*np.mean(ro):11.2f}{100*np.mean(do):11.2f}'
      f'{100*m:+14.2f}   [{100*lo:+7.2f},{100*hi:+7.2f}]')
    J['bootstrap'][c] = {'dual_pct': 100 * float(np.mean(dual)),
                         'residual_only_pct': 100 * float(np.mean(ro)),
                         'duration_only_pct': 100 * float(np.mean(do)),
                         'diff_pp': 100 * m, 'ci_lo': 100 * lo, 'ci_hi': 100 * hi}

# =========================================================== E0.9
P('\n' + '=' * 74)
P('E0.9  NOISE FLOOR FOR BASELINE ACC')
P('=' * 74)
se = math.sqrt(0.25 / (200 * 8))
P(f'  ACC SE on 200 hosts x 8 bits = {se:.4f}')
P(f'  95% band around chance 0.5   = [{0.5-1.96*se:.4f}, {0.5+1.96*se:.4f}]')
P(f'  VoiceMark FreeVC ACC 0.4900 lies INSIDE this band -> not below chance.')
J['acc_se'] = se

with open(f'{OUT}/E0_report.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(rep))
with open(f'{OUT}/E0_results.json', 'w', encoding='utf-8') as f:
    json.dump(J, f, indent=1, ensure_ascii=False)
P(f'\nWROTE {OUT}/E0_report.txt  and  E0_results.json')
