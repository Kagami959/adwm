#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build rows files for feature extraction over a calibration/negative audio set.

Rows: {"sample_id":..., "audio": path, "transcript": source text}
for every manifest_plan row of (split, carrier, attack-subset) whose final audio
file exists. transcript = normalized source text (known-transcript task).
Writes one jsonl per requested (split, carrier).
Usage: build_feat_rows.py --plan manifest_plan.jsonl --text_dir texts
       --audio-root /path/to/audio --split calibration --carriers duration,residual,dual --attacks clean,cosyvoice,freevc
       --outdir rows
"""
import argparse
import json
import os

SCP = {"train": "old_train.scp", "calibration": "new_cal_pos.scp",
       "cal_neg": "new_cal_neg.scp", "test": "new_test_pos.scp",
       "test_neg": "new_test_neg.scp", "regression": "new_dev.scp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--text_dir", required=True)
    ap.add_argument("--audio-root", required=True, help="Directory containing split/carrier/attack audio")
    ap.add_argument("--split", required=True)
    ap.add_argument("--carriers", required=True)
    ap.add_argument("--attacks", default="clean,cosyvoice,freevc,maskgct")
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    texts = {}
    with open(os.path.join(args.text_dir, SCP[args.split]), encoding="utf-8") as f:
        for l in f:
            parts = l.rstrip("\n").split(" ", 1)
            if len(parts) == 2:
                texts[parts[0]] = parts[1].strip()

    wanted_carriers = set(args.carriers.split(","))
    wanted_atks = set(args.attacks.split(","))
    per_carrier = {}
    with open(args.plan, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] != args.split or r["carrier"] not in wanted_carriers \
                    or r["attack"] not in wanted_atks:
                continue
            p = os.path.join(os.path.abspath(args.audio_root), args.split, r["carrier"], r["attack"],
                             r["sample_id"] + ".wav")
            if not os.path.exists(p):
                continue
            txt = texts.get(r["host_id"], "")
            per_carrier.setdefault(r["carrier"], []).append(
                {"sample_id": r["sample_id"], "audio": p, "transcript": txt})
    for carrier, rows in per_carrier.items():
        out = os.path.join(args.outdir, f"{args.split}_{carrier}_rows.jsonl")
        with open(out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(args.split, carrier, len(rows), "->", out)


if __name__ == "__main__":
    main()
