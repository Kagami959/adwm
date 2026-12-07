#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build E03 training/selection lists from manifest_plan.jsonl + generated audio.

For config in {dual, residual}:
  train list  = audio/train/<carrier>/<atk>/<sample_id>.wav for atk in
                [clean,cosyvoice,f5tts,freevc] (existing files only), carrier
                = dual or residual, with P from the manifest row.
  calib list  = audio/calibration/<carrier>/<atk>/... for atk in
                [clean,cosyvoice,freevc] (checkpoint selection by raw residual
                recovery; dual detector uses dual audio, matched detector uses
                residual audio).
Outputs JSON under exp/checkpoints/lists/.
"""
import json
import os

EXP = "/root/autodl-tmp/exp20260907"
PLAN = f"{EXP}/manifest/manifest_plan.jsonl"
AUDIO = f"{EXP}/audio"
OUT = f"{EXP}/checkpoints/lists"


def load_plan():
    with open(PLAN, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def sample_path(split, uid, carrier, atk):
    return os.path.join(AUDIO, split, carrier, atk,
                        f"{split}_{uid}_{carrier}_{atk}.wav")


def main():
    os.makedirs(OUT, exist_ok=True)
    plan = load_plan()
    for config, carrier in (("dual", "dual"), ("residual", "residual")):
        tr = []
        for r in plan:
            if r["split"] != "train" or r["carrier"] != carrier:
                continue
            if r["attack"] not in ("clean", "cosyvoice", "f5tts", "freevc"):
                continue
            p = sample_path("train", r["host_id"], carrier, r["attack"])
            if os.path.exists(p):
                tr.append({"audio": p, "P": r["payload_bits"], "host": r["host_id"],
                           "attack": r["attack"]})
        cb = []
        for r in plan:
            if r["split"] != "calibration" or r["carrier"] != carrier:
                continue
            if r["attack"] not in ("clean", "cosyvoice", "freevc"):
                continue
            p = sample_path("calibration", r["host_id"], carrier, r["attack"])
            if os.path.exists(p):
                cb.append({"audio": p, "P": r["payload_bits"], "host": r["host_id"],
                           "attack": r["attack"]})
        with open(os.path.join(OUT, f"train_{config}.json"), "w", encoding="utf-8") as f:
            json.dump(tr, f, ensure_ascii=False)
        with open(os.path.join(OUT, f"calib_{config}.json"), "w", encoding="utf-8") as f:
            json.dump(cb, f, ensure_ascii=False)
        print(config, "train", len(tr), "calib", len(cb))


if __name__ == "__main__":
    main()
