#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E04/E05 batch raw-feature extraction.

Loads the duration detector (and optionally a residual detector) once, then
processes a rows file (JSONL: {"sample_id": ..., "audio": ..., "transcript": ...}).
Writes two feature files:
  --outdur  duration-branch features (one JSON per row, keyed by sample_id)
  --outres  residual-branch features for the given --res_detector (optional)
Truth never enters. Feature definitions follow the protocol E04 §9.2.
"""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from receiver import polarity, unpack_acoustic_message
from runtime import load_duration_evaluator, load_voicemark
SR = 16000
EPS = 1e-8


def load_res_model(detector_path, device):
    model, _ = load_voicemark(device)
    detector_state = torch.load(detector_path, map_location="cpu", weights_only=True)
    model.detector.load_state_dict(detector_state)
    return model


def dur_feats(durs):
    s = np.array([polarity(d) for d in durs])
    L = 8
    nbits = np.zeros(L, dtype=int)
    v = np.zeros(L)
    a = np.zeros(L)
    for i, si in enumerate(s):
        j = i % L
        nbits[j] += 1
        v[j] += si
        a[j] += abs(si)
    q = np.abs(v) / (a + EPS)
    return {
        "n_syl": int(len(s)),
        "d_i": [round(float(x), 4) for x in durs],
        "s_i": [round(float(x), 4) for x in s],
        "n_j": [int(x) for x in nbits],
        "v_j": [round(float(x), 4) for x in v],
        "a_j": [round(float(x), 4) for x in a],
        "q_j": [round(float(x), 4) for x in q],
        "q_d": round(float(q.min()), 4),
        "n_min": int(nbits.min()),
        "c_d": round(float(np.mean(np.abs(s))), 4),
        "raw_dur_message": "".join("1" if x > 0 else "0" for x in v),
    }


def res_feats(model, audio_path, device):
    samples, sr = sf.read(audio_path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(samples[:, :1].T.copy())
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    wav = wav[:1].to(device).unsqueeze(1)
    with torch.no_grad():
        emb = model.st_model.forward_feature(wav)
        logits, cl = model.detector(emb)
        presence = torch.sigmoid(logits).mean().item()
        probs = torch.softmax(cl, dim=-1)
        idx = torch.argmax(probs, dim=-1)[0]
        top2 = torch.topk(probs[0], 2, dim=-1)
        margins = (top2.values[:, 0] - top2.values[:, 1]).tolist()
    bits = []
    for sym in idx.tolist():
        for b in range(4):
            bits.append(str((sym >> b) & 1))
    msg16 = "".join(bits)
    Pv, crc_ok = unpack_acoustic_message(msg16)
    return {
        "msg16": msg16,
        "P_v": Pv,
        "crc_ok": bool(crc_ok),
        "presence": float(presence),
        "chunk_margin_min": round(float(min(margins)), 5),
        "chunk_margins": [round(float(m), 5) for m in margins],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--outdur", default="", help="Duration features JSONL (omit for acoustic-only extraction)")
    ap.add_argument("--res_detector", default="")
    ap.add_argument("--outres", default="")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.rows, encoding="utf-8") if l.strip()]
    print(f"rows={len(rows)}")

    if bool(args.outres) != bool(args.res_detector):
        ap.error("--outres and --res_detector must be supplied together")
    if not args.outdur and not args.outres:
        ap.error("at least one of --outdur and --outres is required")
    if len({Path(p).resolve() for p in (args.rows, args.outdur, args.outres) if p}) != 1 + bool(args.outdur) + bool(args.outres):
        ap.error("input and output paths must differ")
    if not rows:
        ap.error("empty rows manifest")
    ev = load_duration_evaluator(args.device) if args.outdur else None
    model = load_res_model(args.res_detector, args.device) if args.res_detector else None

    with ExitStack() as stack:
        fd = stack.enter_context(open(args.outdur, "w", encoding="utf-8")) if args.outdur else None
        fr = stack.enter_context(open(args.outres, "w", encoding="utf-8")) if args.outres else None
        n_dur_fail = 0
        n_res_fail = 0
        for i, r in enumerate(rows, 1):
            sid = r["sample_id"]
            audio = r["audio"]
            if fd is not None:
                outd = {"sample_id": sid, "audio": audio, "dur": None, "dur_fail": None}
                if r.get("transcript"):
                    try:
                        durs = ev.infer_soft_durations(audio, r["transcript"])
                        if durs:
                            outd["dur"] = dur_feats(durs)
                        else:
                            outd["dur_fail"] = "no_durations"
                            n_dur_fail += 1
                    except Exception as e:
                        outd["dur_fail"] = f"ERR:{e}"
                        n_dur_fail += 1
                else:
                    outd["dur_fail"] = "no_transcript"
                fd.write(json.dumps(outd, ensure_ascii=False) + "\n")
            if fr is not None:
                outr = {"sample_id": sid, "audio": audio, "res": None, "res_fail": None}
                try:
                    outr["res"] = res_feats(model, audio, args.device)
                    outr["res"]["presence"] = round(outr["res"]["presence"], 5)
                except Exception as e:
                    outr["res_fail"] = f"ERR:{e}"
                    n_res_fail += 1
                fr.write(json.dumps(outr, ensure_ascii=False) + "\n")
            if i % 50 == 0:
                print(f"[feat {i}/{len(rows)}]", flush=True)
        print(f"EXTRACT_DONE dur_fail={n_dur_fail} res_fail={n_res_fail}")


if __name__ == "__main__":
    main()
