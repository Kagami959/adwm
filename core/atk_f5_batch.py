#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""F5-TTS batched clone attack driver (runs under the f5tts conda env).

For each job line "<out>\t<ref_audio>\t<ref_text>\t<gen_text>" invokes the
f5-tts_infer-cli (installed in the f5tts env) once. Slow per file but resumable
(skips existing). Failures appended to --fails.
"""
import argparse
import os
import subprocess
import sys
import time

CKPT = "/root/autodl-tmp/selfvc_test/models/f5tts/F5TTS_v1_Base/model_1250000.safetensors"
VOCAB = "/root/autodl-tmp/selfvc_test/models/f5tts/F5TTS_v1_Base/vocab.txt"
OUTTMP = "/root/autodl-tmp/exp20260907/stage/f5tmp"
F5CLI = "/root/autodl-tmp/selfvc_test/conda_envs/f5tts/bin/f5-tts_infer-cli"
F5DIR = "/root/autodl-tmp/selfvc_test/third_party/F5-TTS"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--fails", default="")
    args = ap.parse_args()
    jobs = []
    for line in open(args.jobs, encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) == 4:
            jobs.append(parts)
    print(f"f5 jobs={len(jobs)}")
    os.makedirs(OUTTMP, exist_ok=True)
    fails = open(args.fails, "a", encoding="utf-8") if args.fails else None
    n_ok = 0
    t0 = time.time()
    for i, (out, ref_audio, ref_text, gen_text) in enumerate(jobs, 1):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if os.path.exists(out):
            n_ok += 1
            continue
        # clear tmp
        for f in os.listdir(OUTTMP):
            os.remove(os.path.join(OUTTMP, f))
        try:
            prev = os.getcwd()
            os.chdir(F5DIR)
            try:
                subprocess.run([
                    F5CLI, "--model", "F5TTS_v1_Base",
                    "--ckpt_file", CKPT, "--vocab_file", VOCAB,
                    "--ref_audio", ref_audio, "--ref_text", ref_text,
                    "--gen_text", gen_text,
                    "--output_dir", OUTTMP, "--output_file", "out.wav",
                    "--device", "cuda", "--load_vocoder_from_local",
                ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   timeout=600)
            finally:
                os.chdir(prev)
            src = os.path.join(OUTTMP, "out.wav")
            if os.path.exists(src):
                os.replace(src, out)
                n_ok += 1
            else:
                raise RuntimeError("no output wav")
        except Exception as e:
            if fails:
                fails.write(f"{out}\tERR:{e}\n")
                fails.flush()
            print(f"ERR {out}: {e}", flush=True)
        if i % 10 == 0:
            el = time.time() - t0
            print(f"[f5 {i}/{len(jobs)}] elapsed={el:.0f}s", flush=True)
    if fails:
        fails.close()
    print(f"F5_BATCH_DONE ok={n_ok}/{len(jobs)}")


if __name__ == "__main__":
    main()
