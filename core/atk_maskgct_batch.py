#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Batch MaskGCT zero-shot attack (E02 test phase). Run under the amphion env.

Loads MaskGCT once; jobs "<out>\t<prompt_wav>\t<prompt_text>\t<target_text>".
Resamples 24k output to 16k mono. Resumable; failures to --fails.
"""
import argparse
import os
import sys
from pathlib import Path

import safetensors.torch
import soundfile as sf
import torch
import torchaudio
import importlib.util
import types


def install_langsegment_compat():
    root = "/root/autodl-tmp/selfvc_test/conda_envs/amphion/lib/python3.10/site-packages/LangSegment"
    spec = importlib.util.spec_from_file_location("LangSegment.LangSegment", f"{root}/LangSegment.py")
    impl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(impl)
    impl.setLangfilters = impl.setfilters
    impl.getLangfilters = impl.getfilters
    pkg = types.ModuleType("LangSegment")
    pkg.__path__ = [root]
    for name in dir(impl):
        if not name.startswith("__"):
            setattr(pkg, name, getattr(impl, name))
    sys.modules["LangSegment"] = pkg
    sys.modules["LangSegment.LangSegment"] = impl


def build_pipeline(device):
    # Amphion g2p/tokenizer assets load relative to the Amphion repo root
    os.chdir("/root/autodl-tmp/selfvc_test/third_party/Amphion")
    sys.path.insert(0, "/root/autodl-tmp/selfvc_test/third_party/Amphion")
    install_langsegment_compat()
    from models.tts.maskgct.maskgct_utils import (
        MaskGCT_Inference_Pipeline, build_acoustic_codec, build_s2a_model,
        build_semantic_codec, build_t2s_model, load_config,
    )
    from transformers import Wav2Vec2BertModel, SeamlessM4TFeatureExtractor
    cfg_path = "/root/autodl-tmp/selfvc_test/third_party/Amphion/models/tts/maskgct/config/maskgct.json"
    cfg = load_config(cfg_path)
    semantic_model = Wav2Vec2BertModel.from_pretrained(
        "/root/autodl-tmp/selfvc_test/models/w2v-bert-2.0").eval().to(device)
    stats = torch.load(
        "/root/autodl-tmp/selfvc_test/third_party/Amphion/models/tts/maskgct/ckpt/wav2vec2bert_stats.pt",
        map_location=device)
    semantic_mean = stats["mean"].to(device)
    semantic_std = torch.sqrt(stats["var"]).to(device)
    processor = SeamlessM4TFeatureExtractor.from_pretrained(
        "/root/autodl-tmp/selfvc_test/models/w2v-bert-2.0")
    SeamlessM4TFeatureExtractor.from_pretrained = classmethod(
        lambda cls, *a, **k: processor)
    semantic_codec = build_semantic_codec(cfg.model.semantic_codec, device)
    enc, dec = build_acoustic_codec(cfg.model.acoustic_codec, device)
    t2s = build_t2s_model(cfg.model.t2s_model, device)
    s2a1 = build_s2a_model(cfg.model.s2a_model.s2a_1layer, device)
    s2af = build_s2a_model(cfg.model.s2a_model.s2a_full, device)
    repo = Path("/root/autodl-tmp/selfvc_test/models/maskgct_ms")
    safetensors.torch.load_model(semantic_codec, str(repo / "semantic_codec/model.safetensors"))
    safetensors.torch.load_model(enc, str(repo / "acoustic_codec/model.safetensors"))
    safetensors.torch.load_model(dec, str(repo / "acoustic_codec/model_1.safetensors"))
    safetensors.torch.load_model(t2s, str(repo / "t2s_model/model.safetensors"))
    safetensors.torch.load_model(s2a1, str(repo / "s2a_model/s2a_model_1layer/model.safetensors"))
    safetensors.torch.load_model(s2af, str(repo / "s2a_model/s2a_model_full/model.safetensors"))
    return MaskGCT_Inference_Pipeline(semantic_model, semantic_codec, enc, dec,
                                      t2s, s2a1, s2af, semantic_mean, semantic_std, device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--fails", default="")
    ap.add_argument("--lang", default="zh")
    args = ap.parse_args()
    jobs = [l.rstrip("\n").split("\t") for l in open(args.jobs, encoding="utf-8")]
    jobs = [j for j in jobs if len(j) == 4]
    print(f"maskgct jobs={len(jobs)}")
    device = torch.device("cuda:0")
    pipe = build_pipeline(device)
    print("pipeline ready", flush=True)
    resampler = torchaudio.transforms.Resample(24000, 16000)
    fails = open(args.fails, "a", encoding="utf-8") if args.fails else None
    n = 0
    for i, (out, pwav, ptext, ttext) in enumerate(jobs, 1):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if os.path.exists(out):
            n += 1
            continue
        try:
            tmp = out + ".tmp.wav"
            audio = pipe.maskgct_inference(pwav, ptext, ttext, args.lang, args.lang, target_len=8)
            sf.write(tmp, audio, 24000)
            w, _ = torchaudio.load(tmp)
            w = resampler(w)
            torchaudio.save(out, w, 16000)
            os.remove(tmp)
            n += 1
        except Exception as e:
            if fails:
                fails.write(f"{out}\tERR:{e}\n")
                fails.flush()
            print(f"ERR {out}: {e}", flush=True)
        if i % 20 == 0:
            print(f"[maskgct {i}/{len(jobs)}] ok={n}", flush=True)
    if fails:
        fails.close()
    print(f"MASKGCT_BATCH_DONE ok={n}/{len(jobs)}")


if __name__ == "__main__":
    main()
