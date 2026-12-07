#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E1.1  Attribution ablation for the presence-adaptation gain.

The published claim is "joint message and presence supervision fixes selection".
The original driver updated the WHOLE detector, so that before/after difference
cannot isolate presence supervision. This trainer re-runs the identical update
schedule while restricting which parameter groups receive gradients.

  --freeze full           all parameters (reproduces the published run)
  --freeze presence_only  only the framewise presence head
  --freeze message_only   only the four chunk-classification heads
  --freeze frozen         nothing (checkpoint is copied verbatim)
"""
import argparse, glob, json, os, random, sys, time

import numpy as np
import torch
import torch.nn.functional as F

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'core'))
import train_detector_presence as T  # noqa: E402


def group_of(name):
    """WMDetector parameters are: nchunk_embeddings, embedding.*, transformer.*,
    watermark_head.* (presence), message_heads.{0..3}.* (chunk classification)."""
    n = name.lower()
    if n.startswith('watermark_head') or 'presence' in n:
        return 'presence'
    if n.startswith('message_heads') or n.startswith('nchunk_embeddings') or 'chunk' in n:
        return 'message'
    return 'trunk'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True, choices=['dual', 'residual'])
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--train_list', required=True)
    ap.add_argument('--neg_dir', default='')
    ap.add_argument('--init_detector', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--freeze', required=True,
                    choices=['full', 'presence_only', 'message_only', 'frozen'])
    ap.add_argument('--updates', type=int, default=3200)
    ap.add_argument('--lambda_pres', type=float, default=0.5)
    ap.add_argument('--neg_prob', type=float, default=0.5)
    ap.add_argument('--save_every', type=int, default=0)
    ap.add_argument('--smoke', type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)

    tag = f'{args.config}_seed{args.seed}_{args.freeze}'
    data = json.load(open(args.train_list, encoding='utf-8'))
    pairs = [(d['audio'], torch.tensor([T.chunk_targets(T.msg16_from_P(d['P']))], dtype=torch.long))
             for d in data]
    neg_files = sorted(glob.glob(os.path.join(args.neg_dir, '**', '*.wav'), recursive=True)) \
        if args.neg_dir else []
    print(f'[ablate {tag}] pos={len(pairs)} neg={len(neg_files)} updates={args.updates} '
          f'freeze={args.freeze}', flush=True)

    dev = torch.device('cuda:0')
    st = T.SpeechTokenizer.load_from_checkpoint(T.ST_CFG, T.ST_CKPT).to(dev).eval()
    for p in st.parameters():
        p.requires_grad = False
    det = T.WMDetector().to(dev)
    det.load_state_dict(torch.load(args.init_detector, map_location='cpu', weights_only=False))

    groups = {}
    for name, p in det.named_parameters():
        groups.setdefault(group_of(name), []).append(name)
    print(f'[ablate {tag}] parameter groups:', {k: len(v) for k, v in groups.items()}, flush=True)
    for k, v in groups.items():
        print(f'   {k}: {v[:6]}{"..." if len(v) > 6 else ""}', flush=True)

    allow = {'full': {'presence', 'message', 'trunk'},
             'presence_only': {'presence'},
             'message_only': {'message'},
             'frozen': set()}[args.freeze]
    n_train = 0
    for name, p in det.named_parameters():
        p.requires_grad = group_of(name) in allow
        n_train += int(p.requires_grad)
    print(f'[ablate {tag}] trainable tensors={n_train}', flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f'det_{tag}_up{args.updates}.pt')

    if args.freeze == 'frozen':
        torch.save(det.state_dict(), out)
        print(f'FROZEN_COPIED {out}', flush=True)
        return

    opt = torch.optim.Adam([p for p in det.parameters() if p.requires_grad],
                           lr=3e-5, betas=(0.9, 0.999), weight_decay=0.0)
    n_q = st.n_q
    step = 0; ep = 0; t0 = time.time(); loss_acc = 0.0

    while step < args.updates:
        erng = random.Random(args.seed * 1000 + ep)
        perm = list(range(len(pairs))); erng.shuffle(perm)
        for k in perm:
            if step >= args.updates:
                break
            f, tgt = pairs[k]
            x = T.load_audio(f, dev)
            if erng.random() < 0.7:
                x = torch.from_numpy(T.random_distort(x.squeeze().cpu().numpy(), erng)).to(dev).view(1, 1, -1)
            emb = T.residual(st, x, n_q)
            logits, cl = det(emb)
            ce = F.cross_entropy(cl.reshape(-1, 16), tgt.to(dev).reshape(-1))
            pres_pos = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
            loss = ce + args.lambda_pres * pres_pos
            if neg_files and erng.random() < args.neg_prob:
                nx = T.load_audio(erng.choice(neg_files), dev)
                nemb = T.residual(st, nx, n_q)
                nlogits, _ = det(nemb)
                pres_neg = F.binary_cross_entropy_with_logits(nlogits, torch.zeros_like(nlogits))
                loss = loss + args.lambda_pres * pres_neg
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in det.parameters() if p.requires_grad], 1.0)
            opt.step()
            step += 1; loss_acc += loss.item()
            if step % 100 == 0:
                print(f'[{tag}] step={step} loss={loss_acc/100:.4f} ce={ce.item():.4f} '
                      f'pres_pos={pres_pos.item():.4f} el={(time.time()-t0)/60:.1f}min', flush=True)
                loss_acc = 0.0
            if args.save_every and step % args.save_every == 0:
                torch.save(det.state_dict(), os.path.join(args.out_dir, f'det_{tag}_up{step}.pt'))
            if args.smoke and step >= args.smoke:
                print('SMOKE_DONE', flush=True); return
        ep += 1
    torch.save(det.state_dict(), out)
    print(f'ABLATE_DONE {tag} elapsed={(time.time()-t0)/60:.1f}min -> {out}', flush=True)


if __name__ == '__main__':
    main()
