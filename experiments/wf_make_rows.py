#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build an extract_features.py rows file for an arbitrary audio directory."""
import argparse, json, os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--audio_dir', required=True)
    ap.add_argument('--template_rows', required=True, help='existing rows file to copy schema from')
    ap.add_argument('--texts', required=True, help='scp: <host> <text>')
    ap.add_argument('--host_filter', default='', help='comma list of hosts to keep (optional)')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    tmpl = json.loads(open(args.template_rows, encoding='utf-8').readline())
    keys = list(tmpl.keys())
    print('template keys:', keys)

    texts = {}
    for line in open(args.texts, encoding='utf-8'):
        p = line.rstrip('\n').split(' ', 1)
        if len(p) == 2:
            texts[p[0]] = p[1].strip()
    keep = set(args.host_filter.split(',')) if args.host_filter else None

    n = 0
    with open(args.out, 'w', encoding='utf-8') as f:
        for fn in sorted(os.listdir(args.audio_dir)):
            if not fn.endswith('.wav'):
                continue
            sid = fn[:-4]
            # host id is the token that matches a text key
            host = None
            for tok in sid.split('_'):
                if tok in texts:
                    host = tok
                    break
            if host is None:
                continue
            if keep and host not in keep:
                continue
            row = dict(tmpl)
            for k in keys:
                if k in ('sid', 'sample_id', 'id'):
                    row[k] = sid
                elif k in ('audio', 'audio_path', 'path', 'wav'):
                    row[k] = os.path.join(args.audio_dir, fn)
                elif k in ('transcript', 'text'):
                    row[k] = texts[host]
                elif k in ('host', 'host_id'):
                    row[k] = host
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            n += 1
    print(f'WROTE {args.out} n={n}')


if __name__ == '__main__':
    main()
