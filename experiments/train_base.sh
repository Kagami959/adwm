#!/bin/bash
# E02 stage T1: base carrier generation for the 100 OLD train hosts (residual+dual).
# Builds: audio/train/{host,donly,ronly,dual}; files keep uid_P.wav *internally only* for the
# embedder step; the final manifest/audio naming for detection is derived separately
# (payload never enters the inference file names).
set -u
EXP=/root/autodl-tmp/exp20260907
RES=$EXP/audio/train
PY=/root/miniconda3/envs/selfvc/bin/python
PYVM=/root/miniconda3/envs/voicemark/bin/python
SRV=/root/selfvc_test
DATA=/root/autodl-tmp/selfvc_test
OLDTXT=$DATA/results/serial200_text.scp
TRAINLIST=$DATA/results/split_train.txt

mkdir -p $EXP/texts $RES/{host,donly,ronly,dual}

# build old_train.scp (uid + text) from the 100 train uids
$PY - "$OLDTXT" "$TRAINLIST" "$EXP/texts/old_train.scp" <<'PYEOF'
import sys
text_map = {}
for line in open(sys.argv[1], encoding="utf-8"):
    parts = line.rstrip().split(" ", 1)
    if len(parts) == 2:
        text_map[parts[0]] = parts[1]
ids = [l.strip() for l in open(sys.argv[2], encoding="utf-8") if l.strip()]
with open(sys.argv[3], "w", encoding="utf-8") as f:
    for uid in sorted(ids):
        if uid in text_map:
            f.write(f"{uid} {text_map[uid]}\n")
lines = [l for l in open(sys.argv[3], encoding="utf-8") if l.strip()]
print("old_train.scp lines", len(lines))
PYEOF

echo "[T1] plain host synth"
$PY $SRV/synth_plain.py --text_scp $EXP/texts/old_train.scp \
    --output_dir $RES/host --model_dir $DATA/models/tts --n 100
echo "[T1] D-only (mod4) synth"
$PY $SRV/duramark_noref_embed.py --text_scp $EXP/texts/old_train.scp \
    --output_dir $RES/donly --model_dir $DATA/models/tts --n 100
echo "[T1] residual embed host -> ronly"
$PYVM $SRV/serial_embed.py --input_dir $RES/host --output_dir $RES/ronly --meta $RES/ronly_meta.csv
echo "[T1] residual embed donly -> dual"
$PYVM $SRV/serial_embed.py --input_dir $RES/donly --output_dir $RES/dual --meta $RES/dual_meta.csv
for d in host donly ronly dual; do echo "$d $(ls $RES/$d 2>/dev/null | wc -l)"; done
echo TRAIN_BASE_DONE
