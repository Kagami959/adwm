# Training the acoustic detector

The release contains two stages of acoustic-detector training. Both keep the speech tokenizer fixed. The first learns to read four symbols; the second also learns when to report a watermark. Neither stage retrains the duration model or generates a regeneration corpus. The commands below train the released architecture on **your supplied, labeled audio**. They do not recreate the original experimental population or its numerical results from source code alone.

## Runtime and assets

Run from the repository root on Linux. The experiment snapshot records PyTorch 2.3.1 and NumPy 1.26.4. The following setup pairs PyTorch with torchaudio 2.3.1 and uses the [official CUDA 12.1 wheels](https://pytorch.org/get-started/previous-versions/#v231). CUDA 12.1 is a concrete install choice, **not** a verified historical CUDA version. Use an NVIDIA driver compatible with the selected wheels. Python 3.10 is a suggested starting point, not a recovered environment lock.

1. Install Python with the venv module and FFmpeg with MP3 and AAC encoders; install your OS audio/build libraries if an upstream dependency requires them. On Debian/Ubuntu, common starting packages include `ffmpeg`, `libsndfile1`, `python3-venv` and `build-essential`.
2. Run `PYTHON=python3.10 bash scripts/setup_adwm.sh install` (downloads packages). The script creates a private `.venv/`; it neither downloads model weights nor silently runs a training job. Some upstream requirements specify lower bounds, so this is not a complete dependency lock. If dependency resolution fails, keep the resolver error; do not silently substitute a different torch build.
3. Obtain a trusted copy of the [VoiceMark source and assets](https://huggingface.co/spaces/haiyunli/VoiceMark/tree/main), including its Python package dependencies. Set `ADWM_VOICEMARK_DIR` to that checkout's absolute path, or use `assets/VoiceMark/`. It must contain `infer.py`, `models.py`, `voicemark.pth`, the `speechtokenizer` package and `speechtokenizer/pretrained_model/{speechtokenizer_hubert_avg_config.json,SpeechTokenizer.pt}`.
4. Run `bash scripts/setup_adwm.sh doctor`. This offline check inspects the training runtime, GPU visibility, FFmpeg encoders and asset paths. It does not train, deserialize checkpoints, inspect the dataset or verify numerical equivalence. For a nondefault venv set an absolute `ADWM_VENV` for both commands. Activate the chosen venv before using the Python commands below.
5. The two training stages only need the acoustic assets and prepared audio. Full two-branch recovery additionally needs the native DuraMark duration detector, its YAML and a Mandarin transcript. Carrier synthesis also needs the TTS weights, ONNX files and configuration. See [README](../README.md) and [runtime.py](../core/runtime.py) for the path variables. Regeneration routes such as CosyVoice, F5-TTS, FreeVC and MaskGCT may require separate upstream environments; the acoustic setup script does not install or test those stacks.

## Prepare the training inputs

Provide a nonempty JSON **array** of *positive* recordings. Each `audio` must point to the actual watermarked recording; `P` is the eight-bit binary string embedded in it. It is not an arbitrary label. For example (illustrative paths, not bundled data):

```json
[{"audio":"/data/adwm/train/dual/clean/recording.wav","P":"00000101","host":"host_001","attack":"clean"}]
```

Use absolute paths. Labels are training supervision only; do not hand labels or payload-coded identifiers to the blind receiver. Separately provide a **nonempty** directory of unwatermarked WAV recordings (`*.wav`, searched recursively) from training hosts. Empty negatives do not raise an error in stage 2: they silently remove the negative presence-loss term. For a new benchmark, keep the final test set disjoint from training and model selection. The original E0 calibration negatives were used during presence training, so their false-acceptance estimate is developmental, not independent. Preserve an inventory of all source hosts, split identities and regeneration routes.

[make_train_lists.py](../core/make_train_lists.py) records how positive lists were constructed in the historical filesystem. Its training routes are clean, CosyVoice, F5-TTS and FreeVC; its calibration list omits F5-TTS. The script includes **only existing files** at its hard-coded paths. Check the resulting per-route and per-host counts against your plan before training. The script does not generate missing audio. [train_base.sh](../experiments/train_base.sh) documents the four base carrier directories: ordinary host, duration-only, residual-only and dual. Its synthesis references original absolute paths; it is not a fresh-clone preparation command.

```bash
source "${ADWM_VENV:-$PWD/.venv}/bin/activate"
export POS=/absolute/path/train_dual.json
export NEG=/absolute/path/unwatermarked-train-wavs
export RUN=/absolute/path/to/a/new/adwm-run
export ADWM_TMP_DIR="$RUN/codec-tmp"     # unique per concurrent job
python - "$POS" "$NEG" <<'PY'
import json, re, sys
from pathlib import Path
rows = json.loads(Path(sys.argv[1]).read_text())
assert isinstance(rows, list) and rows, "no positive examples"
for row in rows:
    wav = Path(row["audio"])
    assert wav.is_absolute() and wav.is_file() and re.fullmatch(r"[01]{8}", row["P"]), row
negs = list(Path(sys.argv[2]).rglob("*.wav"))
assert negs, "no negative WAVs"
print(f"{len(rows)} positive rows, {len(negs)} negative files (labels and host splits still require verification)")
PY
```

## Stage 1: message reading

```bash
python core/train_detector.py --config dual --seed 0 --device cuda:0 \
  --train_list "$POS" --out_dir "$RUN/message/dual/seed0" --updates 3200 --save_every 800
```

With no `--init_detector`, the script starts from the official VoiceMark weights. Optionally supply a compatible **detector-only** state dictionary, not the entire VoiceMark checkpoint. Every update uses one positive utterance, resampled to 16 kHz if needed; the first channel is retained. The script constructs `CRC8(P) || P` and trains four 16-class predictions with cross-entropy. The eight checksum bits do not increase the eight-bit user payload. Adam uses a learning rate of 0.00003, zero weight decay and gradient-norm clipping at 1.0. With probability 0.7, the positive is augmented: MP3/AAC, resampling, noise or low-pass filtering. The branch named `distort_speed` is another sample-rate round trip, not a true tempo change.

The seed-0 detector weights at the final default update are written to `$RUN/message/dual/seed0/det_dual_seed0_up3200.pt`; intermediate checkpoints occur every 800 updates. For the residual-only comparator, use `--config residual` **and change the positive manifest**. The configuration label alone does not validate which recordings are present.

## Stage 2: message reading and presence estimation

```bash
python core/train_detector_presence.py --config dual --seed 0 --device cuda:0 \
  --train_list "$POS" --neg_dir "$NEG" \
  --init_detector "$RUN/message/dual/seed0/det_dual_seed0_up3200.pt" \
  --out_dir "$RUN/stage2/dual/seed0" --updates 3200 --save_every 800 \
  --lambda_pres 0.5 --neg_prob 0.5
```

This stage initializes its detector from stage 1. It computes the frozen tokenizer's residual features, subtracting the first quantizer layer from the encoder output. Each positive contributes message cross-entropy and a per-frame presence loss. On half the updates in expectation, a random unmarked recording contributes an additional presence loss and **no** message loss. Both presence terms have weight 0.5. The optimizer, positive-example augmentation probability and gradient clipping match stage 1. The default schedule is 3,200 updates **per stage**, not 3,200 in total. Use different output directories: both scripts write the same filenames. These saves are detector weights, not optimizer or RNG snapshots for exact mid-run resumption.

Use the stage-2 file `$RUN/stage2/dual/seed0/det_dual_seed0_up3200.pt` as `--res-detector` in [recover.py](../core/recover.py). A successful training run alone does not establish test performance or demonstrate that the final update is the best checkpoint. Keep model selection and threshold choices separate from held-out tests. For comparison across seeds, use the same split and change the seed, filenames and paths together; do not rerun into previous output directories.

The batch evaluator takes `--stage2-dir "$RUN/stage2"`. See the [E0 evaluation guide](evaluation.md) for the manifest and detector layout for both configurations and all three seeds.

## What to archive

Record the commit hash, external-model revisions and weight hashes, Python and FFmpeg versions, NVIDIA driver, torch/torchaudio and CUDA build, resolved dependencies (`python -m pip freeze`), manifest hashes, positive/negative file inventories, training commands, logs and output hashes. Source alone does not reconstruct the original host splits, missing recordings, upstream revisions, negative pool or final detector. Treat a run with replacement recordings as a new experiment and identify those substitutions in the results.
