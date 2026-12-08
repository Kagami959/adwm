# Batch evaluation and E0 analysis

[Back to the implementation guide](../README.md)

E0 measures recovery after four conditions: clean, CosyVoice, FreeVC, and
MaskGCT. Run the commands from the repository root. The batch runner starts from
prepared audio; it does not download corpora, synthesize hosts, or regenerate
audio. The original utterance lists, transcripts, regenerated WAV files, and
trained checkpoints or feature caches are needed to reproduce the numerical
results. They are not distributed in this repository. The upstream models and
several original regeneration scripts use separate environments and may still
require their original path settings.

## 1. Supply the prepared sets

- Test positives: the same 200 hosts, in all four channel conditions, for
  dual-carrier, residual-only, and duration-only audio.
- Test negatives: unwatermarked audio for the held-out negative set.
- Calibration negatives: the original development negative set. This is not an
  independent estimate of false acceptance; those negatives were used during
  presence training.
- Each sample manifest is JSONL with `sample_id`, an absolute `audio` path, and
  the Mandarin `transcript` used for the duration branch. Do not place the
  reference payload in the sample ID or the feature manifest.
- A separate CSV with `host,P` holds one eight-bit reference payload per test
  host. Only analysis reads it. Keep leading zeros.

Example, for illustration only (one row of each type, not a benchmark):

```json
{"sample_id":"test_u0001_dual_clean","audio":"/data/test/dual/clean/test_u0001_dual_clean.wav","transcript":"这是一条语音样本。"}
```

```csv
host,P
u0001,00100101
```

The legacy E0 parser reads the host, carrier, and channel from the last three
fields shown above. Negative IDs have a preceding `neg` field, for example
`test_neg_u0901_none_clean` and `cal_neg_u0902_none_clean`. Do not use underscores
inside those identifiers. Channel labels are exactly `clean`, `cosyvoice`,
`freevc`, and `maskgct`. Supply the set counts and pairings from the original run.

Name the five manifests as follows:

| Filename | Rows |
| --- | --- |
| `test_dual_rows.jsonl` | dual-carrier test positives |
| `test_residual_rows.jsonl` | residual-only test positives |
| `test_duration_rows.jsonl` | duration-only test positives |
| `test_neg_none_rows.jsonl` | test negatives |
| `cal_neg_none_rows.jsonl` | calibration negatives |

If you already have the original manifest plan with fields `split`, `carrier`,
`attack`, `sample_id`, `host_id` and transcript SCP files, the existing helper
builds these manifests from a user-supplied audio directory. The WAV layout
is `<audio-root>/<split>/<carrier>/<attack>/<sample_id>.wav`.

```bash
python core/build_feat_rows.py --plan /data/manifest_plan.jsonl \
  --text_dir /data/texts --audio-root /data/audio \
  --split test --carriers dual,residual,duration --outdir /data/rows
python core/build_feat_rows.py --plan /data/manifest_plan.jsonl \
  --text_dir /data/texts --audio-root /data/audio \
  --split test_neg --carriers none --outdir /data/rows
python core/build_feat_rows.py --plan /data/manifest_plan.jsonl \
  --text_dir /data/texts --audio-root /data/audio \
  --split cal_neg --carriers none --outdir /data/rows
```

The helper skips missing audio; inspect the row counts against the original plan
before running. The E0 analyzer rejects incomplete positive sets, rather than
silently treating the output as the published 200-host benchmark.

## 2. Extract features and run E0

Use the second-stage detector checkpoints from both training configurations and
seeds 0, 1, and 2. Place them under
`<stage2-dir>/<config>/seed<seed>/det_<config>_seed<seed>_up3200.pt`.
The dual detector is used for test/calibration negatives. The extraction step
runs the original acoustic and duration implementations and never reads `P`.

```bash
python experiments/reproduce_e0.py \
  --rows-dir /data/rows --stage2-dir /data/ckpts/stage2 \
  --payload-meta /data/test_payloads.csv --run-dir ./runs/e0 --device cuda:0
```

Append `--print-plan` to inspect the commands without accessing model files.
For one manifest you can also invoke these directly:

```bash
python core/extract_features.py --rows /data/rows/test_dual_rows.jsonl \
  --outdur /data/test_dual_dur.jsonl --device cuda:0
python core/extract_features.py --rows /data/rows/test_dual_rows.jsonl \
  --res_detector /data/ckpts/stage2/dual/seed0/det_dual_seed0_up3200.pt \
  --outres /data/test_dual_res_s0.jsonl --device cuda:0
```

## 3. Re-analyze an existing feature cache (CPU)

```bash
python experiments/e0_analysis.py --features-dir /data/features \
  --payload-meta /data/test_payloads.csv --out-dir ./runs/e0-from-cache
```

Keep the original layout:

- `p1a/`: `test_dual_dur.jsonl`, `test_residual_dur.jsonl`,
  `test_duration_dur.jsonl`, `test_neg_none_dur.jsonl`.
- `p1a_v2/`: for each seed `N=0,1,2`, supply `test_dual_res_sN.jsonl`,
  `test_residual_res_sN.jsonl`, `test_neg_res_dualdet_sN.jsonl`,
  and `cal_neg_res_dualdet_sN.jsonl`.

The runner saves features and writes `report/E0_report.txt` and
`report/E0_results.json`. The thresholds, choice of comparator, bootstrap, and
historical reference values follow the original analysis. The WavMark,
VoiceMark, and DuraMark reference table contains archived numbers from the
original logs; the E0 runner does not recompute that table.

Run `python -m unittest discover -s tests -v` for a CPU smoke check using synthetic
feature records. A passing smoke test checks the software path, not model
accuracy or GPU compatibility.
