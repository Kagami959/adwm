#!/usr/bin/env python3
"""Run the ADWM E0 feature extraction and analysis on prepared paper audio."""
import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)
DURATION = ("test_dual", "test_residual", "test_duration", "test_neg_none")
ACOUSTIC = (
    ("test_dual", "test_dual_res", "dual"),
    ("test_residual", "test_residual_res", "residual"),
    ("test_neg_none", "test_neg_res_dualdet", "dual"),
    ("cal_neg_none", "cal_neg_res_dualdet", "dual"),
)


def build_plan(rows_dir, stage2_dir, metadata, run_dir, device):
    feature_dir = run_dir / "features"
    extractor = [sys.executable, str(ROOT / "core/extract_features.py")]
    commands = []
    inputs = {metadata}
    for group in DURATION:
        rows = rows_dir / f"{group}_rows.jsonl"
        inputs.add(rows)
        commands.append(extractor + [
            "--device", device, "--rows", str(rows),
            "--outdur", str(feature_dir / "p1a" / f"{group}_dur.jsonl"),
        ])
    for seed in SEEDS:
        for group, name, model in ACOUSTIC:
            rows = rows_dir / f"{group}_rows.jsonl"
            model_path = stage2_dir / model / f"seed{seed}" / f"det_{model}_seed{seed}_up3200.pt"
            inputs.update((rows, model_path))
            commands.append(extractor + [
                "--device", device, "--rows", str(rows), "--res_detector", str(model_path),
                "--outres", str(feature_dir / "p1a_v2" / f"{name}_s{seed}.jsonl"),
            ])
    commands.append([sys.executable, str(ROOT / "experiments/e0_analysis.py"),
                     "--features-dir", str(feature_dir), "--payload-meta", str(metadata),
                     "--out-dir", str(run_dir / "report")])
    return inputs, commands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows-dir", type=Path, required=True)
    parser.add_argument("--stage2-dir", type=Path, required=True,
                        help="Directory with dual/seedN and residual/seedN checkpoint outputs")
    parser.add_argument("--payload-meta", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True, help="A new output directory")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--print-plan", action="store_true",
                        help="Show commands without opening data or loading models")
    args = parser.parse_args()
    run = args.run_dir.expanduser().resolve()
    inputs, commands = build_plan(
        args.rows_dir.expanduser().resolve(), args.stage2_dir.expanduser().resolve(),
        args.payload_meta.expanduser().resolve(), run, args.device)
    if not args.print_plan:
        missing = [str(path) for path in sorted(inputs) if not path.is_file()]
        if missing:
            parser.error("missing inputs:\n  " + "\n  ".join(missing))
        if run.exists():
            parser.error(f"output already exists: {run}; use a new run directory")
        (run / "features/p1a").mkdir(parents=True, exist_ok=False)
        (run / "features/p1a_v2").mkdir()
    for command in commands:
        print(shlex.join(command), flush=True)
        if not args.print_plan:
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
