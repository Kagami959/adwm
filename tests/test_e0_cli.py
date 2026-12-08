"""Exercise the original E0 implementation via the portable CLI on synthetic data."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONDS = ("clean", "cosyvoice", "freevc", "maskgct")


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def setup_fixture(base):
    feat = base / "features"
    dur = feat / "p1a"
    res = feat / "p1a_v2"
    dur.mkdir(parents=True)
    res.mkdir()
    metadata = base / "payloads.csv"
    hosts = [f"h{i:03}" for i in range(200)]
    payload = "01011010"
    with metadata.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("host", "P"))
        writer.writerows((host, payload) for host in hosts)
    d = {"d_i": [2 if bit == "1" else 4 for bit in payload]}

    for carrier in ("dual", "residual", "duration"):
        write_rows(dur / f"test_{carrier}_dur.jsonl", (
            {"sample_id": f"test_{host}_{carrier}_{cond}", "dur": d}
            for host in hosts for cond in CONDS
        ))
    write_rows(dur / "test_neg_none_dur.jsonl", (
        {"sample_id": f"test_neg_n999_none_{cond}", "dur": d} for cond in CONDS
    ))
    for seed in range(3):
        for carrier in ("dual", "residual"):
            write_rows(res / f"test_{carrier}_res_s{seed}.jsonl", (
                {"sample_id": f"test_{host}_{carrier}_{cond}",
                 "res": {"P_v": payload, "presence": 0.9, "crc_ok": True}}
                for host in hosts for cond in CONDS
            ))
        for split in ("test", "cal"):
            write_rows(res / f"{split}_neg_res_dualdet_s{seed}.jsonl", (
                {"sample_id": f"{split}_neg_n999_none_{cond}",
                 "res": {"presence": 0.1, "crc_ok": False}}
                for cond in CONDS
            ))
    return feat, metadata


class E0CLI(unittest.TestCase):
    def command(self, features, metadata, out):
        return [sys.executable, str(ROOT / "experiments/e0_analysis.py"),
                "--features-dir", str(features), "--payload-meta", str(metadata),
                "--out-dir", str(out)]

    def test_cpu_report(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            feat, meta = setup_fixture(base)
            out = base / "report"
            p = subprocess.run(self.command(feat, meta, out), cwd=base,
                               capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            report = json.loads((out / "E0_results.json").read_text())
            self.assertEqual(report["selection_rules"]["residual-first (paper)"]["per_cond"]["clean"], 100)
            self.assertEqual(report["roc"]["maskgct"]["AUC"], 1)
            self.assertEqual(report["paper_rule_seeds"]["freevc"]["seeds"], [100, 100, 100])
            self.assertIn("not recomputed", (out / "E0_report.txt").read_text())

    def test_missing_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            out = base / "report"
            p = subprocess.run(self.command(base, base / "meta.csv", out),
                               capture_output=True, text=True)
            self.assertEqual(p.returncode, 2)
            self.assertIn("missing input files", p.stderr)
            self.assertFalse(out.exists())

    def test_plan_without_models(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            cmd = [
                sys.executable, str(ROOT / "experiments/reproduce_e0.py"),
                "--rows-dir", "rows", "--stage2-dir", "models", "--payload-meta", "payloads.csv",
                "--run-dir", "output", "--print-plan",
            ]
            p = subprocess.run(cmd, cwd=base, capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("models/dual/seed2/det_dual_seed2_up3200.pt", p.stdout)
            self.assertIn("cal_neg_res_dualdet_s2.jsonl", p.stdout)
            self.assertEqual(len(p.stdout.splitlines()), 17)
            self.assertFalse((base / "output").exists())


if __name__ == "__main__":
    unittest.main()
