"""Decode one recording using the route-independent receiver."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

from receiver import (
    ACOUSTIC_THRESHOLD, DURATION_THRESHOLD, accepts_acoustic, recover_payload,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--transcript")
    parser.add_argument("--res-detector", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    for file in (args.audio, args.res_detector):
        if not file.is_file():
            parser.error(f"File not found: {file}")

    from extract_features import load_res_model, res_feats
    from runtime import load_duration_evaluator

    with redirect_stdout(sys.stderr):
        model = load_res_model(str(args.res_detector.resolve()), args.device)
    acoustic = res_feats(model, str(args.audio.resolve()), args.device)
    durations = None
    if not accepts_acoustic(acoustic, ACOUSTIC_THRESHOLD) and args.transcript:
        evaluator = load_duration_evaluator(args.device)
        try:
            durations = evaluator.infer_soft_durations(
                str(args.audio.resolve()), args.transcript
            )
        except (ValueError, RuntimeError) as error:
            print(f"Duration extraction failed: {error}", file=sys.stderr)
    payload, branch = recover_payload(
        acoustic, durations, ACOUSTIC_THRESHOLD, DURATION_THRESHOLD
    )
    print(json.dumps({"payload": payload, "branch": branch}))


if __name__ == "__main__":
    main()
