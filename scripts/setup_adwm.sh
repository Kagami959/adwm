#!/usr/bin/env bash
# Explicit install, read-only offline diagnosis. Neither command trains a detector.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
venv="${ADWM_VENV:-$root/.venv}"
help() {
  cat <<'EOF'
Usage: bash scripts/setup_adwm.sh {install|doctor|--help}
  install  Create/reuse a private venv; install PyTorch 2.3.1 + torchaudio
           2.3.1 (CUDA 12.1 wheels) and the repository's requirements.
  doctor   Offline check of the detector-training runtime, FFmpeg encoders
           and acoustic asset paths; reports missing prerequisites (exit 1).
Overrides: ADWM_VENV (absolute path), PYTHON (base interpreter, e.g. python3.10),
           ADWM_DATA_DIR, ADWM_VOICEMARK_DIR. No weights or speech data are installed.
EOF
}
case "${1:---help}" in --help|-h|help) help; exit 0;; install|doctor) ;; *) help >&2; exit 2;; esac
[[ $# == 1 ]] || { help >&2; exit 2; }
if [[ ! "$venv" = /* ]]; then echo 'ADWM_VENV must be absolute.' >&2; exit 2; fi
base="${PYTHON:-python3}"
if [[ "$1" == install ]]; then
  command -v ffmpeg >/dev/null || { echo 'Install FFmpeg via your OS first, then rerun install.' >&2; exit 1; }
  if [[ ! -e "$venv" ]]; then "$base" -m venv "$venv"; fi
  [[ -f "$venv/pyvenv.cfg" && -x "$venv/bin/python" ]] || { echo "Not a venv: $venv" >&2; exit 1; }
  py="$venv/bin/python"
  "$py" -m pip install 'torch==2.3.1' 'torchaudio==2.3.1' --index-url https://download.pytorch.org/whl/cu121
  # Preserve the chosen torch and torchaudio versions when resolving upstream packages.
  "$py" -m pip install 'torch==2.3.1' 'torchaudio==2.3.1' -r "$root/requirements.txt"
  "$py" -m pip check
  echo "Installed into $venv. Provision VoiceMark assets, then run doctor."
  exit 0
fi
if [[ -x "$venv/bin/python" ]]; then py="$venv/bin/python"; else py="$base"; fi
PYTHONDONTWRITEBYTECODE=1 "$py" - "$root" <<'PY'
import importlib
from pathlib import Path
import shutil
import subprocess
import sys
root = Path(sys.argv[1])
sys.path.insert(0, str(root / "core"))
import runtime
errors = []
def chk(ok, label):
    print(("OK      " if ok else "MISSING ") + label)
    if not ok: errors.append(label)
print("Interpreter:", sys.executable, sys.version.split()[0])
for pkg, ver in (("torch", "2.3.1"), ("torchaudio", "2.3.1"), ("numpy", "1.26.4"), ("scipy", None), ("soundfile", None)):
    try:
        mod = importlib.import_module(pkg)
        actual = getattr(mod, "__version__", "?")
        chk(ver is None or actual.split("+")[0] == ver, f"{pkg}={actual}" + (f" (expected {ver})" if ver else ""))
        if pkg == "torch":
            chk(mod.cuda.is_available(), f"GPU usable by PyTorch (wheel CUDA={mod.version.cuda})")
    except Exception as exc:
        chk(False, f"{pkg}: {exc}")
ffmpeg = shutil.which("ffmpeg")
chk(bool(ffmpeg), "FFmpeg on PATH")
if ffmpeg:
    result = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True)
    names = {row.split()[1] for row in result.stdout.splitlines() if len(row.split()) >= 2}
    chk(result.returncode == 0 and bool({"libmp3lame", "libshine"} & names), "MP3 encoder")
    chk(result.returncode == 0 and "aac" in names, "AAC encoder")
for entry in ("infer.py", "models.py", "voicemark.pth"):
    p = runtime.VOICEMARK_DIR / entry
    chk(p.is_file(), str(p))
for p in (runtime.SPEECH_CONFIG, runtime.SPEECH_CHECKPOINT):
    chk(p.is_file(), str(p))
print("Checks do not load models or validate checkpoint contents, corpora, routes or benchmark results.")
sys.exit(bool(errors))
PY
