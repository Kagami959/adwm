"""Paths and lazy loaders for the external models used by ADWM."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def path_from_env(name, default):
    return Path(os.environ.get(name) or default).expanduser().resolve()


DATA_DIR = path_from_env("ADWM_DATA_DIR", ROOT / "assets")
MODELS_DIR = path_from_env("ADWM_MODELS_DIR", DATA_DIR / "models")
DURATION_TTS_DIR = path_from_env("ADWM_TTS_DIR", MODELS_DIR / "tts")
DURATION_DETECTOR_DIR = path_from_env(
    "ADWM_DURATION_DIR", MODELS_DIR / "duration_detector"
)
VOICEMARK_DIR = path_from_env("ADWM_VOICEMARK_DIR", DATA_DIR / "VoiceMark")
SPEECH_DIR = VOICEMARK_DIR / "speechtokenizer" / "pretrained_model"
SPEECH_CONFIG = SPEECH_DIR / "speechtokenizer_hubert_avg_config.json"
SPEECH_CHECKPOINT = SPEECH_DIR / "SpeechTokenizer.pt"
AUGMENTATION_DIR = path_from_env("ADWM_TMP_DIR", DATA_DIR / "augmentation")


def configure_duration_imports():
    source = ROOT / "third_party" / "DuraMark"
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))


def require_file(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing model asset: {path}")


def load_voicemark(device):
    checkpoint = VOICEMARK_DIR / "voicemark.pth"
    for file in (VOICEMARK_DIR / "infer.py", checkpoint, SPEECH_CONFIG, SPEECH_CHECKPOINT):
        require_file(file)
    if str(VOICEMARK_DIR) not in sys.path:
        sys.path.insert(0, str(VOICEMARK_DIR))

    # Upstream constructs SpeechTokenizer with paths relative to its checkout.
    previous = Path.cwd()
    try:
        os.chdir(VOICEMARK_DIR)
        from infer import WatermarkSolver, string_to_message

        solver = WatermarkSolver()
        solver.load_model(str(VOICEMARK_DIR), checkpoint.name, strict=False)
    finally:
        os.chdir(previous)
    return solver.model.to(device).eval(), string_to_message


def load_duration_evaluator(device):
    for name in ("duration_detector.yaml", "duration_detector.pt"):
        require_file(DURATION_DETECTOR_DIR / name)
    import torch

    configure_duration_imports()
    from duramark.detector.evaluator import DurationWatermarkEvaluator

    return DurationWatermarkEvaluator(str(DURATION_DETECTOR_DIR), torch.device(device))
