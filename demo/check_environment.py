#!/usr/bin/env python3
"""Check demo runtime dependencies and required model files."""

from __future__ import annotations

import importlib
import importlib.metadata as metadata
import json
import sys
from pathlib import Path


DEMO_ROOT = Path(__file__).resolve().parent
REQUIRED_IMPORTS = {
    "numpy": "numpy",
    "scipy": "scipy",
    "soundfile": "soundfile",
    "torch": "torch",
    "transformers": "transformers",
    "tqdm": "tqdm",
    "serial": "pyserial",
}
MORPHEUS_MODEL = DEMO_ROOT / "models" / "morpheus" / "model.pth"
REQUIRED_FILES = [
    DEMO_ROOT / "models" / "lower_inverse_v3" / "checkpoint.pt",
    DEMO_ROOT / "models" / "lower_inverse_v3" / "adapter_config.json",
    DEMO_ROOT / "models" / "huggingface" / "jonatasgrosman_wav2vec2-large-xlsr-53-english" / "config.json",
    DEMO_ROOT / "models" / "huggingface" / "jonatasgrosman_wav2vec2-large-xlsr-53-english" / "model.safetensors",
    DEMO_ROOT / "models" / "huggingface" / "jonatasgrosman_wav2vec2-large-xlsr-53-english" / "pytorch_model.bin",
    DEMO_ROOT / "models" / "huggingface" / "jonatasgrosman_wav2vec2-large-xlsr-53-english" / "preprocessor_config.json",
    DEMO_ROOT / "models" / "huggingface" / "jonatasgrosman_wav2vec2-large-xlsr-53-english" / "vocab.json",
    DEMO_ROOT / "models" / "huggingface" / "r-f_wav2vec-english-speech-emotion-recognition" / "config.json",
    DEMO_ROOT / "models" / "huggingface" / "r-f_wav2vec-english-speech-emotion-recognition" / "pytorch_model.bin",
    DEMO_ROOT / "models" / "huggingface" / "r-f_wav2vec-english-speech-emotion-recognition" / "preprocessor_config.json",
    DEMO_ROOT / "sample_audio" / "news2.wav",
    DEMO_ROOT / "sample_audio" / "qa.wav",
]


def package_version(distribution: str, module: object) -> str:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return str(getattr(module, "__version__", "unknown"))


def main() -> int:
    imports: dict[str, dict[str, str | bool]] = {}
    ok = True
    for module_name, distribution in REQUIRED_IMPORTS.items():
        try:
            module = importlib.import_module(module_name)
            imports[module_name] = {
                "ok": True,
                "package": distribution,
                "version": package_version(distribution, module),
            }
        except Exception as exc:
            ok = False
            imports[module_name] = {
                "ok": False,
                "package": distribution,
                "error": f"{type(exc).__name__}: {exc}",
            }

    files = {str(path.relative_to(DEMO_ROOT)): path.exists() for path in REQUIRED_FILES}
    if not all(files.values()):
        ok = False

    morpheus_model_exists = MORPHEUS_MODEL.exists()
    if not morpheus_model_exists:
        ok = False

    device = "unknown"
    try:
        import torch

        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    except Exception:
        pass

    payload = {
        "python": sys.version.split()[0],
        "demo_root": str(DEMO_ROOT),
        "imports": imports,
        "required_files": files,
        "external_model_assets": {
            "models/morpheus/model.pth": {
                "ok": morpheus_model_exists,
                "reason": "This file is not committed because it is larger than GitHub LFS single-file limit.",
                "fix": "Download/copy the Morpheus checkpoint separately and place it at demo/models/morpheus/model.pth.",
            }
        },
        "preferred_device": device,
        "ok": ok,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
