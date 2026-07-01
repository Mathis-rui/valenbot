#!/usr/bin/env python3
"""Minimal Morpheus raw blendshape inference for the demo runtime."""

from __future__ import annotations

import sys
from argparse import Namespace
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly


DEMO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = DEMO_ROOT.parent
LOCAL_MORPHEUS_ROOT = DEMO_ROOT / "morpheus_runtime"
MORPHEUS_ROOT = LOCAL_MORPHEUS_ROOT if LOCAL_MORPHEUS_ROOT.exists() else PROJECT_ROOT / "Morpheus-Software"

for item in (PROJECT_ROOT, MORPHEUS_ROOT, DEMO_ROOT):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

from mapping_model.lower_mapping.blendshape_names import MORPHEUS_BS_NAMES


def actual_device(device: str) -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda:0"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_audio_16k(wav_path: Path) -> tuple[np.ndarray, int]:
    speech_array, sampling_rate = sf.read(str(wav_path), dtype="float32")
    if speech_array.ndim > 1:
        speech_array = np.mean(speech_array, axis=1)
    if sampling_rate != 16000:
        import math

        gcd = math.gcd(int(sampling_rate), 16000)
        speech_array = resample_poly(speech_array, 16000 // gcd, int(sampling_rate) // gcd).astype(np.float32)
        sampling_rate = 16000
    return speech_array.astype(np.float32), int(sampling_rate)


@torch.no_grad()
def generate_morpheus_raw_bs(audio_wav: Path, model_path: Path, device: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Generate raw 52D Morpheus blendshape without post-processing or random blink."""

    from a2fmodel import A2BModel

    device_name = actual_device(device)
    model_args = Namespace(
        bs_dim=52,
        feature_dim=832,
        period=30,
        model_path=str(model_path),
        device=device_name,
        result_path="",
        emo_guide=True,
        max_seq_len=5000,
        num_workers=0,
        batch_size=1,
        post_processing=False,
        blender_path=str(MORPHEUS_ROOT / "blender" / "blender"),
    )
    model = A2BModel(model_args)
    model.load_state_dict(torch.load(model_path, map_location=torch.device(device_name), weights_only=False), strict=False)
    model = model.to(device_name).eval()

    speech_array, sampling_rate = load_audio_16k(audio_wav)
    audio = torch.FloatTensor(speech_array).unsqueeze(0).to(device_name)
    level = torch.tensor([1]).to(device_name)
    person = torch.tensor([0]).to(device_name)
    prediction = model.predict(audio, level, person).squeeze().detach().cpu().numpy().astype(np.float32)
    if prediction.ndim != 2 or prediction.shape[1] != len(MORPHEUS_BS_NAMES):
        raise ValueError(f"Morpheus output must be shaped (T, 52), got {prediction.shape}")
    return prediction, {
        "source": "morpheus_raw_no_post_processing",
        "audio_wav": str(audio_wav),
        "model_path": str(model_path),
        "device": device_name,
        "sampling_rate": int(sampling_rate),
        "frames": int(prediction.shape[0]),
        "fps": 30,
    }


__all__ = ["actual_device", "generate_morpheus_raw_bs", "load_audio_16k"]
