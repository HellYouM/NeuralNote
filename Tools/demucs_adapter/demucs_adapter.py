#!/usr/bin/env python3
"""Run one pinned Demucs separation and write stems plus a machine-readable run record.

This adapter is deliberately separate from NeuralNote's model downloads. It never asks the
Hugging Face hub for a missing revision: `snapshot_download(local_files_only=True)` must resolve
the configured revision from the local cache, or the run fails before loading torch.

The C++ side owns the saved-set manifest and the publish rename. This script writes only into the
caller-provided staging directory:

    <staging>/<stem>.wav
    <staging>/run-info.json
    <status-file>                 (status updates are atomic; the caller captures stdout/stderr)

Exit codes: 0 success, 2 bad request/preflight, 3 model unavailable, 4 separation failed,
5 output failed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Any


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _status(path: Path, phase: str, fraction: float, message: str = "", **extra: Any) -> None:
    value = {
        "phase": phase,
        "fraction": fraction,
        "message": message,
        "updatedAtUnixMs": int(time.time() * 1000),
    }
    value.update(extra)
    _atomic_json(path, value)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pinned Demucs six-stem separation")
    parser.add_argument("--input", required=True)
    parser.add_argument("--staging", required=True)
    parser.add_argument("--status-file", required=True)
    parser.add_argument("--hf-home", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--shifts", type=int, default=1)
    parser.add_argument("--overlap", type=float, default=0.25)
    parser.add_argument("--segment", type=float, default=0.0)
    parser.add_argument("--int24", action="store_true")
    return parser.parse_args()


def _repo_id(model: str) -> str:
    from demucs.hf import hf_repo_name

    namespace = "adefossez"
    name = model
    if "/" in name:
        namespace, name = name.split("/", 1)
    return f"{namespace}/{hf_repo_name(name)}"


def _resolve_snapshot(model: str, revision: str, hf_home: str) -> Path:
    from huggingface_hub import snapshot_download

    repo_id = _repo_id(model)
    try:
        return Path(
            snapshot_download(
                repo_id=repo_id,
                revision=revision,
                local_files_only=True,
                cache_dir=str(Path(hf_home) / "hub"),
            )
        )
    except Exception as error:  # noqa: BLE001 - reported verbatim for the UI
        raise RuntimeError(
            f"Pinned model {repo_id}@{revision} is not available in the local cache "
            f"({hf_home}); NeuralNote never downloads models during separation. {error}"
        ) from error


def _load_model(snapshot: Path, model: str):
    import yaml
    from demucs.apply import BagOfModels
    from demucs.hf import load_safetensors_model

    yaml_path = snapshot / f"{model}.yaml"
    if not yaml_path.is_file():
        raise RuntimeError(f"the cached snapshot has no {model}.yaml")
    bag = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    signatures = bag.get("models") or []
    if not signatures:
        raise RuntimeError("the cached model definition lists no checkpoints")

    checkpoints = []
    models = []
    for signature in signatures:
        weights = snapshot / f"{signature}.safetensors"
        if not weights.is_file():
            raise RuntimeError(f"the cached snapshot has no {weights.name}")
        models.append(load_safetensors_model(weights))
        checkpoints.append(
            {
                "filename": weights.name,
                "sha256": _sha256(weights),
                "sizeBytes": weights.stat().st_size,
            }
        )

    network = BagOfModels(models, bag.get("weights"), bag.get("segment"))
    network.eval()
    return network, checkpoints


def main() -> int:
    args = _parse_args()
    status_file = Path(args.status_file)
    staging = Path(args.staging)
    source = Path(args.input)

    os.environ["HF_HOME"] = args.hf_home
    os.environ["HF_HUB_OFFLINE"] = "1"

    _status(status_file, "preflight", 0.0, "Checking the local model cache")

    if not source.is_file():
        _status(status_file, "failed", 0.0, f"Input does not exist: {source}")
        return 2
    if not staging.is_dir():
        _status(status_file, "failed", 0.0, f"Staging directory does not exist: {staging}")
        return 2
    if not Path(args.hf_home).is_dir():
        _status(status_file, "failed", 0.0, f"Hugging Face cache does not exist: {args.hf_home}")
        return 2

    _status(status_file, "model", 0.0, "Resolving the pinned model revision")

    try:
        snapshot = _resolve_snapshot(args.model, args.revision, args.hf_home)
        network, checkpoints = _load_model(snapshot, args.model)
    except Exception as error:  # noqa: BLE001
        _status(status_file, "failed", 0.0, str(error))
        traceback.print_exc()
        return 3

    import importlib.metadata

    import numpy as np
    import sphn
    import torch
    from demucs.apply import apply_model
    from demucs.audio import convert_audio, save_audio

    _status(status_file, "audio", 0.0, "Loading the original stereo recording")

    try:
        samples, sample_rate = sphn.read(str(source))
        wave = torch.from_numpy(np.asarray(samples))
        if wave.ndim == 1:
            wave = wave.unsqueeze(0)
        if wave.ndim != 2:
            raise RuntimeError(f"unsupported audio shape {tuple(wave.shape)}")
        original_frames = int(wave.shape[-1])
        original_channels = int(wave.shape[-2])
        wave = convert_audio(wave, int(sample_rate), network.samplerate, network.audio_channels)
    except Exception as error:  # noqa: BLE001
        _status(status_file, "failed", 0.0, f"Could not read the recording: {error}")
        traceback.print_exc()
        return 2

    device = args.device
    last_write = 0.0

    def progress(info: dict[str, Any]) -> None:
        nonlocal last_write
        now = time.monotonic()
        if now - last_write < 0.5:
            return
        length = max(float(info.get("audio_length") or 1.0), 1.0)
        fraction = max(0.0, min(0.99, float(info.get("segment_offset") or 0.0) / length))
        last_write = now
        _status(status_file, "separating", fraction, "Separating six stems")

    _status(status_file, "separating", 0.0, "Separating six stems")

    try:
        reference = wave.mean(0)
        mean = reference.mean()
        standard_deviation = reference.std() + 1e-8
        with torch.no_grad():
            result = apply_model(
                network,
                ((wave - mean) / standard_deviation)[None],
                segment=args.segment if args.segment > 0 else None,
                shifts=args.shifts,
                split=True,
                overlap=args.overlap,
                device=device,
                num_workers=0,
                callback=progress,
                progress=False,
            )
        result = result * standard_deviation + mean
    except Exception as error:  # noqa: BLE001
        _status(status_file, "failed", 0.0, f"Separation failed: {error}")
        traceback.print_exc()
        return 4

    _status(status_file, "writing", 0.0, "Writing six WAV stems")

    stems = []
    try:
        for stem_id, stem_wave in zip(network.sources, result[0]):
            filename = f"{stem_id}.wav"
            output = staging / filename
            save_audio(
                stem_wave.cpu(),
                output,
                network.samplerate,
                clip="rescale",
                bits_per_sample=24 if args.int24 else 16,
            )
            stems.append(
                {
                    "id": stem_id,
                    "filename": filename,
                    "sampleRate": float(network.samplerate),
                    "channels": int(stem_wave.shape[0]),
                    "frames": int(stem_wave.shape[-1]),
                }
            )
    except Exception as error:  # noqa: BLE001
        _status(status_file, "failed", 0.0, f"Could not write a stem: {error}")
        traceback.print_exc()
        return 5

    run_info = {
        "model": {
            "name": args.model,
            "repo": _repo_id(args.model),
            "revision": args.revision,
            "checkpoints": checkpoints,
        },
        "runtime": {
            "pythonVersion": platform.python_version(),
            "demucsVersion": importlib.metadata.version("demucs"),
            "torchVersion": str(torch.__version__),
        },
        "settings": {
            "model": args.model,
            "device": device,
            "shifts": args.shifts,
            "overlap": args.overlap,
            "segmentSeconds": args.segment,
            "int24": bool(args.int24),
            "clipMode": "rescale",
        },
        "source": {
            "sampleRate": float(sample_rate),
            "channels": original_channels,
            "frames": original_frames,
            "durationSeconds": original_frames / float(sample_rate),
        },
        "stems": stems,
    }

    try:
        _atomic_json(staging / "run-info.json", run_info)
    except Exception as error:  # noqa: BLE001
        _status(status_file, "failed", 0.0, f"Could not write run-info.json: {error}")
        traceback.print_exc()
        return 5

    _status(status_file, "done", 1.0, "Separation complete")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
