#!/usr/bin/env python3
"""Extract frozen, release-pinned XLS-R representations from prepared waveforms.

Input manifest paths must point to already prepared 16 kHz mono float32 NPYs.
This stage never trims, crops, augments, or fits an audio normalization model.
The checkpoint's own feature extractor performs its pretrained normalization.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
from importlib import metadata as package_metadata
import io
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import time

import numpy as np


MODEL_NAME = "facebook/wav2vec2-xls-r-300m"
SAMPLE_RATE = 16000
FEATURE_SHAPE = (25, 1024)
SCHEMA_VERSION = 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8",
                                         prefix=f".{path.name}.", delete=False) as output:
            temporary = Path(output.name)
            json.dump(value, output, ensure_ascii=False, indent=2)
            output.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _versions() -> dict:
    result = {}
    for name in ("numpy", "torch", "transformers", "huggingface-hub"):
        try:
            result[name] = package_metadata.version(name)
        except package_metadata.PackageNotFoundError:
            result[name] = "not-installed"
    return result


def select_device(requested: str, torch_module=None) -> str:
    if torch_module is None:
        import torch as torch_module
    if requested not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError("device must be auto, cpu, cuda, or mps.")
    cuda = torch_module.cuda.is_available()
    mps_backend = getattr(torch_module.backends, "mps", None)
    mps = bool(mps_backend and mps_backend.is_available())
    if requested == "auto":
        return "cuda" if cuda else "mps" if mps else "cpu"
    if requested == "cuda" and not cuda:
        raise ValueError("CUDA was requested but is unavailable.")
    if requested == "mps" and not mps:
        raise ValueError("MPS was requested but is unavailable.")
    return requested


@dataclass
class Backend:
    torch: object
    extractor: object
    model: object
    device: str
    dtype: object


def select_dtype(requested: str, device: str) -> str:
    if requested not in {"auto", "float32", "float16"}:
        raise ValueError("dtype must be auto, float32, or float16.")
    selected = "float16" if requested == "auto" and device == "cuda" else "float32" if requested == "auto" else requested
    if selected == "float16" and device == "cpu":
        raise ValueError("Use float32 inference on CPU; float16 is supported here only on CUDA/MPS.")
    return selected


def _load_backend(revision: str, device: str, dtype_name: str = "auto") -> Backend:
    import torch
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

    dtype = torch.float16 if select_dtype(dtype_name, device) == "float16" else torch.float32
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME, revision=revision)
    if int(extractor.sampling_rate) != SAMPLE_RATE:
        raise ValueError("Checkpoint feature extractor has an unexpected sampling rate.")
    model = Wav2Vec2Model.from_pretrained(
        MODEL_NAME, revision=revision, dtype=dtype, attn_implementation="sdpa",
    )
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    return Backend(torch, extractor, model, device, dtype)


def pool_hidden_states(hidden_states, attention_mask, model, torch_module) -> np.ndarray:
    """Pool only valid encoder frames for each clip, excluding batch padding."""
    if len(hidden_states) != FEATURE_SHAPE[0]:
        raise ValueError(f"Expected {FEATURE_SHAPE[0]} returned hidden-state slots.")
    pooled = []
    masks = {}
    for hidden in hidden_states:
        if hidden.ndim != 3 or hidden.shape[2] != FEATURE_SHAPE[1]:
            raise ValueError("Unexpected XLS-R hidden-state dimensions.")
        frames = hidden.shape[1]
        if frames not in masks:
            valid = model._get_feature_vector_attention_mask(frames, attention_mask).to(device=hidden.device)
            counts = valid.sum(dim=1)
            if bool((counts <= 0).any().item()):
                raise ValueError("An input has no valid encoder frames.")
            masks[frames] = valid, counts
        valid, counts = masks[frames]
        values = hidden.float()
        # where avoids 0 * NaN leaking from a padded position.
        values = torch_module.where(valid.unsqueeze(-1), values, torch_module.zeros_like(values))
        pooled.append(values.sum(dim=1) / counts[:, None].float())
    result = torch_module.stack(pooled, dim=1).cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("XLS-R produced nonfinite pooled features.")
    result = result.astype(np.float16)
    if not np.isfinite(result).all():
        raise ValueError("XLS-R feature overflow while storing float16.")
    return result


def _load_rows(manifest_path: Path, limit: int | None) -> list[dict]:
    if limit is not None and (not isinstance(limit, int) or limit < 1):
        raise ValueError("limit must be a positive integer.")
    required = {"clip_id", "path", "lang", "split", "preprocessing_id", "model_input_duration",
                "sample_rate", "prepared_audio_sha256"}
    with manifest_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not required <= set(reader.fieldnames or []):
            raise ValueError("Use the decoded, prepared-audio manifest, not the raw manifest.")
        rows = list(reader)
    ids = set()
    for row in rows:
        if None in row or any(value is None for value in row.values()):
            raise ValueError("Malformed prepared manifest row.")
        if not row["clip_id"] or row["clip_id"] in ids:
            raise ValueError("Prepared manifest clip IDs must be nonempty and unique.")
        ids.add(row["clip_id"])
        if row["split"] not in {"train", "val", "test"} or not row["lang"] or not row["preprocessing_id"]:
            raise ValueError("Prepared manifest has invalid language, split, or preprocessing identity.")
        if row["sample_rate"] != str(SAMPLE_RATE):
            raise ValueError("Prepared waveforms must have a 16000 Hz sample rate.")
        try:
            duration = float(row["model_input_duration"])
        except ValueError:
            raise ValueError("Invalid model_input_duration in prepared manifest.") from None
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Invalid model_input_duration in prepared manifest.")
        if not re.fullmatch(r"[0-9a-f]{64}", row["prepared_audio_sha256"]):
            raise ValueError("Prepared manifest must contain each NPY file's SHA-256.")
        path = Path(row["path"])
        row["_path"] = path if path.is_absolute() else manifest_path.parent / path
        if row["_path"].suffix != ".npy" or row["_path"].is_symlink():
            raise ValueError("Prepared audio must be a regular NPY file.")
    if not rows:
        raise ValueError("Prepared manifest is empty.")
    if len({row["preprocessing_id"] for row in rows}) != 1:
        raise ValueError("A feature run must use exactly one shared preprocessing profile.")
    if limit is None or limit >= len(rows):
        return rows
    groups = defaultdict(list)
    for row in rows:
        groups[(row["lang"], row["split"])].append(row["clip_id"])
    if limit < len(groups):
        raise ValueError(f"A representative smoke subset requires at least {len(groups)} clips.")
    selected = {min(values) for values in groups.values()}
    for row in rows:
        if len(selected) >= limit:
            break
        selected.add(row["clip_id"])
    return [row for row in rows if row["clip_id"] in selected]


def _verify_sources(rows: list[dict]) -> None:
    for i, row in enumerate(rows, 1):
        if _sha256(row["_path"]) != row["prepared_audio_sha256"]:
            raise ValueError(f"Prepared waveform changed for {row['clip_id']}; rerun audio preparation.")
        if i % 5000 == 0 or i == len(rows):
            print(f"    Verified {i:,}/{len(rows):,} prepared waveform files.", flush=True)


def _load_waveform(row: dict) -> np.ndarray:
    contents = row["_path"].read_bytes()
    if hashlib.sha256(contents).hexdigest() != row["prepared_audio_sha256"]:
        raise ValueError(f"Prepared waveform changed during extraction: {row['clip_id']}.")
    waveform = np.load(io.BytesIO(contents), allow_pickle=False)
    if waveform.ndim != 1 or waveform.dtype != np.float32 or not waveform.size or not np.isfinite(waveform).all():
        raise ValueError(f"Invalid prepared waveform: {row['clip_id']}.")
    if abs(waveform.size / SAMPLE_RATE - float(row["model_input_duration"])) > 1 / SAMPLE_RATE + 1e-6:
        raise ValueError(f"Prepared duration differs from manifest: {row['clip_id']}.")
    return waveform


def _infer_batch(rows: list[dict], backend: Backend) -> np.ndarray:
    waves = [_load_waveform(row) for row in rows]
    inputs = backend.extractor(waves, sampling_rate=SAMPLE_RATE, return_tensors="pt",
                               padding=True, return_attention_mask=True)
    input_values = inputs["input_values"].to(device=backend.device, dtype=backend.dtype)
    attention_mask = inputs["attention_mask"].to(device=backend.device)
    with backend.torch.inference_mode():
        outputs = backend.model(input_values, attention_mask=attention_mask,
                                output_hidden_states=True, return_dict=True)
        return pool_hidden_states(outputs.hidden_states, attention_mask, backend.model, backend.torch)


def _batches(rows: list[dict], batch_size: int, max_seconds: float):
    order = sorted(range(len(rows)), key=lambda i: (float(rows[i]["model_input_duration"]), i))
    batch = []
    seconds = 0.0
    for index in order:
        duration = float(rows[index]["model_input_duration"])
        if batch and (len(batch) >= batch_size or seconds + duration > max_seconds):
            yield batch
            batch, seconds = [], 0.0
        batch.append(index)
        seconds += duration
    if batch:
        yield batch


def _read_chunk(path: Path, rows: list[dict], identity_hash: str, record: dict | None) -> np.ndarray:
    if path.is_symlink():
        raise ValueError("XLS-R chunk must not be a symlink.")
    if record and _sha256(path) != record.get("sha256"):
        raise ValueError(f"XLS-R chunk checksum mismatch: {path.name}.")
    try:
        with np.load(path, allow_pickle=False) as stored:
            ids = stored["ids"]
            features = stored["features"]
            signature = stored["identity_hash"].item()
    except (OSError, ValueError, KeyError) as exc:
        raise ValueError(f"Invalid XLS-R chunk: {path.name}.") from exc
    if (signature != identity_hash or not np.array_equal(ids, np.array([row["clip_id"] for row in rows]))
            or features.shape != (len(rows), *FEATURE_SHAPE) or features.dtype != np.float16
            or not np.isfinite(features).all()):
        raise ValueError(f"XLS-R chunk does not match this manifest/configuration: {path.name}.")
    return features


def _save_chunk(path: Path, features: np.ndarray, ids: list[str], identity_hash: str) -> dict:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", prefix=".chunk-", delete=False) as output:
            temporary = Path(output.name)
            np.savez_compressed(output, features=features, ids=np.array(ids), identity_hash=np.array(identity_hash))
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {"sha256": _sha256(path), "clips": len(ids), "shape": list(features.shape)}


def _merge(output_dir: Path, chunks: list[tuple[Path, list[dict]]], identity_hash: str, records: dict) -> dict:
    count = sum(len(rows) for _, rows in chunks)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=output_dir, suffix=".npy", prefix=".xlsr-", delete=False) as output:
            temporary = Path(output.name)
        combined = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float16,
                                             shape=(count, *FEATURE_SHAPE))
        offset = 0
        ids = []
        for path, rows in chunks:
            features = _read_chunk(path, rows, identity_hash, records[path.name])
            combined[offset:offset + len(rows)] = features
            ids.extend(row["clip_id"] for row in rows)
            offset += len(rows)
        combined.flush()
        del combined
        temporary.replace(output_dir / "xlsr_features.npy")
        temporary = None
        with tempfile.NamedTemporaryFile(dir=output_dir, suffix=".npy", prefix=".ids-", delete=False) as output:
            temporary = Path(output.name)
            np.save(output, np.array(ids), allow_pickle=False)
        temporary.replace(output_dir / "xlsr_ids.npy")
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {name: {"sha256": _sha256(output_dir / name)} for name in ("xlsr_features.npy", "xlsr_ids.npy")}


def _verify_outputs(output_dir: Path, rows: list[dict], records: dict) -> None:
    for name in ("xlsr_features.npy", "xlsr_ids.npy"):
        path = output_dir / name
        if path.is_symlink() or not path.is_file() or _sha256(path) != records.get(name, {}).get("sha256"):
            raise ValueError(f"Completed XLS-R output is missing or changed: {name}.")
    features = np.load(output_dir / "xlsr_features.npy", mmap_mode="r", allow_pickle=False)
    ids = np.load(output_dir / "xlsr_ids.npy", allow_pickle=False)
    if (features.shape != (len(rows), *FEATURE_SHAPE) or features.dtype != np.float16
            or not np.array_equal(ids, np.array([row["clip_id"] for row in rows]))):
        raise ValueError("Completed XLS-R arrays do not match the prepared manifest.")


def extract_xlsr(manifest_path: Path, output_dir: Path, revision: str, device: str = "auto",
                 batch_size: int = 4, chunk_size: int = 500, limit: int | None = None,
                 max_batch_seconds: float = 32.0, dtype: str = "auto") -> dict:
    """Extract/verify all selected clips, resuming only provenance-matched chunks."""
    if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
        raise ValueError("revision must be the checkpoint's pinned 40-character commit hash.")
    if (not isinstance(batch_size, int) or batch_size < 1 or not isinstance(chunk_size, int) or chunk_size < 1
            or not math.isfinite(max_batch_seconds) or max_batch_seconds <= 0):
        raise ValueError("Batch/chunk sizes and max_batch_seconds must be positive.")
    manifest_path, output_dir = Path(manifest_path).resolve(), Path(output_dir).resolve()
    rows = _load_rows(manifest_path, limit)
    resolved_device = select_device(device)
    resolved_dtype = select_dtype(dtype, resolved_device)
    identity = {
        "schema_version": SCHEMA_VERSION, "model": MODEL_NAME, "revision": revision,
        "manifest_sha256": _sha256(manifest_path), "clip_ids": [row["clip_id"] for row in rows],
        "preprocessing_ids": sorted({row["preprocessing_id"] for row in rows}),
        "sample_rate": SAMPLE_RATE, "device": resolved_device,
        "inference_dtype": resolved_dtype,
        "storage_dtype": "float16", "feature_shape": list(FEATURE_SHAPE),
        "pooling": "masked_time_mean_each_returned_hidden_state", "batch_size": batch_size,
        "chunk_size": chunk_size, "max_batch_seconds": max_batch_seconds, "versions": _versions(),
    }
    identity_hash = _json_hash(identity)
    metadata_path = output_dir / "xlsr_metadata.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    chunk_dir = output_dir / "xlsr_chunks"
    if metadata_path.exists():
        if metadata_path.is_symlink():
            raise ValueError("XLS-R metadata must not be a symlink.")
        state = json.loads(metadata_path.read_text())
        if not isinstance(state, dict) or state.get("identity_hash") != identity_hash or state.get("identity") != identity:
            raise ValueError("XLS-R output directory belongs to another manifest/configuration; choose a fresh directory.")
        if not isinstance(state.get("chunks"), dict) or state.get("status") not in {"running", "complete"}:
            raise ValueError("XLS-R cache metadata is malformed.")
    else:
        if any((output_dir / name).exists() for name in ("xlsr_features.npy", "xlsr_ids.npy")) or (
            chunk_dir.exists() and any(chunk_dir.glob("chunk_*.npz"))
        ):
            raise ValueError("Existing XLS-R artifacts have no matching provenance; choose a fresh directory.")
        state = {"identity_hash": identity_hash, "identity": identity, "status": "running",
                 "chunks": {}, "inference_seconds": 0.0, "inferred_clips": 0}
    if chunk_dir.is_symlink():
        raise ValueError("XLS-R chunk directory must not be a symlink.")
    chunk_dir.mkdir(exist_ok=True)
    _verify_sources(rows)
    _write_json(metadata_path, state)
    chunks = [(chunk_dir / f"chunk_{i // chunk_size:04d}.npz", rows[i:i + chunk_size])
              for i in range(0, len(rows), chunk_size)]
    expected_names = {path.name for path, _ in chunks}
    if any(path.name not in expected_names for path in chunk_dir.glob("chunk_*.npz")):
        raise ValueError("Unexpected XLS-R chunks were found; the cache is not this complete manifest.")
    if state.get("status") == "complete":
        _verify_outputs(output_dir, rows, state.get("outputs", {}))
        # Chunk checksums still establish that the resumable source cache is intact.
        for path, selected in chunks:
            _read_chunk(path, selected, identity_hash, state["chunks"].get(path.name))
        return _report(state, output_dir, rows, resumed=True)
    backend = None
    for number, (path, selected) in enumerate(chunks, 1):
        if path.exists():
            _read_chunk(path, selected, identity_hash, state["chunks"].get(path.name))
            state["chunks"][path.name] = {"sha256": _sha256(path), "clips": len(selected),
                                         "shape": [len(selected), *FEATURE_SHAPE]}
            _write_json(metadata_path, state)
            print(f"    Verified XLS-R chunk {number}/{len(chunks)}; reusing {len(selected)} clips.", flush=True)
            continue
        if backend is None:
            print(f"Loading {MODEL_NAME}@{revision} on {resolved_device}.", flush=True)
            backend = _load_backend(revision, resolved_device, resolved_dtype)
        features = np.empty((len(selected), *FEATURE_SHAPE), dtype=np.float16)
        start_time = time.monotonic()
        done = 0
        for indices in _batches(selected, batch_size, max_batch_seconds):
            features[indices] = _infer_batch([selected[index] for index in indices], backend)
            done += len(indices)
            if done % 32 < len(indices) or done == len(selected):
                elapsed = time.monotonic() - start_time
                print(f"    XLS-R chunk {number}/{len(chunks)}: {done}/{len(selected)} clips, "
                      f"{elapsed / done:.3f} seconds/clip.", flush=True)
        elapsed = time.monotonic() - start_time
        state["chunks"][path.name] = _save_chunk(path, features, [row["clip_id"] for row in selected], identity_hash)
        state["inference_seconds"] += elapsed
        state["inferred_clips"] += len(selected)
        state["status"] = "running"
        _write_json(metadata_path, state)
    state["outputs"] = _merge(output_dir, chunks, identity_hash, state["chunks"])
    state["status"] = "complete"
    _write_json(metadata_path, state)
    report = _report(state, output_dir, rows, resumed=False)
    print(f"XLS-R complete: {len(rows):,} clips; shape {report['shape']}; "
          f"{report['seconds_per_clip']:.3f} seconds/clip.", flush=True)
    return report


def _report(state: dict, output_dir: Path, rows: list[dict], resumed: bool) -> dict:
    seconds = state.get("inference_seconds", 0.0)
    count = state.get("inferred_clips", 0)
    return {"clips": len(rows), "shape": [len(rows), *FEATURE_SHAPE], "device": state["identity"]["device"],
            "dtype": state["identity"]["inference_dtype"],
            "model": MODEL_NAME, "revision": state["identity"]["revision"],
            "manifest_sha256": state["identity"]["manifest_sha256"],
            "preprocessing_ids": state["identity"]["preprocessing_ids"],
            "inference_seconds": seconds, "seconds_per_clip": seconds / count if count else 0.0,
            "resumed_completed_output": resumed, "output_directory": str(output_dir),
            "metadata": str(output_dir / "xlsr_metadata.json"),
            "features": str(output_dir / "xlsr_features.npy"), "ids": str(output_dir / "xlsr_ids.npy")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--revision", required=True, help="Pinned 40-character Hugging Face commit hash.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "float32", "float16"), default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--max-batch-seconds", type=float, default=32.0)
    parser.add_argument("--limit", type=int, help="Representative language/split smoke subset; use a separate output directory.")
    args = parser.parse_args(argv)
    try:
        extract_xlsr(args.manifest, args.output_dir, args.revision, device=args.device,
                     batch_size=args.batch_size, chunk_size=args.chunk_size, limit=args.limit,
                     max_batch_seconds=args.max_batch_seconds, dtype=args.dtype)
    except (OSError, RuntimeError, ValueError, csv.Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped. Verified complete XLS-R chunks were kept; rerun the same command to resume.", file=sys.stderr)
        sys.exit(130)
