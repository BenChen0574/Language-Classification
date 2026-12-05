#!/usr/bin/env python3
"""Extract resumable MFCC features from prepared float32 waveform .npy files.

The prepared manifest, waveform hashes, MFCC settings, and dependency versions
bind every cache. Pooled features and the final frame NPZ are assembled one
chunk at a time, without retaining all variable-length sequences in memory.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
from importlib import metadata
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import time
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from src.features import DEFAULT_MFCC_CONFIG, extract_mfcc_features


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", delete=False) as output:
            temporary = Path(output.name)
            json.dump(value, output, indent=2, sort_keys=True)
            output.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_manifest(path: Path):
    required = {"clip_id", "path", "preprocessing_id", "prepared_audio_sha256", "sample_rate", "prepared_samples"}
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not required <= set(reader.fieldnames or []):
            raise ValueError("Use the prepared audio manifest with waveform hashes, not the original MP3 manifest.")
        rows = list(reader)
    if not rows:
        raise ValueError("The prepared manifest is empty.")
    ids, profiles = set(), set()
    for row in rows:
        clip_id = row["clip_id"]
        if not clip_id or "/" in clip_id or "\\" in clip_id or clip_id in ids:
            raise ValueError("Prepared clip IDs must be unique, nonempty NPZ member names.")
        ids.add(clip_id)
        profiles.add(row["preprocessing_id"])
        if int(row["sample_rate"]) != DEFAULT_MFCC_CONFIG.sample_rate or int(row["prepared_samples"]) < 400:
            raise ValueError("Prepared waveforms must be 16 kHz and have at least 400 samples.")
        if not re.fullmatch(r"[0-9a-f]{64}", row["prepared_audio_sha256"]):
            raise ValueError("Prepared waveform SHA-256 is missing or invalid.")
        waveform = Path(row["path"]).expanduser()
        row["_waveform_path"] = str(waveform.resolve() if waveform.is_absolute() else (path.parent / waveform).resolve())
        if Path(row["_waveform_path"]).suffix != ".npy":
            raise ValueError("The MFCC stage accepts prepared .npy waveforms only.")
    if len(profiles) != 1 or not next(iter(profiles)):
        raise ValueError("The prepared manifest must identify exactly one preprocessing profile.")
    return rows, next(iter(profiles))


def _extract_row(row):
    payload = Path(row["_waveform_path"]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != row["prepared_audio_sha256"]:
        raise ValueError(f"Prepared waveform changed: {row['clip_id']}.")
    waveform = np.load(io.BytesIO(payload), allow_pickle=False)
    if (not isinstance(waveform, np.ndarray) or waveform.ndim != 1
            or waveform.dtype != np.float32 or len(waveform) != int(row["prepared_samples"])):
        raise ValueError(f"Prepared waveform shape, dtype, or sample count changed: {row['clip_id']}.")
    pooled, frames = extract_mfcc_features(waveform)
    return pooled, frames


def _verify_waveforms(rows) -> None:
    for row in rows:
        if digest_file(Path(row["_waveform_path"])) != row["prepared_audio_sha256"]:
            raise ValueError(f"Prepared waveform changed: {row['clip_id']}.")


def _chunk_identity(rows, identity):
    return {"feature_identity": identity, "ids": [row["clip_id"] for row in rows],
            "waveform_sha256": [row["prepared_audio_sha256"] for row in rows]}


def _valid_chunk(path: Path, rows, identity) -> bool:
    metadata_path = path.with_suffix(".json")
    if not path.exists() and not metadata_path.exists():
        return False
    if not metadata_path.exists():
        # A crash before publishing the metadata does not make a chunk reusable.
        return False
    if not path.exists():
        return False
    saved = json.loads(metadata_path.read_text())
    expected = _chunk_identity(rows, identity)
    if any(saved.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Stale MFCC chunk identity: {path.name}; choose a fresh output directory.")
    if saved.get("sha256") != digest_file(path):
        raise ValueError(f"MFCC chunk is corrupt: {path.name}; choose a fresh output directory.")
    _verify_waveforms(rows)
    return True


def _save_chunk(path, rows, features, identity):
    pooled = np.stack([item[0] for item in features])
    arrays = {"pooled": pooled, "ids": np.array([row["clip_id"] for row in rows])}
    arrays.update({f"frame_{i:04d}": item[1] for i, item in enumerate(features)})
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("wb", dir=path.parent, prefix=".mfcc-", delete=False) as output:
            temporary = Path(output.name)
            np.savez(output, **arrays)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    atomic_json(path.with_suffix(".json"), {**_chunk_identity(rows, identity), "sha256": digest_file(path)})


def _temporary_path(directory, prefix):
    with tempfile.NamedTemporaryFile(dir=directory, prefix=prefix, delete=False) as output:
        return Path(output.name)


def _assemble(output_dir: Path, rows, chunks):
    pooled_path, ids_path, frames_path = (output_dir / name for name in (
        "pooled_features.npy", "mfcc_ids.npy", "frame_features.npz"
    ))
    temporary_pool = _temporary_path(output_dir, ".pooled-")
    temporary_ids = _temporary_path(output_dir, ".ids-")
    temporary_frames = _temporary_path(output_dir, ".frames-")
    pooled = None
    try:
        pooled = np.lib.format.open_memmap(temporary_pool, mode="w+", dtype=np.float32, shape=(len(rows), 160))
        offset = 0
        with zipfile.ZipFile(temporary_frames, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            for chunk_path, chunk_rows in chunks:
                with np.load(chunk_path, allow_pickle=False) as chunk:
                    expected_ids = [row["clip_id"] for row in chunk_rows]
                    if chunk["ids"].tolist() != expected_ids or chunk["pooled"].shape != (len(chunk_rows), 160):
                        raise ValueError(f"Invalid IDs or dimensions in {chunk_path.name}.")
                    values = chunk["pooled"]
                    if values.dtype != np.float32 or not np.isfinite(values).all():
                        raise ValueError(f"Invalid pooled values in {chunk_path.name}.")
                    pooled[offset:offset + len(chunk_rows)] = values
                    for i, clip_id in enumerate(expected_ids):
                        frames = chunk[f"frame_{i:04d}"]
                        if (frames.ndim != 2 or frames.shape[1] != 40 or not len(frames)
                                or frames.dtype != np.float16 or not np.isfinite(frames).all()):
                            raise ValueError(f"Invalid MFCC sequence for {clip_id}.")
                        with archive.open(clip_id + ".npy", "w", force_zip64=True) as member:
                            np.lib.format.write_array(member, frames, allow_pickle=False)
                    offset += len(chunk_rows)
        if offset != len(rows):
            raise ValueError("MFCC chunks do not cover the complete prepared manifest.")
        pooled.flush()
        del pooled
        pooled = None
        with temporary_ids.open("wb") as output:
            np.save(output, np.array([row["clip_id"] for row in rows]), allow_pickle=False)
        temporary_pool.replace(pooled_path)
        temporary_ids.replace(ids_path)
        temporary_frames.replace(frames_path)
    finally:
        if pooled is not None:
            del pooled
        for temporary in (temporary_pool, temporary_ids, temporary_frames):
            temporary.unlink(missing_ok=True)
    return {name: {"path": str(path), "sha256": digest_file(path), "size_bytes": path.stat().st_size}
            for name, path in (("pooled_features", pooled_path), ("mfcc_ids", ids_path), ("frame_features", frames_path))}


def extract_mfcc(manifest_path: Path, output_dir: Path, workers: int = 4, chunk_size: int = 500) -> dict:
    if not isinstance(workers, int) or workers < 1 or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("workers and chunk_size must be positive integers.")
    manifest_path, output_dir = Path(manifest_path).resolve(), Path(output_dir).resolve()
    rows, preprocessing_id = load_manifest(manifest_path)
    source_hash = digest_file(manifest_path)
    versions = {name: metadata.version(name) for name in ("numpy", "librosa", "scipy")}
    identity = {"manifest_sha256": source_hash, "preprocessing_id": preprocessing_id,
                "mfcc_config": DEFAULT_MFCC_CONFIG.as_dict(), "versions": versions,
                "chunk_size": chunk_size, "implementation": "mfcc-v1"}
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "mfcc_metadata.json"
    cache_dir = output_dir / "mfcc_chunks"
    saved = json.loads(metadata_path.read_text()) if metadata_path.exists() else None
    if saved is not None and saved.get("feature_identity") != identity:
        raise ValueError("MFCC output belongs to another manifest/profile/configuration; choose a fresh directory.")
    if saved is None and (cache_dir.exists() and any(cache_dir.iterdir()) or
                          any((output_dir / name).exists() for name in (
                              "pooled_features.npy", "mfcc_ids.npy", "frame_features.npz"))):
        raise ValueError("Existing MFCC files have no matching provenance; choose a fresh directory.")
    shared_manifest = output_dir / "manifest.csv"
    if shared_manifest.exists() and digest_file(shared_manifest) != source_hash:
        raise ValueError("Feature directory manifest differs from the supplied prepared manifest.")
    if not shared_manifest.exists():
        temporary = _temporary_path(output_dir, ".manifest-")
        try:
            temporary.write_bytes(manifest_path.read_bytes())
            temporary.replace(shared_manifest)
        finally:
            temporary.unlink(missing_ok=True)
    cache_dir.mkdir(exist_ok=True)
    chunks = [(cache_dir / f"chunk_{index // chunk_size:04d}.npz", rows[index:index + chunk_size])
              for index in range(0, len(rows), chunk_size)]
    expected_names = {path.name for path, _ in chunks}
    if any(path.name not in expected_names for path in cache_dir.glob("chunk_*.npz")):
        raise ValueError("Unexpected extra MFCC chunks; choose a fresh directory.")
    if saved is None:
        atomic_json(metadata_path, {"feature_identity": identity, "complete": False})
    started = time.monotonic()
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        reused = 0
        for number, (path, chunk_rows) in enumerate(chunks, 1):
            if _valid_chunk(path, chunk_rows, identity):
                reused += 1
            else:
                features = list(executor.map(_extract_row, chunk_rows, chunksize=8)) if executor else list(map(_extract_row, chunk_rows))
                _save_chunk(path, chunk_rows, features, identity)
            print(f"MFCC chunk {number}/{len(chunks)} ready ({min(number * chunk_size, len(rows)):,} clips; "
                  f"{time.monotonic() - started:.1f}s).", flush=True)
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
    if saved and saved.get("complete") and all(
        Path(item["path"]).is_file() and digest_file(Path(item["path"])) == item["sha256"]
        for item in saved.get("artifacts", {}).values()
    ) and len(saved.get("artifacts", {})) == 3:
        return saved
    artifacts = _assemble(output_dir, rows, chunks)
    report = {"feature_identity": identity, "complete": True, "manifest_sha256": source_hash,
              "preprocessing_id": preprocessing_id, "clips": len(rows), "pooled_shape": [len(rows), 160],
              "frame_count": len(rows), "chunks": len(chunks), "reused_chunks": reused,
              "artifacts": artifacts, "metadata_path": str(metadata_path)}
    atomic_json(metadata_path, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Prepared waveform manifest.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=500)
    args = parser.parse_args(argv)
    try:
        report = extract_mfcc(args.manifest, args.output_dir, args.workers, args.chunk_size)
    except (OSError, RuntimeError, ValueError, EOFError, csv.Error, zipfile.BadZipFile) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"MFCC preparation complete: {report['clips']:,} clips. Metadata: {report['metadata_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
