#!/usr/bin/env python3
"""Prepare cached 16 kHz waveforms while preserving frozen speaker splits."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
from importlib import metadata
from functools import partial
import json
import math
import multiprocessing
from pathlib import Path
import statistics
import sys
import tempfile
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import librosa

from data.build_training_manifest import write_csv, write_json
from data.download_common_voice_metadata import file_digest
from src.audio import AudioConfig, AudioRejected, process_audio
from src.dataset_splits import split_report, validate_splits


ALGORITHM_VERSION = "waveform-qc-v1"
EXTRA_COLUMNS = [
    "raw_path", "preprocessing_id", "prepared_audio_sha256", "prepared_samples",
    "model_input_duration", "sample_rate", "decoded_sample_rate", "decoded_channels",
    "decoded_duration", "trim_start_seconds", "trim_end_seconds", "trimmed_duration",
    "crop_start_seconds", "input_start_sample", "input_end_sample", "decoded_peak",
    "decoded_clipping_fraction", "prepared_peak", "prepared_rms", "audio_warnings",
]
AUDIT_COLUMNS = ["clip_id", "lang", "split", "status", "reason", "cache_action", "raw_path"] + [
    field for field in EXTRA_COLUMNS if field not in {"raw_path", "preprocessing_id", "audio_warnings"}
] + ["audio_warnings"]


class ManifestIntegrityError(ValueError):
    pass


def _runtime_versions() -> dict:
    return {name: metadata.version(name) for name in ("numpy", "librosa", "soundfile", "soxr")}


def _source_rows(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        columns = reader.fieldnames or []
        required = {"clip_id", "path", "lang", "speaker_id", "split_group", "split", "audio_sha256"}
        if not required <= set(columns) or len(columns) != len(set(columns)):
            raise ValueError("Source manifest has invalid headers.")
        rows = list(reader)
    for row in rows:
        if None in row or any(value is None for value in row.values()):
            raise ValueError("Source manifest has malformed rows.")
        if not row["clip_id"] or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in row["clip_id"]):
            raise ValueError("Unsafe clip ID in manifest.")
        if len(row["audio_sha256"]) != 64 or any(c not in "0123456789abcdef" for c in row["audio_sha256"]):
            raise ValueError("Source manifest requires verified SHA-256 values for every source file.")
        raw = Path(row["path"])
        row["_raw_path"] = raw.resolve() if raw.is_absolute() else (PROJECT_ROOT / "notebooks" / raw).resolve()
    validate_splits(rows, group_col="split_group")
    return columns, rows


def representative_rows(rows: list[dict], limit: int | None) -> list[dict]:
    """Round-robin over language/split cells, preserving frozen manifest order."""
    if limit is None:
        return rows
    cells = defaultdict(list)
    for row in sorted(rows, key=lambda item: item["clip_id"]):
        cells[(row["lang"], row["split"])].append(row)
    if limit < len(cells):
        raise ValueError(f"Smoke limit must be at least {len(cells)} to cover every language/split.")
    selected = set()
    index = 0
    while len(selected) < min(limit, len(rows)):
        progress = False
        for key in sorted(cells):
            if index < len(cells[key]) and len(selected) < limit:
                selected.add(cells[key][index]["clip_id"])
                progress = True
        if not progress:
            break
        index += 1
    return [row for row in rows if row["clip_id"] in selected]


def _write_waveform(path: Path, waveform: np.ndarray) -> str:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("wb", dir=path.parent, prefix=".wave-", delete=False) as target:
            temporary = Path(target.name)
            np.save(target, waveform, allow_pickle=False)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return file_digest(path)


def _warm_audio_kernels(config: AudioConfig) -> None:
    """Initialize native/lazy kernels once inside each spawned worker."""
    warm = np.sin(np.arange(2048, dtype=np.float32) * .1)
    warm = librosa.resample(warm, orig_sr=22050, target_sr=config.sample_rate,
                           res_type=config.resample_type)
    librosa.effects.trim(warm, top_db=config.trim_top_db,
                         frame_length=config.trim_frame_length, hop_length=config.trim_hop_length)


def _prepare_one(row: dict, config: AudioConfig, profile_id: str, folder: Path) -> dict:
    raw = row["_raw_path"]
    try:
        before = raw.stat()
        actual_source_hash = file_digest(raw)
    except OSError:
        return {"clip_id": row["clip_id"], "status": "rejected", "reason": "source_unreadable",
                "metrics": {}, "cache_action": "processed"}
    if actual_source_hash != row["audio_sha256"]:
        raise ManifestIntegrityError(f"Source file changed after the frozen manifest: {row['clip_id']}.")
    wave_path = folder / "audio" / f"{row['clip_id']}.npy"
    cache_path = folder / "cache" / f"{row['clip_id']}.json"
    cache_action = "processed"
    if cache_path.is_file() and not cache_path.is_symlink():
        try:
            record = json.loads(cache_path.read_text())
            if (record["status"] in ("accepted", "rejected") and record["clip_id"] == row["clip_id"] and record["preprocessing_id"] == profile_id and
                    record["source_sha256"] == actual_source_hash):
                if record["status"] == "rejected":
                    return {**record, "cache_action": "reused"}
                if wave_path.is_file() and not wave_path.is_symlink() and file_digest(wave_path) == record["prepared_audio_sha256"]:
                    waveform = np.load(wave_path, allow_pickle=False)
                    if (waveform.dtype == np.float32 and waveform.ndim == 1 and
                            math.ceil(config.minimum_seconds * config.sample_rate) <= len(waveform) <= round(config.maximum_seconds * config.sample_rate) and
                            len(waveform) == record["metrics"]["prepared_samples"] and np.isfinite(waveform).all()):
                        return {**record, "cache_action": "reused"}
        except (OSError, ValueError, KeyError, TypeError):
            pass
        cache_action = "rebuilt"
    elif wave_path.exists():
        cache_action = "rebuilt"
    if wave_path.is_symlink() or cache_path.is_symlink():
        raise ManifestIntegrityError("Prepared cache paths must not be symlinks.")
    record = {"clip_id": row["clip_id"], "preprocessing_id": profile_id,
              "source_sha256": actual_source_hash, "cache_action": cache_action}
    try:
        waveform, metrics = process_audio(raw, config)
        after = raw.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ManifestIntegrityError("Source audio changed while decoding; stop concurrent writes and rerun.")
        record.update(status="accepted", reason="", metrics=metrics,
                      prepared_audio_sha256=_write_waveform(wave_path, waveform))
    except AudioRejected as exc:
        record.update(status="rejected", reason=exc.reason, metrics=exc.metrics)
    write_json(cache_path, record)
    return record


def prepare_dataset(manifest_path: Path, output_root: Path | None = None, workers: int = 4,
                    limit: int | None = None, config: AudioConfig | None = None) -> dict:
    """Audit/prepare all selected clips, preserving surviving split assignments."""
    started = time.monotonic()
    config = config or AudioConfig()
    config.validate()
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer.")
    if limit is not None and (not isinstance(limit, int) or limit < 1):
        raise ValueError("limit must be a positive integer.")
    manifest_path = Path(manifest_path).expanduser().resolve()
    output_root = Path(output_root or PROJECT_ROOT / "data" / "preprocessed").expanduser().resolve()
    columns, all_rows = _source_rows(manifest_path)
    rows = representative_rows(all_rows, limit)
    identity = {"algorithm": ALGORITHM_VERSION, "source_manifest_sha256": file_digest(manifest_path),
                "config": config.to_dict(), "runtime_versions": _runtime_versions(),
                "audio_implementation_sha256": file_digest(PROJECT_ROOT / "src" / "audio.py"),
                "selected_clip_ids": [row["clip_id"] for row in rows],
                "scope": "full" if limit is None else "smoke"}
    profile_id = "audio_" + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
    folder = output_root / profile_id
    for path in (output_root, folder, folder / "audio", folder / "cache"):
        if path.is_symlink():
            raise ValueError("Prepared output directories must not be symlinks.")
        path.mkdir(parents=True, exist_ok=True)
    profile_path = folder / "profile.json"
    if profile_path.exists() and json.loads(profile_path.read_text()) != identity:
        raise ManifestIntegrityError("Prepared profile identity mismatch.")
    write_json(profile_path, identity)
    accepted, audits = [], []
    failures, warnings, cache_counts = Counter(), Counter(), Counter()
    print(f"Preparing {len(rows):,} clips with {workers} workers; profile {profile_id}.", flush=True)
    # Spawned processes isolate libsndfile's MPEG decoder state. Native sf_open
    # calls in several threads have produced SIGBUS on macOS despite successful
    # short pilots. No worker performs concurrent decode calls.
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                               initializer=_warm_audio_kernels, initargs=(config,))
    try:
        results = pool.map(partial(_prepare_one, config=config, profile_id=profile_id, folder=folder),
                           rows, chunksize=8)
        for index, (row, result) in enumerate(zip(rows, results), 1):
            metrics = result["metrics"]
            cache_counts[result["cache_action"]] += 1
            audit = {"clip_id": row["clip_id"], "lang": row["lang"], "split": row["split"],
                     "status": result["status"], "reason": result["reason"],
                     "raw_path": str(row["_raw_path"]), "cache_action": result["cache_action"],
                     **metrics, "audio_warnings": ";".join(metrics.get("warnings", []))}
            audits.append(audit)
            if result["status"] == "accepted":
                prepared = {key: row[key] for key in columns}
                prepared.update(path=str(folder / "audio" / f"{row['clip_id']}.npy"),
                                raw_path=str(row["_raw_path"]), preprocessing_id=profile_id,
                                prepared_audio_sha256=result["prepared_audio_sha256"],
                                audio_decode_checked=True, **{key: value for key, value in metrics.items() if key in EXTRA_COLUMNS},
                                audio_warnings=";".join(metrics.get("warnings", [])))
                accepted.append(prepared)
                warnings.update(metrics.get("warnings", []))
            else:
                failures[result["reason"]] += 1
            if index % 1000 == 0 or index == len(rows):
                print(f"    {index:,}/{len(rows):,}: {len(accepted):,} accepted; "
                      f"{sum(failures.values()):,} rejected; {time.monotonic()-started:.1f}s.", flush=True)
    except BaseException:
        # Cancel queued chunks, then let the few active atomic writes finish
        # before returning control to a caller or cleaning temporary folders.
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)
    if file_digest(manifest_path) != identity["source_manifest_sha256"]:
        raise ManifestIntegrityError("Source manifest changed during preparation; frozen inputs were not preserved.")
    report = {"preprocessing_id": profile_id, "algorithm": ALGORITHM_VERSION,
              "source_manifest": str(manifest_path), "source_manifest_sha256": identity["source_manifest_sha256"],
              "config": config.to_dict(), "runtime_versions": identity["runtime_versions"],
              "scope": identity["scope"], "input_clips": len(rows), "source_clips": len(all_rows),
              "accepted_clips": len(accepted), "rejected_clips": sum(failures.values()),
              "rejection_reasons": dict(failures), "warning_counts": dict(warnings),
              "cache_counts": dict(cache_counts), "output_directory": str(folder),
              "prepared_manifest": str(folder / "manifest.csv"), "audio_decode_checked": True,
              "resampled_sample_rate": config.sample_rate, "split_assignments_preserved": True,
              "personal_recordings_included": False,
              "quality_definition": "Decode/finite/near-silence/duration checks, not a learned speech or language detector.",
              "elapsed_seconds": time.monotonic() - started}
    waveform_hashes = defaultdict(list)
    for row in accepted:
        waveform_hashes[row["prepared_audio_sha256"]].append(row)
    duplicates = [group for group in waveform_hashes.values() if len(group) > 1]
    cross_split = [group for group in duplicates if len({row["split"] for row in group}) > 1]
    report["prepared_duplicate_groups"] = len(duplicates)
    report["prepared_cross_split_duplicate_groups"] = len(cross_split)
    report["prepared_cross_split_duplicate_clips"] = sum(len(group) for group in cross_split)
    if accepted:
        summary = split_report(accepted, group_col="split_group")
        report["split_report"] = summary
        report["all_languages_in_all_splits"] = summary["all_languages_in_all_splits"] and (
            {row["lang"] for row in accepted} == {row["lang"] for row in rows})
        if any(summary["speaker_overlap"].values()) or any(summary["group_overlap"].values()):
            raise ManifestIntegrityError("Filtering unexpectedly changed speaker/group separation.")
    else:
        report["split_report"] = {}
        report["all_languages_in_all_splits"] = False
    durations = defaultdict(list)
    for row in accepted:
        durations[f"{row['lang']}/{row['split']}"].append(row["model_input_duration"])
    report["duration_report"] = {key: {"hours": sum(values)/3600,
                                          "minimum": min(values), "median": statistics.median(values),
                                          "maximum": max(values)} for key, values in sorted(durations.items())}
    report["complete"] = report["all_languages_in_all_splits"] and not cross_split
    output_columns = columns + [key for key in EXTRA_COLUMNS if key not in columns]
    write_csv(folder / "manifest.csv", output_columns, accepted)
    write_csv(folder / "audio_audit.csv", AUDIT_COLUMNS, audits)
    write_csv(folder / "excluded_clips.csv", AUDIT_COLUMNS, [row for row in audits if row["status"] == "rejected"])
    report["prepared_manifest_sha256"] = file_digest(folder / "manifest.csv")
    write_json(folder / "report.json", report)
    print(f"Prepared manifest: {report['prepared_manifest']}\nAudio audit: {folder/'report.json'}", flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data" / "manifest.csv")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "data" / "preprocessed")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Representative smoke subset, isolated from full-run cache.")
    args = parser.parse_args(argv)
    try:
        report = prepare_dataset(args.manifest, args.output_root, workers=args.workers, limit=args.limit)
    except (OSError, ValueError, RuntimeError, csv.Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped. Verified clip caches remain available for resuming.", file=sys.stderr)
        sys.exit(130)
