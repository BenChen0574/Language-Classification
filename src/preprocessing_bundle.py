"""Publish and load one complete, provenance-bound preprocessing bundle.

Default loading validates small metadata/manifests, array shapes and ID order,
and frame archive keys. Explicit full verification additionally hashes every
feature file and checks all numeric arrays without loading them all at once.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re
import tempfile

import numpy as np

from src.dataset_splits import validate_splits


SCHEMA_VERSION = 1
LEGACY_FILES = (
    "pooled_features.npy", "mfcc_ids.npy", "frame_features.npz",
    "xlsr_features.npy", "xlsr_ids.npy",
)
MFCC_FILES = {
    "pooled_features": "pooled_features.npy", "mfcc_ids": "mfcc_ids.npy",
    "frame_features": "frame_features.npz",
}
COMMON_COLUMNS = {"clip_id", "lang", "speaker_id", "split_group", "split", "audio_sha256"}
PREPARED_COLUMNS = COMMON_COLUMNS | {
    "preprocessing_id", "prepared_audio_sha256", "sample_rate", "prepared_samples", "audio_decode_checked",
}


def _root(project_root) -> Path:
    return Path(project_root).expanduser().resolve() if project_root is not None else Path(__file__).resolve().parent.parent


def _path(value, base: Path) -> Path:
    if not isinstance(value, (str, Path)) or not str(value):
        raise ValueError("Bundle paths must be nonempty strings.")
    value = Path(value).expanduser()
    return value.resolve() if value.is_absolute() else (base / value).resolve()


def _json(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Required bundle metadata is missing or a symlink: {path.name}.")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object in {path.name}.")
    return value


def _sha256(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Required bundle file is missing or a symlink: {path.name}.")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash(value) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Bundle provenance requires valid SHA-256 values.")
    return value


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8",
                                         prefix=f".{path.name}.", delete=False) as output:
            temporary = Path(output.name)
            json.dump(value, output, ensure_ascii=False, indent=2, sort_keys=True)
            output.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _csv(path: Path, required: set[str]) -> list[dict]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Required manifest is missing or a symlink: {path.name}.")
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        headers = reader.fieldnames or []
        if not required <= set(headers) or len(headers) != len(set(headers)):
            raise ValueError(f"Invalid bundle manifest columns: {path.name}.")
        rows = []
        for row in reader:
            if None in row or any(row.get(key) in (None, "") for key in required):
                raise ValueError(f"Invalid bundle manifest row in {path.name}.")
            rows.append({key: row[key] for key in required})
    if not rows:
        raise ValueError("A preprocessing bundle cannot have an empty manifest.")
    return rows


def _validate_preparation(report: dict) -> None:
    if report.get("complete") is not True or report.get("scope") != "full":
        raise ValueError("Only a complete full preparation can be published; smoke runs remain separate.")
    for key in ("all_languages_in_all_splits", "split_assignments_preserved", "audio_decode_checked"):
        if report.get(key) is not True:
            raise ValueError(f"Preparation has not established {key}.")
    for key in ("prepared_cross_split_duplicate_groups", "prepared_cross_split_duplicate_clips"):
        if report.get(key) != 0:
            raise ValueError("Preparation must establish zero cross-split prepared waveform duplicates.")
    if report.get("personal_recordings_included") is not False:
        raise ValueError("Personal recordings must remain outside the Common Voice preprocessing bundle.")
    counts = [report.get(key) for key in ("input_clips", "accepted_clips", "rejected_clips")]
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in counts):
        raise ValueError("Preparation clip counts are missing or invalid.")
    if counts[1] == 0 or counts[0] != counts[1] + counts[2]:
        raise ValueError("Preparation accepted/rejected counts do not cover its inputs.")
    reasons = report.get("rejection_reasons")
    if (not isinstance(reasons, dict)
            or any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in reasons.values())
            or sum(reasons.values()) != counts[2]):
        raise ValueError("Preparation rejection reasons do not match its excluded clip count.")
    if not isinstance(report.get("preprocessing_id"), str) or not report["preprocessing_id"]:
        raise ValueError("Preparation ID is missing.")
    if report.get("config", {}).get("sample_rate") != 16000:
        raise ValueError("The prepared bundle must use 16 kHz waveforms.")
    summary = report.get("split_report", {})
    if (summary.get("all_languages_in_all_splits") is not True
            or any(summary.get("speaker_overlap", {"unknown": 1}).values())
            or any(summary.get("group_overlap", {"unknown": 1}).values())):
        raise ValueError("Preparation split report is incomplete or has overlapping speakers/groups.")


def _validate_manifests(report: dict, root: Path, feature_dir: Path):
    source_path = _path(report.get("source_manifest"), root)
    prepared_path = _path(report.get("prepared_manifest"), root)
    feature_path = feature_dir / "manifest.csv"
    source_hash = _hash(report.get("source_manifest_sha256"))
    prepared_hash = _hash(report.get("prepared_manifest_sha256"))
    if _sha256(source_path) != source_hash:
        raise ValueError("Frozen source manifest changed after audio preparation.")
    if _sha256(prepared_path) != prepared_hash:
        raise ValueError("Prepared manifest changed after audio preparation.")
    if _sha256(feature_path) != prepared_hash:
        raise ValueError("Feature manifest does not match the complete prepared manifest.")
    original = _csv(source_path, COMMON_COLUMNS)
    prepared = _csv(prepared_path, PREPARED_COLUMNS)
    validate_splits(original, group_col="split_group")
    validate_splits(prepared, group_col="split_group")
    if len(original) != report["input_clips"] or len(prepared) != report["accepted_clips"]:
        raise ValueError("Manifest sizes do not match the full preparation report.")
    if {row["lang"] for row in original} != {row["lang"] for row in prepared}:
        raise ValueError("Audio preparation lost an entire language.")
    by_id = {row["clip_id"]: row for row in original}
    waveform_splits = {}
    for row in prepared:
        source = by_id.get(row["clip_id"])
        if source is None or any(row[key] != source[key] for key in COMMON_COLUMNS):
            raise ValueError("Prepared clips changed frozen source identities or split assignments.")
        if row["preprocessing_id"] != report["preprocessing_id"] or row["audio_decode_checked"] != "True":
            raise ValueError("Prepared rows have inconsistent profile or decode validation.")
        if int(row["sample_rate"]) != 16000 or int(row["prepared_samples"]) < 400:
            raise ValueError("Prepared waveform rate/length is invalid.")
        waveform_hash = _hash(row["prepared_audio_sha256"])
        previous = waveform_splits.setdefault(waveform_hash, row["split"])
        if previous != row["split"]:
            raise ValueError("Identical prepared waveforms cross frozen splits.")
    return source_path, prepared_path, feature_path, prepared


def _feature_metadata(feature_dir: Path, prepared_hash: str, profile: str, ids: list[str]):
    mfcc_path, xlsr_path = feature_dir / "mfcc_metadata.json", feature_dir / "xlsr_metadata.json"
    mfcc, xlsr = _json(mfcc_path), _json(xlsr_path)
    if mfcc.get("complete") is not True or xlsr.get("status") != "complete":
        raise ValueError("Both MFCC and XLS-R feature extraction must be complete.")
    mfcc_identity, xlsr_identity = mfcc.get("feature_identity", {}), xlsr.get("identity", {})
    if (mfcc_identity.get("manifest_sha256") != prepared_hash
            or mfcc_identity.get("preprocessing_id") != profile
            or xlsr_identity.get("manifest_sha256") != prepared_hash
            or xlsr_identity.get("preprocessing_ids") != [profile]):
        raise ValueError("Feature metadata belongs to another manifest or preprocessing profile.")
    if xlsr_identity.get("clip_ids") != ids:
        raise ValueError("XLS-R metadata does not cover the complete ordered prepared manifest.")
    revision = xlsr_identity.get("revision", "")
    if (xlsr_identity.get("model") != "facebook/wav2vec2-xls-r-300m"
            or not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision)):
        raise ValueError("A pinned XLS-R 300m model revision is required.")
    artifacts = {}
    for logical, filename in MFCC_FILES.items():
        record = mfcc.get("artifacts", {}).get(logical, {})
        path = feature_dir / filename
        if _path(record.get("path"), feature_dir) != path:
            raise ValueError("MFCC artifact paths do not belong to the selected feature directory.")
        if record.get("size_bytes") != path.stat().st_size:
            raise ValueError(f"MFCC artifact size changed: {filename}.")
        artifacts[filename] = {"path": str(path), "sha256": _hash(record.get("sha256")),
                               "size_bytes": path.stat().st_size}
    for filename in ("xlsr_features.npy", "xlsr_ids.npy"):
        record = xlsr.get("outputs", {}).get(filename, {})
        path = feature_dir / filename
        artifacts[filename] = {"path": str(path), "sha256": _hash(record.get("sha256")),
                               "size_bytes": path.stat().st_size}
    return artifacts, revision, {"mfcc_metadata.json": _sha256(mfcc_path), "xlsr_metadata.json": _sha256(xlsr_path)}


def _validate_features(artifacts: dict, ids: list[str], verify_hashes: bool) -> None:
    if set(artifacts) != set(LEGACY_FILES):
        raise ValueError("A complete bundle requires all five legacy feature artifacts.")
    for name, record in artifacts.items():
        path = Path(record["path"])
        if path.is_symlink() or not path.is_file() or path.stat().st_size != record["size_bytes"]:
            raise ValueError(f"Feature artifact is missing or changed: {name}.")
        if verify_hashes and _sha256(path) != record["sha256"]:
            raise ValueError(f"Feature artifact SHA-256 differs: {name}.")
    pooled = np.load(artifacts["pooled_features.npy"]["path"], mmap_mode="r", allow_pickle=False)
    xlsr = np.load(artifacts["xlsr_features.npy"]["path"], mmap_mode="r", allow_pickle=False)
    mfcc_ids = np.load(artifacts["mfcc_ids.npy"]["path"], allow_pickle=False)
    xlsr_ids = np.load(artifacts["xlsr_ids.npy"]["path"], allow_pickle=False)
    if pooled.shape != (len(ids), 160) or pooled.dtype != np.float32:
        raise ValueError("Pooled MFCC shape/dtype is inconsistent with the prepared manifest.")
    if xlsr.shape != (len(ids), 25, 1024) or xlsr.dtype != np.float16:
        raise ValueError("XLS-R shape/dtype is inconsistent with the prepared manifest.")
    if not np.array_equal(mfcc_ids, np.array(ids)) or not np.array_equal(xlsr_ids, np.array(ids)):
        raise ValueError("Feature ID arrays do not match the ordered prepared manifest.")
    with np.load(artifacts["frame_features.npz"]["path"], allow_pickle=False) as frames:
        if len(frames.files) != len(ids) or set(frames.files) != set(ids):
            raise ValueError("MFCC frame archive keys do not cover the prepared manifest.")
        if verify_hashes:
            for clip_id in ids:
                values = frames[clip_id]
                if (values.ndim != 2 or not len(values) or values.shape[1] != 40
                        or values.dtype != np.float16 or not np.isfinite(values).all()):
                    raise ValueError(f"Invalid MFCC frame sequence: {clip_id}.")
    if verify_hashes:
        for start in range(0, len(ids), 256):
            if not np.isfinite(pooled[start:start + 256]).all() or not np.isfinite(xlsr[start:start + 256]).all():
                raise ValueError("Feature artifacts contain nonfinite values.")


def _class_mapping(ids_manifest: list[dict], manifest_hash: str, profile: str) -> dict:
    languages = sorted({row["lang"] for row in ids_manifest})
    return {"languages": languages, "lang_to_index": {language: index for index, language in enumerate(languages)},
            "index_to_lang": languages, "manifest_sha256": manifest_hash, "preprocessing_id": profile}


def publish_bundle(preparation_report: dict, feature_dir: Path, project_root: Path | None = None) -> dict:
    """Fully verify artifacts once, then atomically publish the current pointer."""
    root, feature_dir = _root(project_root), Path(feature_dir).expanduser().resolve()
    _validate_preparation(preparation_report)
    source, prepared, feature_manifest, rows = _validate_manifests(preparation_report, root, feature_dir)
    profile, manifest_hash = preparation_report["preprocessing_id"], preparation_report["prepared_manifest_sha256"]
    artifacts, revision, metadata_hashes = _feature_metadata(feature_dir, manifest_hash, profile, [row["clip_id"] for row in rows])
    _validate_features(artifacts, [row["clip_id"] for row in rows], verify_hashes=True)
    mapping_path = feature_dir / "class_mapping.json"
    _write_json(mapping_path, _class_mapping(rows, manifest_hash, profile))
    report = {
        **preparation_report, "status": "complete", "schema_version": SCHEMA_VERSION,
        "total_input_clips": preparation_report["input_clips"],
        "total_accepted_clips": preparation_report["accepted_clips"],
        "total_excluded_clips": preparation_report["rejected_clips"],
        "exclusion_counts": preparation_report.get("rejection_reasons", {}),
        "feature_directory": str(feature_dir), "feature_manifest": str(feature_manifest),
        "xlsr_revision": revision, "class_mapping": str(mapping_path),
        "quality": {key: preparation_report.get(key) for key in (
            "quality_definition", "warning_counts", "prepared_duplicate_groups",
            "prepared_cross_split_duplicate_groups", "prepared_cross_split_duplicate_clips",
        )},
    }
    summary_path = feature_dir / "preprocessing_report.json"
    _write_json(summary_path, report)
    bundle = {
        "status": "complete", "schema_version": SCHEMA_VERSION, "source_manifest": str(source),
        "source_manifest_sha256": preparation_report["source_manifest_sha256"],
        "prepared_manifest": str(prepared), "feature_manifest": str(feature_manifest),
        "feature_directory": str(feature_dir), "preprocessing_id": profile,
        "prepared_manifest_sha256": manifest_hash, "xlsr_revision": revision,
        "preprocessing_report": str(summary_path), "preprocessing_report_sha256": _sha256(summary_path),
        "class_mapping": str(mapping_path), "class_mapping_sha256": _sha256(mapping_path),
        "metadata_sha256": metadata_hashes, "artifacts": artifacts,
        "artifact_hashes": {name: record["sha256"] for name, record in artifacts.items()},
    }
    _write_json(root / "data" / "preprocessing_current.json", bundle)
    return bundle


def load_bundle(project_root: Path | None = None, verify_hashes: bool = False) -> dict:
    """Load only a complete bundle whose manifests, metadata, and features agree."""
    root = _root(project_root)
    pointer = root / "data" / "preprocessing_current.json"
    if not pointer.is_file():
        raise ValueError("No completed preprocessing bundle. Run data/preprocess_dataset.py first.")
    bundle = _json(pointer)
    if bundle.get("status") != "complete" or bundle.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("The current preprocessing bundle is incomplete or uses an unsupported schema.")
    feature_dir = _path(bundle.get("feature_directory"), root)
    summary_path = _path(bundle.get("preprocessing_report"), root)
    if summary_path != feature_dir / "preprocessing_report.json" or _sha256(summary_path) != bundle.get("preprocessing_report_sha256"):
        raise ValueError("Published preprocessing report changed or belongs to another feature directory.")
    report = _json(summary_path)
    _validate_preparation(report)
    source, prepared, feature_manifest, rows = _validate_manifests(report, root, feature_dir)
    for key, expected in (("source_manifest", str(source)), ("prepared_manifest", str(prepared)),
                          ("feature_manifest", str(feature_manifest)), ("preprocessing_id", report["preprocessing_id"]),
                          ("source_manifest_sha256", report["source_manifest_sha256"]),
                          ("prepared_manifest_sha256", report["prepared_manifest_sha256"])):
        if bundle.get(key) != expected:
            raise ValueError(f"Current bundle pointer has inconsistent {key}.")
    artifacts, revision, metadata_hashes = _feature_metadata(
        feature_dir, report["prepared_manifest_sha256"], report["preprocessing_id"], [row["clip_id"] for row in rows]
    )
    if revision != bundle.get("xlsr_revision") or metadata_hashes != bundle.get("metadata_sha256"):
        raise ValueError("Published feature metadata or pinned revision changed.")
    if artifacts != bundle.get("artifacts") or bundle.get("artifact_hashes") != {
        name: record["sha256"] for name, record in artifacts.items()
    }:
        raise ValueError("Published artifact provenance changed.")
    mapping_path = _path(bundle.get("class_mapping"), root)
    if mapping_path != feature_dir / "class_mapping.json" or _sha256(mapping_path) != bundle.get("class_mapping_sha256"):
        raise ValueError("Published class mapping changed.")
    if _json(mapping_path) != _class_mapping(rows, report["prepared_manifest_sha256"], report["preprocessing_id"]):
        raise ValueError("Published class mapping does not match the prepared labels.")
    _validate_features(artifacts, [row["clip_id"] for row in rows], verify_hashes=verify_hashes)
    return bundle
