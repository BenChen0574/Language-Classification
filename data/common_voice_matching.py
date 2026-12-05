"""Match a saved Common Voice MP3 subset to release-bound TSV metadata.

Matching reads filenames and TSVs only; audio files are never opened or changed.
Large TSVs are streamed and only records for locally saved clips are retained.
"""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path, PurePosixPath
import tempfile

try:
    from data.download_common_voice import LANGUAGES
except ImportError:
    from download_common_voice import LANGUAGES


CLIP_TSV_FILES = (
    "validated.tsv", "invalidated.tsv", "other.tsv", "train.tsv", "dev.tsv", "test.tsv",
)
IDENTITY_FIELDS = {"client_id", "locale", "sentence_id", "sentence"}
OFFICIAL_SPLITS = {"train.tsv": "train", "dev.tsv": "dev", "test.tsv": "test"}


def _clip_basename(value: str, filename: str, line: int) -> str:
    value = value.strip()
    path = PurePosixPath(value)
    if (not value or "\\" in value or "\x00" in value or ":" in value
            or path.is_absolute() or ".." in path.parts or path.name in {"", "."}
            or path.suffix.lower() != ".mp3"):
        raise RuntimeError(f"Unsafe or invalid clip path in {filename}, row {line}.")
    return path.name


def _rows(path: Path, required: set[str]):
    if path.is_symlink():
        raise RuntimeError(f"Metadata file must not be a symlink: {path.name}")
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        headers = reader.fieldnames or []
        if (not required.issubset(headers) or len(set(headers)) != len(headers)
                or any(not field for field in headers)):
            raise RuntimeError(f"Invalid headers in {path.name}; required: {', '.join(sorted(required))}.")
        for row in reader:
            if None in row:
                raise RuntimeError(f"Too many fields in {path.name}, row {reader.line_num}.")
            yield reader.line_num, {key: value if value is not None else "" for key, value in row.items()}


def _atomic_csv(path: Path, headers: list[str], rows: list[dict]) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent,
                                         prefix=f".{path.name}.", delete=False) as output:
            temporary = Path(output.name)
            writer = csv.DictWriter(output, fieldnames=headers)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, value: dict) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", delete=False) as output:
            temporary = Path(output.name)
            json.dump(value, output, ensure_ascii=False, indent=2)
            output.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def match_clips(dataset: dict, locale: str, data_dir: Path, metadata_dir: Path) -> dict:
    """Write per-clip reports and return aggregate counts for existing MP3s.

    ``metadata_dir/provenance.json`` must identify the exact dataset, locale,
    and release. Metadata matching is by original MP3 basename, not inferred
    numeric sequences. Conflicting identity fields are reported, not resolved
    by arbitrarily selecting a row. Repetition between validated.tsv and one
    official split is expected; a clip in multiple official splits is flagged.
    ``training_ready`` reports metadata readiness only, not audio decoding or
    speech-quality validation.
    """
    data_dir, metadata_dir = Path(data_dir), Path(metadata_dir)
    if locale not in LANGUAGES or dataset.get("locale") != locale or not dataset.get("release"):
        raise RuntimeError("A supported locale and explicit dataset release are required for matching.")
    if metadata_dir.is_symlink():
        raise RuntimeError("The metadata directory must not be a symlink.")
    provenance_path = metadata_dir / "provenance.json"
    if provenance_path.is_symlink() or not provenance_path.is_file():
        raise RuntimeError("Metadata provenance.json is required before matching.")
    try:
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError("Cannot read metadata provenance.json.") from exc
    if not isinstance(provenance, dict) or any(
        provenance.get(key) != expected for key, expected in (
            ("dataset_id", dataset["id"]), ("locale", locale), ("release", dataset["release"])
        )
    ):
        raise RuntimeError("Metadata provenance does not match the selected dataset, locale, and release.")

    clips_dir = data_dir / LANGUAGES[locale] / "clips"
    clips = {path.name: path for path in sorted(clips_dir.glob("*"))
             if path.is_file() and path.suffix.lower() == ".mp3" and not path.name.startswith("._")}
    if not clips:
        raise RuntimeError(f"No existing MP3 clips found in {clips_dir}.")
    available = [name for name in CLIP_TSV_FILES if (metadata_dir / name).exists()]
    if not available:
        raise RuntimeError("No clip metadata TSVs found; download metadata before matching.")

    records: dict[str, dict] = {}
    metadata_fields: set[str] = set()
    row_counts = {}
    extra_rows = 0
    for name in available:
        count = 0
        for line, row in _rows(metadata_dir / name, {"path", "client_id"}):
            count += 1
            basename = _clip_basename(row["path"], name, line)
            if basename not in clips:
                extra_rows += 1
                continue
            record = records.setdefault(basename, {"values": {}, "files": set(), "conflicts": set()})
            record["files"].add(name)
            metadata_fields.update(row)
            for field, raw_value in row.items():
                value = raw_value.strip() if field in IDENTITY_FIELDS or field == "path" else raw_value
                values = record["values"].setdefault(field, set())
                if value:
                    values.add(value)
                if field in IDENTITY_FIELDS and len(values) > 1:
                    record["conflicts"].add(field)
            row_locale = row.get("locale", "").strip()
            if row_locale and row_locale != locale:
                record["conflicts"].add("locale")
        row_counts[name] = count

    durations: dict[str, set[float]] = {}
    duration_path = metadata_dir / "clip_durations.tsv"
    extra_duration_rows = 0
    if duration_path.exists():
        count = 0
        for line, row in _rows(duration_path, {"clip", "duration[ms]"}):
            count += 1
            basename = _clip_basename(row["clip"], duration_path.name, line)
            if basename not in clips:
                extra_duration_rows += 1
                continue
            try:
                seconds = float(row["duration[ms]"]) / 1000
            except ValueError:
                raise RuntimeError(f"Invalid duration in clip_durations.tsv, row {line}.") from None
            if not math.isfinite(seconds) or seconds <= 0:
                raise RuntimeError(f"Invalid duration in clip_durations.tsv, row {line}.")
            durations.setdefault(basename, set()).add(seconds)
        row_counts[duration_path.name] = count

    report = {
        "dataset_id": dataset["id"], "dataset_name": dataset.get("name", ""),
        "locale": locale, "release": dataset["release"], "existing_clips": len(clips),
        "audio_download_state_verified": provenance.get("audio_download_state_verified") is True,
        "training_ready_definition": "Validated, conflict-free clip metadata with a speaker ID; audio quality is not checked.",
        "metadata_matches": len(records), "matched_with_speaker": 0,
        "validated_clips": 0, "invalidated_clips": 0, "unvalidated_clips": 0,
        "missing_metadata": 0, "missing_speaker_ids": 0, "conflicting_clips": 0,
        "missing_durations": 0, "extra_metadata_rows": extra_rows,
        "extra_duration_rows": extra_duration_rows, "metadata_rows_by_file": row_counts,
        "training_ready_clips": 0,
    }
    rows = []
    for basename, clip in clips.items():
        record = records.get(basename)
        files = record["files"] if record else set()
        values = record["values"] if record else {}
        conflicts = set(record["conflicts"]) if record else set()
        categories = set()
        if "validated.tsv" in files or set(OFFICIAL_SPLITS) & files:
            categories.add("validated")
        if "invalidated.tsv" in files:
            categories.add("invalidated")
        if "other.tsv" in files:
            categories.add("unvalidated")
        if len(categories) > 1:
            conflicts.add("validation_status")
        if len(set(OFFICIAL_SPLITS) & files) > 1:
            conflicts.add("official_splits")
        clip_durations = durations.get(basename, set())
        if len(clip_durations) > 1:
            conflicts.add("duration_s")
        if not clip_durations:
            report["missing_durations"] += 1
        speaker_values = values.get("client_id", set())
        speaker_id = next(iter(speaker_values)) if len(speaker_values) == 1 else ""
        validation_status = next(iter(categories)) if len(categories) == 1 else "conflicting"
        if record and validation_status != "conflicting":
            report[f"{validation_status}_clips"] += 1
        issues = []
        if record is None:
            status = "missing_metadata"
            validation_status = "unknown"
            report["missing_metadata"] += 1
            issues.append(status)
        elif conflicts:
            status = "conflicting_metadata"
            report["conflicting_clips"] += 1
            issues.append(status)
        elif not speaker_id:
            status = "missing_speaker_id"
            issues.append(status)
        else:
            status = f"matched_{validation_status}"
            report["matched_with_speaker"] += 1
        if record is not None and not speaker_values:
            report["missing_speaker_ids"] += 1
            if "missing_speaker_id" not in issues:
                issues.append("missing_speaker_id")
        ready = bool(record and speaker_id and not conflicts and validation_status == "validated")
        report["training_ready_clips"] += int(ready)
        row = {
            "clip_file": basename, "path": str(clip), "lang": "zh" if locale == "zh-CN" else locale,
            "speaker_id": speaker_id, "source": "cv", "dataset_id": dataset["id"],
            "release": dataset["release"], "locale": locale, "status": status,
            "validation_status": validation_status, "training_ready": ready,
            "metadata_files": ";".join(sorted(files)),
            "official_splits": ";".join(OFFICIAL_SPLITS[name] for name in OFFICIAL_SPLITS if name in files),
            "duration_s": next(iter(clip_durations)) if len(clip_durations) == 1 else "",
            "conflict_fields": ";".join(sorted(conflicts)), "issues": ";".join(issues),
        }
        for field in sorted(metadata_fields):
            field_values = sorted(values.get(field, set()))
            row[f"metadata_{field}"] = (field_values[0] if len(field_values) == 1 else
                                          json.dumps(field_values, ensure_ascii=False) if field_values else "")
        rows.append(row)

    report["all_clips_matched"] = report["missing_metadata"] == 0 and report["conflicting_clips"] == 0
    report["all_clips_have_speakers"] = all(row["speaker_id"] for row in rows)
    report["all_clips_ready"] = report["training_ready_clips"] == len(clips)
    report["outputs"] = {name: str(metadata_dir / name) for name in (
        "matched_clips.csv", "unmatched_clips.csv", "summary.json"
    )}
    headers = list(rows[0])
    _atomic_csv(metadata_dir / "matched_clips.csv", headers, rows)
    _atomic_csv(metadata_dir / "unmatched_clips.csv", headers, [row for row in rows if row["issues"]])
    _atomic_json(metadata_dir / "summary.json", report)
    return report
