#!/usr/bin/env python3
"""Build a validated Common Voice manifest with fixed global speaker splits.

Consumes the release-bound matched_clips.csv reports, checks the current file
inventory, hashes eligible MP3s for exact duplicates, and writes an audited
80/10/10 manifest. Standard library only; audio decoding follows this stage.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.download_common_voice import LANGUAGES
from data.download_common_voice_metadata import file_digest, load_datasets, read_json
from src.dataset_splits import assign_splits, split_report


MANIFEST_COLUMNS = [
    "clip_id", "path", "lang", "speaker_id", "source", "accent_set", "split",
    "duration", "window_s", "split_group", "recording_id", "locale", "dataset_id",
    "release", "clip_file", "sentence_id", "accents", "metadata_status",
    "official_splits", "audio_sha256", "audio_bytes", "audio_decode_checked",
]
EXCLUDED_COLUMNS = ["clip_id", "clip_file", "lang", "speaker_id", "locale", "dataset_id", "reason"]
REQUIRED_MATCH_COLUMNS = {
    "clip_file", "lang", "speaker_id", "dataset_id", "release", "locale", "status",
    "validation_status", "training_ready", "duration_s", "conflict_fields", "issues",
}


def write_csv(path: Path, columns: list[str], rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", newline="",
                                         prefix=f".{path.name}.", delete=False) as output:
            temporary = Path(output.name)
            writer = csv.DictWriter(output, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8",
                                         prefix=f".{path.name}.", delete=False) as output:
            temporary = Path(output.name)
            json.dump(value, output, indent=2, ensure_ascii=False)
            output.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def stable_id(dataset_id: str, filename: str) -> str:
    return "cv_" + hashlib.sha256(f"{dataset_id}/{filename}".encode()).hexdigest()[:24]


class SpeakerGroups:
    """Unite real speaker IDs linked by identical audio, across all languages."""

    def __init__(self, speakers):
        self.parent = {speaker: speaker for speaker in speakers}

    def find(self, speaker):
        while self.parent[speaker] != speaker:
            self.parent[speaker] = self.parent[self.parent[speaker]]
            speaker = self.parent[speaker]
        return speaker

    def union(self, a, b):
        a, b = sorted((self.find(a), self.find(b)))
        self.parent[b] = a

    def identifiers(self):
        components = defaultdict(list)
        for speaker in sorted(self.parent):
            components[self.find(speaker)].append(speaker)
        return {speaker: "group_" + hashlib.sha256("\0".join(members).encode()).hexdigest()[:24]
                for members in components.values() for speaker in members}


def load_candidates(datasets: dict, data_dir: Path, min_seconds: float):
    candidates, excluded, source_reports = [], [], []
    for locale, dataset in datasets.items():
        folder = data_dir / "metadata" / locale / dataset["id"]
        provenance = read_json(folder / "provenance.json")
        for key, expected in (("dataset_id", dataset["id"]), ("locale", locale), ("release", dataset["release"])):
            if provenance.get(key) != expected:
                raise ValueError(f"[{locale}] Metadata provenance differs from the pinned dataset.")
        original_state = data_dir / ".common_voice" / f"{locale}.json"
        audio_verified = False
        if original_state.exists():
            if read_json(original_state).get("dataset_id") != dataset["id"]:
                raise ValueError(f"[{locale}] Original audio download state names another dataset.")
            audio_verified = True
        clips_dir = data_dir / LANGUAGES[locale] / "clips"
        inventory = {p.name for p in clips_dir.glob("*")
                     if p.is_file() and p.suffix.lower() == ".mp3" and not p.name.startswith("._")}
        if not inventory:
            raise ValueError(f"[{locale}] No existing MP3s in {clips_dir}.")
        match_path = folder / "matched_clips.csv"
        if match_path.is_symlink():
            raise ValueError("Matching reports must not be symlinks.")
        seen = set()
        language = "zh" if locale == "zh-CN" else locale
        with match_path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            headers = reader.fieldnames or []
            if not REQUIRED_MATCH_COLUMNS <= set(headers) or len(headers) != len(set(headers)):
                raise ValueError(f"[{locale}] Invalid matching report headers; rerun --match-only.")
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"[{locale}] Malformed matching report row {reader.line_num}.")
                name = row["clip_file"]
                if (not name or Path(name).name != name or "\\" in name or ":" in name
                        or name.startswith("._") or Path(name).suffix.lower() != ".mp3"):
                    raise ValueError(f"[{locale}] Invalid clip filename in matching report.")
                if name in seen:
                    raise ValueError(f"[{locale}] Duplicate clip filename in matching report.")
                seen.add(name)
                for key, expected in (("dataset_id", dataset["id"]), ("release", dataset["release"]),
                                      ("locale", locale), ("lang", language)):
                    if row[key] != expected:
                        raise ValueError(f"[{locale}] Matching row has inconsistent {key}.")
                if row["training_ready"] not in ("True", "False"):
                    raise ValueError(f"[{locale}] training_ready must be True or False, not a truthy string.")
                identity = {"clip_id": stable_id(dataset["id"], name), "clip_file": name,
                            "lang": language, "speaker_id": row["speaker_id"].strip(),
                            "locale": locale, "dataset_id": dataset["id"]}
                if row["training_ready"] == "False":
                    reason = ("conflicting_metadata" if row["conflict_fields"] else
                              "missing_metadata" if row["status"] == "missing_metadata" else
                              "missing_speaker_id" if not identity["speaker_id"] else
                              "metadata_" + row["validation_status"])
                    excluded.append({**identity, "reason": reason})
                    continue
                if (row["validation_status"] != "validated" or row["status"] != "matched_validated"
                        or not identity["speaker_id"] or row["conflict_fields"] or row["issues"]):
                    raise ValueError(f"[{locale}] Inconsistent training_ready claim; rerun metadata matching.")
                if row.get("metadata_client_id", identity["speaker_id"]).strip() != identity["speaker_id"]:
                    raise ValueError(f"[{locale}] Speaker identity differs from original metadata.")
                if row.get("metadata_locale", locale).strip() not in ("", locale):
                    raise ValueError(f"[{locale}] Language differs from original metadata.")
                try:
                    duration = float(row["duration_s"])
                except ValueError:
                    duration = float("nan")
                if not math.isfinite(duration) or duration <= 0:
                    excluded.append({**identity, "reason": "duration_missing_or_invalid"})
                    continue
                if duration < min_seconds:
                    excluded.append({**identity, "reason": "duration_below_minimum"})
                    continue
                absolute_path = clips_dir / name
                candidates.append({
                    **identity, "path": os.path.relpath(absolute_path, PROJECT_ROOT / "notebooks"),
                    "source": "cv", "accent_set": "", "split": "", "duration": duration,
                    "window_s": "", "split_group": "", "recording_id": f"{dataset['id']}/{name}",
                    "release": dataset["release"], "sentence_id": row.get("metadata_sentence_id", ""),
                    "accents": row.get("metadata_accents", row.get("metadata_accent", "")),
                    "metadata_status": row["status"], "official_splits": row.get("official_splits", ""),
                    "audio_sha256": "", "audio_bytes": 0, "audio_decode_checked": False,
                    "_absolute_path": absolute_path,
                })
        if seen != inventory:
            raise ValueError(f"[{locale}] Stale matching inventory: {len(inventory-seen)} new and "
                             f"{len(seen-inventory)} missing files. Rerun metadata --match-only.")
        source_reports.append({"locale": locale, "dataset_id": dataset["id"], "release": dataset["release"],
                               "input_clips": len(seen), "matched_csv_sha256": file_digest(match_path),
                               "audio_download_state_verified": audio_verified})
        print(f"[{locale}] Checked metadata for {len(seen):,} existing clips.", flush=True)
    ids = [row["clip_id"] for row in candidates]
    if len(ids) != len(set(ids)):
        raise ValueError("Stable clip IDs are not unique.")
    return candidates, excluded, source_reports


def audit_files(rows: list[dict], excluded: list[dict], hash_audio: bool) -> list[dict]:
    checked = []
    for index, row in enumerate(sorted(rows, key=lambda item: item["clip_id"]), 1):
        path = row["_absolute_path"]
        reason = ""
        try:
            if path.is_symlink():
                reason = "audio_symlink"
            else:
                before = path.stat()
                if before.st_size <= 0:
                    reason = "audio_empty"
                else:
                    row["audio_bytes"] = before.st_size
                    if hash_audio:
                        row["audio_sha256"] = file_digest(path)
                        after = path.stat()
                        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                            raise ValueError("Audio changed during hashing; stop downloads and rerun preparation.")
        except OSError:
            reason = "audio_unreadable"
        if reason:
            excluded.append({**row, "reason": reason})
        else:
            checked.append(row)
        if index % 5000 == 0 or index == len(rows):
            print(f"    Audited {index:,}/{len(rows):,} eligible files" +
                  (" (SHA-256)." if hash_audio else " (size only)."), flush=True)
    return checked


def deduplicate(rows: list[dict], excluded: list[dict], hash_audio: bool) -> list[dict]:
    groups = SpeakerGroups(row["speaker_id"] for row in rows)
    hashes = defaultdict(list)
    if hash_audio:
        for row in rows:
            hashes[row["audio_sha256"]].append(row)
    kept = [] if hash_audio else list(rows)
    for members in hashes.values():
        members.sort(key=lambda row: row["clip_id"])
        for row in members[1:]:
            groups.union(members[0]["speaker_id"], row["speaker_id"])
        if len({row["lang"] for row in members}) > 1:
            excluded.extend({**row, "reason": "conflicting_language_duplicate"} for row in members)
        else:
            kept.append(members[0])
            excluded.extend({**row, "reason": "duplicate_audio"} for row in members[1:])
    identifiers = groups.identifiers()
    for row in kept:
        row["split_group"] = identifiers[row["speaker_id"]]
    return sorted(kept, key=lambda row: row["clip_id"])


def build_manifest(dataset_manifest: Path, data_dir: Path, output_path: Path | None = None,
                   seed: int = 0, ratios=(0.8, 0.1, 0.1), min_seconds: float = 1.0,
                   hash_audio: bool = True, overwrite: bool = False) -> dict:
    """Prepare and freeze a manifest; changed inputs/config require explicit overwrite.

    Durations are original metadata durations. This stage checks file bytes and
    exact duplicates, not decoded audio quality, silence, or acoustic duplicates.
    Manifest paths are relative to the notebooks directory, matching extraction.
    """
    if not math.isfinite(min_seconds) or min_seconds < 0:
        raise ValueError("min_seconds must be finite and nonnegative.")
    data_dir = Path(data_dir).expanduser().resolve()
    dataset_manifest = Path(dataset_manifest).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve() if output_path else data_dir / "manifest.csv"
    preparation = data_dir / "preparation"
    datasets = load_datasets(dataset_manifest, None)
    rows, excluded, sources = load_candidates(datasets, data_dir, min_seconds)
    rows = deduplicate(audit_files(rows, excluded, hash_audio), excluded, hash_audio)
    assignment = assign_splits(rows, ratios=ratios, seed=seed, group_col="split_group")
    for row in rows:
        row["split"] = assignment[row["split_group"]]
    summary = split_report(rows, group_col="split_group")
    config = {"seed": seed, "ratios": list(ratios), "minimum_metadata_seconds": min_seconds,
              "hash_audio": hash_audio, "split_algorithm": "global-speaker-groups-v1"}
    canonical_rows = [{key: row[key] for key in MANIFEST_COLUMNS if key != "path"} for row in rows]
    identity_sources = [{key: source[key] for key in ("locale", "dataset_id", "release")} for source in sources]
    identity = {"config": config, "sources": sorted(identity_sources, key=lambda item: item["locale"]), "rows": canonical_rows,
                "exclusions": sorted(({key: row.get(key, "") for key in EXCLUDED_COLUMNS} for row in excluded),
                                     key=lambda row: (row["clip_id"], row["reason"]))}
    manifest_id = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    report_path = preparation / "report.json"
    if output_path.exists() and not overwrite:
        old_report = read_json(report_path) if report_path.exists() else {}
        if old_report.get("manifest_id") != manifest_id:
            raise ValueError("An existing manifest has different inputs/configuration. Existing splits were kept. "
                             "Use --overwrite only when intentionally creating a new frozen dataset version.")
        if old_report.get("manifest_sha256") != file_digest(output_path):
            raise ValueError("The existing manifest was modified; restore it or intentionally use --overwrite.")
    speakers = defaultdict(set)
    first_speaker_row = {}
    for row in rows:
        speakers[row["speaker_id"]].add(row["lang"])
        first_speaker_row.setdefault(row["speaker_id"], row)
    report = {
        "manifest_id": manifest_id, "config": config,
        "total_input_clips": sum(source["input_clips"] for source in sources),
        "total_selected_clips": len(rows), "total_excluded_clips": len(excluded),
        "exclusion_counts": dict(sorted(Counter(row["reason"] for row in excluded).items())),
        "sources": sources, "split_report": summary,
        "cross_language_speakers": sum(len(langs) > 1 for langs in speakers.values()),
        "audio_decode_checked": False, "exact_duplicate_check": hash_audio,
        "duration_source": "original release clip_durations.tsv; not post-trim duration",
        "personal_recordings_included": False,
        "limitations": ["Audio decoding, silence, clipping and post-trim durations still need checking.",
                        "SHA-256 detects identical file bytes, not re-encoded or acoustically similar recordings."],
    }
    duration_groups = defaultdict(list)
    for row in rows:
        duration_groups[(row["lang"], row["split"])].append(row["duration"])
    report["duration_report"] = {}
    for (lang, split), values in sorted(duration_groups.items()):
        values.sort()
        report["duration_report"].setdefault(lang, {})[split] = {
            "hours": sum(values) / 3600, "minimum_seconds": values[0],
            "median_seconds": statistics.median(values),
            "p90_seconds": values[min(int(len(values) * 0.9), len(values) - 1)],
            "maximum_seconds": values[-1], "over_10_seconds": sum(value > 10 for value in values),
        }
    excluded = sorted(excluded, key=lambda row: (row["clip_id"], row["reason"]))
    speaker_rows = [{"speaker_id": speaker, "split_group": first_speaker_row[speaker]["split_group"],
                     "split": first_speaker_row[speaker]["split"],
                     "languages": ";".join(sorted(languages))}
                    for speaker, languages in sorted(speakers.items())]
    version_dir = preparation / "versions" / manifest_id
    report["artifacts"] = {"manifest": str(output_path), "report": str(report_path),
                           "excluded_clips": str(preparation / "excluded_clips.csv"),
                           "speaker_splits": str(preparation / "speaker_splits.csv"),
                           "version_directory": str(version_dir)}
    # Save a versioned snapshot before publishing the current manifest/report.
    for manifest_file, excluded_file, speaker_file in (
        (version_dir / "manifest.csv", version_dir / "excluded_clips.csv", version_dir / "speaker_splits.csv"),
        (output_path, preparation / "excluded_clips.csv", preparation / "speaker_splits.csv"),
    ):
        write_csv(manifest_file, MANIFEST_COLUMNS, rows)
        write_csv(excluded_file, EXCLUDED_COLUMNS, excluded)
        write_csv(speaker_file, ["speaker_id", "split_group", "split", "languages"], speaker_rows)
    report["manifest_sha256"] = file_digest(output_path)
    write_json(version_dir / "report.json", report)
    write_json(report_path, report)
    print(f"Selected {len(rows):,}/{report['total_input_clips']:,} clips; excluded {len(excluded):,}.\n"
          f"Manifest: {output_path}\nAudit report: {report_path}", flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-manifest", type=Path, default=PROJECT_ROOT / "data" / "common_voice_27.json")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output", type=Path, help="Default: <data-dir>/manifest.csv")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ratios", nargs=3, type=float, default=(0.8, 0.1, 0.1), metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--min-seconds", type=float, default=1.0, help="Minimum ORIGINAL metadata duration (default: 1).")
    parser.add_argument("--overwrite", action="store_true", help="Explicitly replace a manifest with changed inputs/config.")
    args = parser.parse_args(argv)
    try:
        build_manifest(args.dataset_manifest, args.data_dir, args.output, seed=args.seed,
                       ratios=args.ratios, min_seconds=args.min_seconds, overwrite=args.overwrite)
    except (OSError, RuntimeError, ValueError, csv.Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped. Completed manifest snapshots and original audio were kept.", file=sys.stderr)
        sys.exit(130)
