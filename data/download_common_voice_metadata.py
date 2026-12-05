#!/usr/bin/env python3
"""Recover release-pinned Common Voice TSVs and match them to existing MP3s.

Standard library only, Python 3.10+. A run downloads at most 100 MB of new
compressed archive bytes per language by default. Rerun to resume, or use
--auto for automatic batches. Only TSVs are extracted; MP3s are never written.
"""

from __future__ import annotations

import argparse
import hashlib
from http.client import HTTPException
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile
import tempfile
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit

try:
    from data import download_common_voice as audio
    from data.common_voice_matching import match_clips
    from data.request_pacing import RequestPacer, retry_after_seconds
    from data.resumable_archive import CachedArchiveReader, DownloadLimitReached
except ModuleNotFoundError:
    import download_common_voice as audio
    from common_voice_matching import match_clips
    from request_pacing import RequestPacer, retry_after_seconds
    from resumable_archive import CachedArchiveReader, DownloadLimitReached


TSV_FILES = (
    "validated.tsv", "invalidated.tsv", "other.tsv", "train.tsv", "dev.tsv",
    "test.tsv", "clip_durations.tsv",
)
DEFAULT_MANIFEST = Path(__file__).resolve().with_name("common_voice_27.json")


def load_datasets(path: Path, languages: list[str] | None) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError("The dataset manifest must be a nonempty locale-to-dataset object.")
    locales = list(dict.fromkeys(languages or manifest))
    for locale in locales:
        if locale not in audio.LANGUAGES:
            raise ValueError(f"Unsupported locale: {locale}.")
    datasets = audio.load_manifest(path, locales, release=None)
    for locale in locales:
        if not isinstance(datasets[locale].get("release"), str) or not datasets[locale]["release"]:
            raise ValueError(f"The manifest must pin a release for {locale}.")
    return {locale: datasets[locale] for locale in locales}


def read_json(path: Path) -> dict:
    if path.is_symlink():
        raise ValueError(f"Refusing a symlink for {path.name}.")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path.name}.")
    return value


def prepare_output(dataset: dict, locale: str, data_dir: Path) -> Path:
    """Bind each metadata folder to one dataset; never alter audio provenance."""
    original_state = data_dir / ".common_voice" / f"{locale}.json"
    audio_verified = False
    if original_state.exists():
        state = read_json(original_state)
        if state.get("dataset_id") != dataset["id"]:
            raise ValueError(f"[{locale}] Existing audio download state names another dataset. "
                             "Use the manifest matching the original audio release.")
        audio_verified = True
    output = data_dir / "metadata" / locale / dataset["id"]
    for part in (data_dir / "metadata", output.parent, output):
        if part.is_symlink():
            raise ValueError("The metadata directory must not contain symlinks.")
    output.mkdir(parents=True, exist_ok=True)
    provenance_path = output / "provenance.json"
    identity = {"dataset_id": dataset["id"], "locale": locale, "release": dataset["release"]}
    if provenance_path.exists():
        provenance = read_json(provenance_path)
        if any(provenance.get(key) != value for key, value in identity.items()):
            raise ValueError("Existing metadata provenance does not match the requested dataset.")
    else:
        if any((output / name).exists() for name in TSV_FILES) or (output / ".archive.tar.gz.part").exists():
            raise ValueError("Existing TSVs/cache have no provenance. Use a new metadata directory.")
        provenance = {**identity, "dataset_name": dataset["name"],
                      "dataset_url": dataset["datasetUrl"], "files": {}}
    provenance["audio_download_state_verified"] = audio_verified
    audio.write_state(provenance_path, provenance)
    return output


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verified_files(output: Path, provenance: dict) -> set[str]:
    files = set()
    for name in TSV_FILES:
        path = output / name
        if path.is_symlink():
            raise ValueError(f"Refusing a TSV symlink: {name}.")
        if not path.exists():
            continue
        record = provenance.get("files", {}).get(name)
        if not isinstance(record, dict) or path.stat().st_size != record.get("size_bytes"):
            raise ValueError(f"{name} has no matching size/provenance record.")
        if file_digest(path) != record.get("sha256"):
            raise ValueError(f"{name} changed since extraction; restore it or use a new output directory.")
        files.add(name)
    return files


def extract_tsvs(reader, output_dir: Path, requested_files, provenance: dict) -> dict:
    """Atomically extract requested clip TSVs, stopping as soon as all are found."""
    requested = set(requested_files)
    if not requested or not requested <= set(TSV_FILES):
        raise ValueError("Choose at least one supported clip TSV.")
    found = verified_files(output_dir, provenance)
    reason = "requested_files_complete"
    if not requested <= found:
        reason = "archive_finished"
        try:
            with tarfile.open(fileobj=reader, mode="r|gz") as archive:
                for member in archive:
                    path = PurePosixPath(member.name)
                    if path.is_absolute() or ".." in path.parts or "\\" in member.name:
                        raise ValueError("The archive contains an unsafe path.")
                    if path.name not in requested:
                        continue
                    if not member.isfile():
                        raise ValueError(f"Requested TSV is not a regular file: {path.name}.")
                    if len(path.parts) > 1 and path.parent.name != provenance["locale"]:
                        raise ValueError(f"{path.name} is not inside the requested locale directory.")
                    if path.name in found:
                        continue
                    source = archive.extractfile(member)
                    if source is None:
                        raise ValueError(f"Cannot read {path.name} from the archive.")
                    temporary = None
                    try:
                        digest = hashlib.sha256()
                        with source, tempfile.NamedTemporaryFile(dir=output_dir, prefix=".tsv-", delete=False) as target:
                            temporary = Path(target.name)
                            remaining = member.size
                            while remaining:
                                chunk = source.read(min(remaining, audio.CHUNK_SIZE))
                                if not chunk:
                                    raise EOFError("Archive ended inside a TSV; no partial TSV was published.")
                                digest.update(chunk)
                                target.write(chunk)
                                remaining -= len(chunk)
                        # Check header before publishing; sentence-level TSVs are not clip metadata.
                        with temporary.open(encoding="utf-8-sig") as check:
                            header = check.readline().rstrip("\r\n").split("\t")
                        required = {"clip", "duration[ms]"} if path.name == "clip_durations.tsv" else {"path", "client_id"}
                        if not required <= set(header):
                            raise ValueError(f"{path.name} is missing required columns: {', '.join(sorted(required))}.")
                        temporary.replace(output_dir / path.name)
                        temporary = None
                        provenance.setdefault("files", {})[path.name] = {
                            "archive_member": member.name, "size_bytes": member.size,
                            "sha256": digest.hexdigest(),
                        }
                        audio.write_state(output_dir / "provenance.json", provenance)
                        found.add(path.name)
                        print(f"    Saved {path.name} ({member.size / 1_000_000:.2f} MB).", flush=True)
                    finally:
                        if temporary is not None:
                            temporary.unlink(missing_ok=True)
                    if requested <= found:
                        reason = "requested_files_complete"
                        break
        except DownloadLimitReached:
            reason = "download_limit"
    return {"complete": requested <= found, "stop_reason": reason,
            "files": sorted(found), "missing_files": sorted(requested - found)}


def download_batch(dataset: dict, locale: str, data_dir: Path, api_key: str,
                   requested_files, transfer_limit: int) -> dict:
    output = prepare_output(dataset, locale, data_dir)
    provenance = read_json(output / "provenance.json")
    cache = output / ".archive.tar.gz.part"
    if cache.is_symlink():
        raise ValueError("The metadata archive cache must not be a symlink.")
    found = verified_files(output, provenance)
    if set(requested_files) <= found:
        return {"complete": True, "stop_reason": "requested_files_complete",
                "files": sorted(found), "missing_files": [],
                "archive_bytes_read": 0, "cached_bytes": cache.stat().st_size if cache.exists() else 0}
    if not api_key:
        raise ValueError("Set MDC_API_KEY or use --api-key-file before downloading.")
    state_path = output / "download_state.json"
    state = read_json(state_path) if state_path.exists() else {}
    if state and state.get("dataset_id") != dataset["id"]:
        raise ValueError("The metadata cache belongs to a different dataset.")
    if cache.exists() and cache.stat().st_size and state.get("resume_version") != 1:
        raise ValueError("The metadata cache has no matching resume state.")
    session_dir = data_dir / ".common_voice"
    session_dir.mkdir(parents=True, exist_ok=True)
    session = audio.get_download_session(dataset, locale, session_dir, api_key)
    url = session.get("downloadUrl", "")
    filename = session.get("filename") or dataset.get("filename", "")
    if urlsplit(url).scheme != "https" or not filename.endswith((".tar.gz", ".tgz")):
        raise ValueError("Expected an HTTPS tar.gz download session.")
    if dataset.get("filename") and filename != dataset["filename"]:
        raise ValueError("The archive filename differs from the pinned manifest.")
    checksum = session.get("checksum") or dataset.get("checksum")
    size = session.get("sizeBytes") or dataset.get("sizeBytes")
    size = int(size) if size is not None else state.get("archive_size")
    if size is not None and size <= 0:
        raise ValueError("Invalid archive size from the download session.")
    for key, value in (("archive_checksum", checksum), ("archive_size", size)):
        if state.get(key) is not None and value is not None and state[key] != value:
            raise ValueError("The archive changed; metadata cache was kept. Use the original release.")
    state.update(dataset_id=dataset["id"], resume_version=1, archive_checksum=checksum,
                 archive_size=size, requested_files=list(requested_files), complete=False)
    audio.write_state(state_path, state)
    previous_bytes = state.get("archive_bytes_total", 0)
    reader = CachedArchiveReader(cache, url, transfer_limit, audio.open_http,
                                 size_bytes=size, etag=state.get("archive_etag"))
    result = None
    try:
        with reader:
            result = extract_tsvs(reader, output, requested_files, provenance)
    except HTTPError as exc:
        status, retry_after = exc.code, retry_after_seconds(exc.headers)
        exc.close()
        if status in (401, 403):
            (data_dir / ".common_voice" / f"{locale}.session.json").unlink(missing_ok=True)
        if status in (401, 403, 408, 429) or status >= 500:
            raise audio.RetryableDownloadError(f"Storage returned HTTP {status}; metadata progress was kept.",
                                               status=status, retry_after=retry_after) from None
        raise RuntimeError(f"Storage returned HTTP {status}; metadata progress was kept.") from None
    except (URLError, TimeoutError, ConnectionError, HTTPException) as exc:
        raise audio.RetryableDownloadError("Storage connection failed; metadata progress was kept.") from exc
    finally:
        state.update(archive_bytes_read=reader.bytes_read,
                     archive_bytes_total=previous_bytes + reader.bytes_read,
                     cached_bytes=reader.cached_bytes, archive_etag=reader.etag,
                     archive_size=reader.size_bytes, complete=False)
        if result is not None:
            state.update(result)
        audio.write_state(state_path, state)
    if result["complete"]:
        cache.unlink(missing_ok=True)
        state["cached_bytes"] = 0
        audio.write_state(state_path, state)
    elif result["stop_reason"] == "archive_finished":
        raise ValueError("Archive ended without requested TSVs: " + ", ".join(result["missing_files"]))
    print(f"    {reader.bytes_read / 1_000_000:.2f} MB new archive data; {result['stop_reason']}.", flush=True)
    return state


def download_metadata(dataset, locale, data_dir, api_key, requested_files, transfer_limit, auto=False):
    auth_failures = 0
    while True:
        try:
            result = download_batch(dataset, locale, data_dir, api_key, requested_files, transfer_limit)
        except (audio.APIError, audio.RetryableDownloadError) as exc:
            if not auto or not audio.is_retryable(exc):
                raise
            if isinstance(exc, audio.RetryableDownloadError) and exc.status in (401, 403):
                auth_failures += 1
                if auth_failures >= 2:
                    raise RuntimeError("Storage denied refreshed links repeatedly. Check dataset access.") from None
            print(f"    Temporary failure: {exc}", file=sys.stderr, flush=True)
            audio.wait_for_resume(exc.retry_after)
            continue
        if result["complete"] or not auto:
            return result
        if result["archive_bytes_read"] <= 0:
            raise RuntimeError("No new archive bytes received; inspect the storage response before retrying.")
        auth_failures = 0
        audio.wait_for_resume()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--languages", nargs="+", help="Default: all locales in the pinned manifest.")
    parser.add_argument("--files", nargs="+", choices=TSV_FILES, default=list(TSV_FILES))
    parser.add_argument("--download-mb", type=int, default=100, metavar="1..500",
                        help="Maximum new compressed archive MB per language/batch (default: 100).")
    parser.add_argument("--auto", action="store_true", help="Continue batches automatically; total transfer can be large.")
    parser.add_argument("--env-file", type=Path, default=Path(__file__).resolve().parent.parent / ".env")
    parser.add_argument("--api-key-file", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="Preview dataset IDs/outputs; no key or network needed.")
    modes.add_argument("--match-only", action="store_true", help="Match existing clips against saved TSVs offline.")
    modes.add_argument("--local-archive", type=Path, help="Extract from a local release archive; select one language.")
    args = parser.parse_args(argv)
    if not 1 <= args.download_mb <= 500:
        parser.error("--download-mb must be between 1 and 500.")
    try:
        datasets = load_datasets(args.dataset_manifest.expanduser(), args.languages)
    except (RuntimeError, OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    if args.local_archive and len(datasets) != 1:
        parser.error("--local-archive requires exactly one --languages locale.")
    data_dir = args.data_dir.expanduser().resolve()
    files = list(dict.fromkeys(args.files))
    failed = incomplete = False
    # All HTTP calls share the original downloader's persisted cooldown.
    with audio.paced_requests(RequestPacer(state_path=data_dir / ".common_voice" / "request_timing.json")):
        for locale, dataset in datasets.items():
            print(f"[{locale}] {dataset['name']} ({dataset['id']})", flush=True)
            output = data_dir / "metadata" / locale / dataset["id"]
            if args.dry_run:
                print(f"    {dataset['datasetUrl']} -> {output}\n    TSVs: {', '.join(files)}")
                continue
            try:
                if args.match_only:
                    # prepare_output verifies the original audio dataset if state exists,
                    # but matching must never create provenance for unverified loose TSVs.
                    if not (output / "provenance.json").exists():
                        raise ValueError("Download/extract metadata first; provenance.json is missing.")
                    output = prepare_output(dataset, locale, data_dir)
                    verified_files(output, read_json(output / "provenance.json"))
                elif args.local_archive:
                    output = prepare_output(dataset, locale, data_dir)
                    provenance = read_json(output / "provenance.json")
                    with args.local_archive.expanduser().open("rb") as archive:
                        result = extract_tsvs(archive, output, files, provenance)
                    if not result["complete"]:
                        raise ValueError("Local archive is missing TSVs: " + ", ".join(result["missing_files"]))
                else:
                    api_key = audio.load_key_file(args.api_key_file) if args.api_key_file else audio.load_api_key(args.env_file)
                    result = download_metadata(dataset, locale, data_dir, api_key, files,
                                               args.download_mb * 1_000_000, auto=args.auto)
                    if not result["complete"]:
                        incomplete = True
                        print("    Not reached yet: " + ", ".join(result["missing_files"]) +
                              ". Rerun to resume, or add --auto.", flush=True)
                        continue
                if not any((output / name).is_file() for name in TSV_FILES if name != "clip_durations.tsv"):
                    print("    Durations saved. Download a clip TSV (such as validated.tsv) before matching.")
                    continue
                report = match_clips(dataset, locale, data_dir, output)
                print(f"    Matched {report['metadata_matches']}/{report['existing_clips']} existing clips; "
                      f"missing metadata: {report['missing_metadata']}; "
                      f"conflicts: {report['conflicting_clips']}; "
                      f"missing speakers: {report['missing_speaker_ids']}.\n    Reports: {output}", flush=True)
            except (RuntimeError, OSError, ValueError, tarfile.TarError, EOFError, HTTPException) as exc:
                print(f"    ERROR: {exc}", file=sys.stderr, flush=True)
                failed = True
                if isinstance(exc, audio.APIError) and exc.status == 401:
                    break
    return 1 if failed else 2 if incomplete else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped. TSVs and resume progress were kept; rerun to continue.", file=sys.stderr)
        sys.exit(130)
