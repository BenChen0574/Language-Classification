#!/usr/bin/env python3
"""Prepare and verify the complete shared dataset and all model feature branches.

Rerunning resumes verified caches. This command never trains classifiers or
adds personal recordings to the Common Voice dataset.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import re
import sys
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def write_quality_plot(preparation: dict) -> Path:
    """Export source/prepared duration histograms without opening audio again."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    groups = {}
    with Path(preparation["prepared_manifest"]).open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            original, prepared = groups.setdefault(row["lang"], ([], []))
            original.append(float(row["decoded_duration"]))
            prepared.append(float(row["model_input_duration"]))
    languages = sorted(groups)
    columns = min(3, len(languages))
    row_count = (len(languages) + columns - 1) // columns
    figure, axes = plt.subplots(row_count, columns, figsize=(12, 3.6 * row_count), squeeze=False)
    names = {"de": "German", "en": "English", "es": "Spanish", "fr": "French", "it": "Italian", "zh": "Chinese"}
    maximum = max(max(original) for original, _ in groups.values())
    bins = np.arange(0, max(11, np.ceil(maximum)) + 0.5, 0.5)
    for axis, lang in zip(axes.flat, languages):
        original, prepared = groups[lang]
        axis.hist(original, bins=bins, density=True, histtype="step", linewidth=1.5, label="Decoded input")
        axis.hist(prepared, bins=bins, density=True, histtype="step", linewidth=1.5, label="Prepared input")
        axis.axvline(10, color="gray", linestyle=":", linewidth=1)
        axis.set_title(f"{names.get(lang, lang)} · {len(prepared):,} accepted clips")
        axis.set_xlabel("Duration (seconds)")
        axis.set_ylabel("Density")
        axis.set_xlim(0, bins[-1])
        axis.grid(alpha=0.2)
    for axis in list(axes.flat)[len(languages):]:
        axis.set_visible(False)
    axes.flat[0].legend(frameon=False)
    figure.suptitle("Audio preparation: duration distributions of accepted clips", fontsize=14)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    path = Path(preparation["output_directory"]) / "quality_summary.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def load_config(path: Path) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("audio"), dict) or not isinstance(config.get("xlsr"), dict):
        raise ValueError("Preprocessing configuration needs audio and xlsr objects.")
    if config["xlsr"].get("model") != "facebook/wav2vec2-xls-r-300m":
        raise ValueError("The current feature contract requires facebook/wav2vec2-xls-r-300m.")
    if not re.fullmatch(r"[0-9a-f]{40}", config["xlsr"].get("revision", "")):
        raise ValueError("Pin an exact 40-character XLS-R checkpoint revision.")
    return config


def run_preprocessing(manifest_path: Path | None = None, config_path: Path | None = None,
                      prepared_root: Path | None = None, feature_root: Path | None = None,
                      audio_workers: int | None = None, mfcc_workers: int | None = None,
                      device: str | None = None, dtype: str | None = None,
                      batch_size: int | None = None, limit: int | None = None) -> dict:
    """Run quality filtering, MFCC, XLS-R, and full-bundle publication in order."""
    # Set caches before importing plotting/model libraries. Avoid CPU thread
    # multiplication when several isolated preprocessing workers are active.
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(PROJECT_ROOT / ".cache"))

    from data.build_training_manifest import write_json
    from data.prepare_audio import prepare_dataset
    from data.extract_mfcc import extract_mfcc
    from data.extract_xlsr import extract_xlsr, select_device
    from src.audio import AudioConfig
    from src.preprocessing_bundle import publish_bundle

    config_path = Path(config_path or PROJECT_ROOT / "configs" / "preprocessing.json").resolve()
    config = load_config(config_path)
    audio_config = AudioConfig(**config["audio"])
    audio_config.validate()
    audio_workers = config.get("audio_workers", 8) if audio_workers is None else audio_workers
    mfcc_workers = config.get("mfcc_workers", 8) if mfcc_workers is None else mfcc_workers
    batch_size = config["xlsr"].get("batch_size", 16) if batch_size is None else batch_size
    for name, value in (("audio_workers", audio_workers), ("mfcc_workers", mfcc_workers), ("batch_size", batch_size)):
        if not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    source_manifest = Path(manifest_path or PROJECT_ROOT / "data" / "manifest.csv").resolve()
    prepared_root = Path(prepared_root or PROJECT_ROOT / "data" / "preprocessed").resolve()
    feature_root = Path(feature_root or PROJECT_ROOT / "features").resolve()
    preparation = prepare_dataset(source_manifest, output_root=prepared_root,
                                  workers=audio_workers,
                                  limit=limit, config=audio_config)
    if not preparation.get("complete"):
        raise ValueError("Audio preparation did not pass coverage/duplicate checks. Inspect its report before extracting features.")
    write_quality_plot(preparation)
    prepared_manifest = Path(preparation["prepared_manifest"])
    output_dir = feature_root / preparation["preprocessing_id"]
    mfcc = extract_mfcc(prepared_manifest, output_dir,
                        workers=mfcc_workers,
                        chunk_size=config.get("chunk_size", 500))
    xlsr_settings = config["xlsr"]
    resolved_device = select_device(device or xlsr_settings.get("device", "auto"))
    requested_dtype = dtype or xlsr_settings.get("dtype", "auto")
    # Both GPU precisions were compared on representative real clips. Use the
    # validated faster float16 GPU path; CPU remains float32.
    if requested_dtype == "auto":
        requested_dtype = "float16" if resolved_device in ("mps", "cuda") else "float32"
    xlsr = extract_xlsr(prepared_manifest, output_dir, revision=xlsr_settings["revision"],
                        device=resolved_device, dtype=requested_dtype,
                        batch_size=batch_size,
                        chunk_size=config.get("chunk_size", 500),
                        max_batch_seconds=xlsr_settings.get("max_batch_seconds", 128.0))
    if limit is not None:
        report = {"status": "smoke_complete", "preparation": preparation, "mfcc": mfcc, "xlsr": xlsr}
        write_json(output_dir / "smoke_report.json", report)
        print("Representative smoke features verified; the active full-dataset bundle was not changed.", flush=True)
        return report
    bundle = publish_bundle(preparation, output_dir, project_root=PROJECT_ROOT)
    print(f"Preprocessing complete: {preparation['accepted_clips']:,} clips.\n"
          f"Active bundle: {PROJECT_ROOT / 'data' / 'preprocessing_current.json'}\n"
          f"Features: {output_dir}", flush=True)
    return bundle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="Frozen input manifest (default: data/manifest.csv).")
    parser.add_argument("--config", type=Path, help="Default: configs/preprocessing.json.")
    parser.add_argument("--prepared-root", type=Path)
    parser.add_argument("--feature-root", type=Path)
    parser.add_argument("--audio-workers", type=int)
    parser.add_argument("--mfcc-workers", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--dtype", choices=("auto", "float32", "float16"))
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--limit", type=int, help="Representative smoke subset; never publishes a full bundle.")
    args = parser.parse_args(argv)
    try:
        run_preprocessing(manifest_path=args.manifest, config_path=args.config,
                          prepared_root=args.prepared_root, feature_root=args.feature_root,
                          audio_workers=args.audio_workers, mfcc_workers=args.mfcc_workers,
                          device=args.device, dtype=args.dtype, batch_size=args.batch_size, limit=args.limit)
    except (OSError, RuntimeError, ValueError, csv.Error, zipfile.BadZipFile) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped. Completed quality/feature caches were preserved for resuming.", file=sys.stderr)
        sys.exit(130)
