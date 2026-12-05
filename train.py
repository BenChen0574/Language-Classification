#!/usr/bin/env python3
"""Train, resume, or finally evaluate the three language classifiers."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache/matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(PROJECT_ROOT / ".cache"))


def parser():
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    mode = result.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path, metavar="RUN_DIR", help="Resume saved candidates/epoch checkpoints with unchanged settings")
    mode.add_argument("--evaluate", type=Path, metavar="RUN_DIR", help="Evaluate a completed full run on the reserved test set")
    result.add_argument("--run-dir", type=Path, help="New output directory; refuses to overwrite an existing run")
    result.add_argument("--config", type=Path, help="JSON training configuration (default: configs/training.json)")
    result.add_argument("--pilot", action="store_true", help="Bounded real-data smoke run: up to 32 train/8 validation clips per language, 1 LSTM epoch, reduced searches")
    result.add_argument("--models", nargs="+", choices=["knn", "lr", "lstm"], help="Classifiers to train (default: all three)")
    result.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], help="BiLSTM device override; auto prefers CUDA then MPS")
    result.add_argument("--batch-size", type=int, help="BiLSTM batch size override")
    result.add_argument("--max-epochs", type=int, help="BiLSTM epoch limit override (pilot always uses 1)")
    result.add_argument("--threads", type=int, help="CPU numerical-library/PyTorch thread limit override")
    result.add_argument("--frame-cache", choices=["memory", "lazy"], help="Preload selected MFCC sequences, or read them lazily")
    result.add_argument("--verify-features", action="store_true", help="Additionally hash/check all feature payloads before starting")
    result.add_argument("--no-live", action="store_true", help="Plain periodic progress lines instead of the interactive dashboard")
    result.add_argument("--no-hardware", action="store_true", help="Disable hardware polling; keep training progress/logging")
    result.add_argument("--refresh", type=float, default=1.0, metavar="SECONDS", help="Dashboard/hardware refresh interval")
    return result


def main(argv=None):
    arguments = parser()
    args = arguments.parse_args(argv)
    if not 0.2 <= args.refresh <= 60:
        arguments.error("--refresh must be between 0.2 and 60 seconds.")
    overrides = any(value is not None for value in
        (args.config, args.models, args.device, args.batch_size, args.max_epochs, args.threads, args.frame_cache))
    if (args.resume or args.evaluate) and (args.run_dir or args.pilot or overrides):
        arguments.error("Resume/evaluation uses saved settings. Do not combine it with --run-dir, --pilot, or training overrides.")
    from src.training import default_config, evaluate_run, read_json, run_training, validate_config
    run_dir = args.resume or args.evaluate or args.run_dir
    if run_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run_dir = PROJECT_ROOT / "runs" / f"{'pilot' if args.pilot else 'full'}-{stamp}"
    run_dir = run_dir.expanduser().resolve()
    try:
        if args.evaluate:
            result = evaluate_run(PROJECT_ROOT, run_dir, live=not args.no_live, hardware=not args.no_hardware,
                                  refresh_seconds=args.refresh, verify_features=args.verify_features)
            for name, metrics in result["models"].items():
                print(f"{name.upper():5} test accuracy={metrics['accuracy']:.4f}  macro-F1={metrics['macro_f1']:.4f}")
        else:
            config = None
            if not args.resume:
                config = read_json(args.config) if args.config else default_config(PROJECT_ROOT)
                if args.models is not None:
                    config["models"] = args.models
                if args.threads is not None:
                    config["cpu_threads"] = args.threads
                for argument, setting in (("device", "device"), ("batch_size", "batch_size"),
                                          ("max_epochs", "max_epochs"), ("frame_cache", "frame_cache")):
                    value = getattr(args, argument)
                    if value is not None:
                        config["lstm"][setting] = value
                config = validate_config(config)
            run_training(PROJECT_ROOT, run_dir, config=config, pilot=args.pilot, resume=bool(args.resume),
                         live=not args.no_live, hardware=not args.no_hardware,
                         refresh_seconds=args.refresh, verify_features=args.verify_features)
            print(f"Saved run: {run_dir}")
            is_pilot = read_json(run_dir / "run.json")["scope"] == "pilot"
            print("Pilot complete; these results are a smoke check, not a final evaluation." if is_pilot
                  else "Training complete. Test evaluation remains a separate --evaluate command.")
        return 0
    except KeyboardInterrupt:
        print(f"\nInterrupted. Resume the same settings with:\n  .venv-preprocess/bin/python train.py --resume '{run_dir}'", file=sys.stderr)
        return 130
    except (ValueError, FileNotFoundError, RuntimeError, OSError) as error:
        print(f"Training error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
