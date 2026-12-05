# Language Classification

Classify short speech recordings into six languages using KNN on MFCC statistics,
logistic regression on frozen XLS-R embeddings, and a BiLSTM on MFCC sequences.

Download up to 500 MB of Common Voice audio per language with
[`data/download_common_voice.py`](data/download_common_voice.py).
See [`data/README.md`](data/README.md) for API key setup and usage.

Recover release-matched TSV metadata and match it to existing MP3 filenames with
[`data/download_common_voice_metadata.py`](data/download_common_voice_metadata.py).
See the [metadata recovery instructions](data/README.md#recover-tsv-metadata-for-existing-audio)
and the [model review and preprocessing design](notebooks/readme.md).

After metadata matching, build the validated manifest and fixed speaker-separated
splits with `python3 data/build_training_manifest.py`. See the
[manifest preparation instructions](data/README.md#build-the-training-manifest-and-fixed-splits).

Prepare the shared audio and all model features with the locked Python 3.11
environment:

```bash
UV_PROJECT_ENVIRONMENT=.venv-preprocess UV_CACHE_DIR=.cache/uv \
  uv sync --locked --python 3.11
.venv-preprocess/bin/python data/preprocess_dataset.py
```

The pipeline preserves speaker splits, resumes verified caches, and publishes
`data/preprocessing_current.json` after full validation. The notebooks load this
bundle, including the prepared manifest, class mapping, and aligned feature files.
Personal recordings remain separate for later prediction and external evaluation.

## Train from the terminal

Use the terminal runner for saved, resumable training and live progress. From the
project root, update the locked environment and run a bounded real-data pilot:

```bash
UV_PROJECT_ENVIRONMENT=.venv-preprocess UV_CACHE_DIR=.cache/uv \
  uv sync --locked --python 3.11
.venv-preprocess/bin/python train.py --pilot --run-dir runs/pilot-m3max
```

The pilot uses up to 32 training and eight validation clips per language, reduced
KNN/XLS-R layer searches, and one BiLSTM epoch. It checks the workflow; its scores
are not final model results. The held-out test partition is not used.

Verification passed: 223 offline tests and a real 192-training/48-validation-clip
pilot across all three models, including MPS training, live Apple GPU telemetry,
saved artifacts, and resume. Full training has not been started.

Start the full three-model comparison in a new directory:

```bash
.venv-preprocess/bin/python train.py --run-dir runs/full-m3max --verify-features
```

The default [configuration](configs/training.json) uses eight CPU threads for
KNN/logistic regression, Apple MPS when available for BiLSTM, float32 training,
batch size 32, frame caching in RAM, and length-aware batches. BiLSTM allows up
to 50 epochs with patience five. Frozen XLS-R features are reused.

The terminal dashboard displays the current model/search candidate or epoch,
batch progress, loss, validation accuracy/macro-F1, elapsed time, throughput,
CPU usage, RAM/swap, GPU utilization when available, and accelerator memory.
Apple GPU utilization is read from `ioreg` without administrator access; systems
that do not expose it display `N/A`. MPS allocated memory is shown separately
and is not treated as utilization. Hardware and training events are saved as
JSONL alongside the models. No browser or custom web UI is needed.

Interrupt with Ctrl-C, then resume using the same saved settings:

```bash
.venv-preprocess/bin/python train.py --resume runs/full-m3max
```

Completed classical-model candidates and BiLSTM epochs are retained; unfinished
work since the last checkpoint is repeated. Resume verifies the saved data,
configuration, training code, and runtime identity. Use a new run directory when
changing settings. Useful fresh-run overrides include `--models lstm`,
`--device mps`, `--batch-size 64`, `--threads 8`, and `--frame-cache lazy`.
Use `--no-live` for plain progress lines or `--no-hardware` to disable hardware
polling. See `train.py --help` for all options.

After model selection is finished, evaluate a completed full run separately:

```bash
.venv-preprocess/bin/python train.py --evaluate runs/full-m3max
```

This saves `test_metrics.json` and `test_predictions.csv`. Pilot runs cannot be
evaluated on the final test set. Repeating evaluation returns the saved report.
Run artifacts under `runs/` are ignored by Git. A file-prediction command for
personal recordings is still future work; see the
[training and evaluation guide](notebooks/readme.md#terminal-training-workflow).

Run the tests with:

```bash
.venv-preprocess/bin/python -m unittest discover -s tests -q
```
