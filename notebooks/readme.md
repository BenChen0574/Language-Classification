# Models and preprocessing roadmap

The project classifies a short audio recording as one of six spoken languages.
The original notebooks were reviewed on December 4, 2026. The data workflow now
has reproducible scripts, real speaker identities, frozen splits, decoded audio,
and model-specific feature extraction. The terminal training runner now adds
saved model selection, resumable checkpoints, and live progress/hardware
monitoring. **No full-data classifier comparison has completed yet, so there
is no final accuracy result or winning model to report.**

## Current status

| Stage | Result |
| --- | --- |
| Downloaded MP3s and metadata | All 83,141 saved MP3s matched release 27.0 metadata, with anonymous speaker IDs and durations |
| Frozen source manifest | 74,417 validated clips after metadata/file checks; saved global speaker splits |
| Full audio preparation | 74,226 accepted; 191 clips excluded for being under one second after trimming |
| Full MFCC feature extraction | Completed for all 74,226 prepared clips, including 149 chunks and the final frame archive |
| Full XLS-R extraction and bundle publication | Completed all 149 chunks; full feature verification passed and active bundle published |
| Terminal training pilot | Passed all three models on 192 training/48 validation clips; BiLSTM used MPS; live Apple GPU counters and resume verified |
| Full model training and own-recording evaluation | Not yet run; terminal training/monitoring workflow implemented |

The completed audio profile is `audio_4b98e55f54d38f4a98c93fb7`.
Its [quality report](../data/preprocessed/audio_4b98e55f54d38f4a98c93fb7/report.json)
records approximately 79.95 hours of model-input audio, all six languages in all
three partitions, zero speaker/group overlaps, and no identical prepared
waveforms across splits. The source manifest and raw MP3s remain unchanged.
All feature files are complete under
`features/audio_4b98e55f54d38f4a98c93fb7/`. The active pointer
[`data/preprocessing_current.json`](../data/preprocessing_current.json) identifies
the prepared manifest, class mapping, and verified feature files. The
[duration summary](../data/preprocessed/audio_4b98e55f54d38f4a98c93fb7/quality_summary.png)
shows decoded versus prepared durations for each language. The full offline
suite has 223 passing tests. Both the earlier preprocessing CPU pilot and the
terminal three-model MPS training pilot passed end to end. Pilot scores are not
full-dataset accuracy estimates; the held-out Common Voice test remains unused.

| Language | Prepared clips | Train | Validation | Common Voice test |
| --- | ---: | ---: | ---: | ---: |
| German (`de`) | 14,754 | 11,805 | 1,474 | 1,475 |
| English (`en`) | 12,348 | 9,878 | 1,235 | 1,235 |
| Spanish (`es`) | 13,337 | 10,668 | 1,336 | 1,333 |
| French (`fr`) | 13,598 | 10,878 | 1,364 | 1,356 |
| Italian (`it`) | 11,359 | 9,084 | 1,138 | 1,137 |
| Chinese (`zh`) | 8,830 | 7,064 | 884 | 882 |
| **Total** | **74,226** | **59,377** | **7,431** | **7,418** |

Six anonymous speaker IDs occur in both German and French. Splits are therefore
global, not separate random splits within each language. Quality filtering keeps
the saved assignment of every surviving clip; it does not reshuffle speakers to
restore exact percentages. Personal recordings remain outside these partitions.

## Run the preprocessing pipeline

From the project root, install the Python 3.11 environment pinned by
[pyproject.toml](../pyproject.toml) and [uv.lock](../uv.lock), then run:

```bash
UV_PROJECT_ENVIRONMENT=.venv-preprocess UV_CACHE_DIR=.cache/uv \
  uv sync --locked --python 3.11
.venv-preprocess/bin/python data/preprocess_dataset.py
```

The pipeline prepares waveforms, produces the MFCC and frozen XLS-R features,
checks alignment and checksums, and publishes `data/preprocessing_current.json`
only after the full bundle passes. Until that pointer exists and reports a
complete bundle, preprocessing is not finished. Rerunning verifies and resumes
matching caches. Run the offline tests in the same environment:

```bash
.venv-preprocess/bin/python -m unittest discover -s tests -v
```

The standard-library [manifest builder](../data/build_training_manifest.py)
remains independently runnable as `python3 data/build_training_manifest.py`.
Detailed downloader, recovery, manifest, and preprocessing commands are in
[data/README.md](../data/README.md).

## Notebook roles and defaults

| Notebook | Current role |
| --- | --- |
| [dataset_builder.ipynb](dataset_builder.ipynb) | Calls the tested metadata-based builder and displays the frozen source split audit |
| [extract_features.ipynb](extract_features.ipynb) | Inspects the completed active bundle and verifies IDs/shapes; optional train/validation t-SNE |
| [train_eval.ipynb](train_eval.ipynb) | Loads the active feature bundle and defines training/evaluation for the three classifiers |

Use the [terminal runner](../train.py) for full, resumable runs. The training
notebook remains an experiment/reference implementation and does not provide
the runner's persistence or live hardware monitoring.

Use the `.venv-preprocess` notebook kernel. Bundle inspection and training accept
the project root or `notebooks/` as the working directory; the manifest builder
notebook documents its `notebooks/` working directory. The old feature notebook's
`TEST_RUN=True`/`head(20)` extraction and filename-only chunk skipping have been
replaced by the pipeline. Smoke outputs cannot silently become full-run inputs.

Training now defaults to `FAKE_DATA=False`. `FAKE_DATA=True` is available only to
exercise notebook logic using 600 independently random examples; those scores
would not measure language recognition. `RUN_TEST=False` remains the default so
final test results are reserved until model selection is finished. Loading a
completed bundle does not itself train a model.

## Shared waveform preparation

[prepare_audio.py](../data/prepare_audio.py) uses the reusable
[src/audio.py](../src/audio.py) functions to:

1. Decode audio, downmix to mono, and resample to **16 kHz float32** with `soxr_hq`.
2. Trim leading/trailing low-energy regions using `top_db=40`, a 400-sample frame,
   and a 160-sample hop; retain up to 150 ms of context at either edge. Internal
   pauses are preserved.
3. Reject decode failures, nonfinite samples, near-zero/constant signals, and
   clips under **one second after trimming**. Failed clips are not padded into
   synthetic training examples.
4. Center-crop clips longer than **ten seconds** and record trim/crop offsets and
   actual model-input duration.
5. Flag clipping and large DC offset without applying denoising, amplitude
   scaling, pitch shifting, time stretching, or augmentation.

All 191 exclusions in the full run were for short post-trim duration. There were
593 clipping warnings and eight DC-offset warnings; those recordings were
retained. These thresholds provide reproducible signal checks, not a semantic
speech detector, pronunciation assessment, or guarantee of correct labels.

The completed run uses spawned worker processes to isolate native MPEG decoder
state. Concurrent threaded decoder entry caused crashes on this Mac during
initial trials; process isolation and serialized decoder calls within each
process resolved the full-run failure. Raw files were not modified.

The prepared manifest points to `.npy` waveforms under
`data/preprocessed/<preprocessing_id>/audio/`. It retains source identity,
original metadata duration, real speaker/group/split IDs, `raw_path`, actual
model-input duration, sample rate, source SHA-256, and prepared-file SHA-256.
Downstream stages load these arrays directly and do not trim them again.
Profiles bind the source manifest, selected IDs, audio settings, implementation,
and runtime versions. Resume checks verify source and prepared-file contents.
A representative audio pilot (`--limit 36`) covers every language/split cell and
uses a separate profile from the full run.

## Feature branches

All three branches use the **same accepted clips, prepared waveforms, and fixed
splits**. Differences are in representation and later classifier normalization.

| Representation | Construction | Complete shape | Storage | Classifier |
| --- | --- | --- | --- | --- |
| Pooled MFCC | 40 MFCCs plus 40 first-order deltas; concatenate each coefficient's time mean and standard deviation | `(N, 160)` | `pooled_features.npy`, float32 | KNN |
| Frame MFCC | 40 raw coefficients per time frame; no delta features | Per clip `(T, 40)` | `frame_features.npz`, float16, keyed by stable clip ID | BiLSTM |
| XLS-R | Masked time mean for every returned hidden-state slot of `facebook/wav2vec2-xls-r-300m` | `(N, 25, 1024)` | `xlsr_features.npy`, float16 | Logistic regression |

For the full prepared dataset, `N=74,226`. MFCCs use `n_fft=400` and
`hop_length=160`, giving a 25 ms FFT window and 10 ms frame spacing. Shared
functions are in [src/features.py](../src/features.py), with the resumable driver
in [extract_mfcc.py](../data/extract_mfcc.py).

**Do not normalize frame coefficients per clip before KNN pooling.** That would
make their means approximately zero and standard deviations approximately one,
removing the information the pooled representation is intended to retain.
BiLSTM normalization is a separate operation during batch preparation.

[extract_xlsr.py](../data/extract_xlsr.py) uses immutable checkpoint revision
`1a640f32ac3e39899438a2931f9924c02f080a54`, also recorded in the bundle. XLS-R runs in evaluation/inference mode and
is **not fine-tuned**. Its checkpoint feature extractor performs the pretrained
waveform normalization. Encoder attention masks and masked pooling exclude batch
padding. The 25 indices refer to the positions in `outputs.hidden_states`, not
25 selected or averaged classifier layers. CPU, CUDA, and Apple MPS extraction
are supported. The orchestrator automatically uses float16 for CUDA/MPS and
float32 for CPU, with up to 16 clips/128 seconds per batch and 500 clips per
chunk. Device, precision, batch policy, and checkpoint revision are recorded in
the extraction identity. Defaults are saved in
[configs/preprocessing.json](../configs/preprocessing.json); changed XLS-R
settings need a fresh feature root rather than reusing incompatible chunks.

Final outputs under `features/<preprocessing_id>/` include `mfcc_ids.npy` and
`xlsr_ids.npy` in exact feature-manifest row order, the pooled/frame/XLS-R arrays,
and extraction reports. The active pointer supplies the authoritative
`prepared_manifest`, `feature_manifest`, and `feature_directory` paths.
Large arrays use memory mapping, frame sequences remain lazy in their NPZ, and
assembly processes one chunk at a time. Cached chunks bind manifest/configuration,
waveform hashes, IDs, and checksums; incompatible or corrupt chunks are rejected.

## Classifiers defined in the training notebook

### KNN on pooled MFCCs

Fit `StandardScaler` on training pooled features only and reuse it for validation
and testing. Search Euclidean/cosine distance and
`k = 1, 3, 5, 9, 15, 25, 45`; select the highest validation accuracy. The full
training subset has enough examples for every candidate. The notebook keeps
the classifier/scaler in memory; the terminal runner persists them together as
a fitted pipeline and checkpoints the search after each completed candidate.

### Logistic regression on frozen XLS-R

First compare all 25 hidden-state slots using a separate training-fitted scaler
and `LogisticRegression(class_weight="balanced", max_iter=1000)` with the
library's default `C`. Select the best validation slot, then search
`C = 0.001, 0.01, 0.1, 1, 10` using `max_iter=2000`. The final classifier uses one
1,024-dimensional slot vector rather than a concatenation of all slots. The
terminal runner persists the selected slot, classifier, and scaler; the notebook
keeps them in memory.

### BiLSTM on frame MFCCs

The architecture is a two-layer bidirectional LSTM with 40 inputs, hidden size
256 per direction, and inter-layer dropout `0.3`. Packed sequences prevent
padding from entering recurrence; masked mean pooling produces 512 values,
followed by a linear `512 -> N_CLASSES` classifier.

Training normalizes each clip's MFCC coefficients using that clip's mean/std.
The existing notebook also randomly crops training sequences to a target of
2–8 seconds using 100 frames per second; shorter sequences pass through. This
is training augmentation, not part of the stored preprocessing. Validation and
prediction use complete stored sequences. Cropping cannot recover audio outside
the shared ten-second center crop. A strict no-augmentation baseline should
explicitly disable the training crop before a later augmentation comparison.

Optimization uses Adam at `1e-3`, batch size 32, class-weighted cross-entropy,
maximum 50 epochs, and patience five epochs without a strictly higher validation
accuracy. Class weights come from training labels. The best weights are restored
and saved as `best_lstm.pth`; the notebook does not yet save architecture,
preprocessing, class mapping, or optimizer state with them.

NumPy and PyTorch seeds are zero; full deterministic execution is not configured.
BiLSTM device selection now prefers CUDA, then Apple MPS, then CPU. Override
`device = "cpu"` in the batching cell when comparing CPU throughput. The separate
XLS-R extraction script also supports MPS.

## Training on the 64 GB M3 Max

The existing data and classifier sizes fit this machine. Optimize completed
examples per second and validation quality; a busy GPU is useful only when it
reduces run time. The 40 GPU cores form one MPS device, not 40 data-loader workers.

| Work | Hardware | Practical starting point |
| --- | --- | --- |
| KNN search over pooled MFCCs | CPU | Controlled thread limits; separate candidate queries preserve boundary-tie behavior |
| Logistic-regression layer/C searches | CPU | Start sequentially; later compare 2–4 independent fits with bounded BLAS threads |
| BiLSTM training | Apple GPU through PyTorch MPS | Float32, batch 32 first; benchmark 64 and 128 before selecting |
| Frozen XLS-R encoding | Apple GPU | Already complete; training logistic regression reuses the saved embeddings |

A short local probe on December 4, 2026 used the exact notebook architecture,
32 randomly selected training clips, the existing crop/normalization policy,
and eight CPU threads. The batch had 180–532 frames per clip, mean 294. Each
device ran one warm-up step and two timed forward/loss/backward/Adam steps;
MPS timings explicitly synchronized GPU execution. Results were:

| Device | Mean seconds per timed step | Clips/second |
| --- | ---: | ---: |
| CPU, eight threads | 2.647 | 12.1 |
| MPS, float32 | 0.872 | 36.7 |

The probe used dummy class targets; all losses were finite. This is roughly a threefold compute speedup on
that batch, not a full-run estimate or an accuracy measurement. It excludes
archive I/O, batch preparation, and validation; it repeats one batch rather than
sampling a whole epoch. The first MPS step took 5.83 seconds, so warm-up matters.
No classifier checkpoint was saved by the probe, and no held-out test clips
were used. A tiny earlier synthetic probe also passed packed BiLSTM forward and
backward on MPS. This does not establish mixed-precision training stability.

The terminal runner caches the selected frame sequences in RAM by default, at
their stored float16 precision, and converts minibatches to float32. The entire
frame archive is about 2.33 GB in float16, approximately 4.66 GB of float32
coefficient payload, plus array/container overhead. The notebook still reads
NPZ entries each epoch. Caching removes repeated archive reads while preserving
training crops. `--frame-cache lazy` trades RAM for repeated reads. Keep enough
unified memory free for GPU activations, the OS, and other apps.

Compare in-memory loading with zero worker processes first, then 2–4 spawned
workers if CPU collation limits throughput. Do not share an open NPZ handle
between processes. Batch similar lengths while retaining shuffling and packed
recurrence. Removing packing from the bidirectional LSTM would change the
effect of padding on the reverse recurrence, even with masked output pooling.
Do not carry the preprocessing stage's one-thread limits into all CPU training
jobs, or launch every layer search with unrestricted BLAS threads. Benchmark
the thread/worker combination instead of assuming more is faster.

## Terminal training workflow

Preprocessing is complete. The [terminal runner](../train.py) loads the published
bundle and preserves its fixed speaker-separated train/validation/test splits.
Its [default configuration](../configs/training.json) matches the notebook
architectures/searches, with eight CPU threads, automatic accelerator selection,
float32 BiLSTM training, batch 32, RAM frame caching, and length-aware shuffled
batches. Recurrence remains packed. The full run uses 59,377 training and 7,431
validation clips; its 7,418 test clips remain reserved.

1. Update the environment from the project root:

   ```bash
   UV_PROJECT_ENVIRONMENT=.venv-preprocess UV_CACHE_DIR=.cache/uv \
     uv sync --locked --python 3.11
   ```

2. Start a bounded real-data pilot in a fresh run directory:

   ```bash
   .venv-preprocess/bin/python train.py --pilot --run-dir runs/pilot-m3max
   ```

   The pilot uses up to 32 training/eight validation clips per language, reduced
   classical searches, and one BiLSTM epoch. It exercises data loading, model
   fitting, monitoring, and saving. Its scores are a workflow check, not an
   estimate of final accuracy. It cannot evaluate the held-out test set.

3. Start the full three-model comparison in a separate fresh directory:

   ```bash
   .venv-preprocess/bin/python train.py --run-dir runs/full-m3max --verify-features
   ```

   Full verification additionally hashes/checks feature payloads before fitting.
   KNN searches distance/neighbor count; logistic regression selects its XLS-R
   slot and regularization; BiLSTM runs up to 50 epochs with patience five.
   Each model uses validation accuracy for selection, with macro-F1 also saved.
   This command does not evaluate the final test split.

4. After Ctrl-C or another interruption, resume the saved run:

   ```bash
   .venv-preprocess/bin/python train.py --resume runs/full-m3max
   ```

   Completed classical candidates and BiLSTM epochs are retained. An unfinished
   candidate/epoch is repeated. The initial BiLSTM epoch-zero checkpoint also
   makes a first-epoch interruption recoverable. Resume uses the saved settings
   and checks bundle, selected IDs, code, and runtime identity. Do not pass
   changed training overrides; start a new directory for a new experiment.

5. Once choices are fixed, evaluate the completed full run separately:

   ```bash
   .venv-preprocess/bin/python train.py --evaluate runs/full-m3max
   ```

   This writes held-out accuracy, top-two accuracy, macro-F1, per-language recall,
   confusion matrices, and per-clip predictions. Repeating the command returns
   the existing report rather than evaluating again. Keep test results outside
   subsequent setting selection.

Fresh runs support `--models knn lr lstm`, `--device auto|cpu|mps|cuda`,
`--batch-size`, `--max-epochs`, `--threads`, `--frame-cache memory|lazy`, and
`--config`. Defaults train all three models. See `train.py --help`. To compare
batch sizes, keep the same data/configuration and use distinct run directories;
the very small pilot is a correctness check, not a reliable throughput study.

Each run saves configuration/bundle/runtime/code identity in `run.json`, selected
train/validation IDs, `class_mapping.json`, `status.json`, search results and
`selection.json`. Classical artifacts contain the fitted scaler/classifier
pipeline and selected settings. `last_lstm.pt` contains the completed epoch,
model/optimizer state, best weights, NumPy/Torch/accelerator RNG state, history,
and configuration. `best_lstm.pt` is the selected inference checkpoint. Writes
are atomic; the authoritative last checkpoint can repair a missing/inconsistent
best file during resume. Load pickle-based model files only from trusted runs.
Run artifacts under `runs/` are ignored by Git.

### Live terminal monitoring

The Rich terminal dashboard refreshes while training or a classical fit is
running. It shows the current stage and search candidate or epoch, batch/clip
progress, elapsed time, throughput/ETA where meaningful, training and validation
loss, validation accuracy/macro-F1, system/process CPU use, RAM/swap, and GPU
information. Classical estimators do not expose per-iteration progress through
this runner; their dashboard identifies the active candidate while hardware
sampling continues. A process can show more than 100% CPU when using several
cores.

Hardware sampling is recorded in `hardware.jsonl`; model candidates, epochs,
and run events are recorded in `events.jsonl`. MPS allocated/driver memory is
shown separately from actual GPU utilization. Apple GPU utilization comes from
`ioreg` without administrator access and can be unavailable on some systems;
the dashboard displays `N/A` rather than substituting memory use or inventing a
percentage. The Apple driver counter is polled every five seconds; the dashboard
retains its latest reading between polls. It was successfully read on this M3
Max during the real-data pilot. macOS Activity Monitor's **Window > GPU History** is an independent
way to inspect GPU activity.

Use `--no-live` for plain periodic progress lines, useful when redirecting output
or using a limited terminal; use `--no-hardware` to disable hardware polling while
retaining training progress and events. The live terminal display requires no
browser, custom web UI, or TensorBoard setup. TensorBoard is an optional future
addition for learning-curve comparisons. A personal audio recording/upload UI
is a separate later feature.

### Notebook experiment reference

[train_eval.ipynb](train_eval.ipynb) still supports manual experiments using the
`.venv-preprocess/bin/python` kernel. Counting its opening Markdown as cell 1:
cells **2–4** load data/labels/splits, **5** trains KNN, **6–7** search XLS-R
slots/logistic regression, and **8–10** train BiLSTM. Keep `FAKE_DATA=False` and
`RUN_TEST=False` during selection. Cells **11–12** evaluate the reserved test only
after selection when `RUN_TEST=True` in the live kernel. The notebook keeps
classical models in memory and saves BiLSTM weights only at the end; use the
terminal runner for checkpointing, durable model artifacts, and monitoring.

References: [PyTorch MPS](https://docs.pytorch.org/docs/2.15/notes/mps.html),
[scikit-learn parallelism](https://scikit-learn.org/stable/computing/parallelism.html),
[TensorBoard with PyTorch](https://docs.pytorch.org/tutorials/recipes/recipes/tensorboard_with_pytorch.html),
[Apple GPU History](https://support.apple.com/en-sa/guide/activity-monitor/actm9329b315/10.14/mac/27).

## Evaluation and personal recordings

The fixed label order is `de, en, es, fr, it, zh` for the intended six classes.
The notebook builds its mapping from sorted manifest labels. Validation accuracy
selects classifier settings and the best BiLSTM epoch. With `RUN_TEST=True` after
selection, the notebook reports overall/top-2 test accuracy, validation-minus-test
gap, row-normalized confusion matrices, and error rate per test speaker. It skips
2/4/8-second plots when there are no labeled test windows. The terminal runner
also saves macro-F1 and per-language recall. Confidence intervals and
repeated-seed comparisons remain future improvements.
The optional t-SNE plot uses train/validation rows only and is not an accuracy
measurement.

Personal recordings are the intended final prediction input. A new-recording
entry point must reuse `process_audio` and the saved profile/settings, then the
appropriate feature branch and fitted classifier/scaler. Prediction requires
no transcript or known language label; accuracy evaluation requires independent
labels. The initial scope is a single supported language per recording. Current
six-class classifiers have no trained unknown-language or mixed-language output.

Keep personal final-test recordings out of training and model selection. If
some personal examples influence settings, treat them as development recordings
and reserve other sessions/sentences for the final test. All windows of a source
recording stay together. A personal test by one person evaluates that person's
new recordings; it does not establish generalization to unseen speakers.
Report Common Voice and personal-recording results separately. Long personal
recordings need an explicit windowing/aggregation policy before support; the
current shared function center-crops at ten seconds.

## Remaining work

Data preprocessing and the terminal training/monitoring implementation are
complete. Remaining work is:

1. Train/select the three classifiers using validation rows, then evaluate the
   held-out Common Voice test set. The runner now persists model/scaler/settings,
   class mapping, selected XLS-R slot/revision, and preprocessing identity.
2. Add a file-based prediction command and labeled personal-recording evaluation.
3. Compare additional preprocessing or augmentation one factor at a time on the
   same clips and splits. Keep final tests outside those decisions.

The terminal runner handles zero-accuracy initial candidates and stores safe
resume state. The notebook's older best-model variables still initialize
accuracy to zero and are assigned only after a positive validation result. The
offline suite covers preprocessing and tiny synthetic training/resume behavior;
those tests do not supply a real full-dataset accuracy result.
