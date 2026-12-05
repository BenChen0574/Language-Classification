# Common Voice audio downloader

Run with Python 3.10 or newer. No packages need to be installed.

1. Sign in to [Mozilla Data Collective](https://mozilladatacollective.com/), complete your profile, and create an API key in your profile settings.
2. Run the preview below to find the dataset pages. Open each page and accept its download terms using the same account as the API key. Any required access approval must also be completed on the website.
3. Export your key and run the downloader from the project root:

```bash
python3 data/download_common_voice.py --dry-run
export MDC_API_KEY='your-api-key'
python3 data/download_common_voice.py
```

Do not put your real key in the Python file or commit it. The script reads `MDC_API_KEY` from the environment or, if it is not exported, from the project-root `.env` file. An exported value takes precedence. Both sources stay private.

To use the exact release 27.0 dataset IDs from your accepted dataset pages:

```bash
.venv/bin/python data/download_common_voice.py --dataset-manifest data/common_voice_27.json
```

If your credential file contains only the key (without `MDC_API_KEY=`), use `--api-key-file data/.env` to read that file directly.

Requests run sequentially. Every HTTP call, including the storage download, waits at least 60 seconds after the preceding call finishes. Failures impose at least a 120-second cooldown. The script automatically continues unfinished languages, waiting a random **2–5 minutes** between batches or after transient transfer failures. A longer server `Retry-After` is honored even when it exceeds five minutes. API requests make up to three attempts before the outer automatic retry loop takes over. Invalid API keys, denied dataset access, disk errors, changed archives, and corrupt data are reported instead of retried indefinitely. The cooldown is saved under `data/.common_voice/request_timing.json` so restarting the script preserves it. Run only one downloader at a time.

Each language has a saved-audio target of **500 MB (500,000,000 bytes)**. Existing MP3 files count toward that target. The script saves complete clips until the next clip would exceed the target, or the source archive ends. This is an archive-order sample, not a random or balanced sample. It does not include transcripts, speaker metadata, or train/test splits.

Downloads **continue automatically until each selected language is complete**. The script keeps a compressed archive prefix under `data/.common_voice/<locale>.tar.gz.part`. At the next batch it replays those cached bytes locally to reconstruct gzip decompression, then requests only the missing archive bytes using HTTP Range. Completed MP3s are skipped. Network failures and Ctrl+C retain the cache and complete clips; an incomplete MP3 is never published. Unexpired download-session URLs are reused to reduce API calls. Session files are private and must not be shared.

The default transfer budget is 500 MB of **new archive data per batch**, excluding HTTP/TLS overhead. Replaying the local cache uses no network budget. Multiple batches can download more than 500 MB of archive data in total to collect up to 500 MB of audio. Archive metadata and compression mean these sizes differ. Reaching the batch transfer budget leaves the language unfinished: the script waits 2–5 minutes, then automatically requests the next range. Zero new clips during cache rebuilding is normal as long as the archive cache grows. A completed target or exhausted source archive is skipped on subsequent runs.

The temporary archive cache uses **additional disk space**, and can grow beyond 500 MB while a language is unfinished. It is removed once the audio target is reached or the archive is exhausted. Keep the `.common_voice` directory between runs to preserve resume progress and cooldowns. Older downloads have no archive cache: their existing MP3s are preserved, but the first upgraded run must rebuild the prefix once before later runs can request new bytes. Old `complete` markers from transfer-cap stops are reopened automatically.

Start Spanish once, keep the 500 MB audio target, and download in 100 MB batches:

```bash
.venv/bin/python data/download_common_voice.py \
  --dataset-manifest data/common_voice_27.json \
  --api-key-file data/.env \
  --languages es --download-mb 100
```

Leave that command running; it continues until Spanish reaches its audio target or exhausts its archive. Remove `--languages es` to process all ten languages. Press **Ctrl+C** to pause safely, then rerun the same command to continue later. The program waits within the running process; it does not create a scheduled task or background service.

Use `--once` to stop after one batch per language when you want manual control. `--max-mb` changes the saved-audio target; `--download-mb` changes only the new archive transfer budget per batch. If `--download-mb` is omitted, its value defaults to `--max-mb`. Both accept 1–500 MB. If the server ignores or changes a requested resume range, the script stops that download and preserves the cache instead of appending mismatched bytes.

Output paths are relative to this repository, not the filesystem root:

| Language | Locale | MP3 directory |
| --- | --- | --- |
| Chinese (China) | `zh-CN` | `data/chinese_china/clips/` |
| English | `en` | `data/english/clips/` |
| Spanish | `es` | `data/spanish/clips/` |
| German | `de` | `data/german/clips/` |
| Italian | `it` | `data/italian/clips/` |
| French | `fr` | `data/french/clips/` |
| Hindi | `hi` | `data/hindi/clips/` |
| Arabic | `ar` | `data/arabic/clips/` |
| Bengali | `bn` | `data/bengali/clips/` |
| Portuguese | `pt` | `data/portuguese/clips/` |

Download a selection, use a smaller limit, or change the destination:

```bash
python3 data/download_common_voice.py --languages zh-CN en es --max-mb 100
python3 data/download_common_voice.py --data-dir /path/to/data
python3 data/download_common_voice.py --release 27.0
```

The default is the latest official Common Voice **Scripted Speech** release for each exact locale. If a newer release appears, use the original `--release` or a new output directory to avoid mixing releases. `zh-CN` specifically selects Chinese (China); the other requested locales do not restrict recordings to a single country or accent.

Mozilla enforces download quotas, so automatic completion can take time. On API HTTP 401 the script stops for an invalid key; on API 403 it reports the dataset page and continues to the next language; on 429 or a temporary server/connection error it waits and retries automatically. An expired storage link is refreshed, but repeated access failures on refreshed links stop that language. See the [official API documentation](https://mozilladatacollective.com/api-reference/docs).

If you get HTTP 403 errors, the script prints Mozilla's specific error message and a list of affected dataset pages. An API key by itself does not grant download access. Sign in to the website using the account that created your key, complete all required profile fields, and open each affected language/release page. Use its Download or access controls to review and accept the terms and submit any required access request. Wait for approval if the page says access is pending. These steps must be completed on the website, not through the download API. Then rerun the same command; finished subsets will be skipped. You can test just English first:

```bash
.venv/bin/python data/download_common_voice.py --languages en
```

Run the full offline checks from the project root after setting up the
preprocessing environment described below:

```bash
.venv-preprocess/bin/python -m unittest discover -s tests -v
```

## Recover TSV metadata for existing audio

The audio downloader above deliberately saves MP3s only. Use the separate
`download_common_voice_metadata.py` script to recover clip metadata from the
**exact six release 27.0 datasets pinned in `common_voice_27.json`**. It does not
search for a newer release, save additional MP3s, or alter existing clips.
Python 3.10+ and the standard library are sufficient.

Preview the dataset IDs and output paths without credentials or network access:

```bash
python3 data/download_common_voice_metadata.py --dry-run
```

Start with English and a bounded 100 MB transfer:

```bash
python3 data/download_common_voice_metadata.py --languages en --download-mb 100
```

Authentication uses the original downloader's `MDC_API_KEY` environment variable
or project-root `.env`. For a raw-key file, add `--api-key-file data/.env`.
`--dataset-manifest` and `--data-dir` can select another manifest or data root.
The default language selection is all locales in the manifest; `--languages en es`
selects a subset. If original audio download state exists, its dataset ID must
match the manifest before metadata recovery or matching can proceed.

The default requested files are `validated.tsv`, `invalidated.tsv`, `other.tsv`,
`train.tsv`, `dev.tsv`, `test.tsv`, and `clip_durations.tsv`. To recover just the
validated subset first, add `--files validated.tsv`. Later, rerunning with the
default file list adds the remaining tables. Sentence-only TSVs are not needed
to join audio clips to speakers.

**Only TSV files are extracted, but network transfer can still be large.** The
source is a single compressed `.tar.gz`. Reaching a TSV may require reading audio
entries before it. Each default invocation fetches at most 100 MB of new
compressed bytes per language; `--download-mb 1..500` changes that batch budget.
Exit code `2` means a batch ended before all requested TSVs were reached. Rerun
the same command to resume from the saved compressed prefix. Complete TSVs are
published atomically and verified by size and SHA-256 on subsequent runs.

For automatic continuation across all six languages:

```bash
python3 data/download_common_voice_metadata.py --download-mb 100 --auto
```

`--auto` can transfer substantially more than 100 MB in total. It shares the
audio downloader's request pacing, persistent cooldowns, and retry behavior.
Run only one downloader at a time. Ctrl+C keeps completed TSVs and resume
progress. The metadata archive cache is separate from the audio download cache
and is removed once all requested TSVs have been recovered. Restarting an old
audio-cache prefix is not currently supported; metadata recovery has its own
cache. Missing requested files at archive end are reported as an error.

Outputs are kept outside the language/audio directories:

```text
data/metadata/<locale>/<dataset_id>/
  provenance.json
  validated.tsv, invalidated.tsv, other.tsv, ...
  matched_clips.csv
  unmatched_clips.csv
  summary.json
  download_state.json                 # network progress
  .archive.tar.gz.part                # only while recovery is incomplete
```

After a complete download, matching runs automatically. To rerun it offline
after more clips have arrived, or inspect already recovered tables:

```bash
python3 data/download_common_voice_metadata.py --languages en --match-only
```

The join uses each original MP3 basename and the TSV's `path`; it never guesses
speaker identity from filename numbers. Large tables are streamed and only
rows relevant to existing clips are retained. MP3 contents are not opened.

- `matched_clips.csv` contains **every existing MP3**, including unmatched ones,
  with its status, anonymous `client_id` as `speaker_id`, normalized language
  label, validation category, official split membership, duration if available,
  and original TSV fields under `metadata_` column names.
- `unmatched_clips.csv` contains clips with missing metadata, missing speaker
  IDs, or conflicting metadata. Invalidated and unreviewed clips can match
  successfully but are marked as unsuitable for the validated training subset
  in `matched_clips.csv`.
- `summary.json` answers whether all existing clips have consistent metadata
  (`all_clips_matched`), have speaker IDs (`all_clips_have_speakers`), and have
  validated, conflict-free metadata with speaker IDs (`all_clips_ready`). The
  last flag covers **metadata readiness only**, not audio quality checks.
  Missing durations are reported separately and do not prevent metadata
  readiness. `audio_download_state_verified` indicates whether original audio
  download state verified the manifest's dataset ID; without it, release identity
  relies on the supplied manifest.

Rows for clips not downloaded locally are counted separately; they are expected
because your MP3 collection is a subset of the original dataset. Repeated rows
across `validated.tsv` and an official split are merged. Conflicting speaker,
language, sentence, validation category, duration, or multiple official split
assignments are reported rather than silently choosing a record. Do not use the
official split column as a newly audited cross-language speaker split without
checking it first.

To use an archive already saved locally, without credentials or HTTP requests:

```bash
python3 data/download_common_voice_metadata.py --languages en \
  --local-archive /path/to/the-original-english-release-27.tar.gz
```

Select exactly one language and ensure this is the original release archive;
the local file is not cryptographically authenticated against Mozilla. The
script verifies locale directories and TSV headers and records per-file hashes.
It refuses to relabel existing metadata with different provenance. Exit codes
are `0` for a completed operation (check the match report for data issues), `1`
for an error, `2` for an incomplete bounded batch, and `130` for Ctrl+C.

Downloaded data, metadata, caches, and credentials remain ignored by Git;
Python helpers, tests, this README, and the pinned dataset-ID manifest are
allowlisted so the workflow can be shared with teammates.

## Build the training manifest and fixed splits

After recovering metadata, run from the project root:

```bash
python3 data/build_training_manifest.py
```

This stage uses Python 3.10+ and the standard library. It reads the exact dataset
manifest and `matched_clips.csv` reports, verifies that those reports cover the
current MP3 inventory, and keeps validated, conflict-free entries with real
anonymous speaker IDs. The default minimum of one second uses the original
metadata duration, before trimming or resampling. Matching reports with changed
or missing files must be regenerated using the metadata script's `--match-only`.

Eligible MP3s are checked for empty/unreadable files and hashed with SHA-256.
Same-language files with identical bytes are deduplicated; conflicting language
labels on identical files are quarantined. Speakers associated with identical
audio are linked into one group before deduplication/quarantine. The splitter
assigns whole groups globally, including speakers present in multiple languages,
and targets **80/10/10 train/validation/test clip proportions per language**.
The seed is zero by default. Group constraints take priority over exact ratios.

Generated outputs:

| File | Purpose |
| --- | --- |
| `data/manifest.csv` | One shared input manifest for all three feature/model branches |
| `data/preparation/report.json` | Dataset version, settings, source fingerprints, exclusions, language/split counts, duration distributions, and overlap checks |
| `data/preparation/excluded_clips.csv` | Excluded source clips with explicit reasons; originals remain on disk |
| `data/preparation/speaker_splits.csv` | Saved speaker/group assignments, including multilingual identities |
| `data/preparation/versions/<manifest_id>/` | Versioned copies of the manifest and reports |

Clip IDs derive from dataset ID plus original filename, independent of row order
or split. The manifest retains real speaker IDs, source/release, original
duration, optional sentence/accent metadata, group ID, file size, and audio hash.
Paths are relative to `notebooks/`, matching the existing feature extractor.
`accent_set` is left blank rather than presenting a release label as an accent.
The `test` split here is **held-out Common Voice** audio; personal recordings
remain a separate external test and future prediction input.

For the same inputs/configuration, rerunning preserves the manifest version and
assignments. Changed inputs or settings cannot silently replace a frozen
manifest. Intentional replacement requires `--overwrite`; previous version
directories remain available. Configurable options include `--dataset-manifest`,
`--data-dir`, `--output`, `--seed`, `--ratios TRAIN VAL TEST`, and `--min-seconds`.
Regenerate feature caches whenever the manifest or preprocessing version changes.

The orchestration notebook `notebooks/dataset_builder.ipynb` calls the same
builder and displays language/split counts. Its display cells require pandas;
the command above does not. The old filename-based speaker guessing and
sequential clip IDs have been removed.

**This is a metadata and file audit, not decoded audio quality validation.**
The report records `audio_decode_checked=false`. SHA-256 detects exact byte
duplicates, but does not detect every re-encoding or validate speech, silence,
clipping, or post-trim durations. The decoded-audio and feature stages below
consume this frozen source manifest without changing its split assignments.

## Prepare model inputs and the feature bundle

The scientific runtime is pinned in the project-root `pyproject.toml` and
`uv.lock`. The downloader and manifest builder above remain standard-library
tools; waveform processing and feature extraction use a separate Python 3.11
environment:

```bash
UV_PROJECT_ENVIRONMENT=.venv-preprocess UV_CACHE_DIR=.cache/uv \
  uv sync --locked --python 3.11
.venv-preprocess/bin/python data/preprocess_dataset.py
```

Run from the project root. The pipeline prepares audio, extracts both MFCC
representations and frozen XLS-R embeddings, validates their alignment, and
publishes `data/preprocessing_current.json` only when the full bundle passes.
Rerun the same command to resume verified caches. The source MP3s and
`data/manifest.csv` remain unchanged. Personal recordings are not added to this
pipeline; they remain a future prediction input and external test.

### Current processing status

The full audio and feature stages have completed successfully. All five feature
artifacts passed full SHA-256, shape, ID, and numeric checks, including every
MFCC frame sequence. The validated active bundle is published at
`data/preprocessing_current.json`; the notebooks use this completion boundary.

| Stage | Current evidence |
| --- | --- |
| Metadata matching | All 83,141 existing MP3s matched; real anonymous speaker IDs available |
| Frozen source manifest | 74,417 validated clips; global speaker-separated splits saved |
| Decoded audio preparation | 74,226 accepted; 191 excluded for duration below one second after trimming |
| MFCC extraction | Completed for all 74,226 prepared clips, including all 149 chunks and the final frame archive |
| XLS-R extraction and bundle publication | All 149 chunks complete; verified `(74226, 25, 1024)` array and active bundle published |
| Model training and personal-recording evaluation | Not yet run |

The completed audio profile is `audio_4b98e55f54d38f4a98c93fb7`. It contains
59,377 training, 7,431 validation, and 7,418 Common Voice test clips, with all six
languages in every partition. All surviving clips retain their original split.
There are zero speaker/group overlaps and zero identical prepared waveforms
across splits. The model-input audio totals approximately 79.95 hours.

### Shared waveform preparation

`src/audio.py` supplies the same deterministic preparation function for this
pipeline and future new-recording prediction:

- Decode audio, downmix to mono, and resample to 16 kHz float32 using `soxr_hq`.
- Trim only leading/trailing low-energy regions at 40 dB below the clip's
  reference, retaining up to 150 ms of context at each edge. Internal pauses stay.
- Reject decode failures, nonfinite samples, near-zero/constant signals, and
  inputs shorter than one second after trimming. No artificial padding is used
  to turn a failed clip into a training example.
- Center-crop unusually long recordings to a maximum of ten seconds. Record
  raw, trimmed, and final input durations and offsets separately.
- Record clipping and large DC-offset warnings, without automatically deleting
  these recordings or applying denoising, amplitude scaling, pitch shifts, time
  stretching, or augmentation.

The full audio run found 593 clipping warnings and eight DC-offset warnings;
these clips were retained. All 191 exclusions were for short post-trim audio.
These are reproducible signal checks, not a learned speech detector or proof
that every recording is correctly pronounced. Human listening and the later
personal-recording test still matter.

Audio decoding uses spawned worker processes. This isolates native MPEG
decoder state after concurrent threaded decoding caused crashes on this Mac;
the process-based full run completed. Calls into the shared decoder are also
serialized within a process for future threaded callers.

Prepared outputs are stored under:

```text
data/preprocessed/<preprocessing_id>/
  profile.json
  manifest.csv
  report.json
  audio_audit.csv
  excluded_clips.csv
  quality_summary.png
  audio/<clip_id>.npy
  cache/<clip_id>.json
```

The prepared manifest's `path` is an already processed NPY waveform. It retains
`raw_path`, original metadata duration, real speaker/group/split IDs, actual
model-input duration, sample rate, source SHA-256, and prepared-file SHA-256.
Feature stages must load this waveform directly, without trimming it again.
The profile binds source manifest, selected IDs, audio settings, implementation,
and runtime versions. Resume checks verify source bytes and cached waveforms;
changed or corrupt data cannot be silently reused.

For a representative audio-only pilot, or to resume that stage independently:

```bash
.venv-preprocess/bin/python data/prepare_audio.py --limit 36 --workers 4
.venv-preprocess/bin/python data/prepare_audio.py --workers 4
```

The pilot covers every language/split cell and has a separate profile from the
full dataset. It cannot replace the full-run bundle.

### Model-specific features

| Branch | Output per accepted clip | Storage |
| --- | --- | --- |
| KNN | Means/stds of 40 MFCCs plus their first-order deltas: 160 values | `pooled_features.npy`, float32 |
| BiLSTM | Unnormalized frame sequence with 40 MFCC coefficients per frame | `frame_features.npz`, float16, keyed by clip ID |
| XLS-R + logistic regression | Masked time mean for all 25 returned hidden-state slots, each 1,024 values | `xlsr_features.npy`, float16 |

MFCCs use a 400-sample FFT and 160-sample hop at 16 kHz. Per-clip BiLSTM
normalization happens later during training; applying it before KNN pooling
would remove the intended mean/std information. Scalers for KNN and logistic
regression are fitted only on training rows.

XLS-R uses `facebook/wav2vec2-xls-r-300m` at immutable checkpoint revision
`1a640f32ac3e39899438a2931f9924c02f080a54`. It runs in evaluation/inference mode and is not fine-tuned. The
checkpoint feature extractor performs its own waveform normalization. Attention
masks exclude batch padding from the encoder and pooled vectors. CPU, CUDA,
and Apple MPS extraction are supported. The orchestrator's automatic policy
uses float16 on CUDA/MPS and float32 on CPU; it defaults to batches of up to 16
clips/128 seconds and chunks of 500. The chosen device, precision, batch policy,
and checkpoint revision are recorded in the run identity.

Feature extraction writes resumable chunks and verifies their source waveform
hashes, IDs, settings, and checksums. Final arrays are assembled without loading
the whole dataset into memory. The completed feature directory is
`features/<preprocessing_id>/`, identified by `data/preprocessing_current.json`.
It contains the feature manifest, MFCC/XLS-R ID arrays, feature arrays,
`class_mapping.json`, and `preprocessing_report.json`; follow the paths in the
active pointer rather than guessing a cache directory. Old smoke tests and
other profiles remain separate. The full offline suite has 192 passing tests;
an 18-clip CPU pilot also completed the one-command pipeline end to end.

`notebooks/extract_features.ipynb` now inspects the completed bundle; it does not
generate a 20-clip cache. `notebooks/train_eval.ipynb` defaults to real bundle
features (`FAKE_DATA=False`), keeps final tests disabled (`RUN_TEST=False`), and
loads large arrays lazily. Completion of preprocessing does not run training.

The saved default policy is in `configs/preprocessing.json`. The orchestrator
accepts `--manifest`, `--config`, `--prepared-root`, `--feature-root`,
`--audio-workers`, `--mfcc-workers`, `--device auto|cpu|cuda|mps`,
`--dtype auto|float32|float16`, `--batch-size`, and a representative `--limit`.
The default audio and MFCC worker counts are eight. For an end-to-end pilot:

```bash
.venv-preprocess/bin/python data/preprocess_dataset.py --limit 36
```

A pilot writes a separate smoke report and never changes the active full
bundle. Changing waveform settings creates another audio profile. Changing
XLS-R precision, batch settings, device, or checkpoint requires a fresh feature
location, for example `--feature-root features/alternative`; an incompatible
existing cache is rejected instead of silently overwritten.
