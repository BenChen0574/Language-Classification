"""Terminal training orchestration over the published, speaker-separated bundle.

The test split is accessed only by evaluate_run(), never by model selection.
Classical searches checkpoint after candidates; LSTM checkpoints after epochs.
"""
from __future__ import annotations

import contextlib
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import tempfile
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score, top_k_accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.preprocessing_bundle import load_bundle
from src.training_monitor import TerminalMonitor

SCHEMA_VERSION = 1
MODEL_NAMES = {"knn", "lr", "lstm"}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as output:
            temporary = Path(output.name)
            json.dump(value, output, indent=2, sort_keys=True, allow_nan=False)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def default_config(project_root=None):
    root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
    return read_json(root / "configs/training.json")


def validate_config(config):
    config = copy.deepcopy(config)
    if set(config) != {"seed", "cpu_threads", "models", "knn", "lr", "lstm"}:
        raise ValueError("Training config must contain seed, cpu_threads, models, knn, lr, lstm.")
    for key in ("seed", "cpu_threads"):
        if type(config[key]) is not int or config[key] < (0 if key == "seed" else 1):
            raise ValueError(f"Invalid {key}.")
    if (not isinstance(config["models"], list) or not config["models"]
            or len(config["models"]) != len(set(config["models"]))
            or not set(config["models"]) <= MODEL_NAMES):
        raise ValueError("models must be a nonempty unique list of knn, lr, lstm.")
    knn, lr, lstm = config["knn"], config["lr"], config["lstm"]
    if (set(knn) != {"neighbors", "metrics", "n_jobs"}
            or not knn["neighbors"] or any(type(k) is not int or k < 1 for k in knn["neighbors"])
            or not knn["metrics"] or not set(knn["metrics"]) <= {"euclidean", "cosine"}
            or type(knn["n_jobs"]) is not int or knn["n_jobs"] == 0 or knn["n_jobs"] < -1):
        raise ValueError("Invalid KNN search settings.")
    if (set(lr) != {"layers", "c_values", "layer_max_iter", "max_iter"}
            or not lr["layers"] or len(lr["layers"]) != len(set(lr["layers"]))
            or any(type(i) is not int or not 0 <= i < 25 for i in lr["layers"])
            or not lr["c_values"] or any(not np.isfinite(c) or c <= 0 for c in lr["c_values"])
            or any(type(lr[k]) is not int or lr[k] < 1 for k in ("layer_max_iter", "max_iter"))):
        raise ValueError("Invalid logistic-regression search settings.")
    expected = {"device", "batch_size", "max_epochs", "patience", "learning_rate", "hidden", "layers",
                "dropout", "crop_min_seconds", "crop_max_seconds", "frame_cache", "bucket_by_length"}
    if set(lstm) != expected:
        raise ValueError(f"LSTM settings must contain exactly {sorted(expected)}.")
    if lstm["device"] not in {"auto", "cpu", "mps", "cuda"} or lstm["frame_cache"] not in {"memory", "lazy"}:
        raise ValueError("Invalid LSTM device or frame cache.")
    if type(lstm["bucket_by_length"]) is not bool:
        raise ValueError("bucket_by_length must be true or false.")
    if any(type(lstm[k]) is not int or lstm[k] < 1 for k in ("batch_size", "max_epochs", "patience", "hidden", "layers")):
        raise ValueError("LSTM integer settings must be positive.")
    numeric = [lstm[k] for k in ("learning_rate", "dropout", "crop_min_seconds", "crop_max_seconds")]
    if (not all(np.isfinite(v) for v in numeric) or lstm["learning_rate"] <= 0
            or not 0 <= lstm["dropout"] < 1
            or not 0 <= lstm["crop_min_seconds"] <= lstm["crop_max_seconds"] <= 10
            or (lstm["crop_min_seconds"] == 0) != (lstm["crop_max_seconds"] == 0)):
        raise ValueError("Invalid LSTM learning rate/dropout/crop settings.")
    return config


def pilot_config(config):
    config = copy.deepcopy(config)
    config["knn"]["neighbors"] = [1, 3, 5]
    config["lr"]["layers"] = [0, 12, 24]
    config["lr"]["c_values"] = [0.1, 1]
    config["lstm"]["max_epochs"] = 1
    return config


def select_indices(manifest, languages, pilot, seed):
    rng = np.random.default_rng(seed)
    result = {}
    for split, per_language in (("train", 32), ("val", 8)):
        indices = np.flatnonzero(manifest["split"].to_numpy() == split)
        if pilot:
            chosen = []
            for language in languages:
                available = indices[manifest.iloc[indices]["lang"].to_numpy() == language]
                chosen.extend(rng.choice(available, min(per_language, len(available)), replace=False).tolist())
            indices = np.asarray(sorted(chosen), dtype=np.int64)
        if set(manifest.iloc[indices]["lang"]) != set(languages):
            raise ValueError(f"Every language must occur in the {split} partition.")
        result[split] = indices
    return result


def metric_summary(y_true, probabilities, languages):
    probabilities = np.asarray(probabilities)
    if (probabilities.shape != (len(y_true), len(languages)) or not np.isfinite(probabilities).all()
            or (probabilities < 0).any() or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-4)):
        raise ValueError("Classifier returned invalid probabilities or class order/shape.")
    predictions = probabilities.argmax(axis=1)
    labels = np.arange(len(languages))
    recalls = recall_score(y_true, predictions, labels=labels, average=None, zero_division=0)
    top2 = (top_k_accuracy_score(y_true, probabilities, k=2, labels=labels)
            if len(languages) > 2 else 1.0)
    return {"accuracy": float(accuracy_score(y_true, predictions)),
            "macro_f1": float(f1_score(y_true, predictions, labels=labels, average="macro", zero_division=0)),
            "top2_accuracy": float(top2), "count": len(y_true),
            "per_language_recall": dict(zip(languages, map(float, recalls))),
            "confusion_matrix": confusion_matrix(y_true, predictions, labels=labels).tolist()}


def bundle_identity(bundle):
    return {key: bundle[key] for key in ("preprocessing_id", "source_manifest_sha256", "prepared_manifest_sha256",
            "class_mapping_sha256", "artifact_hashes", "metadata_sha256", "xlsr_revision")}


def implementation_identity():
    root = Path(__file__).resolve().parent
    return {name: sha256_file(root / name) for name in ("training.py", "training_lstm.py")}


def runtime_identity():
    return {"python": platform.python_version(), **{name: version(name) for name in
            ("numpy", "scipy", "scikit-learn", "torch", "joblib")}}


@contextlib.contextmanager
def run_lock(run_dir):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / ".lock").open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("This run is already being trained or evaluated by another process.") from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def save_artifact(run_dir, relative, value):
    path = Path(run_dir) / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        joblib.dump(value, temporary, compress=0)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return {"path": str(relative), "sha256": sha256_file(path)}


def checked_artifact(run_dir, record):
    root = Path(run_dir).resolve()
    path = (root / record["path"]).resolve()
    if not path.is_relative_to(root) or not path.is_file() or sha256_file(path) != record["sha256"]:
        raise ValueError("Saved model artifact is missing, modified, or outside its run directory.")
    return path


def _search_state(path, identity):
    if path.exists():
        state = read_json(path)
        if state["identity"] != identity:
            raise ValueError("Search state belongs to another run identity.")
        return state
    return {"identity": identity, "candidates": [], "best": None}


def _fit_candidate(pipeline, train_x, train_y, val_x, val_y, languages):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        pipeline.fit(train_x, train_y)
    if not np.array_equal(pipeline.classes_, np.arange(len(languages))):
        raise ValueError("Fitted classifier classes do not match the published label mapping.")
    metrics = metric_summary(val_y, pipeline.predict_proba(val_x), languages)
    classifier = pipeline.named_steps["classifier"]
    metrics["convergence_warnings"] = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    metrics["n_iter"] = getattr(classifier, "n_iter_", np.asarray([], dtype=int)).tolist()
    return metrics


def train_classical(name, features, train_idx, val_idx, y, languages, config, run_dir, identity, monitor):
    """Resume a candidate search without accessing any test feature rows."""
    state_path = Path(run_dir) / f"{name}_search.json"
    state = _search_state(state_path, identity)
    if state["best"]:
        checked_artifact(run_dir, state["best"]["artifact"])
    candidates = []
    if name == "knn":
        candidates = [{"metric": metric, "k": k} for metric in config["knn"]["metrics"]
                      for k in config["knn"]["neighbors"]]
        if any(c["k"] > len(train_idx) for c in candidates):
            raise ValueError("KNN neighbor count exceeds the selected training population.")
    else:
        candidates = [{"phase": "layer", "layer": layer, "C": 1.0} for layer in config["lr"]["layers"]]
    max_candidates = len(candidates) + (len(config["lr"]["c_values"]) if name == "lr" else 0)
    # A separate query for each k preserves sklearn's boundary-tie behavior.
    index = 0
    while index < max_candidates:
        if name == "lr" and index == len(config["lr"]["layers"]):
            layer_rows = state["candidates"][:index]
            best_layer_row = max(layer_rows, key=lambda row: row["metrics"]["accuracy"])
            candidates += [{"phase": "C", "layer": best_layer_row["settings"]["layer"], "C": c}
                           for c in config["lr"]["c_values"]]
        settings = candidates[index]
        if index < len(state["candidates"]):
            if state["candidates"][index]["settings"] != settings:
                raise ValueError("Completed candidate settings disagree with this search.")
            index += 1
            continue
        monitor.update(stage=f"{name.upper()} search", completed=index, total=max_candidates,
                       epoch=None, max_epochs=None, loss=None, unit="candidates",
                       detail=f"Fitting {settings}; inner iterations are not reported")
        started = time.monotonic()
        if name == "knn":
            train_x, val_x = features[train_idx], features[val_idx]
            estimator = KNeighborsClassifier(n_neighbors=settings["k"], metric=settings["metric"],
                                             n_jobs=config["knn"]["n_jobs"])
        else:
            layer = settings["layer"]
            train_x = features[train_idx, layer, :].astype(np.float32)
            val_x = features[val_idx, layer, :].astype(np.float32)
            estimator = LogisticRegression(C=settings["C"], class_weight="balanced", random_state=config["seed"],
                max_iter=config["lr"]["layer_max_iter"] if settings["phase"] == "layer" else config["lr"]["max_iter"])
        pipeline = Pipeline([("scaler", StandardScaler()), ("classifier", estimator)])
        with threadpool_limits(limits=config["cpu_threads"]):
            metrics = _fit_candidate(pipeline, train_x, y[train_idx], val_x, y[val_idx], languages)
        record = {"settings": settings, "metrics": metrics, "seconds": time.monotonic() - started}
        # C search chooses among C candidates, not against the earlier layer probes.
        first_c = name == "lr" and index == len(config["lr"]["layers"])
        if first_c or state["best"] is None or metrics["accuracy"] > state["best"]["metrics"]["accuracy"]:
            record["artifact"] = save_artifact(run_dir, f"models/{name}_candidate_{index:03}.joblib",
                {"pipeline": pipeline, "settings": settings, "languages": languages, "identity": identity, "model": name})
            state["best"] = record
        state["candidates"].append(record)
        atomic_json(state_path, state)
        monitor.event("candidate", model=name, index=index, **record)
        monitor.update(completed=index + 1, val_accuracy=metrics["accuracy"], val_macro_f1=metrics["macro_f1"],
                       detail=f"{settings}; saved candidate result" + ("; WARNING: solver did not converge" if metrics["convergence_warnings"] else ""))
        index += 1
        del pipeline, train_x, val_x
    monitor.log(f"{name.upper()} best validation accuracy={state['best']['metrics']['accuracy']:.4f}")
    return state["best"]


def _selection_ids(manifest, indices):
    return {split: manifest.iloc[rows]["clip_id"].astype(str).tolist() for split, rows in indices.items()}


def _validate_saved_run(run_dir, bundle):
    meta = read_json(Path(run_dir) / "run.json")
    if meta.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported training run format.")
    binding = meta["binding"]
    if binding.get("scope") not in {"pilot", "full"} or meta.get("scope") != binding["scope"]:
        raise ValueError("Saved run scope is invalid or changed.")
    if (binding["bundle"] != bundle_identity(bundle) or binding["runtime"] != runtime_identity()
            or binding["implementation"] != implementation_identity()
            or meta["identity"] != digest_json(binding)):
        raise ValueError("Dataset, training code, runtime, or saved configuration changed; start a new run.")
    validate_config(binding["config"])
    ids = read_json(Path(run_dir) / "split_ids.json")
    if digest_json(ids) != binding["selected_ids_sha256"]:
        raise ValueError("Saved training/validation selection changed.")
    mapping = read_json(Path(run_dir) / "class_mapping.json")
    if sha256_file(Path(run_dir) / "class_mapping.json") != bundle["class_mapping_sha256"]:
        raise ValueError("Saved class mapping changed.")
    manifest = pd.read_csv(bundle["feature_manifest"], usecols=["clip_id", "lang", "split"])
    if set(ids) != {"train", "val"}:
        raise ValueError("Saved selections must contain only training and validation IDs.")
    for split in ("train", "val"):
        chosen = ids[split]
        frozen = manifest.loc[manifest["split"].eq(split)]
        if (not isinstance(chosen, list) or not chosen or len(set(chosen)) != len(chosen)
                or not set(chosen) <= set(frozen["clip_id"].astype(str))
                or set(frozen.loc[frozen["clip_id"].astype(str).isin(chosen), "lang"]) != set(mapping["index_to_lang"])):
            raise ValueError("Saved selections cross partitions, repeat clips, or omit a language.")
        if binding["scope"] == "full" and set(chosen) != set(frozen["clip_id"].astype(str)):
            raise ValueError("A full run must use the complete frozen training/validation partitions.")
    return meta, ids, mapping


def run_training(project_root, run_dir, config=None, pilot=False, resume=False,
                 live=True, hardware=True, refresh_seconds=1, verify_features=False):
    root, run_dir = Path(project_root).resolve(), Path(run_dir).resolve()
    print("Checking the published preprocessing bundle...", flush=True)
    bundle = load_bundle(root, verify_hashes=verify_features)
    manifest = pd.read_csv(bundle["feature_manifest"])
    with run_lock(run_dir):
        if resume:
            meta, saved_ids, mapping = _validate_saved_run(run_dir, bundle)
            config = meta["binding"]["config"]
            if (run_dir / "test_metrics.json").exists():
                raise ValueError("This run has already been tested; start a new run for further training.")
            pilot = meta["scope"] == "pilot"
        else:
            if any(path.name != ".lock" for path in run_dir.iterdir()):
                raise ValueError("Run directory is not empty. Use --resume or choose a new --run-dir.")
            config = validate_config(config or default_config(root))
            if pilot:
                config = validate_config(pilot_config(config))
            mapping = read_json(bundle["class_mapping"])
            indices = select_indices(manifest, mapping["index_to_lang"], pilot, config["seed"])
            saved_ids = _selection_ids(manifest, indices)
            binding = {"bundle": bundle_identity(bundle), "config": config, "runtime": runtime_identity(),
                       "implementation": implementation_identity(), "selected_ids_sha256": digest_json(saved_ids),
                       "scope": "pilot" if pilot else "full"}
            meta = {"schema_version": SCHEMA_VERSION, "created_at": utc_now(), "scope": binding["scope"],
                    "identity": digest_json(binding), "binding": binding, "bundle": bundle}
            atomic_json(run_dir / "split_ids.json", saved_ids)
            (run_dir / "class_mapping.json").write_bytes(Path(bundle["class_mapping"]).read_bytes())
            atomic_json(run_dir / "run.json", meta)
        languages = mapping["index_to_lang"]
        id_lookup = dict(zip(manifest["clip_id"].astype(str), range(len(manifest))))
        indices = {split: np.array([id_lookup[clip] for clip in saved_ids[split]], dtype=np.int64) for split in ("train", "val")}
        for split, rows in indices.items():
            if not manifest.iloc[rows]["split"].eq(split).all():
                raise ValueError("Saved selections cross the frozen partitions.")
            if len(set(saved_ids[split])) != len(rows):
                raise ValueError("Saved selections contain duplicate clip IDs.")
            if set(manifest.iloc[rows]["lang"]) != set(languages):
                raise ValueError("Saved selections do not cover every language.")
            if not pilot and set(rows) != set(np.flatnonzero(manifest["split"].to_numpy() == split)):
                raise ValueError("A full run must use the complete frozen training/validation partitions.")
        y = manifest["lang"].map(mapping["lang_to_index"]).to_numpy(dtype=np.int64)
        feature_dir = Path(bundle["feature_directory"])
        selection_path = run_dir / "selection.json"
        selection = read_json(selection_path) if selection_path.exists() else {"identity": meta["identity"], "models": {}}
        if selection["identity"] != meta["identity"]:
            raise ValueError("Model selection belongs to another run.")
        with TerminalMonitor(run_dir, refresh_seconds=refresh_seconds, enabled=live, hardware=hardware) as monitor:
            monitor.log(f"{meta['scope'].upper()} run: {run_dir}; train={len(indices['train'])}, val={len(indices['val'])}; test reserved")
            atomic_json(run_dir / "status.json", {"status": "running", "updated_at": utc_now()})
            try:
                for name in config["models"]:
                    if name in selection["models"]:
                        checked_artifact(run_dir, selection["models"][name]["artifact"])
                        monitor.log(f"Skipping completed {name.upper()} selection.")
                        continue
                    if name in {"knn", "lr"}:
                        filename = "pooled_features.npy" if name == "knn" else "xlsr_features.npy"
                        features = np.load(feature_dir / filename, mmap_mode="r", allow_pickle=False)
                        result = train_classical(name, features, indices["train"], indices["val"], y, languages,
                                                 config, run_dir, meta["identity"], monitor)
                        del features
                    else:
                        from src.training_lstm import train_lstm
                        lstm_config = {**config["lstm"], "seed": config["seed"], "cpu_threads": config["cpu_threads"]}
                        result = train_lstm(feature_dir / "frame_features.npz", np.asarray(saved_ids["train"]), y[indices["train"]],
                            np.asarray(saved_ids["val"]), y[indices["val"]], len(languages), lstm_config,
                            run_dir, meta["identity"], monitor, resume=resume and (run_dir / "last_lstm.pt").is_file())
                        checkpoint = Path(result["checkpoint"])
                        if not checkpoint.is_absolute():
                            checkpoint = run_dir / checkpoint
                        result["artifact"] = {"path": str(checkpoint.relative_to(run_dir)), "sha256": sha256_file(checkpoint)}
                    selection["models"][name] = result
                    atomic_json(selection_path, selection)
                atomic_json(run_dir / "status.json", {"status": "complete", "updated_at": utc_now(), "scope": meta["scope"]})
                monitor.event("training_complete", models=list(selection["models"]), scope=meta["scope"])
                monitor.update(stage="Training complete", completed=1, total=1, detail="Models saved. Held-out test remains reserved.")
            except BaseException as error:
                atomic_json(run_dir / "status.json", {"status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                            "updated_at": utc_now(), "error": str(error) or type(error).__name__})
                monitor.event("training_stopped", reason=type(error).__name__, message=str(error))
                raise
    return selection


def evaluate_run(project_root, run_dir, live=True, hardware=True, refresh_seconds=1, verify_features=False):
    root, run_dir = Path(project_root).resolve(), Path(run_dir).resolve()
    bundle = load_bundle(root, verify_hashes=verify_features)
    with run_lock(run_dir):
        meta, _, mapping = _validate_saved_run(run_dir, bundle)
        if meta["scope"] != "full":
            raise ValueError("Pilot runs cannot be used for final test evaluation.")
        if read_json(run_dir / "status.json")["status"] != "complete":
            raise ValueError("Finish training before evaluating the held-out test split.")
        selection = read_json(run_dir / "selection.json")
        if selection["identity"] != meta["identity"] or set(selection["models"]) != set(meta["binding"]["config"]["models"]):
            raise ValueError("Selected model set is incomplete or belongs to another run.")
        if (run_dir / "test_metrics.json").exists():
            cached = read_json(run_dir / "test_metrics.json")
            if cached.get("identity") != meta["identity"]:
                raise ValueError("Saved test report belongs to another run.")
            print("Returning the saved final test report; the test set was not evaluated again.", flush=True)
            return cached
        manifest = pd.read_csv(bundle["feature_manifest"])
        test_idx = np.flatnonzero(manifest["split"].to_numpy() == "test")
        languages = mapping["index_to_lang"]
        y_test = manifest.iloc[test_idx]["lang"].map(mapping["lang_to_index"]).to_numpy(dtype=np.int64)
        feature_dir = Path(bundle["feature_directory"])
        report = {"identity": meta["identity"], "scope": "Common Voice held-out test", "evaluated_at": utc_now(), "models": {}}
        predictions = manifest.iloc[test_idx][["clip_id", "lang", "speaker_id"]].copy()
        with TerminalMonitor(run_dir, refresh_seconds=refresh_seconds, enabled=live, hardware=hardware) as monitor:
            for index, (name, record) in enumerate(selection["models"].items()):
                monitor.update(stage=f"Final test: {name.upper()}", completed=index, total=len(selection["models"]), detail="Evaluating frozen selection")
                artifact_path = checked_artifact(run_dir, record["artifact"])
                if name == "lstm":
                    from src.training_lstm import predict_lstm
                    probabilities = predict_lstm(artifact_path, feature_dir / "frame_features.npz",
                        manifest.iloc[test_idx]["clip_id"].astype(str).to_numpy(), device=meta["binding"]["config"]["lstm"]["device"],
                        monitor=monitor)
                else:
                    artifact = joblib.load(artifact_path)
                    if artifact["identity"] != meta["identity"] or artifact["languages"] != languages:
                        raise ValueError("Saved classifier provenance or class mapping differs.")
                    filename = "pooled_features.npy" if name == "knn" else "xlsr_features.npy"
                    features = np.load(feature_dir / filename, mmap_mode="r", allow_pickle=False)
                    x = features[test_idx] if name == "knn" else features[test_idx, artifact["settings"]["layer"], :].astype(np.float32)
                    with threadpool_limits(limits=meta["binding"]["config"]["cpu_threads"]):
                        probabilities = artifact["pipeline"].predict_proba(x)
                    del features, x
                metrics = metric_summary(y_test, probabilities, languages)
                report["models"][name] = metrics
                predictions[f"{name}_prediction"] = np.asarray(languages)[probabilities.argmax(axis=1)]
                for column, language in enumerate(languages):
                    predictions[f"{name}_p_{language}"] = probabilities[:, column]
                monitor.event("test_model", model=name, metrics=metrics)
                monitor.log(f"{name.upper()} test accuracy={metrics['accuracy']:.4f}, macro-F1={metrics['macro_f1']:.4f}")
            temporary = run_dir / ".test_predictions.csv.tmp"
            predictions.to_csv(temporary, index=False)
            temporary.replace(run_dir / "test_predictions.csv")
            atomic_json(run_dir / "test_metrics.json", report)
            monitor.update(stage="Final test complete", completed=len(selection["models"]), total=len(selection["models"]), detail="Results saved")
    return report
