"""Packed MFCC BiLSTM training with portable, atomic epoch checkpoints.

Checkpoint files are pickle-based PyTorch artifacts and must only be loaded from
trusted local runs. Raw frame caches stay on CPU; padded minibatches use the
selected accelerator. Interruptions resume from the last completed epoch.
"""

from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence


DEFAULTS = {
    "batch_size": 32, "max_epochs": 50, "patience": 5,
    "learning_rate": .001, "hidden": 256, "layers": 2, "dropout": .3,
    "crop_min_seconds": 2., "crop_max_seconds": 8., "seed": 0,
    "device": "auto", "cpu_threads": 8, "frame_cache": "memory",
    "bucket_by_length": False,
}


class BiLSTM(nn.Module):
    """Notebook architecture: packed bidirectional LSTM and masked mean pooling."""

    def __init__(self, n_input=40, hidden=256, n_classes=6, layers=2, dropout=.3):
        super().__init__()
        self.lstm = nn.LSTM(n_input, hidden, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout if layers > 1 else 0.)
        self.output = nn.Linear(hidden * 2, n_classes)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True)
        mask = torch.arange(out.size(1), device=out.device)[None, :] < lengths[:, None].to(out.device)
        pooled = (out * mask.unsqueeze(-1)).sum(dim=1) / lengths[:, None].to(out.device)
        return self.output(pooled)


def select_device(requested="auto"):
    if requested not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError("device must be auto, cpu, cuda, or mps")
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable.")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is unavailable in this process.")
    return requested


def _configuration(config):
    result = {**DEFAULTS, **config}
    for key in ("batch_size", "max_epochs", "patience", "hidden", "layers", "cpu_threads"):
        if not isinstance(result[key], int) or isinstance(result[key], bool) or result[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    if not np.isfinite(result["learning_rate"]) or result["learning_rate"] <= 0:
        raise ValueError("learning_rate must be finite and positive.")
    if not 0 <= result["dropout"] < 1:
        raise ValueError("dropout must be in [0, 1).")
    low, high = result["crop_min_seconds"], result["crop_max_seconds"]
    if not np.isfinite([low, high]).all() or low < 0 or high < low or (low == 0) != (high == 0):
        raise ValueError("Cropping requires 0 < crop_min_seconds <= crop_max_seconds, or both zero.")
    if result["frame_cache"] not in {"memory", "lazy"}:
        raise ValueError("frame_cache must be memory or lazy.")
    return result


class FrameStore:
    """One-process NPZ access, optionally preloaded in stored precision."""

    def __init__(self, path, ids, mode="memory", monitor=None):
        self.archive = np.load(path, allow_pickle=False)
        self.cache = None
        ids = list(dict.fromkeys(str(value) for value in ids))
        if not set(ids) <= set(self.archive.files):
            self.close()
            raise ValueError("Requested clips are absent from the frame archive.")
        if mode == "memory":
            self.cache = {}
            if monitor is not None:
                monitor.update(stage="BiLSTM: caching frames", completed=0, total=len(ids), detail=mode)
            try:
                for i, clip_id in enumerate(ids):
                    self.cache[clip_id] = self._checked(self.archive[clip_id], clip_id)
                    if monitor is not None and (i % 100 == 0 or i + 1 == len(ids)):
                        monitor.update(completed=i + 1, total=len(ids))
            except BaseException:
                self.close()
                raise
            self.archive.close()
            self.archive = None
        elif mode != "lazy":
            self.close()
            raise ValueError("frame_cache must be memory or lazy.")

    @staticmethod
    def _checked(x, clip_id):
        if x.ndim != 2 or x.shape[1] != 40 or len(x) < 1 or not np.isfinite(x).all():
            raise ValueError(f"Invalid MFCC frames for {clip_id}.")
        return x

    def __getitem__(self, clip_id):
        clip_id = str(clip_id)
        return self.cache[clip_id] if self.cache is not None else self._checked(self.archive[clip_id], clip_id)

    def close(self):
        if getattr(self, "archive", None) is not None:
            self.archive.close()
            self.archive = None


def make_batch(store, ids, labels, config, rng=None):
    sequences = []
    for clip_id in ids:
        x = store[clip_id].astype(np.float32)
        if rng is not None and config["crop_max_seconds"] > 0:
            frames = max(1, int(rng.uniform(config["crop_min_seconds"], config["crop_max_seconds"]) * 100))
            if len(x) > frames:
                start = int(rng.integers(0, len(x) - frames + 1))
                x = x[start:start + frames]
        x = (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-5)
        sequences.append(torch.from_numpy(x))
    return (pad_sequence(sequences, batch_first=True),
            torch.tensor([len(x) for x in sequences], dtype=torch.int64),
            torch.as_tensor(labels, dtype=torch.int64))


def _cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    return copy.deepcopy(value)


def _atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(value, stream)
            stream.flush()
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _rng_state(rng, device):
    state = {"numpy": rng.bit_generator.state, "torch": torch.get_rng_state()}
    if device == "mps" and hasattr(torch.mps, "get_rng_state"):
        state["mps"] = torch.mps.get_rng_state().cpu()
    elif device == "cuda":
        state["cuda"] = [value.cpu() for value in torch.cuda.get_rng_state_all()]
    return state


def _restore_rng(state, rng, device):
    rng.bit_generator.state = state["numpy"]
    torch.set_rng_state(state["torch"])
    if device == "mps" and "mps" in state:
        torch.mps.set_rng_state(state["mps"])
    elif device == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def _guard_config(config):
    # Extend the epoch budget and move a portable checkpoint across devices.
    return {key: value for key, value in config.items()
            if key not in {"max_epochs", "device", "cpu_threads", "frame_cache"}}


def _best_checkpoint(saved):
    return {"schema_version": saved["schema_version"], "identity": saved["identity"],
            "config": saved["config"], "n_classes": saved["n_classes"],
            "epoch": saved["best_epoch"], "best_accuracy": saved["best_accuracy"],
            "best_macro_f1": saved["best_macro_f1"], "model_state": saved["best_model_state"]}


def _probabilities(model, store, ids, config, device, monitor=None, stage="BiLSTM: validation"):
    model.eval()
    chunks = []
    if monitor is not None:
        monitor.update(stage=stage, completed=0, total=len(ids))
    with torch.inference_mode():
        for start in range(0, len(ids), config["batch_size"]):
            batch_ids = ids[start:start + config["batch_size"]]
            x, lengths, _ = make_batch(store, batch_ids, np.zeros(len(batch_ids), dtype=np.int64), config)
            probs = torch.softmax(model(x.to(device), lengths), dim=1).cpu().numpy()
            if not np.isfinite(probs).all():
                raise ValueError("BiLSTM produced nonfinite probabilities.")
            chunks.append(probs)
            if monitor is not None:
                monitor.update(completed=min(start + len(batch_ids), len(ids)), total=len(ids))
    return np.concatenate(chunks)


def train_lstm(frames_path, train_ids, train_y, val_ids, val_y, n_classes,
               config, run_dir, identity, monitor, resume=False):
    """Train and return best validation metrics; never reads held-out test IDs."""
    config = _configuration(config)
    train_ids, val_ids = np.asarray(train_ids).astype(str), np.asarray(val_ids).astype(str)
    train_y, val_y = np.asarray(train_y, dtype=np.int64), np.asarray(val_y, dtype=np.int64)
    if not len(train_ids) or not len(val_ids) or len(train_ids) != len(train_y) or len(val_ids) != len(val_y):
        raise ValueError("Nonempty aligned training and validation examples are required.")
    if set(train_ids) & set(val_ids):
        raise ValueError("Training and validation clip IDs must not overlap.")
    if set(np.unique(train_y)) != set(range(n_classes)) or not set(np.unique(val_y)) <= set(range(n_classes)):
        raise ValueError("Training must cover every mapped class and validation labels must be valid.")
    device = select_device(config["device"])
    torch.set_num_threads(config["cpu_threads"])
    torch.manual_seed(config["seed"])
    rng = np.random.default_rng(config["seed"])
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path = run_dir / "last_lstm.pt", run_dir / "best_lstm.pt"
    model = BiLSTM(hidden=config["hidden"], n_classes=n_classes,
                   layers=config["layers"], dropout=config["dropout"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    class_weights = compute_class_weight("balanced", classes=np.arange(n_classes), y=train_y)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    epoch, best_acc, best_f1, best_epoch, stale = 0, -float("inf"), 0., 0, 0
    history, best_state = [], None
    if resume:
        if not last_path.is_file():
            raise ValueError("Cannot resume BiLSTM without last_lstm.pt.")
        saved = torch.load(last_path, map_location="cpu", weights_only=False)
        if (saved.get("identity") != identity or saved.get("n_classes") != n_classes
                or _guard_config(saved.get("config", {})) != _guard_config(config)):
            raise ValueError("BiLSTM checkpoint belongs to different data or training settings.")
        if saved["epoch"] > config["max_epochs"]:
            raise ValueError("max_epochs is below the checkpoint's completed epoch count.")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        # Optimizer state is loaded after parameters have moved to the target device.
        for state in optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor) and key != "step":
                    state[key] = value.to(device)
        epoch, best_acc, best_f1 = saved["epoch"], saved["best_accuracy"], saved["best_macro_f1"]
        best_epoch, stale, history = saved["best_epoch"], saved["stale_epochs"], saved["history"]
        best_state = saved.get("best_model_state")
        _restore_rng(saved["rng_state"], rng, device)
        if epoch > 0:
            if best_state is None:
                raise ValueError("The last BiLSTM checkpoint is missing its best model state.")
            # Last is the authoritative epoch boundary. Repair a missing best
            # file or undo an interrupted best/last pair from a newer epoch.
            _atomic_save(_best_checkpoint(saved), best_path)
        monitor.event("lstm_resume", completed_epochs=epoch, device=device)
    elif last_path.exists() or best_path.exists():
        raise ValueError("BiLSTM checkpoints already exist; resume or use a new run directory.")

    monitor.event("lstm_start", device=device, config=config, train_clips=len(train_ids), val_clips=len(val_ids))
    store = None

    def checkpoint():
        return {"schema_version": 1, "identity": identity, "config": config,
                "n_classes": n_classes, "epoch": epoch, "model_state": _cpu_tree(model.state_dict()),
                "optimizer_state": _cpu_tree(optimizer.state_dict()),
                "best_accuracy": best_acc, "best_macro_f1": best_f1,
                "best_epoch": best_epoch, "stale_epochs": stale, "history": history,
                "best_model_state": best_state,
                "rng_state": _rng_state(rng, device)}

    try:
        # An initial checkpoint makes Ctrl-C in the first epoch recoverable.
        if not resume:
            _atomic_save(checkpoint(), last_path)
        monitor.update(device=device, checkpoint=last_path.name)
        store = FrameStore(frames_path, np.concatenate([train_ids, val_ids]), config["frame_cache"], monitor)
        while epoch < config["max_epochs"] and stale < config["patience"]:
            started = time.perf_counter()
            model.train()
            order = rng.permutation(len(train_ids))
            if config["bucket_by_length"]:
                width = config["batch_size"] * 20
                blocks = [group[np.argsort([len(store[train_ids[i]]) for i in group], kind="stable")]
                          for group in (order[start:start + width] for start in range(0, len(order), width))]
                batches = [block[start:start + config["batch_size"]] for block in blocks
                           for start in range(0, len(block), config["batch_size"])]
                rng.shuffle(batches)
            else:
                batches = [order[start:start + config["batch_size"]]
                           for start in range(0, len(order), config["batch_size"])]
            monitor.update(stage="BiLSTM: training", completed=0, total=len(train_ids),
                           epoch=epoch + 1, max_epochs=config["max_epochs"], device=device, unit="clips")
            total_loss, seen = 0., 0
            for batch in batches:
                x, lengths, labels = make_batch(store, train_ids[batch], train_y[batch], config, rng)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(x.to(device), lengths), labels.to(device))
                if not torch.isfinite(loss).item():
                    raise ValueError("Nonfinite BiLSTM training loss; last complete epoch is preserved.")
                loss.backward()
                optimizer.step()
                seen += len(batch)
                total_loss += float(loss.detach().cpu()) * len(batch)
                monitor.update(completed=seen, total=len(train_ids), loss=total_loss / seen,
                               detail=f"{device} | batch {len(batch)}")
            probs = _probabilities(model, store, val_ids, config, device, monitor)
            pred = probs.argmax(axis=1)
            accuracy = float(accuracy_score(val_y, pred))
            macro_f1 = float(f1_score(val_y, pred, labels=np.arange(n_classes), average="macro", zero_division=0))
            sample_weights = class_weights[val_y]
            true_probabilities = np.clip(probs[np.arange(len(val_y)), val_y], np.finfo(np.float32).tiny, 1.)
            val_loss = float(np.average(-np.log(true_probabilities), weights=sample_weights))
            epoch += 1
            record = {"epoch": epoch, "train_loss": total_loss / seen, "val_accuracy": accuracy,
                      "val_macro_f1": macro_f1, "val_loss": val_loss, "seconds": time.perf_counter() - started}
            history.append(record)
            improved = accuracy > best_acc
            if improved:
                best_acc, best_f1, best_epoch, stale = accuracy, macro_f1, epoch, 0
                best_state = _cpu_tree(model.state_dict())
            else:
                stale += 1
            saved = checkpoint()
            # Last embeds the best weights, making this two-file publication
            # repairable if interrupted between atomic replacements.
            if improved:
                _atomic_save(_best_checkpoint(saved), best_path)
            _atomic_save(saved, last_path)
            monitor.event("lstm_epoch", **record, best_accuracy=best_acc, best_epoch=best_epoch)
            monitor.update(val_accuracy=accuracy, val_macro_f1=macro_f1, val_loss=val_loss,
                           checkpoint=last_path.name,
                           detail=f"best epoch {best_epoch}; patience {stale}/{config['patience']}")
        monitor.event("lstm_complete", completed_epochs=epoch, best_epoch=best_epoch,
                      val_accuracy=best_acc, val_macro_f1=best_f1)
    except KeyboardInterrupt:
        monitor.event("lstm_interrupted", resumable_epoch=epoch, checkpoint=str(last_path))
        raise
    finally:
        if store is not None:
            store.close()
    return {"val_accuracy": best_acc, "val_macro_f1": best_f1, "best_epoch": best_epoch,
            "completed_epochs": epoch, "checkpoint": str(best_path), "last_checkpoint": str(last_path),
            "stopped_early": stale >= config["patience"], "device": device, "history": history}


def predict_lstm(checkpoint, frames_path, ids, device="auto", batch_size=64,
                 monitor=None, stage="BiLSTM: prediction"):
    """Load a trusted saved best checkpoint and predict ordered clip IDs."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = _configuration({**saved["config"], "batch_size": batch_size})
    device = select_device(device)
    model = BiLSTM(hidden=config["hidden"], n_classes=saved["n_classes"],
                   layers=config["layers"], dropout=config["dropout"]).to(device)
    model.load_state_dict(saved["model_state"])
    ids = np.asarray(ids).astype(str)
    if not len(ids):
        return np.empty((0, saved["n_classes"]), dtype=np.float32)
    store = FrameStore(frames_path, ids, config["frame_cache"], monitor)
    try:
        return _probabilities(model, store, ids, config, device, monitor, stage)
    finally:
        store.close()
