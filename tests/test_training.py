"""Small isolated training runs exercise split isolation, recovery, and CLI wiring."""

import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

import train as cli
from src import training


class QuietMonitor:
    def __init__(self, *args, **kwargs):
        self.events = []
        self.updates = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def update(self, **fields):
        self.updates.append(fields)

    def event(self, kind, **fields):
        self.events.append((kind, fields))

    def log(self, message):
        pass


class GuardedFeatures:
    """Raise if selection ever attempts to index a held-out feature row."""

    def __init__(self, values, forbidden):
        self.values = values
        self.forbidden = set(forbidden)
        self.accessed = []

    def __getitem__(self, key):
        rows = np.asarray(key[0] if isinstance(key, tuple) else key).ravel()
        if self.forbidden.intersection(map(int, rows)):
            raise AssertionError("Training accessed held-out test features.")
        self.accessed.extend(map(int, rows))
        return self.values[key]


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.features = self.root / "features"
        self.features.mkdir()
        self.run_dir = self.root / "run"
        self.languages = ["de", "en", "fr"]
        rows = []
        for label, language in enumerate(self.languages):
            for split, count in (("train", 4), ("val", 2), ("test", 2)):
                for i in range(count):
                    rows.append({"clip_id": f"{language}_{split}_{i}", "lang": language,
                                 "speaker_id": f"speaker_{language}_{split}_{i}", "split": split})
        self.manifest = pd.DataFrame(rows)
        self.manifest_path = self.features / "manifest.csv"
        self.manifest.to_csv(self.manifest_path, index=False)
        self.indices = {split: np.flatnonzero(self.manifest["split"].eq(split))
                        for split in ("train", "val", "test")}
        self.y = self.manifest["lang"].map(dict(zip(self.languages, range(3)))).to_numpy()
        rng = np.random.default_rng(15)
        self.pooled = rng.normal(size=(len(rows), 160)).astype(np.float32)
        self.xlsr = rng.normal(size=(len(rows), 25, 1024)).astype(np.float16)
        # Deliberately shifted held-out features expose accidental scaler leakage.
        self.pooled[self.indices["val"]] += 200
        self.pooled[self.indices["test"]] += 500
        np.save(self.features / "pooled_features.npy", self.pooled)
        np.save(self.features / "xlsr_features.npy", self.xlsr)
        self.mapping_path = self.features / "class_mapping.json"
        training.atomic_json(self.mapping_path, {"index_to_lang": self.languages,
            "lang_to_index": dict(zip(self.languages, range(3)))})
        self.bundle = {"preprocessing_id": "fixture-profile", "source_manifest_sha256": "a" * 64,
            "prepared_manifest_sha256": training.sha256_file(self.manifest_path),
            "class_mapping_sha256": training.sha256_file(self.mapping_path),
            "artifact_hashes": {"pooled_features.npy": training.sha256_file(self.features / "pooled_features.npy"),
                                "xlsr_features.npy": training.sha256_file(self.features / "xlsr_features.npy")},
            "metadata_sha256": {"fixture": "b" * 64}, "xlsr_revision": "c" * 40,
            "feature_manifest": str(self.manifest_path), "feature_directory": str(self.features),
            "class_mapping": str(self.mapping_path)}
        self.config = training.default_config()
        self.config["models"] = ["knn"]
        self.config["cpu_threads"] = 1
        self.config["knn"] = {"neighbors": [1, 3], "metrics": ["euclidean"], "n_jobs": 1}
        self.config["lr"] = {"layers": [0, 1], "c_values": [0.1, 1], "layer_max_iter": 30, "max_iter": 30}
        self.config["lstm"].update(device="cpu", hidden=4, max_epochs=1, batch_size=2)
        self.addCleanup(patch.stopall)
        patch.object(training, "load_bundle", side_effect=lambda *args, **kwargs: copy.deepcopy(self.bundle)).start()
        patch.object(training, "TerminalMonitor", QuietMonitor).start()
        # Keep identities stable while independent agents finish implementation files.
        patch.object(training, "implementation_identity", return_value={"fixture": "implementation-v1"}).start()
        patch.object(training, "runtime_identity", return_value={"fixture": "runtime-v1"}).start()
        self.output = io.StringIO()
        self.output_context = contextlib.redirect_stdout(self.output)
        self.output_context.__enter__()
        self.addCleanup(self.output_context.__exit__, None, None, None)

    def run_training(self, **kwargs):
        return training.run_training(self.root, self.run_dir, config=self.config,
                                     live=False, hardware=False, **kwargs)

    def test_training_saves_reloadable_pipeline_with_training_only_scaler(self):
        selection = self.run_training()
        self.assertFalse((self.run_dir / "test_metrics.json").exists())
        artifact = joblib.load(training.checked_artifact(self.run_dir, selection["models"]["knn"]["artifact"]))
        expected_mean = self.pooled[self.indices["train"]].mean(axis=0, dtype=np.float64)
        np.testing.assert_allclose(artifact["pipeline"].named_steps["scaler"].mean_, expected_mean)
        self.assertEqual(artifact["languages"], self.languages)
        probabilities = artifact["pipeline"].predict_proba(self.pooled[self.indices["val"]])
        self.assertEqual(probabilities.shape, (6, 3))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        self.assertEqual(training.read_json(self.run_dir / "status.json")["status"], "complete")
        saved_ids = training.read_json(self.run_dir / "split_ids.json")
        self.assertEqual(set(saved_ids), {"train", "val"})

    def test_cli_executes_toy_training_and_writes_completed_run(self):
        config_path = self.root / "training.json"
        training.atomic_json(config_path, self.config)
        result = cli.main(["--config", str(config_path), "--run-dir", str(self.run_dir),
                           "--no-live", "--no-hardware"])
        self.assertEqual(result, 0)
        self.assertEqual(training.read_json(self.run_dir / "status.json")["status"], "complete")
        selection = training.read_json(self.run_dir / "selection.json")
        self.assertEqual(set(selection["models"]), {"knn"})
        self.assertFalse((self.run_dir / "test_metrics.json").exists())

    def test_classical_search_never_reads_test_rows_and_lr_selects_c_phase(self):
        for name, values in (("knn", self.pooled), ("lr", self.xlsr)):
            guarded = GuardedFeatures(values, self.indices["test"])
            result = training.train_classical(name, guarded, self.indices["train"], self.indices["val"],
                self.y, self.languages, self.config, self.root / name, "fixture", QuietMonitor())
            self.assertTrue(guarded.accessed)
            self.assertFalse(set(guarded.accessed) & set(self.indices["test"]))
            if name == "lr":
                self.assertEqual(result["settings"]["phase"], "C")
                rows = training.read_json(self.root / name / "lr_search.json")["candidates"]
                best_layer = max(rows[:2], key=lambda row: row["metrics"]["accuracy"])["settings"]["layer"]
                self.assertEqual(result["settings"]["layer"], best_layer)

    def test_candidate_resume_skips_committed_result_after_interruption(self):
        monitor = QuietMonitor()
        original = monitor.event

        def interrupt(kind, **fields):
            original(kind, **fields)
            if kind == "candidate":
                raise KeyboardInterrupt

        monitor.event = interrupt
        with self.assertRaises(KeyboardInterrupt):
            training.train_classical("knn", self.pooled, self.indices["train"], self.indices["val"],
                self.y, self.languages, self.config, self.run_dir, "fixture", monitor)
        self.assertEqual(len(training.read_json(self.run_dir / "knn_search.json")["candidates"]), 1)
        with patch.object(training, "_fit_candidate", wraps=training._fit_candidate) as fit:
            first = training.train_classical("knn", self.pooled, self.indices["train"], self.indices["val"],
                self.y, self.languages, self.config, self.run_dir, "fixture", QuietMonitor())
            self.assertEqual(fit.call_count, 1)
        with patch.object(training, "_fit_candidate", side_effect=AssertionError("Repeated completed candidate")):
            second = training.train_classical("knn", self.pooled, self.indices["train"], self.indices["val"],
                self.y, self.languages, self.config, self.run_dir, "fixture", QuietMonitor())
        self.assertEqual(first, second)

    def test_nonempty_runs_and_modified_model_artifacts_are_rejected(self):
        selection = self.run_training()
        with self.assertRaisesRegex(ValueError, "not empty"):
            self.run_training()
        path = training.checked_artifact(self.run_dir, selection["models"]["knn"]["artifact"])
        path.write_bytes(path.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "modified"):
            self.run_training(resume=True)

    def test_saved_config_and_bundle_changes_reject_resume(self):
        self.run_training()
        original = training.read_json(self.run_dir / "run.json")
        modified = copy.deepcopy(original)
        modified["binding"]["config"]["seed"] += 1
        training.atomic_json(self.run_dir / "run.json", modified)
        with self.assertRaisesRegex(ValueError, "changed"):
            self.run_training(resume=True)
        training.atomic_json(self.run_dir / "run.json", original)
        self.bundle["xlsr_revision"] = "d" * 40
        with self.assertRaisesRegex(ValueError, "changed"):
            self.run_training(resume=True)

    def test_full_scope_requires_complete_frozen_partitions_even_with_matching_digest(self):
        self.run_training()
        ids = training.read_json(self.run_dir / "split_ids.json")
        ids["train"].pop()
        meta = training.read_json(self.run_dir / "run.json")
        meta["binding"]["selected_ids_sha256"] = training.digest_json(ids)
        meta["identity"] = training.digest_json(meta["binding"])
        training.atomic_json(self.run_dir / "split_ids.json", ids)
        training.atomic_json(self.run_dir / "run.json", meta)
        with self.assertRaisesRegex(ValueError, "complete frozen"):
            training._validate_saved_run(self.run_dir, self.bundle)

    def test_knn_search_preserves_separate_query_behavior_for_equal_distance_ties(self):
        values = np.vstack([np.eye(8, dtype=np.float32), np.zeros((1, 8), dtype=np.float32)])
        labels = np.r_[np.arange(8) % 2, 0]
        config = copy.deepcopy(self.config)
        config["knn"]["neighbors"] = [1, 3, 5, 7]
        training.train_classical("knn", values, np.arange(8), np.array([8]), labels,
            ["de", "en"], config, self.run_dir, "ties", QuietMonitor())
        records = training.read_json(self.run_dir / "knn_search.json")["candidates"]
        # Truncating one max-k query can choose other equally distant labels.
        self.assertEqual([row["metrics"]["accuracy"] for row in records], [1., 1., 1., 1.])

    def test_pilot_cannot_evaluate_or_change_its_outer_scope(self):
        self.run_training(pilot=True)
        with self.assertRaisesRegex(ValueError, "Pilot"):
            training.evaluate_run(self.root, self.run_dir, live=False, hardware=False)
        meta = training.read_json(self.run_dir / "run.json")
        meta["scope"] = "full"
        training.atomic_json(self.run_dir / "run.json", meta)
        with self.assertRaisesRegex(ValueError, "scope"):
            training.evaluate_run(self.root, self.run_dir, live=False, hardware=False)

    def test_full_run_evaluates_saved_model_once_and_reserves_training_afterward(self):
        self.run_training()
        report = training.evaluate_run(self.root, self.run_dir, live=False, hardware=False)
        self.assertEqual(report["models"]["knn"]["count"], len(self.indices["test"]))
        predictions = pd.read_csv(self.run_dir / "test_predictions.csv")
        self.assertEqual(set(predictions["clip_id"]), set(self.manifest.iloc[self.indices["test"]]["clip_id"]))
        with patch.object(joblib, "load", side_effect=AssertionError("Repeated final test")):
            again = training.evaluate_run(self.root, self.run_dir, live=False, hardware=False)
        self.assertEqual(again, report)
        with self.assertRaisesRegex(ValueError, "already been tested"):
            self.run_training(resume=True)
        report["identity"] = "another-run"
        training.atomic_json(self.run_dir / "test_metrics.json", report)
        with self.assertRaisesRegex(ValueError, "identity|another run|belong"):
            training.evaluate_run(self.root, self.run_dir, live=False, hardware=False)

    def test_resuming_earlier_stage_starts_lstm_fresh_if_it_has_no_checkpoint(self):
        self.config["models"] = ["knn", "lstm"]
        with patch.object(training, "train_classical", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_training()
        self.assertFalse((self.run_dir / "last_lstm.pt").exists())

        def fake_lstm(*args, **kwargs):
            self.assertFalse(kwargs["resume"])
            checkpoint = self.run_dir / "best_lstm.pt"
            checkpoint.write_bytes(b"fixture-checkpoint")
            return {"checkpoint": str(checkpoint), "val_accuracy": .5, "val_macro_f1": .4}

        with patch("src.training_lstm.train_lstm", side_effect=fake_lstm) as fit:
            result = self.run_training(resume=True)
        self.assertEqual(fit.call_count, 1)
        self.assertEqual(set(result["models"]), {"knn", "lstm"})


class TrainingCLITests(unittest.TestCase):
    def test_cli_runs_with_overrides_and_passes_plain_monitor_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            training.atomic_json(Path(directory) / "run.json", {"scope": "full"})
            with patch.object(training, "run_training") as run, contextlib.redirect_stdout(io.StringIO()):
                result = cli.main(["--run-dir", directory, "--models", "knn", "--threads", "2",
                                   "--device", "cpu", "--batch-size", "4", "--no-live", "--no-hardware"])
            self.assertEqual(result, 0)
            settings = run.call_args.kwargs
            self.assertEqual(settings["config"]["models"], ["knn"])
            self.assertEqual(settings["config"]["cpu_threads"], 2)
            self.assertEqual(settings["config"]["lstm"]["batch_size"], 4)
            self.assertFalse(settings["live"])
            self.assertFalse(settings["hardware"])

    def test_cli_rejects_ambiguous_resume_options_and_invalid_refresh(self):
        for arguments in (["--resume", "run", "--pilot"], ["--evaluate", "run", "--models", "knn"],
                          ["--refresh", "0"], ["--refresh", "nan"]):
            with self.subTest(arguments=arguments), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    cli.main(arguments)
                self.assertEqual(error.exception.code, 2)

    def test_cli_interrupt_prints_usable_resume_command(self):
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(training, "run_training", side_effect=KeyboardInterrupt), contextlib.redirect_stderr(output):
                result = cli.main(["--run-dir", directory, "--models", "knn"])
        self.assertEqual(result, 130)
        self.assertIn("--resume", output.getvalue())
        self.assertIn(directory, output.getvalue())


if __name__ == "__main__":
    unittest.main()
