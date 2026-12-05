"""Pipeline guards: incomplete/smoke work must never become training input."""

from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from data import preprocess_dataset as pipeline


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.config = self.root / "config.json"
        self.config.write_text(json.dumps({
            "audio": {}, "audio_workers": 2, "mfcc_workers": 2, "chunk_size": 2,
            "xlsr": {"model": "facebook/wav2vec2-xls-r-300m", "revision": "a" * 40,
                     "device": "auto", "dtype": "auto", "batch_size": 4, "max_batch_seconds": 32},
        }))
        self.prepared = {"complete": True, "prepared_manifest": str(self.root / "prepared.csv"),
                         "preprocessing_id": "fixture", "accepted_clips": 6}

    def run_pipeline(self, preparation=None, **options):
        with ExitStack() as stack:
            stack.enter_context(patch.object(pipeline, "PROJECT_ROOT", self.root))
            prepare = stack.enter_context(patch("data.prepare_audio.prepare_dataset", return_value=preparation or self.prepared))
            mfcc = stack.enter_context(patch("data.extract_mfcc.extract_mfcc", side_effect=lambda _, directory, **kw: directory.mkdir(parents=True, exist_ok=True) or {}))
            xlsr = stack.enter_context(patch("data.extract_xlsr.extract_xlsr", return_value={}))
            publish = stack.enter_context(patch("src.preprocessing_bundle.publish_bundle", return_value={"status": "complete"}))
            stack.enter_context(patch("data.extract_xlsr.select_device", return_value="mps"))
            stack.enter_context(patch.object(pipeline, "write_quality_plot"))
            stack.enter_context(redirect_stdout(io.StringIO()))
            result = pipeline.run_preprocessing(config_path=self.config, **options)
        return result, prepare, mfcc, xlsr, publish

    def test_full_success_publishes_only_after_all_branches_with_gpu_precision(self):
        result, prepare, mfcc, xlsr, publish = self.run_pipeline()
        self.assertEqual(result["status"], "complete")
        self.assertEqual(prepare.call_count, 1)
        self.assertEqual(mfcc.call_count, 1)
        self.assertEqual(xlsr.call_count, 1)
        self.assertEqual(xlsr.call_args.kwargs["dtype"], "float16")
        self.assertEqual(xlsr.call_args.kwargs["revision"], "a" * 40)
        publish.assert_called_once_with(self.prepared, self.root / "features" / "fixture", project_root=self.root)

    def test_smoke_success_never_publishes_current_training_bundle(self):
        result, _, _, _, publish = self.run_pipeline(limit=18)
        self.assertEqual(result["status"], "smoke_complete")
        publish.assert_not_called()
        self.assertTrue((self.root / "features" / "fixture" / "smoke_report.json").is_file())
        self.assertFalse((self.root / "data" / "preprocessing_current.json").exists())

    def test_incomplete_audio_stops_before_feature_work_or_publication(self):
        with patch("data.prepare_audio.prepare_dataset", return_value={"complete": False}), \
                patch("data.extract_mfcc.extract_mfcc") as mfcc, \
                patch("data.extract_xlsr.extract_xlsr") as xlsr, \
                patch("src.preprocessing_bundle.publish_bundle") as publish:
            with self.assertRaisesRegex(ValueError, "did not pass"):
                pipeline.run_preprocessing(config_path=self.config)
        mfcc.assert_not_called()
        xlsr.assert_not_called()
        publish.assert_not_called()

    def test_zero_worker_setting_fails_before_audio_work(self):
        with patch("data.prepare_audio.prepare_dataset") as prepare:
            with self.assertRaisesRegex(ValueError, "positive integer"):
                pipeline.run_preprocessing(config_path=self.config, audio_workers=0)
        prepare.assert_not_called()

    def test_unpinned_checkpoint_rejected_before_processing(self):
        config = json.loads(self.config.read_text())
        config["xlsr"]["revision"] = "main"
        self.config.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "exact 40-character"):
            pipeline.load_config(self.config)


if __name__ == "__main__":
    unittest.main()
