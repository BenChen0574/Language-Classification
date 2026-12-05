"""Offline terminal monitoring tests; no native telemetry or GPU is required."""
import io
import json
from pathlib import Path
import plistlib
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rich.console import Console
from src.training_monitor import TerminalMonitor, _apple_gpu


SAMPLE = {'cpu_percent': 40.0, 'process_cpu_percent': 230.0,
          'process_rss_bytes': 1024**3, 'system_memory_percent': 25.0,
          'swap_used_bytes': 0, 'gpu_utilization_percent': None,
          'gpu_reason': 'driver unavailable'}


class FakeSampler:
    def sample(self, state):
        return dict(SAMPLE)


class TerminalMonitorTests(unittest.TestCase):
    def test_hardware_keeps_sampling_while_main_thread_waits(self):
        sampled_again = threading.Event()
        class CountingSampler(FakeSampler):
            count = 0
            def sample(self, state):
                self.count += 1
                if self.count >= 2:
                    sampled_again.set()
                return super().sample(state)
        with tempfile.TemporaryDirectory() as directory:
            monitor = TerminalMonitor(Path(directory), refresh_seconds=.02, enabled=False)
            monitor.console = Console(file=io.StringIO(), force_terminal=False)
            with patch('src.training_monitor.HardwareSampler', return_value=CountingSampler()):
                with monitor:
                    monitor.update(stage='blocking model fit')
                    self.assertTrue(sampled_again.wait(timeout=2))
            rows = [json.loads(line) for line in (Path(directory)/'hardware.jsonl').read_text().splitlines()]
            self.assertGreaterEqual(len(rows), 2)

    def test_records_progress_and_hardware_without_ansi_in_redirected_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = io.StringIO()
            monitor = TerminalMonitor(Path(directory), refresh_seconds=.02)
            monitor.console = Console(file=output, force_terminal=False, width=110)
            with patch('src.training_monitor.HardwareSampler', return_value=FakeSampler()):
                with monitor:
                    monitor.update(stage='BiLSTM train', completed=8, total=16, epoch=1,
                                   max_epochs=2, loss=.6, val_loss=.7,
                                   val_accuracy=.5, val_macro_f1=.4)
                    monitor.event('lstm_epoch', epoch=1, loss=.6)
                    monitor.log('checkpoint saved')
            text = output.getvalue()
            self.assertNotIn('\x1b', text)
            self.assertIn('BiLSTM train', text)
            self.assertIn('driver unavailable', text)
            self.assertIn('val loss=0.7000', text)
            events = [json.loads(line) for line in (Path(directory)/'events.jsonl').read_text().splitlines()]
            self.assertEqual([row['kind'] for row in events], ['lstm_epoch', 'message', 'monitor_stopped'])
            rows = [json.loads(line) for line in (Path(directory)/'hardware.jsonl').read_text().splitlines()]
            self.assertEqual(rows[-1]['state']['completed'], 8)
            self.assertIsNone(rows[-1]['gpu_utilization_percent'])
            self.assertFalse(monitor._thread.is_alive())

    def test_disabled_live_uses_plain_output_retains_events_and_propagates_interrupt(self):
        with tempfile.TemporaryDirectory() as directory:
            monitor = TerminalMonitor(Path(directory), enabled=False, hardware=False)
            output = io.StringIO()
            monitor.console = Console(file=output, force_terminal=False)
            with self.assertRaises(KeyboardInterrupt):
                with monitor:
                    monitor.event('start')
                    raise KeyboardInterrupt()
            events = [json.loads(line) for line in (Path(directory)/'events.jsonl').read_text().splitlines()]
            self.assertEqual(events[-1]['exception'], 'KeyboardInterrupt')
            self.assertTrue(monitor._events_file.closed)
            self.assertFalse(monitor._thread.is_alive())
            self.assertIn('Language classification training', output.getvalue())
            self.assertNotIn('\x1b', output.getvalue())

    def test_sampling_failure_cannot_abort_training(self):
        with tempfile.TemporaryDirectory() as directory:
            sampler = FakeSampler()
            sampler.sample = lambda state: (_ for _ in ()).throw(RuntimeError('restricted'))
            with patch('src.training_monitor.HardwareSampler', return_value=sampler):
                monitor = TerminalMonitor(Path(directory), enabled=False)
                monitor.console = Console(file=io.StringIO(), force_terminal=False)
                with monitor:
                    monitor.update(stage='fit')
            self.assertIn('restricted', monitor.latest_hardware['hardware_reason'])

    def test_progress_resets_on_new_epoch_without_losing_metric(self):
        monitor = TerminalMonitor(Path('.'), hardware=False, enabled=False)
        monitor.update(stage='train', epoch=1, completed=10, total=20, loss=.8)
        monitor.update(stage='train', epoch=2, completed=0, total=20)
        self.assertEqual(monitor.state['completed'], 0)
        self.assertEqual(monitor.state['loss'], .8)

    def test_unavailable_cpu_and_checkpoint_and_ram_render_truthfully(self):
        output = io.StringIO()
        monitor = TerminalMonitor(Path('.'))
        monitor.console = Console(file=output, force_terminal=False, width=180)
        monitor.latest_hardware = {'system_memory_used_bytes': 8*1024**3,
                                   'system_memory_total_bytes': 64*1024**3}
        monitor.update(stage='BiLSTM training', epoch=2, max_epochs=3, checkpoint='best.pt')
        monitor.console.print(monitor.render())
        self.assertIn('system=N/A', output.getvalue())
        self.assertIn('8.00 GiB / 64.00 GiB', output.getvalue())
        self.assertIn('best.pt', output.getvalue())
        monitor.update(stage='Training complete')
        self.assertNotIn('epoch', monitor.state)

    def test_apple_gpu_parses_actual_counter_not_memory(self):
        payload = plistlib.dumps([{'PerformanceStatistics': {'Device Utilization %': 83,
                                                            'In use system memory': 99}}])
        with patch('src.training_monitor.subprocess.run', return_value=SimpleNamespace(stdout=payload)) as run:
            result = _apple_gpu()
        self.assertEqual(result['gpu_utilization_percent'], 83)
        self.assertEqual(run.call_args.kwargs['timeout'], 2)

    def test_apple_gpu_reports_unavailable_for_missing_counter_or_command_failure(self):
        with patch('src.training_monitor.subprocess.run', return_value=SimpleNamespace(stdout=plistlib.dumps([{'PerformanceStatistics': {'In use system memory': 99}}]))):
            result = _apple_gpu()
        self.assertIsNone(result['gpu_utilization_percent'])
        self.assertIn('does not expose', result['gpu_reason'])
        with patch('src.training_monitor.subprocess.run', side_effect=PermissionError()):
            self.assertIsNone(_apple_gpu()['gpu_utilization_percent'])


if __name__ == '__main__':
    unittest.main()
