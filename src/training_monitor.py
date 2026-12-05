"""Live terminal progress and best-effort hardware telemetry, with durable logs."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import plistlib
import subprocess
import sys
import threading
import time

import psutil
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


def _number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _apple_gpu():
    """Read the driver's utilization counter; never derive utilization from RAM."""
    try:
        result = subprocess.run(
            ['/usr/sbin/ioreg', '-r', '-d', '1', '-c', 'IOAccelerator', '-a'],
            capture_output=True, timeout=2, check=True,
        )
        entries = plistlib.loads(result.stdout)
        values = []
        def walk(value):
            if isinstance(value, dict):
                stats = value.get('PerformanceStatistics', {})
                if isinstance(stats, dict):
                    number = _number(stats.get('Device Utilization %'))
                    if number is not None and 0 <= number <= 100:
                        values.append(number)
                for child in value.values():
                    walk(child)
            elif isinstance(value, list):
                for child in value:
                    walk(child)
        walk(entries)
        if values:
            return {'gpu_utilization_percent': max(values), 'gpu_source': 'ioreg driver counter',
                    'gpu_reason': None}
        return {'gpu_utilization_percent': None, 'gpu_source': 'ioreg',
                'gpu_reason': 'driver does not expose Device Utilization %'}
    except (OSError, subprocess.SubprocessError, plistlib.InvalidFileException, ValueError):
        return {'gpu_utilization_percent': None, 'gpu_source': 'ioreg',
                'gpu_reason': 'macOS GPU telemetry unavailable or restricted'}


class HardwareSampler:
    def __init__(self):
        self.process = psutil.Process()
        psutil.cpu_percent(interval=None)
        self.process.cpu_percent(interval=None)
        self._gpu = {'gpu_utilization_percent': None, 'gpu_reason': 'not sampled', 'gpu_source': None}
        self._last_gpu = -float('inf')

    def sample(self, state):
        memory, swap = psutil.virtual_memory(), psutil.swap_memory()
        data = {
            'cpu_percent': psutil.cpu_percent(interval=None),
            'process_cpu_percent': self.process.cpu_percent(interval=None),
            'process_rss_bytes': self.process.memory_info().rss,
            'system_memory_used_bytes': memory.total - memory.available, 'system_memory_total_bytes': memory.total,
            'system_memory_percent': memory.percent, 'swap_used_bytes': swap.used,
        }
        if sys.platform == 'darwin' and time.monotonic() - self._last_gpu >= 5:
            self._gpu = _apple_gpu()
            self._last_gpu = time.monotonic()
        elif sys.platform != 'darwin':
            self._gpu = {'gpu_utilization_percent': None, 'gpu_source': None,
                         'gpu_reason': 'GPU utilization provider unavailable on this platform'}
        data.update(self._gpu)
        # Do not import/initialize an accelerator solely to monitor CPU-only work.
        torch = sys.modules.get('torch')
        device = str(state.get('device', ''))
        if torch is not None and device.startswith('mps'):
            try:
                data['mps_allocated_bytes'] = torch.mps.current_allocated_memory()
                data['mps_driver_bytes'] = torch.mps.driver_allocated_memory()
            except (RuntimeError, AttributeError):
                data['mps_memory_reason'] = 'MPS memory counters unavailable'
        elif torch is not None and device.startswith('cuda'):
            try:
                data['cuda_allocated_bytes'] = torch.cuda.memory_allocated()
                data['cuda_reserved_bytes'] = torch.cuda.memory_reserved()
            except (RuntimeError, AttributeError):
                data['cuda_memory_reason'] = 'CUDA memory counters unavailable'
        return data


def _gib(value):
    return f'{value / 1024**3:.2f} GiB' if value is not None else 'N/A'


def _percent(value):
    return f'{value:.1f}%' if value is not None else 'N/A'


def _duration(seconds):
    if seconds is None or not math.isfinite(seconds):
        return 'N/A'
    seconds = max(0, int(seconds))
    return f'{seconds // 3600:02}:{seconds // 60 % 60:02}:{seconds % 60:02}'


class TerminalMonitor:
    def __init__(self, run_dir: Path, refresh_seconds: float = 1, enabled=True, hardware=True):
        if not math.isfinite(refresh_seconds) or refresh_seconds <= 0:
            raise ValueError('refresh_seconds must be positive and finite')
        self.run_dir = Path(run_dir)
        self.refresh_seconds = refresh_seconds
        self.enabled, self.hardware = enabled, hardware
        self.console = Console(file=sys.stdout, highlight=False, no_color=not enabled,
                               force_terminal=False if not enabled else None)
        self.state = {'stage': 'initializing'}
        self.latest_hardware = {}
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread = None
        self._live = None
        self._started = time.monotonic()
        self._progress_started = self._started
        self._progress_baseline = 0
        self._last_plain = -float('inf')
        self._hardware_file = self._events_file = None
        self._sampler = None

    def __enter__(self):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._events_file = (self.run_dir / 'events.jsonl').open('a', encoding='utf-8', buffering=1)
        self._hardware_file = (self.run_dir / 'hardware.jsonl').open('a', encoding='utf-8', buffering=1)
        self._started = self._progress_started = time.monotonic()
        if self.hardware:
            try:
                self._sampler = HardwareSampler()
            except (OSError, psutil.Error) as error:
                self.latest_hardware = {'hardware_reason': str(error)}
        if self.enabled and self.console.is_terminal:
            self._live = Live(self.render(), console=self.console, auto_refresh=False, transient=False)
            self._live.start()
        self._thread = threading.Thread(target=self._run, name='training-monitor', daemon=True)
        self._thread.start()
        return self

    def update(self, stage=None, completed=None, total=None, epoch=None, max_epochs=None,
               loss=None, val_accuracy=None, val_macro_f1=None, detail=None, **extra):
        fields = dict(stage=stage, completed=completed, total=total, epoch=epoch,
                      max_epochs=max_epochs, loss=loss, val_accuracy=val_accuracy,
                      val_macro_f1=val_macro_f1, detail=detail, **extra)
        with self._lock:
            stage_changed = stage is not None and stage != self.state.get('stage')
            epoch_changed = epoch is not None and epoch != self.state.get('epoch')
            progress_reset = completed is not None and completed < self.state.get('completed', 0)
            if stage_changed or epoch_changed or progress_reset:
                self._progress_started, self._progress_baseline = time.monotonic(), completed or 0
                self.state.pop('completed', None)
                self.state.pop('total', None)
            if stage_changed:
                self.state.pop('unit', None)
            if stage_changed and not str(stage).startswith('BiLSTM'):
                self.state.pop('epoch', None)
                self.state.pop('max_epochs', None)
            self.state.update({key: value for key, value in fields.items() if value is not None})

    def _record(self, handle, record):
        if handle is not None:
            handle.write(json.dumps(record, default=str, allow_nan=False) + '\n')
            handle.flush()

    def event(self, kind: str, **fields):
        with self._lock:
            record = {'time': datetime.now(timezone.utc).isoformat(),
                      'elapsed_seconds': time.monotonic() - self._started,
                      'kind': kind, **fields}
            self._record(self._events_file, record)

    def log(self, message):
        self.event('message', message=str(message))
        with self._lock:
            self.console.print(str(message), markup=False)

    def _snapshot(self):
        with self._lock:
            state, hardware = dict(self.state), dict(self.latest_hardware)
            elapsed = time.monotonic() - self._started
            delta = time.monotonic() - self._progress_started
            done = state.get('completed', 0)
            speed = max(0, done - self._progress_baseline) / delta if delta > 0 else 0
            eta = max(0, state.get('total', done) - done) / speed if speed else None
            return state, hardware, elapsed, speed, eta

    def render(self):
        state, hardware, elapsed, speed, eta = self._snapshot()
        table = Table.grid(padding=(0, 2))
        table.add_column(style='cyan', no_wrap=True)
        table.add_column()
        table.add_row('Stage', Text(str(state.get('stage', 'initializing'))))
        table.add_row('Elapsed / ETA', f'{_duration(elapsed)} / {_duration(eta)}')
        if state.get('epoch') is not None:
            table.add_row('Epoch', f'{state["epoch"]} / {state.get("max_epochs", "?")}')
        if state.get('total') is not None:
            table.add_row('Progress', f'{state.get("completed", 0):,} / {state["total"]:,}  |  {speed:.1f} {state.get("unit", "units")}/s')
        metrics = []
        for key, title in [('loss', 'train loss'), ('val_loss', 'val loss'),
                           ('val_accuracy', 'val accuracy'), ('val_macro_f1', 'val macro-F1')]:
            number = _number(state.get(key))
            if number is not None:
                metrics.append(f'{title}={number:.4f}')
        if metrics:
            table.add_row('Metrics', '  '.join(metrics))
        if self.hardware:
            table.add_row('CPU', f'system={_percent(hardware.get("cpu_percent"))}  process={_percent(hardware.get("process_cpu_percent"))} (100% = one core)')
            table.add_row('Memory', f'process={_gib(hardware.get("process_rss_bytes"))}  system={_gib(hardware.get("system_memory_used_bytes"))} / {_gib(hardware.get("system_memory_total_bytes"))} ({_percent(hardware.get("system_memory_percent"))})  swap={_gib(hardware.get("swap_used_bytes"))}')
            utilization = hardware.get('gpu_utilization_percent')
            gpu_text = f'{utilization:.1f}% ({hardware.get("gpu_source")})' if utilization is not None else 'N/A — ' + hardware.get('gpu_reason', hardware.get('hardware_reason', 'sampling'))
            table.add_row('GPU utilization', Text(gpu_text))
            if 'mps_allocated_bytes' in hardware:
                table.add_row('MPS memory', f'allocated={_gib(hardware["mps_allocated_bytes"])}  driver={_gib(hardware.get("mps_driver_bytes"))}')
            if 'cuda_allocated_bytes' in hardware:
                table.add_row('CUDA memory', f'allocated={_gib(hardware["cuda_allocated_bytes"])}  reserved={_gib(hardware.get("cuda_reserved_bytes"))}')
        if state.get('detail'):
            table.add_row('Detail', Text(str(state['detail'])))
        if state.get('checkpoint'):
            table.add_row('Checkpoint', Text(str(state['checkpoint'])))
        return Panel(table, title='Language classification training', border_style='blue')

    def _tick(self, final=False):
        with self._lock:
            state = dict(self.state)
        if self.hardware and self._sampler is not None:
            try:
                sample = self._sampler.sample(state)
            except Exception as error:  # Monitoring failure must not terminate training.
                sample = {'hardware_reason': f'{type(error).__name__}: {error}',
                          'gpu_utilization_percent': None, 'gpu_reason': 'hardware sample failed'}
            with self._lock:
                self.latest_hardware = sample
                self._record(self._hardware_file, {'time': datetime.now(timezone.utc).isoformat(),
                             'elapsed_seconds': time.monotonic() - self._started,
                             'state': state, **sample})
        with self._lock:
            if self._live is not None:
                self._live.update(self.render(), refresh=True)
            elif final or time.monotonic() - self._last_plain >= max(5, self.refresh_seconds):
                self.console.print(self.render())
                self._last_plain = time.monotonic()

    def _run(self):
        while not self._stop.is_set():
            try:
                self._tick()
            except Exception:
                # The final write/render is retried on orderly context shutdown.
                pass
            self._stop.wait(self.refresh_seconds)

    def __exit__(self, exc_type, exc, traceback):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        try:
            self._tick(final=True)
            self.event('monitor_stopped', exception=exc_type.__name__ if exc_type else None)
        finally:
            if self._live is not None:
                self._live.stop()
            for handle in (self._events_file, self._hardware_file):
                if handle is not None:
                    handle.close()
        return False
