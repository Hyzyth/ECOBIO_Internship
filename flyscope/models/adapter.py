"""App inference workers using the current Python environment."""

import atexit
from collections import OrderedDict
import json
import os
from pathlib import Path
from flyscope.paths import ROOT
import queue
import subprocess
import tempfile
import threading
import sys
import time

WORKERS = OrderedDict()
WORKER_LOCK = threading.RLock()


def read_line(stream, timeout):
    """One line with a deadline; select() cannot watch pipes on Windows."""
    result = queue.Queue(maxsize=1)

    def reader():
        result.put(stream.readline())

    threading.Thread(target=reader, daemon=True).start()
    try:
        return result.get(timeout=timeout)
    except queue.Empty:
        return None


class SuiteAdapter:
    def __init__(self, path, meta):
        self.path = Path(path).resolve()
        self.meta = meta
        self.process = None
        self.stderr = None
        self.lock = threading.Lock()
        self.python = sys.executable
        self.available = True
        self.metadata = {
            "name": meta["name"],
            "version": meta["version"],
            "task": "ccrt",
            "classes": meta["classes"],
            "architecture": meta["architecture"],
            "requires_sequence": meta["requires_sequence"],
            "description": "Trained CCRT model; confidence/streak recovery decisions retain raw predictions.",
            "preprocessing": meta["preprocessing"],
            "image_size": meta["image_size"],
            "class_support": meta["class_support"],
            "recovery_policy": meta["recovery_policy"],
        }

    def close(self):
        if self.process:
            try:
                self.process.stdin.close()
                self.process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self.process.terminate()
            self.process = None
        if self.stderr:
            self.stderr.close()
            self.stderr = None

    def predict(self, content, wells):
        return self.predict_sequence(content, wells)

    def predict_sequence(self, content, wells, session=None, frame=None):
        if not self.available:
            raise ValueError(
                "Install requirements.txt before selecting this trained model."
            )
        with self.lock:
            started = time.perf_counter()
            if self.process is None or self.process.poll() is not None:
                self.close()
                with WORKER_LOCK:
                    for identity, adapter in list(WORKERS.items()):
                        if len(WORKERS) < 2:
                            break
                        if adapter is not self and adapter.lock.acquire(blocking=False):
                            try:
                                adapter.close()
                                WORKERS.pop(identity, None)
                            finally:
                                adapter.lock.release()
                    self.stderr = tempfile.TemporaryFile(mode="w+t")
                    if getattr(sys, "frozen", False):
                        # Packaged executable: the launcher runs the worker loop
                        # when started with --flyscope-worker.
                        command = [
                            self.python,
                            "--flyscope-worker",
                            "--model",
                            str(self.path),
                            "--device",
                            os.environ.get("FLYSCOPE_INFERENCE_DEVICE", "auto"),
                        ]
                    else:
                        command = [
                            self.python,
                            str(ROOT / "tools/suite_worker.py"),
                            "--model",
                            str(self.path),
                            "--device",
                            os.environ.get("FLYSCOPE_INFERENCE_DEVICE", "auto"),
                        ]
                    self.process = subprocess.Popen(
                        command,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=self.stderr,
                        text=True,
                        bufsize=1,
                    )
                    WORKERS[str(self.path)] = self
            with tempfile.TemporaryDirectory(prefix="flyscope-inference-") as tmp:
                image = Path(tmp) / "image"
                image.write_bytes(content)
                request = {
                    "image": str(image),
                    "wells": wells,
                    "session": session,
                    "frame": frame,
                }
                self.process.stdin.write(json.dumps(request) + "\n")
                self.process.stdin.flush()
                reply = read_line(self.process.stdout, timeout=180)
                if reply is None:
                    self.close()
                    raise RuntimeError(
                        "Model inference timed out; start a new analysis session."
                    )
                if not reply:
                    self.stderr.seek(0)
                    message = self.stderr.read()[-2000:]
                    self.close()
                    raise RuntimeError("Model worker failed: " + message)
                value = json.loads(reply)
                if value.get("error"):
                    raise RuntimeError(value["error"])
                self.last_timing = {
                    **value.get("timing", {}),
                    "worker_roundtrip_s": time.perf_counter() - started,
                }
                return value["records"]


def registered_suite_adapters():
    directory = os.environ.get("FLYSCOPE_SUITE_MODELS_DIR")
    if not directory:
        return {}
    adapters = {}
    for path in sorted(Path(directory).rglob("model.json")):
        meta = json.loads(path.read_text())
        if meta.get("kind") != "flyscope-suite-model":
            continue
        if meta.get("architecture") not in [
            "resnet18",
            "resnet50",
            "sleap-rf",
            "deepethogram",
            "temporal-cnn",
            "dinov2-rf",
        ]:
            raise ValueError("Unsupported suite model architecture.")
        adapters["suite-" + meta["version"][:16]] = SuiteAdapter(path, meta)
    return adapters


@atexit.register
def close_workers():
    for adapter in list(WORKERS.values()):
        adapter.close()
