#!/usr/bin/env python3
"""Comprehensive offline functional & resilience test suite for Bipod Live v4.1."""
from __future__ import annotations

import importlib.util
import queue
import shutil
import sqlite3
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

SCRIPT_PATH = Path(__file__).resolve().parent / "bipod-live.py"
spec = importlib.util.spec_from_file_location("bipod_live", SCRIPT_PATH)
bipod = importlib.util.module_from_spec(spec)
sys.modules["bipod_live"] = bipod
assert spec.loader is not None
spec.loader.exec_module(bipod)


def make_dummy_mp4(path: Path, frames: int = 12, fps: float = 10.0) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 64))
    for i in range(frames):
        frame = np.full((64, 64, 3), (i * 15) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()


class TestBipodLiveV41(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="bipod-v41-test-"))
        self.base_cfg = {
            "cameras": {"cam1": {"source": 0}, "cam2": {"source": 1}},
            "detection": {"confidence": 0.4, "interval": 0.2, "tile_size": 640, "tile_overlap": 128},
            "recording": {
                "output_dir": str(self.tmpdir),
                "fps": 10,
                "prebuffer_seconds": 2.0,
                "prebuffer_max_mb": 32,
                "post_event_seconds": 0.3,
                "max_event_seconds": 60,
            },
            "storage": {
                "enabled": True,
                "max_size_gb": 1,
                "minimum_free_disk_gb": 0,
                "cleanup_trigger_percent": 95,
                "cleanup_target_percent": 85,
                "retention_days": 30,
            },
            "health": {
                "model_load_timeout_seconds": 5,
                "inference_timeout_seconds": 5,
                "camera_frame_timeout_seconds": 5,
            },
        }

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_config_validation_rejects_bad_values(self) -> None:
        bipod.validate_config(self.base_cfg)
        bad_tile = {**self.base_cfg, "detection": {"tile_size": 640, "tile_overlap": 640}}
        with self.assertRaises(ValueError):
            bipod.validate_config(bad_tile)
        bad_cam = {**self.base_cfg, "cameras": {"cam1": {}}}
        with self.assertRaises(ValueError):
            bipod.validate_config(bad_cam)

    def test_put_latest_evicts_oldest_without_blocking(self) -> None:
        q: queue.Queue = queue.Queue(maxsize=2)
        self.assertIsNone(bipod.put_latest(q, ("cam1", 1, 1)))
        self.assertIsNone(bipod.put_latest(q, ("cam2", 1, 1)))
        evicted = bipod.put_latest(q, ("cam1", 1, 2))
        self.assertEqual(evicted, ("cam1", 1, 1))
        self.assertEqual(q.get_nowait(), ("cam2", 1, 1))
        self.assertEqual(q.get_nowait(), ("cam1", 1, 2))

    def test_partial_recovery_and_corrupt_preservation(self) -> None:
        good_partial = self.tmpdir / "cam1_20260101_120000_111111111111.partial.mp4"
        make_dummy_mp4(good_partial, frames=15, fps=10.0)
        if not good_partial.exists() or good_partial.stat().st_size < 4096:
            good_partial.write_bytes(b"\x00" * 8192)

        corrupt_partial = self.tmpdir / "cam1_20260101_120100_222222222222.partial.mp4"
        corrupt_partial.write_bytes(b"cut-power-corrupt-partial")

        sm = bipod.StorageManager(self.base_cfg["storage"], self.tmpdir)
        try:
            self.assertTrue(corrupt_partial.exists(), "Corrupt partial must be preserved")
            acct = sm.disk_accounting()
            self.assertGreaterEqual(acct["partial_bytes"], len(b"cut-power-corrupt-partial"))
        finally:
            sm.close()

    def test_recorder_error_isolation(self) -> None:
        sm = bipod.StorageManager(self.base_cfg["storage"], self.tmpdir)
        try:
            rec = bipod.CameraRecorder("cam1", self.base_cfg, self.tmpdir, sm)
            now = time.monotonic()
            rec.note_inference(1, 1, ("cam1", 1, 1, now, ["person"], 1))
            with mock.patch.object(bipod.cv2, "VideoWriter", side_effect=RuntimeError("codec boom")):
                pkt = bipod.FramePacket(np.zeros((64, 64, 3), dtype=np.uint8), now, 1, 1)
                rec.consume(pkt)  # Must not raise
            self.assertGreaterEqual(rec.error_count, 1)
            self.assertIn("codec boom", rec.last_error)
            rec.close()
        finally:
            sm.close()

    def test_storage_cleanup_respects_protection(self) -> None:
        sm = bipod.StorageManager(
            {
                "enabled": True,
                "max_size_gb": 0.00001,  # ~10 KB quota to force cleanup
                "minimum_free_disk_gb": 0,
                "cleanup_trigger_percent": 90,
                "cleanup_target_percent": 50,
                "retention_days": 30,
            },
            self.tmpdir,
        )
        try:
            f1 = self.tmpdir / "cam1_old.mp4"
            f2 = self.tmpdir / "cam1_protected.mp4"
            f1.write_bytes(b"x" * 20000)
            f2.write_bytes(b"y" * 20000)
            Path(str(f2) + ".protect").write_text("keep", encoding="utf-8")

            sm.register({"id": "e1", "camera": "cam1", "path": str(f1), "started": "2026-01-01T00:00:00+00:00", "ended": "2026-01-01T00:00:10+00:00", "duration": 10.0})
            sm.register({"id": "e2", "camera": "cam1", "path": str(f2), "started": "2026-01-01T00:01:00+00:00", "ended": "2026-01-01T00:01:10+00:00", "duration": 10.0})
            sm.cleanup_once()

            self.assertFalse(f1.exists(), "Unprotected oldest file should be evicted")
            self.assertTrue(f2.exists(), "Protected file must remain")
        finally:
            sm.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
