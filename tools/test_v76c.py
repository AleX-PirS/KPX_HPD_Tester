"""Filesystem fault injection (no PLC access). Run with python -m unittest tools.test_v76c."""
import errno
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from calibration_campaign import storage
from calibration_campaign.release import verify_release

class PersistenceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)/"progress.json"
        storage.write_json(self.path, {"old": True})

    def test_transient_share_conflict(self):
        actual = storage.os.replace
        calls = []
        def replace(src, dst):
            calls.append(src)
            if len(calls) <= 2:
                raise PermissionError(errno.EACCES, "simulated WinError 5", str(dst))
            actual(src, dst)
        with patch.object(storage.os, "replace", side_effect=replace), patch.object(storage.time, "sleep"):
            self.assertTrue(storage.write_progress_json(self.path, {"new": True}))
        self.assertEqual(len(calls), 3)
        self.assertEqual(storage.read_json(self.path), {"new": True})
        self.assertEqual(list(self.path.parent.glob("*.tmp")), [])

    def test_persistent_progress_lock_is_nonfatal(self):
        with patch.object(storage.os, "replace", side_effect=PermissionError(errno.EACCES, "sharing conflict")), patch.object(storage.time, "sleep"):
            self.assertFalse(storage.write_progress_json(self.path, {"new": True}))
        self.assertEqual(storage.read_json(self.path), {"old": True})
        self.assertEqual(list(self.path.parent.glob("*.tmp")), [])
        self.assertTrue(storage.write_progress_json(self.path, {"recovered": True}))

    def test_critical_metadata_write_still_fails(self):
        with patch.object(storage.os, "replace", side_effect=PermissionError(errno.EACCES, "sharing conflict")), patch.object(storage.time, "sleep"):
            with self.assertRaises(PermissionError):
                storage.write_json(self.path, {"new": True})
        self.assertEqual(storage.read_json(self.path), {"old": True})

    def test_disk_full_and_serialization_not_hidden(self):
        with patch.object(storage.os, "replace", side_effect=OSError(errno.ENOSPC, "disk full")):
            with self.assertRaises(OSError):
                storage.write_progress_json(self.path, {"new": True})
        with self.assertRaises(ValueError):
            storage.write_progress_json(self.path, {"nan": float("nan")})
        self.assertEqual(storage.read_json(self.path), {"old": True})

    def test_unique_temporary_files(self):
        before = self.path.with_name("progress.json.tmp")
        before.write_text("legacy tmp")
        storage.write_progress_json(self.path, {"new": True})
        self.assertEqual(before.read_text(), "legacy tmp")
        self.assertEqual(storage.read_json(self.path), {"new": True})

    def test_release_identity(self):
        self.assertEqual(verify_release(allow_user_profiles=True),
            "b6e17be0d3125d4009f24596c411833b2d4a08ea137a1ecced12583cb79e1d66")

if __name__ == "__main__":
    unittest.main()
