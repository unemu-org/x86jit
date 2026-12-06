"""Bead-status negative controls; no real bd process or database is used."""

import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "check-lift-effect-defects.py"
SPEC = importlib.util.spec_from_file_location("lift_effect_defects", SCRIPT)
guard = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(guard)


class DefectGuard(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "defects.json"
        self.path.write_text(json.dumps([{"mnemonic": "Mfence", "bead": "xj-0w3.1"}]))
        self.run = patch.object(guard.subprocess, "run").start()
        self.addCleanup(patch.stopall)

    def status(self, status):
        self.run.return_value = subprocess.CompletedProcess(
            [], 0, stdout=json.dumps([{"id": "xj-0w3.1", "status": status}]))

    def test_open_tasks_pass(self):
        for status in ("open", "in_progress"):
            with self.subTest(status=status):
                self.status(status)
                self.assertEqual(guard.check(self.path), 1)
        self.assertEqual(self.run.call_args.args[0], ["bd", "show", "xj-0w3.1", "--json"])
        self.assertEqual(self.run.call_args.kwargs["timeout"], 30)

    def test_done_closed_unknown_or_missing_status_fails(self):
        for status in ("closed", "Done", "done", "unknown", None):
            with self.subTest(status=status):
                self.status(status)
                with self.assertRaisesRegex(ValueError, "remove its lift-effect waiver"):
                    guard.check(self.path)

    def test_missing_or_mismatched_bead_fails(self):
        for records in ([], [{"id": "xj-other", "status": "open"}]):
            self.run.return_value.stdout = json.dumps(records)
            with self.assertRaisesRegex(ValueError, "matching bead"):
                guard.check(self.path)

    def test_unavailable_database_fails(self):
        self.run.side_effect = subprocess.CalledProcessError(1, ["bd"])
        with self.assertRaises(subprocess.CalledProcessError):
            guard.check(self.path)

    def test_empty_list_needs_no_bd(self):
        self.path.write_text("[]")
        self.assertEqual(guard.check(self.path), 0)
        self.run.assert_not_called()

    def test_malformed_and_duplicate_entries_fail_before_bd(self):
        valid = {"mnemonic": "Mfence", "bead": "xj-0w3.1"}
        for entries in ({}, [{}], [dict(valid, bead="TASK-355")], [valid, valid]):
            with self.subTest(entries=entries):
                self.path.write_text(json.dumps(entries))
                with self.assertRaises(ValueError):
                    guard.check(self.path)
        self.run.assert_not_called()
