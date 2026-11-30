"""Keep the test tiers honest: the slow list, the fast profile and the ratchet of
scripts/test-tiers.py (backlog/docs/commands.md § Test tiers)."""

import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "test-tiers.py"
SPEC = importlib.util.spec_from_file_location("test_tiers", SCRIPT)
tiers = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tiers)


def junit(cases):
    """A nextest-shaped JUnit report: {(binary-id, test): seconds}."""
    suites = {}
    for (binary, test), seconds in cases.items():
        suites.setdefault(binary, []).append(
            f'<testcase name="{test}" classname="{binary}" time="{seconds}"/>')
    body = "".join(f'<testsuite name="{binary}" tests="{len(rows)}">{"".join(rows)}</testsuite>'
                   for binary, rows in suites.items())
    return f'<?xml version="1.0"?><testsuites name="nextest-run">{body}</testsuites>\n'


class Ratchet(unittest.TestCase):
    """The ratchet against the committed slow list, on synthetic reports."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.entries = tiers.read_list()
        self.lane = "linux-x86_64"
        # A full-tier report: every listed test on this lane, slow, and fast ones.
        self.cases = {entry.key: 60.0 for entry in self.entries
                      if entry.applies_to(self.lane)}
        self.cases[("x86jit-tests::jit", "a_fast_test")] = 0.2
        self.cases[("x86jit-core", "lift::tests::another")] = 4.9

    def run_ratchet(self, cases, tier="full", lane=None):
        path = Path(self.temp.name) / "junit.xml"
        path.write_text(junit(cases))
        result = subprocess.run(
            [sys.executable, "-B", str(SCRIPT), "ratchet", "--tier", tier,
             "--lane", lane or self.lane, str(path)],
            text=True, capture_output=True, check=False)
        return result

    def test_a_full_report_within_the_bound_passes(self):
        result = self.run_ratchet(self.cases)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ratchet passed", result.stdout)

    def test_a_planted_slow_test_fails(self):
        self.cases[("x86jit-tests::jit", "planted_slow_test")] = 12.5
        result = self.run_ratchet(self.cases)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("x86jit-tests::jit planted_slow_test", result.stdout)
        self.assertIn("over the 10 s bound", result.stdout)

    def test_shard_reports_are_one_run(self):
        paths = []
        keys = sorted(self.cases)
        for shard in range(3):
            paths.append(Path(self.temp.name) / f"shard-{shard}.xml")
            paths[-1].write_text(junit({key: self.cases[key] for key in keys[shard::3]}))
        command = [sys.executable, "-B", str(SCRIPT), "ratchet", "--lane", self.lane]
        result = subprocess.run([*command, *map(str, paths)], text=True, capture_output=True,
                                check=False)
        self.assertEqual(result.returncode, 0, result.stdout)
        result = subprocess.run([*command, *map(str, paths[:2])], text=True, capture_output=True,
                                check=False)
        self.assertIn("gone", result.stdout)

    def test_a_planted_slow_test_fails_on_the_fast_tier_too(self):
        cases = {("x86jit-tests::jit", "a_fast_test"): 0.2,
                 ("x86jit-tests::jit", "planted_slow_test"): 12.5}
        result = self.run_ratchet(cases, tier="fast")
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("planted_slow_test", result.stdout)
        self.assertNotIn("gone", result.stdout)

    def test_a_test_between_admission_and_bound_is_a_candidate(self):
        self.cases[("x86jit-tests::jit", "getting_slower")] = 7.0
        result = self.run_ratchet(self.cases)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("candidate", result.stdout)
        self.assertIn("getting_slower", result.stdout)

    def test_a_listed_test_that_is_gone_fails(self):
        gone = next(entry for entry in self.entries if entry.only is None)
        del self.cases[gone.key]
        result = self.run_ratchet(self.cases)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn(f"gone   {gone.binary} {gone.test}", result.stdout)

    def test_a_lane_restricted_entry_is_not_required_elsewhere(self):
        restricted = [entry for entry in self.entries if entry.only]
        self.assertTrue(restricted)
        for lane in ("linux-x86_64", "linux-aarch64", "macos-aarch64"):
            with self.subTest(lane=lane):
                cases = {entry.key: 60.0 for entry in self.entries if entry.applies_to(lane)}
                result = self.run_ratchet(cases, lane=lane)
                self.assertEqual(result.returncode, 0, result.stdout)

    def test_the_heavy_binary_is_never_a_fast_tier_test(self):
        self.cases[("x86jit-tests::fuzz_robustness", "long_campaign")] = 400.0
        result = self.run_ratchet(self.cases)
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_an_unreadable_report_is_an_input_error(self):
        path = Path(self.temp.name) / "junit.xml"
        path.write_text("<testsuites>")
        result = subprocess.run([sys.executable, "-B", str(SCRIPT), "ratchet", str(path)],
                                text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 2)


SLOW = ("x86jit-tests::legacy", "planted_slow_test")


class Report(unittest.TestCase):
    """The ratchet of a CI run: every lane's shard reports, as the artifacts arrive."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.lanes = {}
        for lane in ("linux-x86_64", "linux-aarch64"):
            self.lanes[lane] = {entry.key: 60.0 for entry in tiers.read_list()
                                if entry.applies_to(lane)}
            self.lanes[lane][("x86jit-tests::exits", "a_fast_test")] = 0.2

    def report(self, *args, shards=3, drop=(), actions=False):
        """Write the reports and run `report`; returns the result and the job summary."""
        directory = self.root / "timings"
        for lane, cases in self.lanes.items():
            keys = sorted(cases)
            for shard in range(1, shards + 1):
                if (lane, shard) in drop:
                    continue
                path = directory / f"junit-{lane}-{shard}-of-{shards}" / "junit.xml"
                path.parent.mkdir(parents=True)
                path.write_text(junit({key: cases[key] for key in keys[shard - 1::shards]}))
        summary = self.root / "summary.md"
        env = {**os.environ, "GITHUB_ACTIONS": "true" if actions else "false",
               "GITHUB_STEP_SUMMARY": str(summary)}
        result = subprocess.run(
            [sys.executable, "-B", str(SCRIPT), "report", *args, str(directory)],
            text=True, capture_output=True, check=False, env=env)
        return result, summary.read_text() if summary.exists() else ""

    def test_shards_of_both_lanes_within_the_bound_pass(self):
        result, summary = self.report("--enforce")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ratchet passed", result.stdout)
        self.assertIn("Passed.", summary)

    def test_a_slow_test_warns_with_the_lines_to_paste(self):
        for cases in self.lanes.values():
            cases[SLOW] = 12.5
        lines = self.root / "lines.txt"
        result, summary = self.report("--lines", str(lines), actions=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(lines.read_text(), "x86jit-tests::legacy planted_slow_test\n")
        self.assertIn("```text\nx86jit-tests::legacy planted_slow_test\n```", summary)
        self.assertIn("linux-aarch64 12.5 s, linux-x86_64 12.5 s", summary)
        (annotation,) = [line for line in result.stdout.splitlines() if line.startswith("::")]
        self.assertTrue(annotation.startswith("::warning title=fast-tier ratchet::"))
        self.assertTrue(annotation.endswith("%0Ax86jit-tests::legacy planted_slow_test"))
        # The lines are list entries as they are.
        path = self.root / "slow-tests.txt"
        path.write_text(tiers.SLOW_LIST.read_text() + lines.read_text())
        self.assertIn(SLOW, {entry.key for entry in tiers.read_list(path)})

    def test_a_slow_test_fails_where_the_list_is_enforced(self):
        self.lanes["linux-aarch64"][SLOW] = 12.5
        self.lanes["linux-x86_64"][SLOW] = 0.5
        result, summary = self.report("--enforce", actions=True)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("::error title=fast-tier ratchet::", result.stdout)
        self.assertIn("| linux-aarch64 12.5 s |", summary)
        self.assertNotIn("only=", summary.split("| Test |")[0])

    def test_a_test_that_one_lane_lacks_gets_only(self):
        for lane, glob in (("linux-x86_64", "linux-x86_64"), ("linux-aarch64", "*-aarch64")):
            with self.subTest(lane=lane):
                self.setUp()
                self.lanes[lane][SLOW] = 12.5
                result, _ = self.report()
                self.assertIn(f"x86jit-tests::legacy planted_slow_test only={glob}\n",
                              result.stdout)

    def test_an_incomplete_lane_is_checked_for_timings_only(self):
        self.lanes["linux-x86_64"][SLOW] = 12.5
        self.lanes["linux-aarch64"].pop(("x86jit-tests::exits", "a_fast_test"))
        result, summary = self.report("--enforce", drop={("linux-aarch64", 2)})
        self.assertEqual(result.returncode, 1)
        self.assertIn("linux-aarch64: 2 of 3 shards reported; timings only", result.stdout)
        # The dropped shard's tests are neither gone nor a reason for only=.
        self.assertNotIn("did not report", result.stdout)
        self.assertNotIn("only=", result.stdout)

    def test_a_listed_test_that_is_gone_warns_and_fails_where_enforced(self):
        entry = next(entry for entry in tiers.read_list() if entry.only is None)
        for cases in self.lanes.values():
            del cases[entry.key]
        result, _ = self.report()
        self.assertEqual(result.returncode, 0)
        self.assertIn(f"line {entry.line}: {entry.binary} {entry.test} "
                      "(not on linux-aarch64, linux-x86_64)", result.stdout)
        self.setUp()
        for cases in self.lanes.values():
            del cases[entry.key]
        self.assertEqual(self.report("--enforce")[0].returncode, 1)

    def test_without_reports_it_warns(self):
        self.lanes = {}
        result, summary = self.report("--enforce", actions=True)
        self.assertEqual(result.returncode, 0)
        self.assertIn("::warning", result.stdout)
        self.assertIn("No test timings", summary)

    def test_an_unreadable_report_is_an_input_error(self):
        path = self.root / "timings" / "junit-linux-x86_64-1-of-3" / "junit.xml"
        path.parent.mkdir(parents=True)
        path.write_text("<testsuites>")
        self.lanes = {}
        self.assertEqual(self.report()[0].returncode, 2)


class Missing(unittest.TestCase):
    """The worker's check of a local run before a push."""

    OUTPUT = """\
    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.08s
        SLOW [> 60.000s] (───────) x86jit-tests::legacy still_running
        PASS [   7.250s] (206/207) x86jit-tests::legacy planted_slow_test
\x1b[32;1m        PASS\x1b[0m [   9.000s] (  1/207) \x1b[35;1mx86jit-core\x1b[0m vm::\x1b[34;1mcolored\x1b[0m
        FAIL [   6.500s] x86jit-tests::isa a_failed_test
        PASS [   5.900s] (207/207) x86jit-core vm::under_the_bound
     Summary [   9.514s] 4 tests run: 3 passed, 1 failed, 449 skipped
"""

    def missing(self, text, *args):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "timings"
            path.write_text(text)
            return subprocess.run([sys.executable, "-B", str(SCRIPT), "missing", *args, str(path)],
                                  text=True, capture_output=True, check=False)

    def test_nextest_output_and_junit_give_list_lines_on_stdout(self):
        result = self.missing(self.OUTPUT)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(result.stdout.splitlines(), [
            "x86jit-core vm::colored",
            "x86jit-tests::legacy planted_slow_test",
            "x86jit-tests::isa a_failed_test",
        ])
        result = self.missing(junit({SLOW: 7.25, ("x86jit-core", "vm::fast"): 1.0}))
        self.assertEqual((result.returncode, result.stdout),
                         (1, "x86jit-tests::legacy planted_slow_test\n"))

    def test_listed_and_heavy_tests_are_not_missing(self):
        cases = {entry.key: 60.0 for entry in tiers.read_list()}
        cases[("x86jit-tests::fuzz_robustness", "long_campaign")] = 400.0
        result = self.missing(junit(cases))
        self.assertEqual((result.returncode, result.stdout), (0, ""))

    def test_the_bound_is_an_option(self):
        self.assertEqual(self.missing(self.OUTPUT, "--bound", "10").returncode, 0)
        self.assertIn("under_the_bound", self.missing(self.OUTPUT, "--bound", "5").stdout)

    def test_a_file_without_results_is_an_input_error(self):
        self.assertEqual(self.missing("nothing here\n").returncode, 2)


class SlowList(unittest.TestCase):
    def test_the_fast_profile_matches_the_slow_list(self):
        result = subprocess.run([sys.executable, "-B", str(SCRIPT), "sync", "--check"],
                                text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_every_listed_test_is_excluded_by_the_fast_filter(self):
        expression = tiers.fast_filter(tiers.read_list())
        for entry in tiers.read_list():
            with self.subTest(test=entry.test):
                self.assertRegex(expression, re.escape(f"binary_id(={entry.binary}) & (")
                                 + r"[^\n]*" + re.escape(f"test(={entry.test})"))
        self.assertTrue(expression.startswith("not (binary(fuzz_robustness))"))

    def test_lane_globs_name_known_lanes(self):
        lanes = ("linux-x86_64", "linux-aarch64", "macos-aarch64")
        for entry in tiers.read_list():
            if entry.only:
                with self.subTest(test=entry.test):
                    self.assertTrue(any(entry.applies_to(lane) for lane in lanes))

    def test_listed_test_files_exist(self):
        # An integration-test binary is a file or a directory with main.rs, whose
        # modules are files beside it; a renamed file shows up here before a CI
        # run reports the entries as gone.
        for entry in tiers.read_list():
            crate, _, binary = entry.binary.partition("::")
            self.assertTrue((ROOT / crate).is_dir(), entry.binary)
            if binary and not binary.startswith("bin/"):
                tests = ROOT / crate / "tests"
                with self.subTest(binary=entry.binary, test=entry.test):
                    if (tests / binary / "main.rs").is_file():
                        module = entry.test.split("::", 1)[0]
                        self.assertTrue((tests / binary / f"{module}.rs").is_file())
                    else:
                        self.assertTrue((tests / f"{binary}.rs").is_file())

    def test_malformed_and_duplicate_entries_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "slow-tests.txt"
            for text in ("x86jit-core\n", "x86jit-core a b c\n", "x86jit-core a only=\n",
                         "x86jit-core a\nx86jit-core a\n", "x86jit-core a-b\n"):
                with self.subTest(text=text):
                    path.write_text(text)
                    with self.assertRaises(tiers.ListError):
                        tiers.read_list(path)
            path.write_text("# comment\n\nx86jit-core a::b only=*-aarch64  # why\n")
            (entry,) = tiers.read_list(path)
            self.assertEqual((entry.binary, entry.test, entry.only),
                             ("x86jit-core", "a::b", "*-aarch64"))

    def test_heavy_profile_selects_the_robustness_binary_and_the_soaks(self):
        text = tiers.NEXTEST.read_text()
        heavy = text.split("[profile.heavy]", 1)[1].split("'''", 2)[1]
        self.assertIn("binary(fuzz_robustness)", heavy)
        self.assertIn("test(=dense_reclamation_soak)", heavy)
        self.assertIn("test(=hundred_thousand_units_have_bounded_mappings_and_residency)",
                      heavy)


if __name__ == "__main__":
    unittest.main()
