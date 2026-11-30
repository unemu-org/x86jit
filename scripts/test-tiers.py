#!/usr/bin/env python3
"""Keep the fast test tier honest: the slow list, the nextest filter and the ratchet.

    python3 -B scripts/test-tiers.py filter
    python3 -B scripts/test-tiers.py sync [--check]
    python3 -B scripts/test-tiers.py missing [--bound S] <junit.xml | nextest output>...
    python3 -B scripts/test-tiers.py ratchet [--tier full|fast] [--lane LANE] [--bound S] <junit.xml>...
    python3 -B scripts/test-tiers.py report [--enforce] [--lines FILE] <directory>

Run from anywhere in the repository. The tiers are nextest profiles in
.config/nextest.toml (backlog/docs/commands.md § Test tiers):

  fast   every test except fuzz_robustness and the tests in .config/slow-tests.txt.
         The local hand-back gate (scripts/test-scope.sh).
  ci     the full tier: everything except fuzz_robustness, with a JUnit report.
         CI runs it on every lane, in shards (scripts/ci-gate.sh tests K-of-N).
  heavy  fuzz_robustness and the ignored soaks, run with --run-ignored all.

.config/slow-tests.txt is the source of the slow list. `filter` prints the fast
profile's filterset; `sync` writes it into the generated block of nextest.toml,
and `sync --check` exits 1 when the block differs (the gate-script tests run it).

`missing` is the worker's check before a push: it reads JUnit reports or captured
nextest output, prints the list line of every unlisted test over the bound, ready
to append to .config/slow-tests.txt, and exits 1 if there is one. Its bound is
lower than the ratchet's, since the CI runners are slower than most workstations.

`ratchet` reads the JUnit reports of one nextest run (all its shards). On the full
tier it fails when
a test that the fast tier runs took longer than the bound, and when a listed test
that applies to this lane is missing from the report: either the tier grew a slow
test, or the list names a test that no longer exists. On the fast tier only the
timing is checked, since the listed tests are not run. It prints the fast-tier
tests over the admission threshold as candidates for the list without failing.

`report` is the ratchet of a CI run: it reads every junit-<lane>-<K>-of-<N>
directory under <directory>, each the report of one shard, and prints the lines to
add to the list and the entries to remove; --lines also writes the former to a file.
Under GitHub Actions it adds them to the job summary and an annotation. Without
--enforce (every ref but main) findings are a warning; with it they exit 1. A lane
without all of its shards is checked for timings only.
Exit status: 0 pass, 1 a check failed, 2 a usage or input error.
"""

import argparse
import fnmatch
import os
from pathlib import Path
import platform
import re
import sys
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
SLOW_LIST = ROOT / ".config" / "slow-tests.txt"
NEXTEST = ROOT / ".config" / "nextest.toml"
# A test enters the slow list when it takes longer than this on any lane.
ADMISSION_SECONDS = 5.0
# The ratchet fails above this. The gap to the admission threshold absorbs the
# run-to-run variance of shared runners, so a test listed at the threshold's
# edge does not fail every other run.
DEFAULT_BOUND_SECONDS = 10.0
# `missing`, run before a push: a test this slow on a workstation is likely to be
# over the ratchet's bound on a CI runner.
LOCAL_BOUND_SECONDS = 6.0
# Never in the fast or full tier: the heavy profile runs it.
HEAVY_BINARIES = ("fuzz_robustness",)
BEGIN = "# BEGIN generated fast-tier filter"
END = "# END generated fast-tier filter"
TEST_NAME = re.compile(r"^[A-Za-z0-9_:]+$")
BINARY_ID = re.compile(r"^[A-Za-z0-9_-]+(::[A-Za-z0-9_/-]+)?$")
# A finished test in nextest's output: `PASS [   6.123s] (12/345) <binary-id> <test>`.
RESULT_LINE = re.compile(r"^\s*(?:PASS|LEAK|FAIL|TIMEOUT|SIG[A-Z]+|ABORT)\s+\[>?\s*([0-9.]+)s\]\s+"
                         r"(?:\(\s*\d+/\d+\)\s+)?(\S+)\s+([A-Za-z0-9_:]+)\s*$")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
SHARD_DIR = re.compile(r"^junit-(?P<lane>.+)-(?P<shard>\d+)-of-(?P<count>\d+)$")


class ListError(Exception):
    pass


class Entry:
    def __init__(self, binary, test, only, line):
        self.binary = binary
        self.test = test
        self.only = only
        self.line = line

    @property
    def key(self):
        return (self.binary, self.test)

    def applies_to(self, lane):
        return self.only is None or fnmatch.fnmatchcase(lane, self.only)


def read_list(path=SLOW_LIST):
    """The slow list: `<binary-id> <test-name> [only=<lane glob>]` per line."""
    entries = []
    seen = set()
    for number, raw in enumerate(path.read_text().splitlines(), 1):
        text = raw.split("#", 1)[0].strip()
        if not text:
            continue
        fields = text.split()
        only = None
        if len(fields) == 3 and fields[2].startswith("only="):
            only = fields[2][len("only="):]
        elif len(fields) != 2:
            raise ListError(f"{path.name}:{number}: expected `<binary-id> <test> "
                            f"[only=<lane glob>]`, got {raw!r}")
        binary, test = fields[:2]
        if not BINARY_ID.match(binary) or not TEST_NAME.match(test) or only == "":
            raise ListError(f"{path.name}:{number}: malformed entry {raw!r}")
        if (binary, test) in seen:
            raise ListError(f"{path.name}:{number}: duplicate entry {binary} {test}")
        seen.add((binary, test))
        entries.append(Entry(binary, test, only, number))
    return entries


def fast_filter(entries):
    """The fast profile's filterset: one exclusion line per binary, sorted."""
    by_binary = {}
    for entry in entries:
        by_binary.setdefault(entry.binary, []).append(entry.test)
    lines = [" | ".join(f"binary({name})" for name in HEAVY_BINARIES)]
    lines[0] = f"not ({lines[0]})"
    for binary in sorted(by_binary):
        tests = " | ".join(f"test(={name})" for name in sorted(by_binary[binary]))
        lines.append(f"& not (binary_id(={binary}) & ({tests}))")
    return "\n".join(lines)


def generated_block(entries):
    return "\n".join([
        BEGIN,
        "# Written by `python3 -B scripts/test-tiers.py sync` from .config/slow-tests.txt;",
        "# edit the list, not this block.",
        "[profile.fast]",
        "default-filter = '''",
        fast_filter(entries),
        "'''",
        END,
    ])


def sync(check):
    text = NEXTEST.read_text()
    start = text.find(BEGIN)
    end = text.find(END)
    if start < 0 or end < start:
        print(f"test-tiers: {NEXTEST.name} has no generated block", file=sys.stderr)
        return 2
    end += len(END)
    updated = text[:start] + generated_block(read_list()) + text[end:]
    if updated == text:
        return 0
    if check:
        print(f"test-tiers: the fast-tier filter in {NEXTEST.relative_to(ROOT)} is out of "
              "date; run `python3 -B scripts/test-tiers.py sync`", file=sys.stderr)
        return 1
    NEXTEST.write_text(updated)
    print(f"test-tiers: updated {NEXTEST.relative_to(ROOT)}")
    return 0


def host_lane():
    system = platform.system().lower()
    system = {"darwin": "macos"}.get(system, system)
    machine = platform.machine().lower()
    machine = {"arm64": "aarch64", "amd64": "x86_64"}.get(machine, machine)
    return f"{system}-{machine}"


def read_junit(path):
    """{(binary-id, test): seconds} from a nextest JUnit report."""
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError) as error:
        raise ListError(f"cannot read the JUnit report {path}: {error}")
    times = {}
    for case in root.iter("testcase"):
        binary = case.get("classname")
        name = case.get("name")
        if not binary or not name:
            raise ListError(f"{path}: a testcase without classname or name")
        times[(binary, name)] = float(case.get("time") or 0.0)
    if not times:
        raise ListError(f"{path}: the report has no test cases")
    return times


def heavy(key):
    binary = key[0].split("::", 1)[-1]
    return binary in HEAVY_BINARIES


def merge(reports):
    """One {(binary-id, test): seconds} from several reports."""
    times = {}
    for report in reports:
        for key, seconds in report.items():
            times[key] = max(seconds, times.get(key, 0.0))
    return times


def read_output(path):
    """{(binary-id, test): seconds} from nextest's captured terminal output."""
    times = {}
    for raw in path.read_text(errors="replace").splitlines():
        match = RESULT_LINE.match(ANSI.sub("", raw))
        if match and BINARY_ID.match(match.group(2)):
            key = (match.group(2), match.group(3))
            times[key] = max(float(match.group(1)), times.get(key, 0.0))
    if not times:
        raise ListError(f"{path}: neither a JUnit report nor nextest output with test results")
    return times


def read_timings(path):
    """A JUnit report or captured nextest output, told apart by the first character."""
    try:
        with path.open(errors="replace") as handle:
            xml = handle.read(64).lstrip("\ufeff \t\r\n").startswith("<")
    except OSError as error:
        raise ListError(f"cannot read {path}: {error}")
    return read_junit(path) if xml else read_output(path)


def over_bound(times, entries, bound):
    """[(seconds, key)] of the fast-tier tests over the bound, slowest first."""
    listed = {entry.key for entry in entries}
    return sorted(((seconds, key) for key, seconds in times.items()
                   if key not in listed and not heavy(key) and seconds > bound),
                  reverse=True)


def gone(times, entries, lane):
    """The entries that apply to the lane and that its full-tier report lacks."""
    return [entry for entry in entries
            if entry.applies_to(lane) and entry.key not in times]


def ratchet(junits, tier, lane, bound):
    entries = read_list()
    listed = {entry.key for entry in entries}
    times = merge(read_junit(path) for path in junits)
    failures = []
    for seconds, (binary, test) in over_bound(times, entries, bound):
        failures.append(f"{seconds:8.3f}s  {binary} {test}  (fast tier, over the "
                        f"{bound:g} s bound: add it to .config/slow-tests.txt)")
    if tier == "full":
        for entry in gone(times, entries, lane):
            failures.append(f"   gone   {entry.binary} {entry.test}  (.config/slow-tests.txt:"
                            f"{entry.line} names a test this {lane} run did not report: "
                            "remove it, or mark the lanes it exists on with only=)")
    candidates = [row for row in over_bound(times, entries, ADMISSION_SECONDS)
                  if row[0] <= bound]
    ran = sum(1 for key in times if key not in listed and not heavy(key))
    print(f"test-tiers: {tier} tier on {lane}: {ran} fast-tier tests checked against "
          f"{bound:g} s, {len(entries)} listed")
    for seconds, (binary, test) in candidates:
        print(f"  candidate {seconds:8.3f}s  {binary} {test}  (over the "
              f"{ADMISSION_SECONDS:g} s admission threshold)")
    if failures:
        print(f"test-tiers: {len(failures)} ratchet failures:")
        for line in failures:
            print(f"  {line}")
        return 1
    print("test-tiers: ratchet passed")
    return 0


def missing(paths, bound):
    """Print the slow-list lines that the given timings call for."""
    rows = over_bound(merge(read_timings(path) for path in paths), read_list(), bound)
    if not rows:
        print(f"test-tiers: no unlisted test over {bound:g} s", file=sys.stderr)
        return 0
    for seconds, (binary, test) in rows:
        print(f"{binary} {test}")
        print(f"test-tiers: {seconds:.3f} s  {binary} {test}", file=sys.stderr)
    print(f"test-tiers: {len(rows)} unlisted tests over {bound:g} s: append the lines above to "
          ".config/slow-tests.txt (with only=<lane glob> for a test that does not exist on every "
          "lane) and run `python3 -B scripts/test-tiers.py sync`", file=sys.stderr)
    return 1


class Lane:
    """The full-tier reports of one lane's shards."""

    def __init__(self, name):
        self.name = name
        self.count = 0
        self.shards = {}

    @property
    def complete(self):
        return bool(self.count) and set(self.shards) == set(range(1, self.count + 1))

    @property
    def times(self):
        return merge(self.shards.values())


def read_lanes(directory):
    lanes = {}
    for path in sorted(directory.glob("junit-*")):
        match = SHARD_DIR.match(path.name)
        reports = sorted(path.glob("*.xml"))
        if not match or not reports:
            continue
        lane = lanes.setdefault(match["lane"], Lane(match["lane"]))
        lane.count = max(lane.count, int(match["count"]))
        lane.shards[int(match["shard"])] = merge(read_junit(report) for report in reports)
    return [lanes[name] for name in sorted(lanes)]


def list_line(key, lanes):
    """The slow-list line of a test, with only= when a complete lane lacks it."""
    line = f"{key[0]} {key[1]}"
    present = {lane.name for lane in lanes if key in lane.times}
    absent = {lane.name for lane in lanes if lane.complete and key not in lane.times}
    if not absent:
        return line
    arches = {name.rsplit("-", 1)[-1] for name in present}
    # An aarch64-only test is not limited to Linux: macOS arm64 runs it as well.
    if arches == {"aarch64"}:
        return f"{line} only=*-aarch64"
    return f"{line} only={sorted(present)[0]}"


def annotate(level, message):
    if os.environ.get("GITHUB_ACTIONS") == "true":
        text = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        print(f"::{level} title=fast-tier ratchet::{text}")


def summarize(text):
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(text + "\n")


def report(directory, bound, enforce, lines_file):
    entries = read_list()
    lanes = read_lanes(directory)
    if not lanes:
        message = f"no test timings under {directory}; the slow list is not checked"
        print(f"test-tiers: {message}")
        annotate("warning", message)
        summarize(f"### Fast-tier ratchet\n\n{message[0].upper()}{message[1:]}.")
        return 0
    slow, stale, notes = {}, {}, []
    for lane in lanes:
        if not lane.complete:
            notes.append(f"{lane.name}: {len(lane.shards)} of {lane.count} shards reported; "
                         "timings only")
        for seconds, key in over_bound(lane.times, entries, bound):
            slow.setdefault(key, []).append((lane.name, seconds))
        if lane.complete:
            for entry in gone(lane.times, entries, lane.name):
                stale.setdefault(entry, []).append(lane.name)
        print(f"test-tiers: {lane.name}: {len(lane.times)} tests reported, bound {bound:g} s, "
              f"{len(entries)} listed")
    for note in notes:
        print(f"test-tiers: {note}")
    add = [list_line(key, lanes) for key in sorted(slow)]
    remove = sorted(stale, key=lambda entry: entry.line)
    if lines_file and add:
        lines_file.write_text("".join(f"{line}\n" for line in add))
    summary = ["### Fast-tier ratchet", ""]
    if not add and not remove:
        print("test-tiers: ratchet passed")
        summarize("\n".join(summary + ["Passed."] + [f"- {note}" for note in notes]))
        return 0
    message = []
    if add:
        message.append(f"{len(add)} fast-tier tests over {bound:g} s. Append to "
                       ".config/slow-tests.txt and run `python3 -B scripts/test-tiers.py sync`:")
        message += add
        summary += [f"Over the {bound:g} s bound. Append to `.config/slow-tests.txt`, then run "
                    "`python3 -B scripts/test-tiers.py sync`:", "", "```text", *add, "```", "",
                    "| Test | Measured |", "| ---- | -------- |"]
        for key in sorted(slow):
            measured = ", ".join(f"{lane} {seconds:.1f} s" for lane, seconds in slow[key])
            summary.append(f"| `{key[0]} {key[1]}` | {measured} |")
        summary.append("")
    if remove:
        rows = [f"line {entry.line}: {entry.binary} {entry.test} (not on "
                f"{', '.join(stale[entry])})" for entry in remove]
        message.append(f"{len(remove)} listed tests that a lane did not report. Remove them from "
                       ".config/slow-tests.txt, or mark the lanes they exist on with only=:")
        message += rows
        summary += ["Listed but not reported. Remove from `.config/slow-tests.txt`, or mark the "
                    "lanes with `only=`:", "", *(f"- {row}" for row in rows), ""]
    print("\n".join(message))
    annotate("error" if enforce else "warning", "\n".join(message))
    summary.append("This ref is enforced: the job fails until the list is complete." if enforce
                   else "A warning here; the same check fails on `main` until the list is "
                        "complete.")
    summarize("\n".join(summary + [f"- {note}" for note in notes]))
    return 1 if enforce else 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("filter", help="print the fast profile's filterset")
    sync_parser = commands.add_parser("sync", help="write the filter into nextest.toml")
    sync_parser.add_argument("--check", action="store_true",
                             help="exit 1 instead of writing when the block is stale")
    missing_parser = commands.add_parser(
        "missing", help="print the slow-list lines that a local run calls for")
    missing_parser.add_argument("timings", type=Path, nargs="+",
                                help="JUnit report or captured nextest output")
    missing_parser.add_argument("--bound", type=float, default=LOCAL_BOUND_SECONDS,
                                help="seconds (default %(default)s)")
    ratchet_parser = commands.add_parser("ratchet", help="check a nextest JUnit report")
    ratchet_parser.add_argument("junit", type=Path, nargs="+")
    ratchet_parser.add_argument("--tier", choices=("full", "fast"), default="full")
    ratchet_parser.add_argument("--lane", default=host_lane(),
                                help="<os>-<arch>, matched by only= (default: this host, "
                                     "%(default)s)")
    ratchet_parser.add_argument("--bound", type=float, default=DEFAULT_BOUND_SECONDS,
                                help="seconds (default %(default)s)")
    report_parser = commands.add_parser("report", help="check the shard reports of a CI run")
    report_parser.add_argument("directory", type=Path)
    report_parser.add_argument("--bound", type=float, default=DEFAULT_BOUND_SECONDS,
                               help="seconds (default %(default)s)")
    report_parser.add_argument("--enforce", action="store_true",
                               help="exit 1 on findings instead of warning")
    report_parser.add_argument("--lines", type=Path, help="write the lines to add to this file")
    args = parser.parse_args(argv)
    try:
        if args.command == "filter":
            print(fast_filter(read_list()))
            return 0
        if args.command == "sync":
            return sync(args.check)
        if args.command == "missing":
            return missing(args.timings, args.bound)
        if args.command == "report":
            return report(args.directory, args.bound, args.enforce, args.lines)
        return ratchet(args.junit, args.tier, args.lane, args.bound)
    except ListError as error:
        print(f"test-tiers: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
