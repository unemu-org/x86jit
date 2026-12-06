#!/usr/bin/env python3
"""Local/pre-push bead-status guard for the structural lift audit.

CI runs the Rust audit and stubbed guard tests, without a bead database. This
guard queries bd only for entries in the shared defect list; an empty list needs
no bd installation. Run from any directory in a checkout with access to beads.
"""

import json
from pathlib import Path
import re
import subprocess
import sys


DEFECTS = Path(__file__).resolve().parents[1] / "x86jit-tests/compat/lift-effect-defects.json"


def check(path=DEFECTS):
    entries = json.loads(path.read_text())
    if not isinstance(entries, list):
        raise ValueError("defect list must be an array")
    seen = set()
    beads = set()
    for entry in entries:
        if (not isinstance(entry, dict) or set(entry) != {"mnemonic", "bead"}
                or not isinstance(entry["mnemonic"], str)
                or not re.fullmatch(r"[A-Z][A-Za-z0-9]*", entry["mnemonic"])
                or not isinstance(entry["bead"], str)
                or not re.fullmatch(r"xj-[a-z0-9]+(?:\.[0-9]+)*", entry["bead"])):
            raise ValueError(f"malformed defect entry: {entry!r}")
        if entry["mnemonic"] in seen:
            raise ValueError(f"duplicate mnemonic: {entry['mnemonic']}")
        seen.add(entry["mnemonic"])
        beads.add(entry["bead"])
    for bead in sorted(beads):
        result = subprocess.run(
            ["bd", "show", bead, "--json"], cwd=DEFECTS.parents[2],
            text=True, capture_output=True, check=True, timeout=30)
        records = json.loads(result.stdout)
        if (not isinstance(records, list) or len(records) != 1
                or not isinstance(records[0], dict)
                or records[0].get("id") != bead):
            raise ValueError(f"{bead}: expected exactly one matching bead")
        status = records[0].get("status")
        if status not in {"open", "in_progress"}:
            raise ValueError(f"{bead}: status {status!r}; remove its lift-effect waiver")
    return len(entries)


def main():
    try:
        count = check()
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"lift-effect defect guard: {error}", file=sys.stderr)
        return 1
    print(f"lift-effect defect guard: {count} waivers, all tasks open")
    return 0


if __name__ == "__main__":
    sys.exit(main())
