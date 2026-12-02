#!/usr/bin/env python3
"""Count the interpreter walk's monomorphized copies and hold them to a budget.

    python3 -B scripts/copy-census.py [--target TRIPLE] [--rlib PATH] [--update]

Run from anywhere in the repository. The interpreter's dispatchers
(`interpret_block_inner`, `walk_instruction`, `walk_child`, and the vCPU's
`run_dispatch`) are generic over const parameters, and every instantiation is a
full copy of a large walk (x86jit-core/src/interp/walk_copies.rs). A change that
adds one const parameter can double them without a test noticing; this census
measures them and fails when one exceeds the budget in
scripts/copy-census-budget.txt.

What is measured: the production artifact, the release rlib of x86jit-core with
its default features (`cargo build --release -p x86jit-core`). The release
profile has no LTO, so the rlib's `.rcgu.o` members are machine code, one per
codegen unit, and their symbol tables name every copy. `--rlib` takes an rlib
that is already built instead.

Which symbols hold the copies. The dispatchers and the bodies they call
(`interpret_block_body`, `walk_instruction_body`, `walk_child_body`) are
`#[inline(always)]` and leave no symbol; each instantiation is compiled as the
entry point of a `walk_copies::mN` submodule:

  block_copies        x86jit_core::interp::walk_copies::mN::block::<...>
  instruction_copies  x86jit_core::interp::walk_copies::mN::instruction::<...>
  child_copies        x86jit_core::interp::walk_copies::mN::child::<...>
  run_dispatch_copies <x86jit_core::vm::Vcpu>::run_dispatch::<...> (#[inline(never)])

A symbol is matched on its demangled name with the trailing generic arguments
removed, so a closure or inner function of a copy (`...::block::<..>::{closure#0}`)
and a function that only names a copy in its own generic arguments are not
counted. Demangling handles v0 and legacy mangling alike; under legacy mangling
every instantiation demangles to the same path, which is why copies are counted
per symbol, not per distinct name. Each `*_bytes` metric is the text size of the
counted symbols. `largest_object_text_bytes` is the text section of the largest
codegen unit (its name is printed, not budgeted): the copies are spread over
submodules so that no unit holds them all.

Tools: `llvm-nm` and `llvm-size` on PATH (the dev shell's clang wrapper provides
them as `nm` and `size`, which are the fallback), `ar` to unpack the rlib. Symbol
sizes come from `nm -S` on ELF; Mach-O symbol tables carry no sizes, so there a
symbol's size is the distance to the next text symbol, the last one ending at the
end of `__text`.

Per target. Both counts and bytes depend on the target: the dispatchers choose
the ordered memory tiers (ORDER 1 and 2) only under cfg(target_arch = "aarch64"),
so an x86_64 host has fewer copies, and code size differs per architecture. The
budget file therefore keys every value by the target triple
(`aarch64-apple-darwin.block_copies 159`). The target is `--target` (passed on to
cargo; a cross build of an rlib needs no linker) or the rustc host.

The budget is the measurement plus 10 %, rounded up. `--update` rewrites the
current target's lines from a fresh measurement and keeps the other targets'.
When a growth is intended, run it and commit the new budget with the change.

Exit status: 0 within budget, or no budget for this target (a warning: run
--update to add one); 1 a metric over its budget; 2 a usage, build or tool error.
"""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
BUDGET = ROOT / "scripts" / "copy-census-budget.txt"
PACKAGE = "x86jit-core"
HEADROOM_PERCENT = 10

# (metric prefix, regex on the demangled name without its trailing generic args).
FAMILIES = (
    ("block", re.compile(r"^x86jit_core::interp::walk_copies::m\d+::block$")),
    ("instruction", re.compile(r"^x86jit_core::interp::walk_copies::m\d+::instruction$")),
    ("child", re.compile(r"^x86jit_core::interp::walk_copies::m\d+::child$")),
    # v0: `<x86jit_core::vm::Vcpu>::run_dispatch`; legacy:
    # `x86jit_core::vm::legacy::<impl x86jit_core::vm::Vcpu>::run_dispatch`.
    ("run_dispatch", re.compile(r"^<?x86jit_core::.*::run_dispatch$")),
)
METRICS = tuple(f"{name}_{kind}" for name, _ in FAMILIES for kind in ("copies", "bytes")) + (
    "largest_object_text_bytes",)
TEXT_TYPES = frozenset("TtWw")
# A local LLVM clone suffix: `.llvm.123`, `.cold.1`, or llvm-nm's ` (.llvm.123)`.
SUFFIX = re.compile(r"(?:\s*\(\.[A-Za-z_]+\.\d+\)|\.(?:llvm|cold|part)\.\d+)+$")
BUDGET_LINE = re.compile(r"^(?P<target>[A-Za-z0-9_.-]+)\.(?P<metric>[a-z_]+)\s+(?P<value>\d+)$")
BUDGET_HEADER = """\
# Budget of scripts/copy-census.py: the interpreter walk's monomorphized copies
# and their text bytes in the release rlib of x86jit-core (default features),
# per target triple. Each value is a measurement plus 10 %, rounded up.
#
# Update after an intended growth, on the target you build for:
#     python3 -B scripts/copy-census.py --update [--target <triple>]
# and commit this file with the change that grew the copies.
"""


class CensusError(Exception):
    pass


# ---------------------------------------------------------------- parsing

def parse_nm(text):
    """`nm -S --defined-only -C` lines as (address, size or None, type, name)."""
    symbols = []
    for line in text.splitlines():
        parts = line.split(None, 3)
        if len(parts) < 3 or not _is_hex(parts[0]):
            continue
        if len(parts) == 4 and _is_hex(parts[1]) and len(parts[2]) == 1:
            symbols.append((int(parts[0], 16), int(parts[1], 16), parts[2], parts[3]))
        elif len(parts[1]) == 1:
            name = line.split(None, 2)[2]
            symbols.append((int(parts[0], 16), None, parts[1], name))
    return symbols


def _is_hex(token):
    return bool(re.fullmatch(r"[0-9a-fA-F]+", token))


def parse_size(text):
    """`size -A` lines as (section, size)."""
    sections = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1].isdigit() and not parts[0].endswith(":"):
            if parts[0] in ("section", "Total"):
                continue
            sections.append((parts[0], int(parts[1])))
    return sections


def text_section_bytes(sections, fmt):
    """The executable text of one object: `__text` (Mach-O), `.text*` (ELF)."""
    if fmt == "macho":
        return sum(size for name, size in sections if name == "__text")
    return sum(size for name, size in sections if name == ".text" or name.startswith(".text."))


def sized_text_symbols(symbols, fmt, text_end):
    """[(name, bytes)] of the text symbols of one object."""
    text = [s for s in symbols if s[2] in TEXT_TYPES]
    if fmt == "elf":
        return [(name, size or 0) for _, size, _, name in text]
    # Mach-O: no sizes; a symbol runs to the next distinct text address.
    addresses = sorted({address for address, _, _, _ in text} | {text_end})
    following = {a: b for a, b in zip(addresses, addresses[1:])}
    return [(name, following.get(address, address) - address) for address, _, _, name in text]


def base_name(name):
    """The demangled path without clone suffixes and trailing generic arguments."""
    name = SUFFIX.sub("", name.strip())
    if not name.endswith(">"):
        return name
    depth = 0
    for i in range(len(name) - 1, -1, -1):
        c = name[i]
        if c == ">" and not (i > 0 and name[i - 1] == "-"):
            depth += 1
        elif c == "<":
            depth -= 1
            if depth == 0:
                return name[:i - 2] if name[i - 2:i] == "::" else name
    return name


def classify(name):
    """The family of a copy's symbol, or None."""
    base = base_name(name)
    for family, pattern in FAMILIES:
        if pattern.match(base):
            return family
    return None


def is_clone_part(name):
    """A split-off part (`.cold.N`) whose bytes belong to a copy counted already."""
    return bool(re.search(r"\.(?:cold|part)\.\d+\)?$", name.strip()))


def census(objects):
    """objects: [(object name, fmt, nm text, size text)] -> (metrics, largest name)."""
    metrics = dict.fromkeys(METRICS, 0)
    largest = (None, -1)
    for object_name, fmt, nm_text, size_text in objects:
        text_bytes = text_section_bytes(parse_size(size_text), fmt)
        if text_bytes > largest[1]:
            largest = (object_name, text_bytes)
        for name, size in sized_text_symbols(parse_nm(nm_text), fmt, text_bytes):
            family = classify(name)
            if family is None:
                continue
            if not is_clone_part(name):
                metrics[f"{family}_copies"] += 1
            metrics[f"{family}_bytes"] += size
    metrics["largest_object_text_bytes"] = max(largest[1], 0)
    return metrics, largest[0]


# ---------------------------------------------------------------- budget

def read_budget(text):
    """{target: {metric: value}}; raises CensusError on a malformed line."""
    budget = {}
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = BUDGET_LINE.match(line)
        if not match or match["metric"] not in METRICS:
            raise CensusError(f"budget line {number}: cannot read {raw!r}")
        budget.setdefault(match["target"], {})[match["metric"]] = int(match["value"])
    return budget


def with_headroom(metrics):
    # Integer arithmetic: 100 * 1.10 is 110.00000000000001 in floating point.
    return {metric: -(-value * (100 + HEADROOM_PERCENT) // 100) for metric, value in metrics.items()}


def render_budget(budget):
    lines = [BUDGET_HEADER.rstrip("\n")]
    for target in sorted(budget):
        lines.append("")
        for metric in METRICS:
            if metric in budget[target]:
                lines.append(f"{target}.{metric} {budget[target][metric]}")
    return "\n".join(lines) + "\n"


def over_budget(metrics, limits):
    """Messages naming each metric over its limit or missing from the budget."""
    problems = []
    for metric in METRICS:
        if metric not in limits:
            problems.append(f"{metric}: no budget line")
        elif metrics[metric] > limits[metric]:
            problems.append(f"{metric}: {metrics[metric]} exceeds the budget of {limits[metric]}")
    return problems


def table(metrics, largest, limits):
    rows = [f"{'metric':<28}{'measured':>12}{'budget':>12}"]
    for metric in METRICS:
        limit = limits.get(metric, "-") if limits else "-"
        rows.append(f"{metric:<28}{metrics[metric]:>12}{limit:>12}")
    rows.append(f"largest object: {largest}")
    return "\n".join(rows)


# ---------------------------------------------------------------- tools

def find_tool(*names):
    for name in names:
        path = shutil.which(name)
        if path:
            return path
    raise CensusError(f"none of {', '.join(names)} on PATH (enter the dev shell: nix develop)")


def run(command, **kwargs):
    result = subprocess.run(command, capture_output=True, text=True, **kwargs)
    if result.returncode != 0:
        raise CensusError(f"{' '.join(map(str, command))} failed:\n{result.stderr.strip()}")
    return result.stdout


def host_target():
    for line in run(["rustc", "-vV"]).splitlines():
        if line.startswith("host:"):
            return line.split()[1]
    raise CensusError("rustc -vV names no host")


def build_rlib(target):
    command = ["cargo", "build", "--release", "--locked", "-p", PACKAGE,
               "--message-format=json-render-diagnostics"]
    if target:
        command += ["--target", target]
    result = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, text=True)
    if result.returncode != 0:
        raise CensusError(f"{' '.join(command)} failed")
    rlib = None
    for line in result.stdout.splitlines():
        message = json.loads(line)
        if message.get("reason") != "compiler-artifact":
            continue
        if message.get("target", {}).get("name") != PACKAGE.replace("-", "_"):
            continue
        rlib = next((f for f in message.get("filenames", []) if f.endswith(".rlib")), rlib)
    if not rlib:
        raise CensusError(f"cargo reported no rlib for {PACKAGE}")
    return Path(rlib)


def object_format(path):
    magic = path.read_bytes()[:4]
    if magic == b"\x7fELF":
        return "elf"
    if magic in (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf"):
        return "macho"
    raise CensusError(f"{path.name}: neither ELF nor 64-bit Mach-O")


def measure(rlib):
    nm = find_tool("llvm-nm", "nm")
    size = find_tool("llvm-size", "size")
    ar = find_tool("ar", "llvm-ar")
    with tempfile.TemporaryDirectory() as work:
        run([ar, "x", str(rlib.resolve())], cwd=work)
        objects = []
        for path in sorted(Path(work).glob("*.o")):
            objects.append((path.name, object_format(path),
                            run([nm, "-S", "--defined-only", "-C", str(path)]),
                            run([size, "-A", str(path)])))
    if not objects:
        raise CensusError(f"{rlib}: no object members (an LTO or bitcode-only build?)")
    metrics, largest = census(objects)
    if not metrics["block_copies"]:
        raise CensusError(f"{rlib}: no walk_copies::mN::block symbol (renamed, or nm cannot demangle?)")
    return metrics, largest


# ---------------------------------------------------------------- main

def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", help="target triple to build for and to budget "
                        "(default: the rustc host)")
    parser.add_argument("--rlib", type=Path, help="measure this rlib instead of building one")
    parser.add_argument("--budget", type=Path, default=BUDGET, help=argparse.SUPPRESS)
    parser.add_argument("--update", action="store_true",
                        help="rewrite this target's budget from the measurement (+10 %%)")
    args = parser.parse_args(argv)
    try:
        target = args.target or host_target()
        rlib = args.rlib or build_rlib(args.target)
        metrics, largest = measure(rlib)
        budget = read_budget(args.budget.read_text()) if args.budget.exists() else {}
    except CensusError as error:
        print(f"copy-census: {error}", file=sys.stderr)
        return 2
    if args.update:
        budget[target] = with_headroom(metrics)
        args.budget.write_text(render_budget(budget))
        print(f"{target}: budget written to {args.budget}")
    limits = budget.get(target)
    print(f"{target}: {rlib}")
    print(table(metrics, largest, limits))
    if limits is None:
        message = f"no budget for {target}; run scripts/copy-census.py --update"
        print(f"::warning::{message}" if os.environ.get("GITHUB_ACTIONS") else f"warning: {message}",
              file=sys.stderr)
        return 0
    problems = over_budget(metrics, limits)
    for problem in problems:
        print(f"copy-census: {target} {problem}", file=sys.stderr)
    if problems:
        print("An intended growth: run scripts/copy-census.py --update and commit the budget.",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
