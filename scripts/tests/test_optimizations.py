"""The table of caches and optimizations (backlog/docs/optimizations.md,
xj-zw2.10) against the code: each row's clocks exist in
`vm::invalidation::Clock`, its off-switch is defined and the reference mode
(`vm/legacy/reference.rs`) lists what the row says it does, its witness test
exists, a converted dependent has its column in the invalidation matrix
(`machine_clocks.rs`) and the clocks of its `Assumes` impl, and its marker
comment stands beside its type. Reads sources only; no cargo build."""

import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "backlog" / "docs" / "optimizations.md"
CORE = ROOT / "x86jit-core" / "src"
INVALIDATION = CORE / "vm" / "invalidation.rs"
REFERENCE = CORE / "vm" / "legacy" / "reference.rs"
MATRIX = ROOT / "x86jit-tests" / "tests" / "legacy" / "machine_clocks.rs"

COLUMNS = [
    "Name", "Owner", "Assumes", "Provides", "Advanced or cleared by",
    "Capacity and eviction", "Off-switch", "Reference mode", "Witness",
    "Matrix", "Measured benefit",
]
MARKER = "// Optimization row: {}."
# The owner's identifier stands within this many lines after its marker.
MARKER_REACH = 12


def split_row(line):
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def parse_table(text):
    """The header and the rows of the table under `## Table`."""
    body = text.split("\n## Table\n", 1)[1]
    lines = [l for l in body.splitlines() if l.startswith("|")]
    header = split_row(lines[0])
    rows = [split_row(l) for l in lines[2:]]
    return header, rows


def enum_variants(source, name):
    block = re.search(r"pub enum %s \{(.*?)\n\}" % name, source, re.S).group(1)
    return re.findall(r"^    ([A-Z]\w*)\b", block, re.M)


def core_sources():
    return {p: p.read_text() for p in sorted(CORE.rglob("*.rs"))}


def resolve_clocks(expr, text, depth=0):
    """The clocks a `ClockSet` expression of the `Assumes` declarations names."""
    if depth > 8:
        raise ValueError(f"unresolved ASSUMES chain at {expr!r}")
    expr = " ".join(expr.split())
    if "ClockSet::of" in expr:
        listed = re.search(r"ClockSet::of\(\s*&\[(.*?)\]\s*\)", expr, re.S)
        if listed is None:
            raise ValueError(f"unparsed ClockSet::of in {expr!r}")
        return {name.split("::")[-1].strip() for name in listed.group(1).split(",") if name.strip()}
    if "ClockSet::EMPTY" in expr:
        return set()
    impl = re.match(r"<\s*(?:[\w:]+::)?(\w+)(?:<[^>]*>)?\s+as\s+[\w:]*Assumes\s*>::ASSUMES$", expr) or \
        re.match(r"(?:[\w:]+::)?(\w+)::ASSUMES$", expr)
    if impl:
        found = re.search(
            r"impl[^{;]*\bAssumes for %s(?:<[^>]*>)?\s*\{\s*const ASSUMES:[^=]*=(.*?);\s*\}" % impl.group(1),
            text, re.S)
        if not found:
            raise ValueError(f"no Assumes impl for {impl.group(1)}")
        return resolve_clocks(found.group(1), text, depth + 1)
    const = re.match(r"(?:[\w:]+::)?([A-Z][A-Z0-9_]+)$", expr)
    if const:
        found = re.search(r"const %s:\s*[\w:]*ClockSet\s*=(.*?);" % const.group(1), text, re.S)
        if not found:
            raise ValueError(f"no const {const.group(1)}")
        return resolve_clocks(found.group(1), text, depth + 1)
    raise ValueError(f"unparsed ASSUMES expression {expr!r}")


def dependent_assumes(invalidation, text):
    body = re.search(r"pub const fn assumes\(self\) -> ClockSet \{(.*?)\n    \}",
                     invalidation, re.S).group(1)
    arms = re.findall(r"Self::(\w+) =>\s*(.*?),\n", body, re.S)
    return {name: resolve_clocks(expr, text) for name, expr in arms}


def reference_lists(source):
    """The reference mode's two lists: what it turns off and what it keeps."""
    doc = " ".join(l[3:].strip() for l in source.splitlines() if l.startswith("//!"))
    doc = " ".join(doc.split())
    off, kept = doc.split("Off in a reference run:", 1)[1].split("Kept,", 1)
    return off, kept


def backticked(cell):
    return re.findall(r"`([^`]+)`", cell)


def snake(name):
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


class Context:
    """Everything the checks read, loaded once."""

    def __init__(self, table_text):
        self.header, self.rows = parse_table(table_text)
        self.sources = core_sources()
        self.text = "\n".join(self.sources.values())
        invalidation = INVALIDATION.read_text()
        self.clocks = set(enum_variants(invalidation, "Clock"))
        self.dependents = enum_variants(invalidation, "Dependent")
        self.assumes = dependent_assumes(invalidation, self.text)
        self.off, self.kept = reference_lists(REFERENCE.read_text())
        self.matrix = MATRIX.read_text()


def row_problems(row, ctx):
    """What is wrong with one row, as messages naming its cell."""
    problems = []
    if len(row) != len(COLUMNS):
        return [f"has {len(row)} cells, the table has {len(COLUMNS)} columns"]
    cell = dict(zip(COLUMNS, row))
    name = cell["Name"]
    for column, value in cell.items():
        if not value:
            problems.append(f"{column} is empty (write UNKNOWN)")

    # Owner: the file, and the marker beside the identifier.
    owner = backticked(cell["Owner"])
    if len(owner) != 2:
        problems.append("Owner must be `path` `Ident`")
    else:
        path, ident = ROOT / owner[0], owner[1]
        if not path.is_file():
            problems.append(f"Owner file {owner[0]} does not exist")
        else:
            lines = path.read_text().splitlines()
            marks = [i for i, l in enumerate(lines) if l.strip() == MARKER.format(name)]
            if len(marks) != 1:
                problems.append(
                    f"Owner file {owner[0]} has {len(marks)} markers "
                    f"'{MARKER.format(name)}', not one")
            elif not any(re.search(r"\b%s\b" % re.escape(ident), l)
                         for l in lines[marks[0] + 1:marks[0] + 1 + MARKER_REACH]):
                problems.append(f"`{ident}` is not within {MARKER_REACH} lines after the marker")

    # Assumes: clocks before the first `;`.
    clocks_part = cell["Assumes"].split(";", 1)[0].strip()
    stated = None
    if clocks_part == "none":
        stated = set()
    elif clocks_part != "UNKNOWN":
        stated = {c.strip() for c in clocks_part.split(",")}
        for clock in sorted(stated - ctx.clocks):
            problems.append(f"Assumes names clock {clock!r}, which `Clock` does not have "
                            f"(it has {', '.join(sorted(ctx.clocks))})")

    # Off-switch: defined in the core.
    switch = cell["Off-switch"]
    if switch not in ("none", "UNKNOWN"):
        idents = backticked(switch)
        if len(idents) != 1:
            problems.append("Off-switch must be one `ident`, none or UNKNOWN")
        else:
            last = idents[0].split("::")[-1]
            if not re.search(r"\b(?:fn|static|const|enum|struct)\s+%s\b" % re.escape(last), ctx.text):
                problems.append(f"Off-switch `{idents[0]}` is defined nowhere in x86jit-core/src")

    # Reference mode: the phrase stands in the list it names.
    reference = cell["Reference mode"]
    kind, _, phrase = reference.partition(":")
    phrase = " ".join(phrase.split())
    if kind == "off":
        if switch in ("none", "UNKNOWN"):
            problems.append("Reference mode is off, but no Off-switch is named")
        if not phrase or phrase not in ctx.off:
            problems.append(f"Reference mode phrase {phrase!r} is not in reference.rs's "
                            "'Off in a reference run' list")
    elif kind == "kept":
        if not phrase or phrase not in ctx.kept:
            problems.append(f"Reference mode phrase {phrase!r} is not in reference.rs's 'Kept' list")
    elif reference not in ("absent", "not-covered", "UNKNOWN"):
        problems.append("Reference mode must be off: <phrase>, kept: <phrase>, absent, "
                        "not-covered or UNKNOWN")

    # Witness: the test exists.
    witness = cell["Witness"]
    if witness != "UNKNOWN":
        names = backticked(witness)
        if len(names) != 1 or ".rs::" not in names[0]:
            problems.append("Witness must be `path.rs::name` or UNKNOWN")
        else:
            file, _, rest = names[0].partition(".rs::")
            path = ROOT / (file + ".rs")
            *modules, test = rest.split("::")
            if not path.is_file():
                problems.append(f"Witness file {file}.rs does not exist")
            else:
                source = path.read_text()
                for module in modules:
                    if not re.search(r"\bmod %s\b" % re.escape(module), source):
                        problems.append(f"Witness module {module} is not in {file}.rs")
                if not (re.search(r"\bfn %s\(" % re.escape(test), source)
                        or re.search(r"^\s*%s Event::" % re.escape(test), source, re.M)):
                    problems.append(f"Witness test {test} is not in {file}.rs")

    # Matrix: a converted dependent's column and its clocks.
    matrix = cell["Matrix"]
    if matrix != "not converted":
        found = re.fullmatch(r"Dependent::(\w+)", matrix)
        if not found or found.group(1) not in ctx.dependents:
            problems.append(f"Matrix {matrix!r} is no `Dependent` variant "
                            f"({', '.join(ctx.dependents)})")
        else:
            variant = found.group(1)
            module = re.search(r"^mod %s \{\n(.*?)^\}" % snake(variant), ctx.matrix, re.S | re.M)
            if not module or f"cells!(Dependent::{variant})" not in module.group(1):
                problems.append(f"machine_clocks.rs has no column `mod {snake(variant)}` "
                                f"of Dependent::{variant}")
            if stated is not None and stated != ctx.assumes[variant]:
                problems.append(
                    f"Assumes says {sorted(stated)}, but Dependent::{variant}'s "
                    f"Assumes impl names {sorted(ctx.assumes[variant])}")
    return problems


class OptimizationTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = Context(TABLE.read_text())

    def test_the_header_is_the_documented_columns(self):
        self.assertEqual(self.ctx.header, COLUMNS)

    def test_every_row_holds(self):
        for row in self.ctx.rows:
            with self.subTest(row=row[0]):
                problems = row_problems(row, self.ctx)
                self.assertEqual(problems, [], f"row {row[0]!r}: " + "; ".join(problems))

    def test_names_are_unique(self):
        names = [row[0] for row in self.ctx.rows]
        self.assertEqual(sorted({n for n in names if names.count(n) > 1}), [])

    def test_every_dependent_has_one_row(self):
        converted = [row[9].removeprefix("Dependent::") for row in self.ctx.rows
                     if row[9].startswith("Dependent::")]
        for dependent in self.ctx.dependents:
            with self.subTest(dependent=dependent):
                self.assertEqual(converted.count(dependent), 1,
                                 f"Dependent::{dependent} needs exactly one row")

    def test_every_marker_names_a_row(self):
        names = {row[0] for row in self.ctx.rows}
        for path, source in self.ctx.sources.items():
            for marker in re.findall(r"// Optimization row: (.*)\.$", source, re.M):
                with self.subTest(marker=marker):
                    self.assertIn(marker, names,
                                  f"{path.relative_to(ROOT)} marks {marker!r}, which has no row")


class OptimizationTableCatches(unittest.TestCase):
    """The checks fail on rows broken on purpose."""

    @classmethod
    def setUpClass(cls):
        cls.ctx = Context(TABLE.read_text())
        cls.row = next(r for r in cls.ctx.rows if r[9] == "Dependent::ProofPages")

    def broken(self, column, value):
        row = list(self.row)
        row[COLUMNS.index(column)] = value
        return " ".join(row_problems(row, self.ctx))

    def test_the_unbroken_row_holds(self):
        self.assertEqual(row_problems(self.row, self.ctx), [])

    def test_an_unknown_clock(self):
        self.assertIn("'Pages'", self.broken("Assumes", "Tlb, Pages; facts"))

    def test_clocks_other_than_the_assumes_impl(self):
        self.assertIn("Assumes impl names ['Tlb']", self.broken("Assumes", "Tlb, Source"))

    def test_a_missing_off_switch(self):
        self.assertIn("defined nowhere", self.broken("Off-switch", "`no_such_switch_for_test`"))

    def test_a_reference_phrase_the_reference_mode_does_not_list(self):
        self.assertIn("not in reference.rs", self.broken("Reference mode", "off: the return ring"))

    def test_a_missing_witness(self):
        self.assertIn("is not in", self.broken(
            "Witness", "`x86jit-tests/tests/legacy/machine_clocks.rs::proof_pages::no_such_event`"))

    def test_a_dependent_without_a_column(self):
        self.assertIn("no `Dependent` variant", self.broken("Matrix", "Dependent::NoSuchDependent"))

    def test_a_missing_marker(self):
        self.assertIn("markers", self.broken("Name", "no such row"))


if __name__ == "__main__":
    unittest.main()
