"""The parsing, counting and budget logic of scripts/copy-census.py, on synthetic
nm and size output (backlog/docs/commands.md § Copy census). No cargo build."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "copy-census.py"
SPEC = importlib.util.spec_from_file_location("copy_census", SCRIPT)
census = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(census)

BLOCK = "x86jit_core::interp::walk_copies::m{}::block::<true, false, 0, &mut x86jit_core::vm::VcpuScratch>"
INSTRUCTION = ("x86jit_core::interp::walk_copies::m7::instruction::<false, 2, "
               "&mut x86jit_core::interp::legacy::InstructionExecution<false, 2, false, true>>")

# llvm-nm -S --defined-only -C on a Mach-O object: sizes are zero, so the
# distance to the next text symbol is the size; `__text` is 0x1000 bytes.
MACHO_NM = f"""\
0000000000000000 0000000000000000 t ltmp0
0000000000000000 0000000000000000 t {BLOCK.format(0)}
0000000000000400 0000000000000000 t {BLOCK.format(0)}::{{closure#0}}
0000000000000500 0000000000000000 T {INSTRUCTION}
0000000000000800 0000000000000000 t <x86jit_core::vm::Vcpu>::run_dispatch::<false, true, false, 0, false, false, 0, false, false>
0000000000000900 0000000000000000 t <x86jit_core::time_stats::HelperTimer>::measure::<x86jit_core::interp::walk_child<0>>
0000000000000a00 0000000000000000 s l_switch.table.{BLOCK.format(0)}
"""
MACHO_SIZE = """\
x.o  :
section                 size      addr
__text                  4096         0
__const                  512      4096
Total                   4608
"""
# GNU/llvm nm -S on an ELF object: every symbol carries its size; the text is
# split over function sections.
ELF_NM = f"""\
0000000000000000 0000000000000300 t {BLOCK.format(11)}
0000000000000000 0000000000000300 t {BLOCK.format(11)}.llvm.1234
0000000000000000 0000000000000040 t {BLOCK.format(11)}.cold.1
0000000000000000 0000000000000100 T x86jit_core::interp::walk_copies::m3::child::<2, x86jit_core::interp::child::ChildMemory<true>>
0000000000000000 0000000000000020 r .Lanon.0
                 U memcpy
"""
ELF_SIZE = """\
y.o  :
section                    size   addr
.text                         0      0
.text._ZN1a1bE              2048      0
.text._ZN1a1cE              1024      0
.rodata                     4000      0
Total                       7072
"""


class Parsing(unittest.TestCase):

    def test_nm_lines_with_and_without_sizes(self):
        symbols = census.parse_nm("0000000000000010 0000000000000004 T foo bar\n"
                                  "0000000000000020 t <a as b>::c\n"
                                  "                 U undefined\n")
        self.assertEqual(symbols, [(0x10, 4, "T", "foo bar"), (0x20, None, "t", "<a as b>::c")])

    def test_text_section_per_format(self):
        self.assertEqual(census.text_section_bytes(census.parse_size(MACHO_SIZE), "macho"), 4096)
        self.assertEqual(census.text_section_bytes(census.parse_size(ELF_SIZE), "elf"), 3072)

    def test_macho_sizes_run_to_the_next_text_symbol(self):
        sized = census.sized_text_symbols(census.parse_nm(MACHO_NM), "macho", 4096)
        sizes = dict(sized)
        self.assertEqual(sizes[BLOCK.format(0)], 0x400)
        self.assertEqual(sizes[INSTRUCTION], 0x300)
        # The last text symbol ends with the section; data symbols are dropped.
        self.assertEqual(sized[-1][1], 4096 - 0x900)
        self.assertEqual(len(sized), 6)


class Classify(unittest.TestCase):

    def test_copies_by_family(self):
        self.assertEqual(census.classify(BLOCK.format(5)), "block")
        self.assertEqual(census.classify(INSTRUCTION), "instruction")
        self.assertEqual(census.classify(
            "<x86jit_core::vm::Vcpu>::run_dispatch::<true, true, false, 1, false, false, 0, false, false>"),
            "run_dispatch")

    def test_legacy_mangling_paths(self):
        self.assertEqual(census.classify("x86jit_core::interp::walk_copies::m10::child"), "child")
        self.assertEqual(census.classify(
            "x86jit_core::vm::legacy::<impl x86jit_core::vm::Vcpu>::run_dispatch"), "run_dispatch")

    def test_closures_inner_fns_and_mentions_are_not_copies(self):
        self.assertIsNone(census.classify(BLOCK.format(0) + "::{closure#0}"))
        self.assertIsNone(census.classify("x86jit_core::interp::walk_copies::m0::block::helper"))
        self.assertIsNone(census.classify(
            "<x86jit_core::time_stats::HelperTimer>::measure::<x86jit_core::interp::walk_child<0>>"))
        self.assertIsNone(census.classify("x86jit_core::interp::interpret_block_inner::<true>"))

    def test_generic_arguments_with_function_pointer_arrows(self):
        name = "x86jit_core::interp::walk_copies::m1::block::<fn(u8) -> u8, Vec<u8>>"
        self.assertEqual(census.base_name(name), "x86jit_core::interp::walk_copies::m1::block")

    def test_clone_suffixes(self):
        self.assertEqual(census.classify(BLOCK.format(1) + " (.llvm.99)"), "block")
        self.assertEqual(census.classify(BLOCK.format(1) + ".llvm.99"), "block")
        self.assertTrue(census.is_clone_part(BLOCK.format(1) + ".cold.1"))
        self.assertFalse(census.is_clone_part(BLOCK.format(1) + ".llvm.99"))


class Census(unittest.TestCase):

    def test_counts_and_bytes_over_objects(self):
        metrics, largest = census.census([
            ("a.o", "macho", MACHO_NM, MACHO_SIZE),
            ("b.o", "elf", ELF_NM, ELF_SIZE),
        ])
        self.assertEqual(metrics["block_copies"], 3)  # m0, m11, m11.llvm; .cold is a part
        self.assertEqual(metrics["block_bytes"], 0x400 + 0x300 + 0x300 + 0x40)
        self.assertEqual(metrics["instruction_copies"], 1)
        self.assertEqual(metrics["instruction_bytes"], 0x300)
        self.assertEqual((metrics["child_copies"], metrics["child_bytes"]), (1, 0x100))
        self.assertEqual((metrics["run_dispatch_copies"], metrics["run_dispatch_bytes"]), (1, 0x100))
        self.assertEqual((largest, metrics["largest_object_text_bytes"]), ("a.o", 4096))


class Budget(unittest.TestCase):

    MEASURED = dict.fromkeys(census.METRICS, 100)

    def test_headroom_rounds_up(self):
        self.assertEqual(census.with_headroom({"child_copies": 3, "block_copies": 144}),
                         {"child_copies": 4, "block_copies": 159})

    def test_render_and_read_round_trip(self):
        budget = {"x86_64-unknown-linux-gnu": census.with_headroom(self.MEASURED),
                  "aarch64-apple-darwin": dict(self.MEASURED)}
        text = census.render_budget(budget)
        self.assertTrue(text.startswith("# Budget of scripts/copy-census.py"))
        self.assertEqual(census.read_budget(text), budget)

    def test_malformed_line(self):
        with self.assertRaises(census.CensusError):
            census.read_budget("aarch64-apple-darwin.block_copies many\n")
        with self.assertRaises(census.CensusError):
            census.read_budget("aarch64-apple-darwin.unknown_metric 3\n")

    def test_over_budget_names_each_metric(self):
        limits = dict(self.MEASURED)
        limits["block_copies"] = 99
        del limits["child_bytes"]
        problems = census.over_budget(self.MEASURED, limits)
        self.assertEqual(problems, ["block_copies: 100 exceeds the budget of 99",
                                    "child_bytes: no budget line"])
        self.assertEqual(census.over_budget(self.MEASURED, dict(self.MEASURED)), [])


class Main(unittest.TestCase):
    """Exit codes, with the measurement replaced."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.budget = Path(self.temp.name) / "budget.txt"
        self.measured = dict.fromkeys(census.METRICS, 100)
        for target, value in (("measure", (self.measured, "cgu.00.o")),
                              ("host_target", "aarch64-apple-darwin")):
            patcher = mock.patch.object(census, target, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def main(self, *args):
        with mock.patch("sys.stdout"), mock.patch("sys.stderr"):
            return census.main(["--rlib", "x.rlib", "--budget", str(self.budget), *args])

    def test_no_budget_for_the_target_warns(self):
        self.assertEqual(self.main(), 0)

    def test_update_then_pass_then_fail(self):
        self.budget.write_text("other-target.block_copies 1\n")
        self.assertEqual(self.main("--update"), 0)
        budget = census.read_budget(self.budget.read_text())
        self.assertEqual(budget["other-target"], {"block_copies": 1})
        self.assertEqual(budget["aarch64-apple-darwin"]["block_copies"], 110)
        self.assertEqual(self.main(), 0)
        self.measured["block_bytes"] = 111
        self.assertEqual(self.main(), 1)

    def test_unreadable_budget(self):
        self.budget.write_text("garbage\n")
        self.assertEqual(self.main(), 2)


if __name__ == "__main__":
    unittest.main()
