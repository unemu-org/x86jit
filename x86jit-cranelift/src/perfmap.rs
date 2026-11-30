//! Perf-map observer for an embedder-supplied writer. No environment or file access.

use std::io::Write;
use std::sync::Mutex;

use crate::CompiledCode;

/// Append perf symbols to a caller-supplied sink, one line per unit named by
/// [`GuestUnit::symbol`](x86jit_core::GuestUnit::symbol). Write errors are ignored
/// because profiler output must not interrupt compilation. Feed it every event of
/// [`JitBackend::set_compiled_code_observer`](crate::JitBackend::set_compiled_code_observer),
/// which keeps every compiled unit's storage for the backend's lifetime, or the
/// `code` of each Publish event of
/// [`JitBackend::set_code_lifecycle_observer`](crate::JitBackend::set_code_lifecycle_observer),
/// which does not; a perf map cannot say that a reused range changed its unit, so
/// prefer [`Jitdump`](crate::jitdump::Jitdump) there.
/// The sink is serialized across foreground and background compiler threads.
pub struct PerfMap<W: Write + Send> {
    writer: Mutex<W>,
}

impl<W: Write + Send> PerfMap<W> {
    pub fn new(writer: W) -> Self {
        Self {
            writer: Mutex::new(writer),
        }
    }

    pub fn record(&self, code: CompiledCode) {
        let mut writer = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        let _ = format_line(&mut *writer, code.host_start, code.host_len, &code.guest);
    }
}

// `<start> <size> <name>`: perf takes the rest of the line as the name, spaces
// included (Linux tools/perf/Documentation/jit-interface.txt).
fn format_line(
    out: &mut impl Write,
    start: usize,
    len: u32,
    guest: &x86jit_core::GuestUnit,
) -> std::io::Result<()> {
    writeln!(out, "{start:x} {len:x} {}", guest.symbol())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CompiledCodeKind;
    use x86jit_core::{GuestUnit, IrRegion};

    fn unit(kind: CompiledCodeKind, guest: u64) -> GuestUnit {
        let mut unit = GuestUnit::region(&IrRegion {
            entry: guest,
            blocks: Vec::new(),
            has_loop: false,
        });
        unit.kind = kind;
        unit
    }

    fn line(start: usize, len: u32, guest: &GuestUnit) -> String {
        let mut buf = Vec::new();
        format_line(&mut buf, start, len, guest).unwrap();
        String::from_utf8(buf).unwrap()
    }

    #[test]
    fn format_line_block_is_well_formed_no_0x_prefixes() {
        assert_eq!(
            line(
                0x7f00_1000,
                0x40,
                &unit(CompiledCodeKind::Block, 0x0040_3146)
            ),
            "7f001000 40 jit_0x403146\n"
        );
    }

    #[test]
    fn format_line_region_uses_region_prefix() {
        assert_eq!(
            line(0x1000, 0x1_2345, &unit(CompiledCodeKind::Region, 0x400000)),
            "1000 12345 jit_region_0x400000\n"
        );
    }

    #[test]
    fn format_line_names_a_machine_unit_by_its_context_and_linear_address() {
        let mut guest = unit(CompiledCodeKind::Block, 0x41_2f40);
        guest.context = Some(x86jit_core::MachineContext {
            segment_class: x86jit_core::SegmentClass::Flat32,
            generation: x86jit_core::CpuGeneration::I386,
            regime: x86jit_core::MachineRegime::Protected,
            default_operand_bits: 32,
            default_address_bits: 32,
            stack_address_bits: 32,
            cpl: 3,
            paging_enabled: true,
        });
        assert_eq!(
            line(0x1000, 0x20, &guest),
            "1000 20 pm32 r3 pg 0x00412f40\n"
        );
    }

    #[test]
    fn format_line_handles_zero_and_large_values() {
        assert_eq!(
            line(0, 0, &unit(CompiledCodeKind::Block, 0)),
            "0 0 jit_0x0\n"
        );
        assert_eq!(
            line(
                usize::MAX,
                u32::MAX,
                &unit(CompiledCodeKind::Block, 0xdead_beef_cafe_babe)
            ),
            format!("{:x} ffffffff jit_0xdeadbeefcafebabe\n", usize::MAX)
        );
    }
}
