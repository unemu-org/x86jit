//! Where the interpreter walk's instantiations are compiled.
//!
//! rustc compiles every instantiation of a generic function in the codegen
//! unit of the module that defines it, and does not split a unit. The walk
//! (`walk_ops`, inlined into each caller) is large and its callers have well
//! over a hundred instantiations, so defined in `interp` they would all land in
//! one object. Each submodule here defines the same entry points, which only
//! call the `#[inline(always)]` bodies in `interp`; the dispatchers there
//! (`interpret_block_inner`, `walk_instruction`, `walk_child`) choose a
//! submodule by their const parameters at compile time, so the instantiations
//! spread over the submodules' codegen units. The submodule changes where a
//! copy is compiled, not what it contains.

macro_rules! copies {
    ($($copies:ident)*) => {$(
        // Each submodule defines every entry point; the dispatchers use some.
        #[allow(dead_code)]
        pub(super) mod $copies {
            use crate::interp::*;

            pub(in crate::interp) fn block<
                const RETRY: bool,
                const ROUTED: bool,
                const DEFAULT: bool,
                const ORDER: u8,
                const STEPPED: bool,
                const STOP_WHEN_IRQ_READY: bool,
                const MACHINE: bool,
                const STR_MMIO: bool,
                const DIRECT20: bool,
                const DEVICE: bool,
            >(
                ir: &IrBlock,
                cpu: &mut CpuState,
                mem: &Access<ROUTED, ORDER>,
                scratch: &mut impl ScratchBuffer,
                info: &mut RetireInfo,
                steps: &mut StepContext,
            ) -> BlockResult {
                interpret_block_body::<
                    RETRY,
                    ROUTED,
                    DEFAULT,
                    ORDER,
                    STEPPED,
                    STOP_WHEN_IRQ_READY,
                    MACHINE,
                    STR_MMIO,
                    DIRECT20,
                    DEVICE,
                    false,
                >(ir, cpu, mem, scratch, info, steps)
            }

            pub(in crate::interp) fn bound_block<
                const RETRY: bool,
                const ROUTED: bool,
                const DEFAULT: bool,
                const ORDER: u8,
                const STEPPED: bool,
                const STOP_WHEN_IRQ_READY: bool,
                const MACHINE: bool,
                const STR_MMIO: bool,
                const DIRECT20: bool,
                const DEVICE: bool,
            >(
                ir: &IrBlock,
                cpu: &mut CpuState,
                mem: &Access<ROUTED, ORDER>,
                scratch: &mut impl ScratchBuffer,
                info: &mut RetireInfo,
                steps: &mut StepContext,
            ) -> BlockResult {
                interpret_block_body::<
                    RETRY,
                    ROUTED,
                    DEFAULT,
                    ORDER,
                    STEPPED,
                    STOP_WHEN_IRQ_READY,
                    MACHINE,
                    STR_MMIO,
                    DIRECT20,
                    DEVICE,
                    true,
                >(ir, cpu, mem, scratch, info, steps)
            }

            pub(in crate::interp) fn instruction<'ir, const ROUTED: bool, const ORDER: u8>(
                ir: &'ir IrBlock,
                ops: &'ir [IrOp],
                ip: u64,
                cpu: &mut CpuState,
                mem: &Access<ROUTED, ORDER>,
                temps: &mut [u64],
                instruction: impl InstructionExecutor<'ir>,
            ) -> Result<(), Exit> {
                walk_instruction_body::<ROUTED, ORDER>(ir, ops, ip, cpu, mem, temps, instruction)
            }

            pub(in crate::interp) fn child<const ORDER: u8>(
                ir: &IrBlock,
                cpu: &mut CpuState,
                mem: &impl InterpreterMemory,
                scratch: &mut Vec<u64>,
            ) -> StepResult {
                walk_child_body::<ORDER>(ir, cpu, mem, scratch)
            }
        }
    )*};
}

copies!(m0 m1 m2 m3 m4 m5 m6 m7 m8 m9 m10 m11);
