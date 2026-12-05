//! Extracted `interpret_block` dispatch arm bodies (vector); see `super`.

use super::*;
use crate::ir::*;

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn exec_v_load<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    addr: &Val,
    size: &u8,
) -> Option<InterpResult> {
    let a = read_val(*addr, &*temps);
    match vload(cpu, mem, cur_addr, a, *size) {
        Ok(v) => cpu.xmm[*dst as usize] = v,
        Err(f) => {
            return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, a, u16::from(*size))
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn exec_v_store<const ROUTED: bool, const ORDER: u8, M: InterpreterMemory>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, M>,
    temps: &mut [u64],
    cur_addr: u64,
    addr: &Val,
    src: &u8,
    size: &u8,
) -> Option<InterpResult> {
    let a = read_val(*addr, &*temps);
    let v = cpu.xmm[*src as usize];
    if *size == 16 {
        // SDM Vol 3A §§7.5–7.6: validate the whole destination before writing.
        // The checked wide copy combines the range check and RAM commit. Recovery
        // mode keeps vstore's host-page preflight and transfer fault reporting.
        if !ROUTED && M::WIDE_STORE {
            let _ordering =
                ordering::Barrier::<ORDER>::new(Some(ordering::Direction::Write), false);
            if mem.unordered().write_ram(a, &v.to_le_bytes()).is_ok() {
                return None;
            }
            // vstore reports the actual sub-transfer, including MMIO bytes.
            let _ = crate::fault::take_fp_fault();
        }
        // Keep MMIO acknowledgements for vstore; probes must not consume them.
        for ea in [a, a.wrapping_add(8)] {
            if let Err(t @ (MemTrap::Unmapped | MemTrap::NonCanonical | MemTrap::HostFault)) =
                mem.probe_write_mode::<false>(ea, 8)
            {
                return Some(trap_out(cpu, cur_addr, t, ea, 8, AccessKind::Write, 0));
            }
        }
    }
    if let Err(f) = vstore(cpu, mem, cur_addr, a, v, *size) {
        return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Write, a, u16::from(*size));
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_mov(cpu: &mut CpuState, dst: &u8, src: &u8) -> Option<InterpResult> {
    cpu.xmm[*dst as usize] = cpu.xmm[*src as usize];
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_load_wide<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    addr: &Val,
    bytes: &u16,
) -> Option<InterpResult> {
    let a = read_val(*addr, &*temps);
    let mut lanes = [0u128; 4];
    // Load `bytes/16` 128-bit lanes; set_vec zero-extends above `bytes`.
    for (i, slot) in lanes.iter_mut().enumerate().take(*bytes as usize / 16) {
        let ea = a.wrapping_add(i as u64 * 16);
        match vload(cpu, mem, cur_addr, ea, 16) {
            Ok(v) => *slot = v,
            Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, a, *bytes),
        }
    }
    cpu.set_vec(*dst as usize, lanes, *bytes);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_store_wide<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    addr: &Val,
    src: &u8,
    bytes: &u16,
) -> Option<InterpResult> {
    let a = read_val(*addr, &*temps);
    let lanes = cpu.vec_lanes(*src as usize);
    // SDM Vol 3A §§7.5–7.6: a fault must leave the pre-instruction state intact.
    // Probe every transfer before committing RAM. Ignore MMIO here: vstore handles
    // its acknowledgements through vpart_store without consuming them in the probe.
    for offset in (0..u64::from(*bytes)).step_by(8) {
        let ea = a.wrapping_add(offset);
        if let Err(t @ (MemTrap::Unmapped | MemTrap::NonCanonical | MemTrap::HostFault)) =
            mem.probe_write_mode::<false>(ea, 8)
        {
            return Some(trap_out(cpu, cur_addr, t, ea, 8, AccessKind::Write, 0));
        }
    }
    if mem.store_crosses_host_page(a, usize::from(*bytes)) {
        if mem.region_kind(a, *bytes as u8) == Ok(crate::RegionKind::Ram) {
            let _ordering =
                ordering::Barrier::<ORDER>::new(Some(ordering::Direction::Write), false);
            return vstore_crossing_ram(mem.unordered(), a, &lanes[..*bytes as usize / 16])
                .err()
                .and_then(|f| {
                    vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Write, a, *bytes)
                });
        }
        if let Err((at, t)) = mem.preflight_store(a, u64::MAX, 8, *bytes) {
            return Some(trap_out(cpu, cur_addr, t, at, 8, AccessKind::Write, 0));
        }
    }
    for (i, v) in lanes.into_iter().enumerate().take(*bytes as usize / 16) {
        let ea = a.wrapping_add(i as u64 * 16);
        let _ordering = ordering::Barrier::<ORDER>::new(Some(ordering::Direction::Write), false);
        if let Err(f) = vstore_parts(cpu, mem.unordered(), cur_addr, ea, v, 16) {
            return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Write, a, *bytes);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_mov_wide(
    cpu: &mut CpuState,
    dst: &u8,
    src: &u8,
    bytes: &u16,
) -> Option<InterpResult> {
    let lanes = cpu.vec_lanes(*src as usize);
    cpu.set_vec(*dst as usize, lanes, *bytes);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_mask_mov(
    cpu: &mut CpuState,
    dst: &u8,
    src: &u8,
    k: &u8,
    elem: &u8,
    zeroing: &bool,
    bytes: &u16,
) -> Option<InterpResult> {
    let newval = cpu.vec_lanes(*src as usize);
    cpu.write_masked(*dst as usize, newval, *k, *elem, *zeroing, *bytes);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_mask_load_mem<const ROUTED: bool>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, 0, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    addr: &Val,
    k: &u8,
    elem: &u8,
    zeroing: &bool,
    bytes: &u16,
    broadcast: &Option<u8>,
) -> Option<InterpResult> {
    let base = read_val(*addr, &*temps);
    let km = if *k == 0 {
        u64::MAX
    } else {
        cpu.kmask[*k as usize]
    };
    let fault = if let Some(width) = broadcast {
        masked_broadcast_load_run(cpu, mem, *dst, base, km, *elem, *bytes, *width, cur_addr)
    } else {
        masked_load_run(cpu, mem, *dst, base, km, *elem, *zeroing, *bytes, cur_addr)
    };
    if let Some(f) = fault {
        return vec_interp_fault(f, base, broadcast.map_or(*bytes, u16::from));
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_mask_store_mem<const ROUTED: bool>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, 0, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    src: &u8,
    addr: &Val,
    k: &u8,
    elem: &u8,
    bytes: &u16,
) -> Option<InterpResult> {
    let base = read_val(*addr, &*temps);
    let km = cpu.kmask[*k as usize];
    if let Some(f) = masked_store_run(cpu, mem, *src, base, km, *elem, *bytes, cur_addr) {
        return vec_interp_fault(f, base, *bytes);
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_vecmask_load_mem<const ROUTED: bool>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, 0, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    addr: &Val,
    mask: &u8,
    elem: &u8,
    bytes: &u16,
) -> Option<InterpResult> {
    let base = read_val(*addr, &*temps);
    let km = vec_msb_mask(&cpu.vec_lanes(*mask as usize), *elem, *bytes);
    // AVX load form zeroes masked-off lanes (zeroing = true).
    if let Some(f) = masked_load_run(cpu, mem, *dst, base, km, *elem, true, *bytes, cur_addr) {
        return vec_interp_fault(f, base, *bytes);
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_vecmask_store_mem<const ROUTED: bool>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, 0, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    src: &u8,
    addr: &Val,
    mask: &u8,
    elem: &u8,
    bytes: &u16,
) -> Option<InterpResult> {
    let base = read_val(*addr, &*temps);
    let km = vec_msb_mask(&cpu.vec_lanes(*mask as usize), *elem, *bytes);
    // §16 commit-last: preflight every selected RAM destination before storing.
    // SDM Vol 2C, VPMASKMOV: an inactive element must not be accessed.
    if !ROUTED {
        for i in 0..(*bytes as usize / *elem as usize) {
            if km & (1 << i) != 0 {
                let ea = base.wrapping_add((i * *elem as usize) as u64);
                if let Err(MemTrap::Unmapped) = mem.probe_write_mode::<false>(ea, *elem) {
                    let fault = (0..*elem)
                        .map(|j| ea.wrapping_add(u64::from(j)))
                        .find(|&at| {
                            matches!(mem.probe_write_mode::<false>(at, 1), Err(MemTrap::Unmapped))
                        })
                        .unwrap_or(ea);
                    cpu.rip = cur_addr;
                    return Some(InterpResult::exit(Exit::unmapped_memory(
                        fault,
                        AccessKind::Write,
                    )));
                }
            }
        }
    }
    if let Some(f) = masked_store_run(cpu, mem, *src, base, km, *elem, *bytes, cur_addr) {
        return vec_interp_fault(f, base, *bytes);
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_logic256(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    op: &VLogicOp,
) -> Option<InterpResult> {
    cpu.xmm[*dst as usize] = vlogic(cpu.xmm[*a as usize], cpu.xmm[*b as usize], *op);
    cpu.ymm_hi[*dst as usize] = vlogic(cpu.ymm_hi[*a as usize], cpu.ymm_hi[*b as usize], *op);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_logic_wide(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    op: &VLogicOp,
    bytes: &u16,
) -> Option<InterpResult> {
    let (al, bl) = (cpu.vec_lanes(*a as usize), cpu.vec_lanes(*b as usize));
    let mut r = [0u128; 4];
    for i in 0..4 {
        r[i] = vlogic(al[i], bl[i], *op);
    }
    cpu.set_vec(*dst as usize, r, *bytes);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_logic_wide_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    a: &u8,
    addr: &Val,
    op: &VLogicOp,
    bytes: &u16,
) -> Option<InterpResult> {
    let al = cpu.vec_lanes(*a as usize);
    let base = read_val(*addr, &*temps);
    let bl = match vload_lanes(cpu, mem, cur_addr, base, *bytes) {
        Ok(v) => v,
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, base, *bytes),
    };
    let mut r = [0u128; 4];
    for i in 0..4 {
        r[i] = vlogic(al[i], bl[i], *op);
    }
    cpu.set_vec(*dst as usize, r, *bytes);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_popcnt(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    lane: &u8,
    bytes: &u16,
) -> Option<InterpResult> {
    let al = cpu.vec_lanes(*a as usize);
    let r = vpopcnt_lanes(al, *lane);
    cpu.set_vec(*dst as usize, r, *bytes);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_popcnt_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    addr: &Val,
    lane: &u8,
    bytes: &u16,
) -> Option<InterpResult> {
    let base = read_val(*addr, &*temps);
    let al = match vload_lanes(cpu, mem, cur_addr, base, *bytes) {
        Ok(v) => v,
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, base, *bytes),
    };
    let r = vpopcnt_lanes(al, *lane);
    cpu.set_vec(*dst as usize, r, *bytes);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_p_mov_extend(
    cpu: &mut CpuState,
    dst: &u8,
    src: &u8,
    from: &u8,
    to: &u8,
    signed: &bool,
) -> Option<InterpResult> {
    cpu.xmm[*dst as usize] = pmov_extend(cpu.xmm[*src as usize], *from, *to, *signed);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_p_mov_extend_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    addr: &Val,
    from: &u8,
    to: &u8,
    signed: &bool,
) -> Option<InterpResult> {
    let nbytes = (16 / *to as usize) * *from as usize;
    let av = read_val(*addr, &*temps);
    match vload(cpu, mem, cur_addr, av, nbytes as u8) {
        Ok(m) => cpu.xmm[*dst as usize] = pmov_extend(m, *from, *to, *signed),
        Err(f) => {
            return Some(trap_out(
                cpu,
                cur_addr,
                f.trap,
                f.at,
                f.size,
                AccessKind::Read,
                0,
            ))
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_p_mov_extend_wide(
    cpu: &mut CpuState,
    dst: &u8,
    src: &u8,
    from: &u8,
    to: &u8,
    signed: &bool,
    dst_width: &u16,
    writemask: &Option<u8>,
    zeroing: &bool,
) -> Option<InterpResult> {
    exec_vpmov_extend_wide(
        cpu,
        *dst,
        *src,
        *from,
        *to,
        *signed,
        *dst_width,
        writemask.unwrap_or(0),
        writemask.is_some(),
        *zeroing,
    );
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_p_abs(
    cpu: &mut CpuState,
    dst: &u8,
    src: &u8,
    elem: &u8,
    dst_width: &u16,
    writemask: &Option<u8>,
    zeroing: &bool,
) -> Option<InterpResult> {
    exec_vpabs(
        cpu,
        *dst,
        *src,
        *elem,
        *dst_width,
        writemask.unwrap_or(0),
        writemask.is_some(),
        *zeroing,
    );
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_p_unary_lane(
    cpu: &mut CpuState,
    dst: &u8,
    src: &u8,
    op: &VpUnaryOp,
    imm: &u8,
    elem: &u8,
    dst_width: &u16,
    writemask: &Option<u8>,
    zeroing: &bool,
) -> Option<InterpResult> {
    exec_vp_unary_lane(
        cpu,
        *dst,
        *src,
        *op,
        *imm,
        *elem,
        *dst_width,
        writemask.unwrap_or(0),
        writemask.is_some(),
        *zeroing,
    );
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_p_blendm(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    k: &u8,
    elem: &u8,
    dst_width: &u16,
    zeroing: &bool,
) -> Option<InterpResult> {
    exec_vp_blendm(cpu, *dst, *a, *b, *k, *elem, *dst_width, *zeroing);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_shuf_lane(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    imm: &u8,
    elem: &u8,
    dst_width: &u16,
    writemask: &Option<u8>,
    zeroing: &bool,
) -> Option<InterpResult> {
    exec_vshuf_lane(
        cpu,
        *dst,
        *a,
        *b,
        *imm,
        *elem,
        *dst_width,
        writemask.unwrap_or(0),
        writemask.is_some(),
        *zeroing,
    );
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_p_multishift(
    cpu: &mut CpuState,
    dst: &u8,
    ctrl: &u8,
    data: &u8,
    dst_width: &u16,
    writemask: &Option<u8>,
    zeroing: &bool,
) -> Option<InterpResult> {
    exec_vp_multishift(
        cpu,
        *dst,
        *ctrl,
        *data,
        *dst_width,
        writemask.unwrap_or(0),
        writemask.is_some(),
        *zeroing,
    );
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_p_blend_v(
    cpu: &mut CpuState,
    dst: &u8,
    src: &u8,
    lane: &u8,
) -> Option<InterpResult> {
    let (d, s, m) = (cpu.xmm[*dst as usize], cpu.xmm[*src as usize], cpu.xmm[0]);
    cpu.xmm[*dst as usize] = blendv(d, s, m, *lane);
    None
}

pub(crate) fn exec_v_p_blend_v_x(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    mask: &u8,
    lane: &u8,
    bytes: &u16,
) -> Option<InterpResult> {
    // Each 128-bit lane blends independently under its own mask lane.
    let av = cpu.vec_lanes(*a as usize);
    let bv = cpu.vec_lanes(*b as usize);
    let m = cpu.vec_lanes(*mask as usize);
    let mut r = [0u128; 4];
    for c in 0..(*bytes as usize / 16) {
        r[c] = blendv(av[c], bv[c], m[c], *lane);
    }
    cpu.set_vec(*dst as usize, r, *bytes); // clears bits above `bytes`
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_p_blend_v_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    addr: &Val,
    lane: &u8,
) -> Option<InterpResult> {
    let av = read_val(*addr, &*temps);
    let (d, m) = (cpu.xmm[*dst as usize], cpu.xmm[0]);
    match vload(cpu, mem, cur_addr, av, 16) {
        Ok(s) => cpu.xmm[*dst as usize] = blendv(d, s, m, *lane),
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, av, 16),
    }
    None
}

/// AVX `vblendv{ps,pd}`/`vpblendvb` with an m128/m256 src2. Read `a` (src1) and the `mask`
/// register before writing `dst` so either aliasing `dst` is safe; a fault on the load traps.
/// Each 128-bit lane blends independently; `set_vec` clears bits above `bytes`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_p_blend_v_xm<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    a: &u8,
    addr: &Val,
    mask: &u8,
    lane: &u8,
    bytes: &u16,
) -> Option<InterpResult> {
    let av = cpu.vec_lanes(*a as usize);
    let m = cpu.vec_lanes(*mask as usize);
    let addr_v = read_val(*addr, &*temps);
    let bv = match vload_lanes(cpu, mem, cur_addr, addr_v, *bytes) {
        Ok(v) => v,
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, addr_v, *bytes),
    };
    let mut r = [0u128; 4];
    for c in 0..(*bytes as usize / 16) {
        r[c] = blendv(av[c], bv[c], m[c], *lane);
    }
    cpu.set_vec(*dst as usize, r, *bytes);
    None
}

/// SSE/AVX imm8 static blend `blendps`/`blendpd`/`vblend*` register src2. Read
/// `a` (merge base) and `b` before writing `dst` so aliasing is safe. For the ymm form the
/// imm8 covers up to 8 lanes across both halves (high lane uses the shifted imm bits);
/// `set_vec` clears bits above `bytes`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_blend_i(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    imm: &u8,
    lane: &u8,
    bytes: &u16,
) -> Option<InterpResult> {
    let av = cpu.vec_lanes(*a as usize);
    let bv = cpu.vec_lanes(*b as usize);
    let mut r = [0u128; 4];
    let per_half = 16 / *lane; // imm bits consumed by each 128-bit lane
    for c in 0..(*bytes as usize / 16) {
        r[c] = blendi(av[c], bv[c], imm >> (c as u8 * per_half), *lane);
    }
    cpu.set_vec_low(*dst as usize, r, *bytes); // SSE preserves upper; VEX.128 zeroes via VZeroUpper
    None
}

/// As [`exec_v_blend_i`] but src2 is an m128/m256 memory operand. `a` is read
/// before `dst` is written so `a` aliasing `dst` is safe; a fault on the load traps.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_blend_i_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    a: &u8,
    addr: &Val,
    imm: &u8,
    lane: &u8,
    bytes: &u16,
) -> Option<InterpResult> {
    let av = cpu.vec_lanes(*a as usize); // read merge base before dst is written
    let addr_v = read_val(*addr, &*temps);
    let bv = match vload_lanes(cpu, mem, cur_addr, addr_v, *bytes) {
        Ok(v) => v,
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, addr_v, *bytes),
    };
    let mut r = [0u128; 4];
    let per_half = 16 / *lane;
    for c in 0..(*bytes as usize / 16) {
        r[c] = blendi(av[c], bv[c], imm >> (c as u8 * per_half), *lane);
    }
    cpu.set_vec_low(*dst as usize, r, *bytes); // SSE preserves upper; VEX.128 zeroes via VZeroUpper
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_p_round<const DEFAULT: bool>(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    src: &u8,
    prec: &FPrec,
    mode: &u8,
    scalar: &bool,
    bytes: &u16,
) -> Option<InterpResult> {
    // Round is per-lane, so the 256-bit packed form is `vround` on each 128-bit lane.
    cpu.xmm[*dst as usize] = vround_mode::<DEFAULT>(
        cpu.xmm[*a as usize],
        cpu.xmm[*src as usize],
        *prec,
        *mode,
        *scalar,
        interp_mxcsr::<DEFAULT>(cpu),
    );
    if *bytes == 32 {
        cpu.ymm_hi[*dst as usize] = vround_mode::<DEFAULT>(
            cpu.ymm_hi[*a as usize],
            cpu.ymm_hi[*src as usize],
            *prec,
            *mode,
            *scalar,
            interp_mxcsr::<DEFAULT>(cpu),
        );
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_p_round_m<const DEFAULT: bool, const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    src1: &u8,
    addr: &Val,
    prec: &FPrec,
    mode: &u8,
    scalar: &bool,
    bytes: &u16,
) -> Option<InterpResult> {
    let av = read_val(*addr, &*temps);
    // Scalar loads only one element; packed loads 16 bytes per 128-bit lane.
    if *scalar {
        let size = prec.bytes();
        let d = cpu.xmm[*src1 as usize];
        match vload(cpu, mem, cur_addr, av, size) {
            Ok(s) => {
                cpu.xmm[*dst as usize] =
                    vround_mode::<DEFAULT>(d, s, *prec, *mode, true, interp_mxcsr::<DEFAULT>(cpu))
            }
            Err(f) => {
                return vec_trap_out_optional(
                    cpu,
                    cur_addr,
                    f,
                    AccessKind::Read,
                    av,
                    u16::from(size),
                )
            }
        }
        return None;
    }
    // Fault atomicity (§16) — see `exec_v_logic256_m`. Every lane loads into
    // `out` first; nothing reaches the destination until the last load has succeeded.
    let lanes = (*bytes as usize) / 16;
    let mut out = [0u128; 2];
    for (l, o) in out.iter_mut().enumerate().take(lanes) {
        let ea = av.wrapping_add((l * 16) as u64);
        let d = if l == 0 {
            cpu.xmm[*src1 as usize]
        } else {
            cpu.ymm_hi[*src1 as usize]
        };
        match vload(cpu, mem, cur_addr, ea, 16) {
            Ok(s) => {
                *o = vround_mode::<DEFAULT>(d, s, *prec, *mode, false, interp_mxcsr::<DEFAULT>(cpu))
            }
            Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, av, *bytes),
        }
    }
    cpu.xmm[*dst as usize] = out[0];
    if lanes > 1 {
        cpu.ymm_hi[*dst as usize] = out[1];
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_masked_logic(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    op: &VLogicOp,
    k: &u8,
    elem: &u8,
    zeroing: &bool,
    bytes: &u16,
) -> Option<InterpResult> {
    apply_masked_logic(cpu, *op, *dst, *a, *b, *k, *elem, *zeroing, *bytes);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_masked_packed(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    op: &PackedBinOp,
    k: &u8,
    elem: &u8,
    zeroing: &bool,
    bytes: &u16,
) -> Option<InterpResult> {
    apply_masked_packed(cpu, *op, *dst, *a, *b, *k, *elem, *zeroing, *bytes);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_insert_lane_wide(
    cpu: &mut CpuState,
    dst: &u8,
    src: &u8,
    ins: &u8,
    idx: &u8,
    num_lanes: &u8,
    bytes: &u16,
) -> Option<InterpResult> {
    let mut lanes = cpu.vec_lanes(*src as usize);
    let inl = cpu.vec_lanes(*ins as usize);
    let base = *idx as usize * *num_lanes as usize;
    let n = *num_lanes as usize;
    lanes[base..base + n].copy_from_slice(&inl[..n]);
    cpu.set_vec(*dst as usize, lanes, *bytes);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_extract_lane_wide(
    cpu: &mut CpuState,
    dst: &u8,
    src: &u8,
    idx: &u8,
    num_lanes: &u8,
) -> Option<InterpResult> {
    let srcl = cpu.vec_lanes(*src as usize);
    let n = *num_lanes as usize;
    let base = *idx as usize * n;
    let mut out = [0u128; 4];
    out[..n].copy_from_slice(&srcl[base..base + n]);
    cpu.set_vec(*dst as usize, out, (n as u16) * 16);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_extract_lane_wide_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    src: &u8,
    addr: &Val,
    idx: &u8,
    num_lanes: &u8,
) -> Option<InterpResult> {
    let a = read_val(*addr, &*temps);
    let srcl = cpu.vec_lanes(*src as usize);
    let n = *num_lanes as usize;
    let base = *idx as usize * n;
    // Atomic whole-region semantics, matching the JIT. A real CPU faults the
    // whole store atomically, committing nothing; the JIT's `emit_v_extract_lane_wide_m`
    // does one up-front `checked_addr(a, n*16, ..)` which — see `checked_addr` — reports
    // the fault at the BASE address `a` (it stores `MEMCTX_FAULT_ADDR = addr`) with size
    // `n*16` and writes nothing. So we pre-probe the entire `[a, a + n*16)` destination
    // before storing any lane; on any trap we surface it at `a` with size `n*16`, never
    // committing a partial store that would leak a different faulting address than the JIT.
    // The probe asks `Memory::probe_write`, which consumes NOTHING. A `vload` probe looks
    // equivalent — a load shares the region and `Trap` checks with a store — but it takes
    // from `pending_mmio`, while the embedder answers a `MmioWrite` through
    // `pending_mmio_write`; the retry then re-probes and the access loops forever.
    //
    // Unmapped RAM and host protection faults abort here. An MMIO destination is not a reason to abandon: the store
    // pass below reports it one transfer at a time and converges through `mmio_parts`,
    // whereas aborting would reproduce that same loop.
    for i in 0..n {
        let ea = a.wrapping_add(i as u64 * 16);
        if let Err(t @ (MemTrap::Unmapped | MemTrap::NonCanonical | MemTrap::HostFault)) =
            mem.probe_write_mode::<false>(ea, 16)
        {
            return Some(trap_out(cpu, cur_addr, t, ea, 16, AccessKind::Write, 0));
        }
    }
    if mem.store_crosses_host_page(a, n * 16) {
        if let Err((at, t)) = mem.preflight_store(a, u64::MAX, 8, (n * 16) as u16) {
            return Some(trap_out(cpu, cur_addr, t, at, 8, AccessKind::Write, 0));
        }
    }
    for (i, &v) in srcl[base..base + n].iter().enumerate() {
        let ea = a.wrapping_add(i as u64 * 16);
        // Unmapped was ruled out above; an MMIO transfer trapping here is expected and
        // resumable, and carries its own bytes.
        let _ordering = ordering::Barrier::<ORDER>::new(Some(ordering::Direction::Write), false);
        if let Err(f) = vstore_parts(cpu, mem.unordered(), cur_addr, ea, v, 16) {
            return vec_trap_out_optional(
                cpu,
                cur_addr,
                f,
                AccessKind::Write,
                a,
                *num_lanes as u16 * 16,
            );
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_pcmp_str(
    cpu: &mut CpuState,
    a: &u8,
    b: &u8,
    imm: &u8,
    explicit: &bool,
) -> Option<InterpResult> {
    let (ecx, cf, zf, sf, of) = pcmpstr_run(cpu, *a, *b, *imm, *explicit);
    cpu.write_gpr(1, ecx as u64, 4); // ECX (zero-extends RCX)
    cpu.flags.cf = cf;
    cpu.flags.zf = zf;
    cpu.flags.sf = sf;
    cpu.flags.of = of;
    cpu.flags.set_af(false);
    cpu.flags.set_pf(false);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_pcmp_str_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    a: &u8,
    addr: &Val,
    imm: &u8,
    explicit: &bool,
) -> Option<InterpResult> {
    let av = read_val(*addr, &*temps);
    let bv = match vload(cpu, mem, cur_addr, av, 16) {
        Ok(v) => v,
        Err(f) => {
            return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, av, 16);
        }
    };
    let (ecx, cf, zf, sf, of) = pcmpstr_run_bv(cpu, *a, bv, *imm, *explicit);
    cpu.write_gpr(1, ecx as u64, 4); // ECX (zero-extends RCX)
    cpu.flags.cf = cf;
    cpu.flags.zf = zf;
    cpu.flags.sf = sf;
    cpu.flags.of = of;
    cpu.flags.set_af(false);
    cpu.flags.set_pf(false);
    None
}

/// Store the `pcmpstr` mask + flags. Shared by the register and memory arms.
fn write_pcmpstrm(cpu: &mut CpuState, mask: u128, cf: bool, zf: bool, sf: bool, of: bool) {
    cpu.xmm[0] = mask; // XMM0 (low 128; legacy SSE preserves 255:128)
    cpu.flags.cf = cf;
    cpu.flags.zf = zf;
    cpu.flags.sf = sf;
    cpu.flags.of = of;
    cpu.flags.set_af(false);
    cpu.flags.set_pf(false);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_pcmp_str_mask(
    cpu: &mut CpuState,
    a: &u8,
    b: &u8,
    imm: &u8,
    explicit: &bool,
) -> Option<InterpResult> {
    let (mask, cf, zf, sf, of) = pcmpstrm_run(cpu, *a, *b, *imm, *explicit);
    write_pcmpstrm(cpu, mask, cf, zf, sf, of);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_pcmp_str_mask_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    a: &u8,
    addr: &Val,
    imm: &u8,
    explicit: &bool,
) -> Option<InterpResult> {
    let av = read_val(*addr, &*temps);
    let bv = match vload(cpu, mem, cur_addr, av, 16) {
        Ok(v) => v,
        Err(f) => {
            return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, av, 16);
        }
    };
    let (mask, cf, zf, sf, of) = pcmpstrm_run_bv(cpu, *a, bv, *imm, *explicit);
    write_pcmpstrm(cpu, mask, cf, zf, sf, of);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_insert_ps(
    cpu: &mut CpuState,
    dst: &u8,
    src: &u8,
    imm: &u8,
) -> Option<InterpResult> {
    let src_lane = ((*imm >> 6) & 3) as usize;
    let tmp = (cpu.xmm[*src as usize] >> (src_lane * 32)) as u32;
    cpu.xmm[*dst as usize] = insertps(cpu.xmm[*dst as usize], tmp, *imm);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_insert_ps_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    addr: &Val,
    imm: &u8,
) -> Option<InterpResult> {
    let av = read_val(*addr, &*temps);
    let tmp = match vload(cpu, mem, cur_addr, av, 4) {
        Ok(v) => v as u32,
        Err(f) => {
            return Some(trap_out(
                cpu,
                cur_addr,
                f.trap,
                f.at,
                f.size,
                AccessKind::Read,
                0,
            ))
        }
    };
    cpu.xmm[*dst as usize] = insertps(cpu.xmm[*dst as usize], tmp, *imm);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_insert_ps3(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    src: &u8,
    imm: &u8,
) -> Option<InterpResult> {
    // Read both sources before writing dst so either aliasing dst is safe (VEX form).
    let src_lane = ((*imm >> 6) & 3) as usize;
    let tmp = (cpu.xmm[*src as usize] >> (src_lane * 32)) as u32;
    cpu.xmm[*dst as usize] = insertps(cpu.xmm[*a as usize], tmp, *imm);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_insert_ps_m3<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    a: &u8,
    addr: &Val,
    imm: &u8,
) -> Option<InterpResult> {
    let base = cpu.xmm[*a as usize]; // read merge base before dst is written
    let av = read_val(*addr, &*temps);
    let tmp = match vload(cpu, mem, cur_addr, av, 4) {
        Ok(v) => v as u32,
        Err(f) => {
            return Some(trap_out(
                cpu,
                cur_addr,
                f.trap,
                f.at,
                f.size,
                AccessKind::Read,
                0,
            ))
        }
    };
    cpu.xmm[*dst as usize] = insertps(base, tmp, *imm);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_dpps<const DEFAULT: bool>(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    imm: &u8,
    bytes: &u16,
) -> Option<InterpResult> {
    // dpps runs independently per 128-bit lane; VEX.256 applies the imm8 to each half.
    cpu.xmm[*dst as usize] = dpps_mode_specialized::<DEFAULT>(
        cpu.xmm[*a as usize],
        cpu.xmm[*b as usize],
        *imm,
        interp_mxcsr::<DEFAULT>(cpu),
    );
    if *bytes == 32 {
        cpu.ymm_hi[*dst as usize] = dpps_mode_specialized::<DEFAULT>(
            cpu.ymm_hi[*a as usize],
            cpu.ymm_hi[*b as usize],
            *imm,
            interp_mxcsr::<DEFAULT>(cpu),
        );
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_dpps_m<const DEFAULT: bool, const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    a: &u8,
    addr: &Val,
    imm: &u8,
    bytes: &u16,
) -> Option<InterpResult> {
    let av = read_val(*addr, &*temps);
    let lanes = (*bytes as usize) / 16;
    // Commit only after every load succeeds (§16; SDM Vol 3A §§7.5–7.6).
    let mut out = [0u128; 2];
    for (l, o) in out.iter_mut().enumerate().take(lanes) {
        let ea = av.wrapping_add((l * 16) as u64);
        let d = if l == 0 {
            cpu.xmm[*a as usize]
        } else {
            cpu.ymm_hi[*a as usize]
        };
        match vload(cpu, mem, cur_addr, ea, 16) {
            Ok(bv) => {
                *o = dpps_mode_specialized::<DEFAULT>(d, bv, *imm, interp_mxcsr::<DEFAULT>(cpu))
            }
            Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, av, *bytes),
        }
    }
    cpu.xmm[*dst as usize] = out[0];
    if lanes > 1 {
        cpu.ymm_hi[*dst as usize] = out[1];
    }
    None
}

/// SSE4.1 `dppd`: double-precision dot product. `dst` is also source 1.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_dppd<const DEFAULT: bool>(
    cpu: &mut CpuState,
    dst: &u8,
    b: &u8,
    imm: &u8,
) -> Option<InterpResult> {
    cpu.xmm[*dst as usize] = dppd_mode_specialized::<DEFAULT>(
        cpu.xmm[*dst as usize],
        cpu.xmm[*b as usize],
        *imm,
        interp_mxcsr::<DEFAULT>(cpu),
    );
    None
}

/// SSE4.1 `dppd xmm, m128, imm8`: source 2 is loaded from memory; a fault traps.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_dppd_m<const DEFAULT: bool, const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    addr: &Val,
    imm: &u8,
) -> Option<InterpResult> {
    let av = read_val(*addr, &*temps);
    let bv = match vload(cpu, mem, cur_addr, av, 16) {
        Ok(v) => v,
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, av, 16),
    };
    cpu.xmm[*dst as usize] = dppd_mode_specialized::<DEFAULT>(
        cpu.xmm[*dst as usize],
        bv,
        *imm,
        interp_mxcsr::<DEFAULT>(cpu),
    );
    None
}

/// AVX `vdpps`/`vdppd`: the VEX 3-operand dot product with a distinct merge base
/// `a` (op1). Read `a` and `b` before writing `dst` so either aliasing `dst` is safe;
/// `prec` picks the f32/f64 helper. VEX.128 upper-zeroing is a trailing `VZeroUpper`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_dp3<const DEFAULT: bool>(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    imm: &u8,
    prec: &FPrec,
) -> Option<InterpResult> {
    let (av, bv) = (cpu.xmm[*a as usize], cpu.xmm[*b as usize]);
    cpu.xmm[*dst as usize] = match prec {
        FPrec::F32 => dpps_mode_specialized::<DEFAULT>(av, bv, *imm, interp_mxcsr::<DEFAULT>(cpu)),
        FPrec::F64 => dppd_mode_specialized::<DEFAULT>(av, bv, *imm, interp_mxcsr::<DEFAULT>(cpu)),
    };
    None
}

/// As [`exec_v_dp3`] but src2 is a 128-bit memory operand. `a` is read before
/// `dst` is written so `a` aliasing `dst` is safe; a fault on the load traps.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_dp3_m<const DEFAULT: bool, const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    a: &u8,
    addr: &Val,
    imm: &u8,
    prec: &FPrec,
) -> Option<InterpResult> {
    let av = cpu.xmm[*a as usize]; // read merge base before dst is written
    let addr_v = read_val(*addr, &*temps);
    let bv = match vload(cpu, mem, cur_addr, addr_v, 16) {
        Ok(v) => v,
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, addr_v, 16),
    };
    cpu.xmm[*dst as usize] = match prec {
        FPrec::F32 => dpps_mode_specialized::<DEFAULT>(av, bv, *imm, interp_mxcsr::<DEFAULT>(cpu)),
        FPrec::F64 => dppd_mode_specialized::<DEFAULT>(av, bv, *imm, interp_mxcsr::<DEFAULT>(cpu)),
    };
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_align(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    shift: &u8,
    elem: &u8,
    bytes: &u16,
) -> Option<InterpResult> {
    cpu.set_vec(
        *dst as usize,
        valign_lanes(
            cpu.vec_lanes(*a as usize),
            cpu.vec_lanes(*b as usize),
            *shift,
            *elem,
            *bytes,
        ),
        *bytes,
    );
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_p_ternlog(
    cpu: &mut CpuState,
    dst: &u8,
    b: &u8,
    c: &u8,
    imm: &u8,
    bytes: &u16,
) -> Option<InterpResult> {
    let al = cpu.vec_lanes(*dst as usize); // dst is also the first source
    let (bl, cl) = (cpu.vec_lanes(*b as usize), cpu.vec_lanes(*c as usize));
    let mut r = [0u128; 4];
    for i in 0..4 {
        r[i] = ternlog(al[i], bl[i], cl[i], *imm);
    }
    cpu.set_vec(*dst as usize, r, *bytes);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_p_ternlog_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    b: &u8,
    addr: &Val,
    imm: &u8,
    bytes: &u16,
) -> Option<InterpResult> {
    let al = cpu.vec_lanes(*dst as usize); // dst is also the first source
    let bl = cpu.vec_lanes(*b as usize);
    let base = read_val(*addr, &*temps);
    let cl = match vload_lanes(cpu, mem, cur_addr, base, *bytes) {
        Ok(v) => v,
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, base, *bytes),
    };
    let mut r = [0u128; 4];
    for i in 0..4 {
        r[i] = ternlog(al[i], bl[i], cl[i], *imm);
    }
    cpu.set_vec(*dst as usize, r, *bytes);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_logic256_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    a: &u8,
    addr: &Val,
    op: &VLogicOp,
) -> Option<InterpResult> {
    let av = read_val(*addr, &*temps);
    let (alo, ahi) = (cpu.xmm[*a as usize], cpu.ymm_hi[*a as usize]);
    // Fault atomicity (§16): both halves compute into locals and commit
    // together. Writing the low half first and then faulting on the high load leaves a
    // partial destination, and `dst == a` is legal — so the retry would read its own
    // output as the source.
    let rlo = match vload(cpu, mem, cur_addr, av, 16) {
        Ok(m) => vlogic(alo, m, *op),
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, av, 32),
    };
    let hi = av.wrapping_add(16);
    let rhi = match vload(cpu, mem, cur_addr, hi, 16) {
        Ok(m) => vlogic(ahi, m, *op),
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, av, 32),
    };
    cpu.xmm[*dst as usize] = rlo;
    cpu.ymm_hi[*dst as usize] = rhi;
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_packed_bin256(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    lane: &u8,
    op: &PackedBinOp,
) -> Option<InterpResult> {
    cpu.xmm[*dst as usize] = packed_bin(cpu.xmm[*a as usize], cpu.xmm[*b as usize], *lane, *op);
    cpu.ymm_hi[*dst as usize] =
        packed_bin(cpu.ymm_hi[*a as usize], cpu.ymm_hi[*b as usize], *lane, *op);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_packed_bin256_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    a: &u8,
    addr: &Val,
    lane: &u8,
    op: &PackedBinOp,
) -> Option<InterpResult> {
    let av = read_val(*addr, &*temps);
    let (alo, ahi) = (cpu.xmm[*a as usize], cpu.ymm_hi[*a as usize]);
    // Fault atomicity (§16) — see `exec_v_logic256_m`.
    let rlo = match vload(cpu, mem, cur_addr, av, 16) {
        Ok(m) => packed_bin(alo, m, *lane, *op),
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, av, 32),
    };
    let hi = av.wrapping_add(16);
    let rhi = match vload(cpu, mem, cur_addr, hi, 16) {
        Ok(m) => packed_bin(ahi, m, *lane, *op),
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, av, 32),
    };
    cpu.xmm[*dst as usize] = rlo;
    cpu.ymm_hi[*dst as usize] = rhi;
    None
}

/// VEX `vpmaddwd`/`vpmaddubsw` memory form: `dst = madd(a, [addr])`, each
/// 128-bit lane via [`pmadd_lane`]. `bytes` is 16 (VEX.128 — the trailing `VZeroUpper`
/// clears bits 255:128) or 32 (VEX.256). `a` is read before `dst` is written, so `dst == a`
/// aliasing is safe.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_pmadd_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    a: &u8,
    addr: &Val,
    ubsw: &bool,
    bytes: &u16,
) -> Option<InterpResult> {
    let av = read_val(*addr, &*temps);
    let (alo, ahi) = (cpu.xmm[*a as usize], cpu.ymm_hi[*a as usize]);
    // Fault atomicity (§16) — see `exec_v_logic256_m`.
    let rlo = match vload(cpu, mem, cur_addr, av, 16) {
        Ok(m) => pmadd_lane(alo, m, *ubsw),
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, av, *bytes),
    };
    let rhi = if *bytes == 32 {
        let hi = av.wrapping_add(16);
        match vload(cpu, mem, cur_addr, hi, 16) {
            Ok(m) => Some(pmadd_lane(ahi, m, *ubsw)),
            Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, av, *bytes),
        }
    } else {
        None
    };
    cpu.xmm[*dst as usize] = rlo;
    if let Some(rhi) = rhi {
        cpu.ymm_hi[*dst as usize] = rhi;
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_packed_wide(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    lane: &u8,
    op: &PackedBinOp,
    bytes: &u16,
) -> Option<InterpResult> {
    let (al, bl) = (cpu.vec_lanes(*a as usize), cpu.vec_lanes(*b as usize));
    let mut r = [0u128; 4];
    for i in 0..4 {
        r[i] = packed_bin(al[i], bl[i], *lane, *op);
    }
    cpu.set_vec(*dst as usize, r, *bytes);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_packed_wide_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    a: &u8,
    addr: &Val,
    lane: &u8,
    op: &PackedBinOp,
    bytes: &u16,
) -> Option<InterpResult> {
    let al = cpu.vec_lanes(*a as usize);
    let base = read_val(*addr, &*temps);
    let bl = match vload_lanes(cpu, mem, cur_addr, base, *bytes) {
        Ok(v) => v,
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, base, *bytes),
    };
    let mut r = [0u128; 4];
    for i in 0..4 {
        r[i] = packed_bin(al[i], bl[i], *lane, *op);
    }
    cpu.set_vec(*dst as usize, r, *bytes);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_move_mask_b256(
    cpu: &mut CpuState,
    temps: &mut [u64],
    dst: &Temp,
    src: &u8,
) -> Option<InterpResult> {
    let (lo, hi) = (cpu.xmm[*src as usize], cpu.ymm_hi[*src as usize]);
    temps[*dst as usize] = movemask_b(lo) | (movemask_b(hi) << 16);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_from_gpr(
    cpu: &mut CpuState,
    temps: &mut [u64],
    dst: &u8,
    src: &Val,
    size: &u8,
) -> Option<InterpResult> {
    let v = read_val(*src, &*temps) & mask(*size);
    cpu.xmm[*dst as usize] = v as u128;
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_to_gpr(
    cpu: &mut CpuState,
    temps: &mut [u64],
    dst: &Temp,
    src: &u8,
    size: &u8,
) -> Option<InterpResult> {
    temps[*dst as usize] = (cpu.xmm[*src as usize] as u64) & mask(*size);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_logic(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    op: &VLogicOp,
) -> Option<InterpResult> {
    let (va, vb) = (cpu.xmm[*a as usize], cpu.xmm[*b as usize]);
    cpu.xmm[*dst as usize] = vlogic(va, vb, *op);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_packed_bin(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    lane: &u8,
    op: &PackedBinOp,
) -> Option<InterpResult> {
    let (va, vb) = (cpu.xmm[*a as usize], cpu.xmm[*b as usize]);
    cpu.xmm[*dst as usize] = packed_bin(va, vb, *lane, *op);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_packed_bin_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    src1: &u8,
    addr: &Val,
    lane: &u8,
    op: &PackedBinOp,
) -> Option<InterpResult> {
    let a = read_val(*addr, &*temps);
    match vload(cpu, mem, cur_addr, a, 16) {
        Ok(bv) => cpu.xmm[*dst as usize] = packed_bin(cpu.xmm[*src1 as usize], bv, *lane, *op),
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, a, 16),
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_logic_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    src1: &u8,
    addr: &Val,
    op: &VLogicOp,
) -> Option<InterpResult> {
    let a = read_val(*addr, &*temps);
    match vload(cpu, mem, cur_addr, a, 16) {
        Ok(bv) => {
            cpu.xmm[*dst as usize] = vlogic(cpu.xmm[*src1 as usize], bv, *op);
        }
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, a, 16),
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_packed_shift(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    imm: &u8,
    lane: &u8,
    right: &bool,
    arith: &bool,
) -> Option<InterpResult> {
    cpu.xmm[*dst as usize] = packed_shift(cpu.xmm[*a as usize], *imm, *lane, *right, *arith);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_masked_shift(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    imm: &u8,
    elem: &u8,
    right: &bool,
    arith: &bool,
    k: &u8,
    zeroing: &bool,
    bytes: &u16,
) -> Option<InterpResult> {
    super::exec_masked_shift(
        cpu, *dst, *a, *imm, *elem, *right, *arith, *k, *zeroing, *bytes,
    );
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_byte_shift(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    shift: &u8,
    right: &bool,
    width: &u16,
) -> Option<InterpResult> {
    // Per-128-bit-lane byte shift: each half shifts independently, NOT a full
    // 256-bit shift. `set_vec` zeroes above `width`.
    let av = cpu.vec_lanes(*a as usize);
    let mut r = [0u128; 4];
    for c in 0..(*width as usize / 16) {
        r[c] = byte_shift128(av[c], *shift, *right);
    }
    // Preserve the upper bits (SSE) / cleared by a trailing VZeroUpper (VEX.128); the ymm
    // form writes both halves.
    cpu.set_vec_low(*dst as usize, r, *width);
    None
}

/// `pslldq`/`psrldq` on one 128-bit lane: byte-shift by `shift` bytes (right if `right`).
fn byte_shift128(v: u128, shift: u8, right: bool) -> u128 {
    if shift >= 16 {
        0
    } else if right {
        v >> (shift as u32 * 8)
    } else {
        v << (shift as u32 * 8)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_shuffle32(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    imm: &u8,
    bytes: &u16,
) -> Option<InterpResult> {
    // In-lane dword shuffle applied to each 128-bit lane independently.
    let av = cpu.vec_lanes(*a as usize);
    let mut r = [0u128; 4];
    for c in 0..(*bytes as usize / 16) {
        r[c] = shuffle32_128(av[c], *imm);
    }
    cpu.set_vec_low(*dst as usize, r, *bytes); // SSE preserves upper; VEX.128 zeroes via VZeroUpper
    None
}

/// `pshufd`/`vpermilps`-imm on one 128-bit lane: permute the four dwords per imm8.
fn shuffle32_128(v: u128, imm: u8) -> u128 {
    let mut r = 0u128;
    for i in 0..4 {
        let sel = (imm >> (2 * i)) & 3;
        let lane = (v >> (sel as u32 * 32)) & 0xffff_ffff;
        r |= lane << (i * 32);
    }
    r
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_blend_w(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    imm: &u8,
    bytes: &u16,
) -> Option<InterpResult> {
    let av = cpu.vec_lanes(*a as usize);
    let bv = cpu.vec_lanes(*b as usize);
    blend_w_value(cpu, *dst, av, bv, *imm, *bytes);
    None
}

pub(super) fn blend_w_value(
    cpu: &mut CpuState,
    dst: u8,
    av: [u128; 4],
    bv: [u128; 4],
    imm: u8,
    bytes: u16,
) {
    let mut r = [0u128; 4];
    for c in 0..(bytes as usize / 16) {
        for i in 0..8u32 {
            let src = if (imm >> i) & 1 != 0 { bv[c] } else { av[c] };
            r[c] |= ((src >> (i * 16)) & 0xffff) << (i * 16);
        }
    }
    cpu.set_vec_low(dst as usize, r, bytes);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_blend_d(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    imm: &u8,
    bytes: &u16,
) -> Option<InterpResult> {
    let al = cpu.vec_lanes(*a as usize);
    let bl = cpu.vec_lanes(*b as usize);
    let mut r = [0u128; 4];
    let dwords = (*bytes / 4) as u32;
    for i in 0..dwords {
        let chunk = (i / 4) as usize;
        let sh = (i % 4) * 32;
        let src = if (imm >> i) & 1 != 0 {
            bl[chunk]
        } else {
            al[chunk]
        };
        r[chunk] |= ((src >> sh) & 0xffff_ffff) << sh;
    }
    cpu.set_vec(*dst as usize, r, *bytes);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_fma<const DEFAULT: bool>(
    cpu: &mut CpuState,
    dst: &u8,
    x: &u8,
    y: &u8,
    z: &u8,
    prec: &FPrec,
    scalar: &bool,
    neg_prod: &bool,
    neg_add: &bool,
    bytes: &u16,
    alt_sign: &u8,
    writemask: &Option<u8>,
    zeroing: &bool,
) -> Option<InterpResult> {
    let xv = cpu.vec_lanes(*x as usize);
    let yv = cpu.vec_lanes(*y as usize);
    let zv = cpu.vec_lanes(*z as usize);
    let old = cpu.vec_lanes(*dst as usize);
    let res = fma_lanes::<DEFAULT>(
        xv,
        yv,
        zv,
        old,
        *prec,
        *scalar,
        *neg_prod,
        *neg_add,
        *bytes,
        *alt_sign,
        interp_mxcsr::<DEFAULT>(cpu),
    );
    // Masked EVEX packed FMA: merge/zero the masked-off lanes at `prec`
    // element granularity. `None` (VEX / EVEX-k0) writes the full result. Scalar masked
    // forms are rejected at lift, so `scalar` implies unmasked here.
    match writemask {
        Some(k) => cpu.write_masked(*dst as usize, res, *k, prec.bytes(), *zeroing, *bytes),
        None => {
            let w = if *scalar { 16 } else { *bytes };
            cpu.set_vec(*dst as usize, res, w);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_fma_m<const DEFAULT: bool, const ROUTED: bool>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, 0, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    x: &u8,
    y: &u8,
    z: &u8,
    addr: &Val,
    mem_role: &u8,
    prec: &FPrec,
    scalar: &bool,
    neg_prod: &bool,
    neg_add: &bool,
    bytes: &u16,
    alt_sign: &u8,
    writemask: &Option<u8>,
    zeroing: &bool,
) -> Option<InterpResult> {
    let base = read_val(*addr, &*temps);
    if let Some(f) = fma_mem_run_specialized::<DEFAULT, _>(
        cpu,
        mem,
        *dst,
        *x,
        *y,
        *z,
        base,
        *mem_role,
        matches!(prec, FPrec::F64),
        *scalar,
        *neg_prod,
        *neg_add,
        *bytes,
        *alt_sign,
        cur_addr,
        *writemask,
        *zeroing,
    ) {
        return vec_interp_fault(
            f,
            base,
            if *scalar {
                u16::from(prec.bytes())
            } else {
                *bytes
            },
        );
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_broadcast_lane(
    cpu: &mut CpuState,
    dst: &u8,
    src: &u8,
    chunk: &u8,
    elem: &u8,
    dst_width: &u16,
    writemask: &Option<u8>,
    zeroing: &bool,
) -> Option<InterpResult> {
    exec_broadcast_lane(
        cpu,
        *dst,
        *src,
        *chunk,
        *elem,
        *dst_width,
        writemask.unwrap_or(0),
        writemask.is_some(),
        *zeroing,
    );
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_broadcast_lane_m<const ROUTED: bool>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, 0, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    addr: &Val,
    chunk: &u8,
    elem: &u8,
    dst_width: &u16,
    writemask: &Option<u8>,
    zeroing: &bool,
) -> Option<InterpResult> {
    let base = read_val(*addr, &*temps);
    if let Some(f) = broadcast_lane_mem_run(
        cpu,
        mem,
        *dst,
        base,
        *chunk,
        *elem,
        *dst_width,
        writemask.unwrap_or(0),
        writemask.is_some(),
        *zeroing,
        cur_addr,
    ) {
        return vec_interp_fault(f, base, u16::from(*chunk));
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_pack_wide(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    from_elem: &u8,
    signed: &bool,
    bytes: &u16,
) -> Option<InterpResult> {
    exec_vpack(cpu, *dst, *a, *b, *from_elem, *signed, *bytes);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_shuffle32_wide(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    imm: &u8,
    bytes: &u16,
    writemask: &Option<u8>,
    zeroing: &bool,
) -> Option<InterpResult> {
    exec_vshuffle32_wide(
        cpu,
        *dst,
        *a,
        *imm,
        *bytes,
        writemask.unwrap_or(0),
        writemask.is_some(),
        *zeroing,
    );
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_move_half(
    cpu: &mut CpuState,
    dst: &u8,
    src: &u8,
    dst_high: &bool,
    src_high: &bool,
) -> Option<InterpResult> {
    let s = cpu.xmm[*src as usize];
    let half = if *src_high {
        s >> 64
    } else {
        s & 0xffff_ffff_ffff_ffffu128
    };
    let d = cpu.xmm[*dst as usize];
    cpu.xmm[*dst as usize] = if *dst_high {
        (d & 0xffff_ffff_ffff_ffffu128) | (half << 64)
    } else {
        (d & !0xffff_ffff_ffff_ffffu128) | half
    };
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_load_half<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    src1: &u8,
    addr: &Val,
    high: &bool,
) -> Option<InterpResult> {
    let a = read_val(*addr, &*temps);
    match vload(cpu, mem, cur_addr, a, 8) {
        Ok(v) => {
            let d = cpu.xmm[*src1 as usize];
            cpu.xmm[*dst as usize] = if *high {
                (d & 0xffff_ffff_ffff_ffffu128) | (v << 64)
            } else {
                (d & !0xffff_ffff_ffff_ffffu128) | v
            };
        }
        Err(f) => {
            return Some(trap_out(
                cpu,
                cur_addr,
                f.trap,
                f.at,
                f.size,
                AccessKind::Read,
                0,
            ))
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_store_half<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    addr: &Val,
    src: &u8,
    high: &bool,
) -> Option<InterpResult> {
    let a = read_val(*addr, &*temps);
    let s = cpu.xmm[*src as usize];
    let half = if *high {
        s >> 64
    } else {
        s & 0xffff_ffff_ffff_ffffu128
    };
    if let Err(f) = vstore(cpu, mem, cur_addr, a, half, 8) {
        return Some(trap_out(
            cpu,
            cur_addr,
            f.trap,
            f.at,
            f.size,
            AccessKind::Write,
            f.value,
        ));
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_extract_w(
    cpu: &mut CpuState,
    temps: &mut [u64],
    dst: &Temp,
    src: &u8,
    index: &u8,
) -> Option<InterpResult> {
    let sh = (*index as u32 & 7) * 16;
    temps[*dst as usize] = ((cpu.xmm[*src as usize] >> sh) & 0xffff) as u64;
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_extract_lane(
    cpu: &mut CpuState,
    temps: &mut [u64],
    dst: &Temp,
    src: &u8,
    index: &u8,
    size: &u8,
) -> Option<InterpResult> {
    let bits = *size as u32 * 8;
    let sh = (*index as u32 % (128 / bits)) * bits;
    let mask = lane_mask(*size);
    temps[*dst as usize] = ((cpu.xmm[*src as usize] >> sh) & mask) as u64;
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_move_mask_b(
    cpu: &mut CpuState,
    temps: &mut [u64],
    dst: &Temp,
    src: &u8,
) -> Option<InterpResult> {
    temps[*dst as usize] = movemask_b(cpu.xmm[*src as usize]);
    None
}

/// movmskps/movmskpd: the sign bit of each packed-float lane of `src` → the low
/// `16/elem` bits of `dst`. `elem` = 4 (ps: 4 lanes) or 8 (pd: 2 lanes).
pub(crate) fn exec_v_move_mask_fp(
    cpu: &mut CpuState,
    temps: &mut [u64],
    dst: &Temp,
    src: &u8,
    elem: &u8,
    bytes: &u16,
) -> Option<InterpResult> {
    let bitw = *elem as u32 * 8; // 32 (ps) or 64 (pd)
    let per_lane = 16 / *elem as u32; // sign bits per 128-bit lane: 4 (ps) or 2 (pd)
    let n = *bytes as usize / 16; // 1 (xmm) or 2 (ymm)
    let mut m = 0u64;
    for l in 0..n {
        let s = if l == 0 {
            cpu.xmm[*src as usize]
        } else {
            cpu.ymm_hi[*src as usize]
        };
        for i in 0..per_lane {
            let sign = ((s >> (bitw * i + (bitw - 1))) & 1) as u64;
            m |= sign << (l as u32 * per_lane + i);
        }
    }
    temps[*dst as usize] = m;
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_broadcast(
    cpu: &mut CpuState,
    dst: &u8,
    src: &u8,
    elem: &u8,
    w256: &bool,
) -> Option<InterpResult> {
    let v = broadcast_elem(cpu.xmm[*src as usize], *elem);
    cpu.xmm[*dst as usize] = v;
    cpu.ymm_hi[*dst as usize] = if *w256 { v } else { 0 };
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_broadcast_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    addr: &Val,
    elem: &u8,
    w256: &bool,
) -> Option<InterpResult> {
    let a = read_val(*addr, &*temps);
    match vpart(cpu, mem, cur_addr, a, *elem) {
        Ok(e) => {
            let v = broadcast_elem(e as u128, *elem);
            cpu.xmm[*dst as usize] = v;
            cpu.ymm_hi[*dst as usize] = if *w256 { v } else { 0 };
        }
        Err(f) => {
            return Some(trap_out(
                cpu,
                cur_addr,
                f.trap,
                f.at,
                f.size,
                AccessKind::Read,
                0,
            ))
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_broadcast_gpr(
    cpu: &mut CpuState,
    temps: &mut [u64],
    dst: &u8,
    src: &Val,
    elem: &u8,
    width: &u16,
) -> Option<InterpResult> {
    let v = broadcast_elem(read_val(*src, &*temps) as u128, *elem);
    cpu.set_vec(*dst as usize, [v; 4], *width);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_p_cmp_to_mask(
    cpu: &mut CpuState,
    k: &u8,
    a: &u8,
    b: &u8,
    elem: &u8,
    width: &u16,
    pred: &u8,
    signed: &bool,
    writemask: &Option<u8>,
) -> Option<InterpResult> {
    let av = cpu.vec_lanes(*a as usize);
    let bv = cpu.vec_lanes(*b as usize);
    let mut m = vpcmp_mask(av, bv, *elem, *width, *pred, *signed);
    if let Some(wk) = writemask {
        m &= cpu.kmask[*wk as usize];
    }
    cpu.kmask[*k as usize] = m;
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_p_cmp_to_mask_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    k: &u8,
    a: &u8,
    addr: &Val,
    elem: &u8,
    width: &u16,
    pred: &u8,
    signed: &bool,
    writemask: &Option<u8>,
) -> Option<InterpResult> {
    let av = cpu.vec_lanes(*a as usize);
    let base = read_val(*addr, &*temps);
    let bv = match vload_lanes(cpu, mem, cur_addr, base, *width) {
        Ok(v) => v,
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, base, *width),
    };
    let mut m = vpcmp_mask(av, bv, *elem, *width, *pred, *signed);
    if let Some(wk) = writemask {
        m &= cpu.kmask[*wk as usize];
    }
    cpu.kmask[*k as usize] = m;
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_p_test_to_mask(
    cpu: &mut CpuState,
    k: &u8,
    a: &u8,
    b: &u8,
    elem: &u8,
    width: &u16,
    neg: &bool,
    writemask: &Option<u8>,
) -> Option<InterpResult> {
    let av = cpu.vec_lanes(*a as usize);
    let bv = cpu.vec_lanes(*b as usize);
    let mut m = vptest_mask(av, bv, *elem, *width, *neg);
    if let Some(wk) = writemask {
        m &= cpu.kmask[*wk as usize];
    }
    cpu.kmask[*k as usize] = m;
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_p_test_to_mask_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    k: &u8,
    a: &u8,
    addr: &Val,
    elem: &u8,
    width: &u16,
    neg: &bool,
    writemask: &Option<u8>,
) -> Option<InterpResult> {
    let av = cpu.vec_lanes(*a as usize);
    let base = read_val(*addr, &*temps);
    let bv = match vload_lanes(cpu, mem, cur_addr, base, *width) {
        Ok(v) => v,
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, base, *width),
    };
    let mut m = vptest_mask(av, bv, *elem, *width, *neg);
    if let Some(wk) = writemask {
        m &= cpu.kmask[*wk as usize];
    }
    cpu.kmask[*k as usize] = m;
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_k_or_test(
    cpu: &mut CpuState,
    a: &u8,
    b: &u8,
    width: &u8,
) -> Option<InterpResult> {
    let wmask = kwidth_mask(*width);
    let t = (cpu.kmask[*a as usize] | cpu.kmask[*b as usize]) & wmask;
    cpu.flags.zf = t == 0;
    cpu.flags.cf = t == wmask;
    cpu.flags.of = false;
    cpu.flags.sf = false;
    cpu.flags.set_af(false);
    cpu.flags.set_pf(false);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_k_from_gpr(
    cpu: &mut CpuState,
    temps: &mut [u64],
    k: &u8,
    src: &Val,
    width: &u8,
) -> Option<InterpResult> {
    cpu.kmask[*k as usize] = read_val(*src, &*temps) & kwidth_mask(*width);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_k_to_gpr(
    cpu: &mut CpuState,
    temps: &mut [u64],
    dst: &Temp,
    k: &u8,
    width: &u8,
) -> Option<InterpResult> {
    temps[*dst as usize] = cpu.kmask[*k as usize] & kwidth_mask(*width);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_k_mov_k_k(
    cpu: &mut CpuState,
    dst: &u8,
    src: &u8,
    width: &u8,
) -> Option<InterpResult> {
    cpu.kmask[*dst as usize] = cpu.kmask[*src as usize] & kwidth_mask(*width);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_k_unpack(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    half: &u8,
) -> Option<InterpResult> {
    let m = kwidth_mask(*half);
    let lo = cpu.kmask[*b as usize] & m;
    let hi = cpu.kmask[*a as usize] & m;
    cpu.kmask[*dst as usize] = (hi << *half) | lo;
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_k_bin_op(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    op: &VKLogicOp,
    width: &u8,
) -> Option<InterpResult> {
    let ka = cpu.kmask[*a as usize];
    let kb = cpu.kmask[*b as usize];
    let r = match op {
        VKLogicOp::Or => ka | kb,
        VKLogicOp::And => ka & kb,
        VKLogicOp::Andn => !ka & kb,
        VKLogicOp::Xor => ka ^ kb,
        VKLogicOp::Xnor => !(ka ^ kb),
    };
    cpu.kmask[*dst as usize] = r & kwidth_mask(*width);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_k_not(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    width: &u8,
) -> Option<InterpResult> {
    cpu.kmask[*dst as usize] = !cpu.kmask[*a as usize] & kwidth_mask(*width);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_k_shift(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    amount: &u8,
    width: &u8,
    left: &bool,
) -> Option<InterpResult> {
    let m = kwidth_mask(*width);
    let s = cpu.kmask[*a as usize] & m;
    let r = if *left {
        s.checked_shl(*amount as u32).unwrap_or(0) & m
    } else {
        s.checked_shr(*amount as u32).unwrap_or(0)
    };
    cpu.kmask[*dst as usize] = r;
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_pmov_narrow(
    cpu: &mut CpuState,
    dst: &u8,
    src: &u8,
    from: &u8,
    to: &u8,
    src_width: &u16,
    writemask: &Option<u8>,
    zeroing: &bool,
) -> Option<InterpResult> {
    exec_vpmov_narrow(
        cpu,
        *dst,
        *src,
        *from,
        *to,
        *src_width,
        writemask.unwrap_or(0),
        writemask.is_some(),
        *zeroing,
    );
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_pmov_narrow_mem<const ROUTED: bool>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, 0, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    src: &u8,
    addr: &Val,
    from: &u8,
    to: &u8,
    src_width: &u16,
) -> Option<InterpResult> {
    let base = read_val(*addr, &*temps);
    if let Some(f) = narrow_store_run(cpu, mem, *src, *from, *to, *src_width, base, cur_addr) {
        return vec_interp_fault(f, base, *src_width / u16::from(*from) * u16::from(*to));
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_perm_t2(
    cpu: &mut CpuState,
    dst: &u8,
    idx: &u8,
    tbl: &u8,
    elem: &u8,
    writemask: &Option<u8>,
    zeroing: &bool,
    bytes: &u16,
    imode: &bool,
) -> Option<InterpResult> {
    exec_vpermt2(
        cpu,
        *dst,
        *idx,
        *tbl,
        *elem,
        writemask.unwrap_or(0),
        writemask.is_some(),
        *zeroing,
        *bytes,
        *imode,
    );
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_perm_t2_m<const ROUTED: bool>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, 0, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    idx: &u8,
    addr: &Val,
    elem: &u8,
    writemask: &Option<u8>,
    zeroing: &bool,
    bytes: &u16,
    imode: &bool,
) -> Option<InterpResult> {
    let base = read_val(*addr, &*temps);
    if let Some(f) = permute2_run(
        cpu,
        mem,
        *dst,
        *idx,
        base,
        *elem,
        writemask.unwrap_or(0),
        writemask.is_some(),
        *zeroing,
        *bytes,
        *imode,
        cur_addr,
    ) {
        return vec_interp_fault(f, base, *bytes);
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_perm1(
    cpu: &mut CpuState,
    dst: &u8,
    idx: &u8,
    src: &u8,
    elem: &u8,
    bytes: &u16,
    writemask: &Option<u8>,
    zeroing: &bool,
) -> Option<InterpResult> {
    exec_vperm1(
        cpu,
        *dst,
        *idx,
        *src,
        *elem,
        *bytes,
        writemask.unwrap_or(0),
        writemask.is_some(),
        *zeroing,
    );
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_perm1_m<const ROUTED: bool>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, 0, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    idx: &u8,
    addr: &Val,
    elem: &u8,
    bytes: &u16,
    writemask: &Option<u8>,
    zeroing: &bool,
) -> Option<InterpResult> {
    let base = read_val(*addr, &*temps);
    if let Some(f) = super::vperm1_run(
        cpu,
        mem,
        *dst,
        *idx,
        base,
        *elem,
        writemask.unwrap_or(0),
        writemask.is_some(),
        *zeroing,
        *bytes,
        cur_addr,
    ) {
        return vec_interp_fault(f, base, *bytes);
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_insert128(
    cpu: &mut CpuState,
    dst: &u8,
    src: &u8,
    ins: &u8,
    hi: &bool,
) -> Option<InterpResult> {
    let (slo, shi, insv) = (
        cpu.xmm[*src as usize],
        cpu.ymm_hi[*src as usize],
        cpu.xmm[*ins as usize],
    );
    if *hi {
        cpu.xmm[*dst as usize] = slo;
        cpu.ymm_hi[*dst as usize] = insv;
    } else {
        cpu.xmm[*dst as usize] = insv;
        cpu.ymm_hi[*dst as usize] = shi;
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_insert128_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    src: &u8,
    addr: &Val,
    hi: &bool,
) -> Option<InterpResult> {
    let a = read_val(*addr, &*temps);
    let insv = match vload(cpu, mem, cur_addr, a, 16) {
        Ok(v) => v,
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, a, 16),
    };
    let (slo, shi) = (cpu.xmm[*src as usize], cpu.ymm_hi[*src as usize]);
    if *hi {
        cpu.xmm[*dst as usize] = slo;
        cpu.ymm_hi[*dst as usize] = insv;
    } else {
        cpu.xmm[*dst as usize] = insv;
        cpu.ymm_hi[*dst as usize] = shi;
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_extract128(
    cpu: &mut CpuState,
    dst: &u8,
    src: &u8,
    hi: &bool,
) -> Option<InterpResult> {
    let v = if *hi {
        cpu.ymm_hi[*src as usize]
    } else {
        cpu.xmm[*src as usize]
    };
    cpu.xmm[*dst as usize] = v;
    cpu.ymm_hi[*dst as usize] = 0; // XMM destination (VEX) zeroes the upper
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_pshufb256(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    idx: &u8,
) -> Option<InterpResult> {
    let (alo, ahi) = (cpu.xmm[*a as usize], cpu.ymm_hi[*a as usize]);
    let (ilo, ihi) = (cpu.xmm[*idx as usize], cpu.ymm_hi[*idx as usize]);
    cpu.xmm[*dst as usize] = pshufb(alo, ilo);
    cpu.ymm_hi[*dst as usize] = pshufb(ahi, ihi);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_pshufb_wide(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    idx: &u8,
    bytes: &u16,
    writemask: &Option<u8>,
    zeroing: &bool,
) -> Option<InterpResult> {
    exec_vpshufb_wide(
        cpu,
        *dst,
        *a,
        *idx,
        *bytes,
        writemask.unwrap_or(0),
        writemask.is_some(),
        *zeroing,
    );
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_pshufb256_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    a: &u8,
    addr: &Val,
) -> Option<InterpResult> {
    let av = read_val(*addr, &*temps);
    let (alo, ahi) = (cpu.xmm[*a as usize], cpu.ymm_hi[*a as usize]);
    // Fault atomicity (§16) — see `exec_v_logic256_m`.
    let rlo = match vload(cpu, mem, cur_addr, av, 16) {
        Ok(ilo) => pshufb(alo, ilo),
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, av, 32),
    };
    let hi = av.wrapping_add(16);
    let rhi = match vload(cpu, mem, cur_addr, hi, 16) {
        Ok(ihi) => pshufb(ahi, ihi),
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, av, 32),
    };
    cpu.xmm[*dst as usize] = rlo;
    cpu.ymm_hi[*dst as usize] = rhi;
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_packed_shift256(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    imm: &u8,
    lane: &u8,
    right: &bool,
    arith: &bool,
) -> Option<InterpResult> {
    cpu.xmm[*dst as usize] = packed_shift(cpu.xmm[*a as usize], *imm, *lane, *right, *arith);
    cpu.ymm_hi[*dst as usize] = packed_shift(cpu.ymm_hi[*a as usize], *imm, *lane, *right, *arith);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_permq(
    cpu: &mut CpuState,
    dst: &u8,
    src: &u8,
    imm: &u8,
) -> Option<InterpResult> {
    let (lo, hi) = (cpu.xmm[*src as usize], cpu.ymm_hi[*src as usize]);
    let q = [lo as u64, (lo >> 64) as u64, hi as u64, (hi >> 64) as u64];
    let sel = |i: u32| q[((*imm >> (2 * i)) & 3) as usize] as u128;
    cpu.xmm[*dst as usize] = sel(0) | (sel(1) << 64);
    cpu.ymm_hi[*dst as usize] = sel(2) | (sel(3) << 64);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_permd(
    cpu: &mut CpuState,
    dst: &u8,
    ctrl: &u8,
    src: &u8,
) -> Option<InterpResult> {
    let index = cpu.vec_lanes(*ctrl as usize);
    let table = cpu.vec_lanes(*src as usize);
    let r = permute1(&index, &table, 4, 32);
    cpu.xmm[*dst as usize] = r[0];
    cpu.ymm_hi[*dst as usize] = r[1];
    None
}

/// AVX `vpermilps`/`vpermilpd` variable (register) control: an IN-LANE permute
/// applied to each 128-bit lane independently over `bytes`. For `elem`=4 (ps) the control
/// dword's bits[1:0] pick one of the 4 dwords **in the same 128-bit lane**; for `elem`=8 (pd)
/// the control qword's bit[1] picks one of the 2 qwords in that lane. Not cross-lane.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_permil_var(
    cpu: &mut CpuState,
    dst: &u8,
    src: &u8,
    ctrl: &u8,
    elem: &u8,
    bytes: &u16,
) -> Option<InterpResult> {
    let sv = cpu.vec_lanes(*src as usize);
    let cv = cpu.vec_lanes(*ctrl as usize);
    let mut r = [0u128; 4];
    for c in 0..(*bytes as usize / 16) {
        r[c] = permil_lane(sv[c], cv[c], *elem);
    }
    cpu.set_vec(*dst as usize, r, *bytes);
    None
}

/// In-lane `vpermil` on one 128-bit lane. `elem` = 4 (ps): the control dword's low 2 bits
/// select one of the 4 dwords. `elem` = 8 (pd): the control qword's bit[1] selects one of
/// the 2 qwords.
pub(super) fn permil_lane(src: u128, ctrl: u128, elem: u8) -> u128 {
    let n = 16 / elem as u32; // elements per 128-bit lane
    let ebits = elem as u32 * 8;
    let emask: u128 = if elem == 8 {
        u64::MAX as u128
    } else {
        0xffff_ffff
    };
    let selbits = if elem == 4 { 2 } else { 1 }; // dword: 2-bit sel; qword: 1-bit (bit 1)
    let mut r = 0u128;
    for i in 0..n {
        let cword = ctrl >> (i * ebits);
        // ps: sel = control[1:0]; pd: sel = control[1] (bit 1 of the qword).
        let sel = if elem == 4 {
            (cword & ((1 << selbits) - 1)) as u32
        } else {
            ((cword >> 1) & 1) as u32
        };
        let e = (src >> (sel * ebits)) & emask;
        r |= e << (i * ebits);
    }
    r
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_perm2i128(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    imm: &u8,
) -> Option<InterpResult> {
    let halves = [
        cpu.xmm[*a as usize],
        cpu.ymm_hi[*a as usize],
        cpu.xmm[*b as usize],
        cpu.ymm_hi[*b as usize],
    ];
    let r = perm2i128_values(halves, *imm);
    cpu.xmm[*dst as usize] = r[0];
    cpu.ymm_hi[*dst as usize] = r[1];
    None
}

/// SDM Vol 2C §5.2, VPERM2I128/F128, Operation: select or zero each output half.
pub(super) fn perm2i128_values(halves: [u128; 4], imm: u8) -> [u128; 2] {
    let lane = |s: u8| {
        if s & 8 != 0 {
            0
        } else {
            halves[usize::from(s & 3)]
        }
    };
    [lane(imm), lane(imm >> 4)]
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_palignr256(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    imm: &u8,
) -> Option<InterpResult> {
    cpu.xmm[*dst as usize] = palignr(cpu.xmm[*a as usize], cpu.xmm[*b as usize], *imm);
    cpu.ymm_hi[*dst as usize] = palignr(cpu.ymm_hi[*a as usize], cpu.ymm_hi[*b as usize], *imm);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_ptest(
    cpu: &mut CpuState,
    a: &u8,
    b: &u8,
    w256: &bool,
) -> Option<InterpResult> {
    let (alo, blo) = (cpu.xmm[*a as usize], cpu.xmm[*b as usize]);
    let (ahi, bhi) = if *w256 {
        (cpu.ymm_hi[*a as usize], cpu.ymm_hi[*b as usize])
    } else {
        (0, 0)
    };
    ptest_value(cpu, alo, blo, ahi, bhi);
    None
}

pub(super) fn ptest_value(cpu: &mut CpuState, alo: u128, blo: u128, ahi: u128, bhi: u128) {
    cpu.flags.zf = (blo & alo) == 0 && (bhi & ahi) == 0;
    cpu.flags.cf = (blo & !alo) == 0 && (bhi & !ahi) == 0;
    cpu.flags.of = false;
    cpu.flags.sf = false;
    cpu.flags.set_af(false);
    cpu.flags.set_pf(false);
}

/// Sign-bit mask for `vtestps`/`vtestpd`: MSB set in each `elem`-byte lane over 128 bits.
pub(super) fn fp_sign_mask(elem: u8) -> u128 {
    let mut m = 0u128;
    let bitw = elem as u32 * 8;
    let mut sh = bitw - 1;
    while sh < 128 {
        m |= 1u128 << sh;
        sh += bitw;
    }
    m
}

/// AVX `vtestps`/`vtestpd`: test only the per-element sign bits.
/// `ZF = (a & b & signmask == 0)`, `CF = (b & !a & signmask == 0)`; others cleared.
pub(crate) fn exec_v_test_fp(
    cpu: &mut CpuState,
    a: &u8,
    b: &u8,
    elem: &u8,
    bytes: &u16,
) -> Option<InterpResult> {
    let m = fp_sign_mask(*elem);
    let (alo, blo) = (cpu.xmm[*a as usize] & m, cpu.xmm[*b as usize] & m);
    let (ahi, bhi) = if *bytes == 32 {
        (cpu.ymm_hi[*a as usize] & m, cpu.ymm_hi[*b as usize] & m)
    } else {
        (0, 0)
    };
    ptest_value(cpu, alo, blo, ahi, bhi);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_zero_upper(cpu: &mut CpuState, reg: &u8) -> Option<InterpResult> {
    cpu.ymm_hi[*reg as usize] = 0;
    cpu.zmm_hi[*reg as usize] = [0; 2]; // a 128-bit write clears bits 511:128
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_zero_upper_all(cpu: &mut CpuState, clear_low: bool) -> Option<InterpResult> {
    // vzeroupper/vzeroall zero bits 511:128 of ZMM0–15 (16–31 unaffected).
    cpu.ymm_hi[..16].fill(0);
    cpu.zmm_hi[..16].fill([0; 2]);
    // vzeroall additionally zeros the low 128 bits (xmm) — vzeroupper preserves them.
    if clear_low {
        cpu.xmm[..16].fill(0);
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_pshufb(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    idx: &u8,
) -> Option<InterpResult> {
    cpu.xmm[*dst as usize] = pshufb(cpu.xmm[*a as usize], cpu.xmm[*idx as usize]);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_pshufb_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    src1: &u8,
    addr: &Val,
) -> Option<InterpResult> {
    let a = read_val(*addr, &*temps);
    match vload(cpu, mem, cur_addr, a, 16) {
        Ok(iv) => cpu.xmm[*dst as usize] = pshufb(cpu.xmm[*src1 as usize], iv),
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, a, 16),
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_alignr(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    src: &u8,
    imm: &u8,
) -> Option<InterpResult> {
    cpu.xmm[*dst as usize] = palignr(cpu.xmm[*a as usize], cpu.xmm[*src as usize], *imm);
    None
}

// --- AES-NI. Register + memory forms; shared pure-Rust primitives. ---

pub(crate) fn exec_v_aes(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    op: &AesOp,
) -> Option<InterpResult> {
    let state = cpu.xmm[*a as usize];
    let rk = cpu.xmm[*b as usize];
    cpu.xmm[*dst as usize] = op.apply(state, rk);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_aes_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    a: &u8,
    addr: &Val,
    op: &AesOp,
) -> Option<InterpResult> {
    let ea = read_val(*addr, &*temps);
    let state = cpu.xmm[*a as usize];
    match vload(cpu, mem, cur_addr, ea, 16) {
        Ok(rk) => cpu.xmm[*dst as usize] = op.apply(state, rk),
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, ea, 16),
    }
    None
}

pub(crate) fn exec_v_aes_imc(cpu: &mut CpuState, dst: &u8, src: &u8) -> Option<InterpResult> {
    cpu.xmm[*dst as usize] = crate::aes::aes_imc(cpu.xmm[*src as usize]);
    None
}

pub(crate) fn exec_v_aes_imc_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    addr: &Val,
) -> Option<InterpResult> {
    let ea = read_val(*addr, &*temps);
    match vload(cpu, mem, cur_addr, ea, 16) {
        Ok(v) => cpu.xmm[*dst as usize] = crate::aes::aes_imc(v),
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, ea, 16),
    }
    None
}

pub(crate) fn exec_v_aes_keygen(
    cpu: &mut CpuState,
    dst: &u8,
    src: &u8,
    imm: &u8,
) -> Option<InterpResult> {
    cpu.xmm[*dst as usize] = crate::aes::aes_keygen(cpu.xmm[*src as usize], *imm);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_aes_keygen_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    addr: &Val,
    imm: &u8,
) -> Option<InterpResult> {
    let ea = read_val(*addr, &*temps);
    match vload(cpu, mem, cur_addr, ea, 16) {
        Ok(v) => cpu.xmm[*dst as usize] = crate::aes::aes_keygen(v, *imm),
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, ea, 16),
    }
    None
}

// --- SHA-NI. Register + memory forms; shared pure-Rust primitives.
// `sha256rnds2` reads xmm0 implicitly (`cpu.xmm[0]`). ---

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_sha(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    imm: &u8,
    op: &ShaOp,
) -> Option<InterpResult> {
    let x = cpu.xmm[*a as usize];
    let y = cpu.xmm[*b as usize];
    let xmm0 = cpu.xmm[0];
    cpu.xmm[*dst as usize] = op.apply(x, y, xmm0, *imm);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_sha_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    a: &u8,
    addr: &Val,
    imm: &u8,
    op: &ShaOp,
) -> Option<InterpResult> {
    let ea = read_val(*addr, &*temps);
    let x = cpu.xmm[*a as usize];
    let xmm0 = cpu.xmm[0];
    match vload(cpu, mem, cur_addr, ea, 16) {
        Ok(y) => cpu.xmm[*dst as usize] = op.apply(x, y, xmm0, *imm),
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, ea, 16),
    }
    None
}

// --- GFNI. Register + memory forms; shared pure-Rust primitives. ---

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_gfni(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    imm: &u8,
    op: &GfniOp,
) -> Option<InterpResult> {
    let x = cpu.xmm[*a as usize];
    let y = cpu.xmm[*b as usize];
    cpu.xmm[*dst as usize] = op.apply(x, y, *imm);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_gf2p8_m<const ROUTED: bool>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, 0, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    a: &u8,
    addr: &Val,
    imm: &u8,
    mode: &u8,
    k: &u8,
    zeroing: &bool,
    bytes: &u16,
) -> Option<InterpResult> {
    let ea = read_val(*addr, &*temps);
    // The shared helper takes its instruction address from CpuState.
    let saved_rip = cpu.rip;
    cpu.rip = cur_addr;
    match super::gf2p8_mem_run(cpu, mem, *dst, *a, ea, *imm, *mode, *k, *zeroing, *bytes) {
        Some(f) => vec_interp_fault(f, ea, *bytes),
        None => {
            cpu.rip = saved_rip;
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_gfni_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    a: &u8,
    addr: &Val,
    imm: &u8,
    op: &GfniOp,
) -> Option<InterpResult> {
    let ea = read_val(*addr, &*temps);
    let x = cpu.xmm[*a as usize];
    match vload(cpu, mem, cur_addr, ea, 16) {
        Ok(y) => cpu.xmm[*dst as usize] = op.apply(x, y, *imm),
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, ea, 16),
    }
    None
}

// --- PCLMULQDQ. Register + memory forms; shared `pclmul` primitive. ---

pub(crate) fn exec_v_pclmul(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    imm: &u8,
) -> Option<InterpResult> {
    let x = cpu.xmm[*a as usize];
    let y = cpu.xmm[*b as usize];
    cpu.xmm[*dst as usize] = crate::pclmul::pclmul(x, y, *imm);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_pclmul_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    a: &u8,
    addr: &Val,
    imm: &u8,
) -> Option<InterpResult> {
    let ea = read_val(*addr, &*temps);
    let x = cpu.xmm[*a as usize];
    match vload(cpu, mem, cur_addr, ea, 16) {
        Ok(y) => cpu.xmm[*dst as usize] = crate::pclmul::pclmul(x, y, *imm),
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, ea, 16),
    }
    None
}

// --- SSSE3 psign. Per `lane`-byte element (1/2/4):
// `dst[i] = ctrl[i] < 0 ? -src[i] : (ctrl[i] == 0 ? 0 : src[i])`. ---

/// Element-wise `psign` on the raw 128-bit patterns. `src` supplies the magnitude,
/// `ctrl` its sign, at `lane`-byte granularity (1=byte, 2=word, 4=dword).
pub(crate) fn psign(src: u128, ctrl: u128, lane: u8) -> u128 {
    let sb = src.to_le_bytes();
    let cb = ctrl.to_le_bytes();
    let n = lane as usize;
    let mut o = [0u8; 16];
    let mut i = 0;
    while i < 16 {
        // Read the two little-endian lanes (up to 4 bytes) as signed values.
        let mut s: i32 = 0;
        let mut c: i32 = 0;
        for j in 0..n {
            s |= (sb[i + j] as i32) << (8 * j);
            c |= (cb[i + j] as i32) << (8 * j);
        }
        // Sign-extend from `n` bytes to i32.
        let shift = 32 - 8 * n as u32;
        let sc = (c << shift) >> shift; // signed ctrl value
        let res: i32 = if sc < 0 {
            s.wrapping_neg()
        } else if sc == 0 {
            0
        } else {
            s
        };
        let rb = res.to_le_bytes();
        o[i..i + n].copy_from_slice(&rb[0..n]);
        i += n;
    }
    u128::from_le_bytes(o)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_psign(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    lane: &u8,
    bytes: &u16,
) -> Option<InterpResult> {
    // psign is element-wise, so the 256-bit form is the same transform on each 128-bit lane.
    cpu.xmm[*dst as usize] = psign(cpu.xmm[*a as usize], cpu.xmm[*b as usize], *lane);
    if *bytes == 32 {
        cpu.ymm_hi[*dst as usize] = psign(cpu.ymm_hi[*a as usize], cpu.ymm_hi[*b as usize], *lane);
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_psign_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    a: &u8,
    addr: &Val,
    lane: &u8,
    bytes: &u16,
) -> Option<InterpResult> {
    let ea = read_val(*addr, &*temps);
    let lanes = (*bytes as usize) / 16;
    // Commit only after every load succeeds (§16; SDM Vol 3A §§7.5–7.6).
    let mut out = [0u128; 2];
    for (l, o) in out.iter_mut().enumerate().take(lanes) {
        let addr_l = ea.wrapping_add((l * 16) as u64);
        let src = if l == 0 {
            cpu.xmm[*a as usize]
        } else {
            cpu.ymm_hi[*a as usize]
        };
        match vload(cpu, mem, cur_addr, addr_l, 16) {
            Ok(ctrl) => *o = psign(src, ctrl, *lane),
            Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, ea, *bytes),
        }
    }
    cpu.xmm[*dst as usize] = out[0];
    if lanes > 1 {
        cpu.ymm_hi[*dst as usize] = out[1];
    }
    None
}

/// One 128-bit `shufps` lane: dst dwords 0,1 selected from `va`, 2,3 from `vb`, per the
/// (dword-expanded) 8-bit `imm`. Shared by the 128-bit and 256-bit (per-half) forms.
pub(crate) fn shufps128(va: u128, vb: u128, imm: u8) -> u128 {
    let mut r = 0u128;
    for i in 0..4 {
        let sel = (imm >> (2 * i)) & 3;
        let src = if i < 2 { va } else { vb };
        let lane = (src >> (sel as u32 * 32)) & 0xffff_ffff;
        r |= lane << (i as u32 * 32);
    }
    r
}

pub(crate) fn exec_v_shufps(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    imm: &u8,
) -> Option<InterpResult> {
    let (va, vb) = (cpu.xmm[*a as usize], cpu.xmm[*b as usize]);
    cpu.xmm[*dst as usize] = shufps128(va, vb, *imm);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_shufps_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    a: &u8,
    addr: &Val,
    imm: &u8,
) -> Option<InterpResult> {
    // Read the merge base before dst is written so `a` aliasing dst is safe (VEX form).
    let va = cpu.xmm[*a as usize];
    let av = read_val(*addr, &*temps);
    let vb = match vload(cpu, mem, cur_addr, av, 16) {
        Ok(v) => v,
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, av, 16),
    };
    cpu.xmm[*dst as usize] = shufps128(va, vb, *imm);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_shuffle16(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    imm: &u8,
    high: &bool,
    bytes: &u16,
) -> Option<InterpResult> {
    // The imm8 word-shuffle of the low (pshuflw) or high (pshufhw) 4 words is applied to
    // EACH 128-bit lane independently — NOT cross-lane.
    let av = cpu.vec_lanes(*a as usize);
    let mut r = [0u128; 4];
    for c in 0..(*bytes as usize / 16) {
        r[c] = shuffle16_128(av[c], *imm, *high);
    }
    cpu.set_vec_low(*dst as usize, r, *bytes); // SSE preserves upper; VEX.128 zeroes via VZeroUpper
    None
}

/// `pshuflw`/`pshufhw` on one 128-bit lane: shuffle the low (`high`=false) or high
/// (`high`=true) 4 words per imm8, copying the other 64-bit half unchanged.
pub(super) fn shuffle16_128(v: u128, imm: u8, high: bool) -> u128 {
    let base = if high { 4u32 } else { 0 };
    let keep = if high {
        v & 0xffff_ffff_ffff_ffffu128 // preserve low 64
    } else {
        v & !0xffff_ffff_ffff_ffffu128 // preserve high 64
    };
    let mut shuf = 0u128;
    for i in 0..4 {
        let sel = (imm >> (2 * i)) & 3;
        let w = (v >> ((base + sel as u32) * 16)) & 0xffff;
        shuf |= w << ((base + i as u32) * 16);
    }
    keep | shuf
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_unpack_low(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    lane: &u8,
    high: &bool,
) -> Option<InterpResult> {
    cpu.xmm[*dst as usize] = unpack_low(cpu.xmm[*a as usize], cpu.xmm[*b as usize], *lane, *high);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_unpack_low_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    a: &u8,
    addr: &Val,
    lane: &u8,
    high: &bool,
) -> Option<InterpResult> {
    let av = read_val(*addr, &*temps);
    // Fault atomicity (§16) — op1 read from `a`, destination untouched until
    // the load succeeds.
    let av1 = cpu.xmm[*a as usize];
    match vload(cpu, mem, cur_addr, av, 16) {
        Ok(bv) => cpu.xmm[*dst as usize] = unpack_low(av1, bv, *lane, *high),
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, av, 16),
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_pack_us_w_b(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
) -> Option<InterpResult> {
    cpu.xmm[*dst as usize] = packuswb(cpu.xmm[*a as usize], cpu.xmm[*b as usize]);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_insert_w(
    cpu: &mut CpuState,
    temps: &mut [u64],
    dst: &u8,
    src: &Val,
    index: &u8,
) -> Option<InterpResult> {
    let v = read_val(*src, &*temps) as u16 as u128;
    let sh = (*index as u32 & 7) * 16;
    let old = cpu.xmm[*dst as usize];
    cpu.xmm[*dst as usize] = (old & !(0xffffu128 << sh)) | (v << sh);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_insert_lane(
    cpu: &mut CpuState,
    temps: &mut [u64],
    dst: &u8,
    base: &u8,
    src: &Val,
    index: &u8,
    size: &u8,
) -> Option<InterpResult> {
    let bits = *size as u32 * 8;
    let lane_mask = lane_mask(*size);
    let v = (read_val(*src, &*temps) as u128) & lane_mask;
    let sh = (*index as u32 % (128 / bits)) * bits;
    let old = cpu.xmm[*base as usize];
    cpu.xmm[*dst as usize] = (old & !(lane_mask << sh)) | (v << sh);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_float_mov(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    src: &u8,
    prec: &FPrec,
) -> Option<InterpResult> {
    // Byte-wise, NOT `(a & !m) | (src & m)`: LLVM's x86-64 backend miscompiles that shape,
    // losing bits 127:64 of the result, so the merge silently keeps the destination's own
    // upper bytes. It needs an i128 mask from a `select` of two constants — which
    // `lane_mask(prec.bytes())` is — AND the other operand loaded in a predecessor block.
    // Reproducer, evidence and the check for "is the toolchain fixed yet" live in
    // `backlog/docs/llvm-i128-miscompile/` (run.sh). Do not restore the masked form until
    // that script exits 1.
    let bytes = prec.bytes() as usize;
    let mut out = cpu.xmm[*a as usize].to_le_bytes();
    out[..bytes].copy_from_slice(&cpu.xmm[*src as usize].to_le_bytes()[..bytes]);
    cpu.xmm[*dst as usize] = u128::from_le_bytes(out);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_float_bin<const DEFAULT: bool>(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    op: &FloatBinOp,
    prec: &FPrec,
    scalar: &bool,
) -> Option<InterpResult> {
    let (va, vb) = (cpu.xmm[*a as usize], cpu.xmm[*b as usize]);
    cpu.xmm[*dst as usize] =
        float_bin_mode::<DEFAULT>(va, vb, *op, *prec, *scalar, interp_mxcsr::<DEFAULT>(cpu));
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_float_bin_m<const DEFAULT: bool, const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    src1: &u8,
    addr: &Val,
    op: &FloatBinOp,
    prec: &FPrec,
    scalar: &bool,
) -> Option<InterpResult> {
    let a = read_val(*addr, &*temps);
    let size = if *scalar { prec.bytes() } else { 16 };
    match vload(cpu, mem, cur_addr, a, size) {
        Ok(bv) => {
            cpu.xmm[*dst as usize] = float_bin_mode::<DEFAULT>(
                cpu.xmm[*src1 as usize],
                bv,
                *op,
                *prec,
                *scalar,
                interp_mxcsr::<DEFAULT>(cpu),
            )
        }
        Err(f) => {
            return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, a, u16::from(size))
        }
    }
    None
}

// --- 256-bit VEX packed float: each 128-bit half handled independently by the
// shared per-128 helpers; VEX.256 writes the WHOLE register (both `xmm` and `ymm_hi`). ---

/// 256-bit `v{add,sub,mul,div,min,max}{ps,pd}` (register src2).
pub(crate) fn exec_v_float_bin256<const DEFAULT: bool>(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    op: &FloatBinOp,
    prec: &FPrec,
) -> Option<InterpResult> {
    let (alo, ahi) = (cpu.xmm[*a as usize], cpu.ymm_hi[*a as usize]);
    let (blo, bhi) = (cpu.xmm[*b as usize], cpu.ymm_hi[*b as usize]);
    cpu.xmm[*dst as usize] =
        float_bin_mode::<DEFAULT>(alo, blo, *op, *prec, false, interp_mxcsr::<DEFAULT>(cpu));
    cpu.ymm_hi[*dst as usize] =
        float_bin_mode::<DEFAULT>(ahi, bhi, *op, *prec, false, interp_mxcsr::<DEFAULT>(cpu));
    None
}

/// 256-bit `v{add,…}{ps,pd}` with a 32-byte memory second source. The halves load
/// independently so a fault reports the exact faulting 16-byte access.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_float_bin256_m<const DEFAULT: bool, const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    a: &u8,
    addr: &Val,
    op: &FloatBinOp,
    prec: &FPrec,
) -> Option<InterpResult> {
    let base = read_val(*addr, &*temps);
    let (alo, ahi) = (cpu.xmm[*a as usize], cpu.ymm_hi[*a as usize]);
    // Fault atomicity (§16) — see `exec_v_logic256_m`. Witnessed by
    // `vaddps ymm0, ymm0, [mem]`.
    let rlo = match vload(cpu, mem, cur_addr, base, 16) {
        Ok(blo) => {
            float_bin_mode::<DEFAULT>(alo, blo, *op, *prec, false, interp_mxcsr::<DEFAULT>(cpu))
        }
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, base, 32),
    };
    let hi = base.wrapping_add(16);
    let rhi = match vload(cpu, mem, cur_addr, hi, 16) {
        Ok(bhi) => {
            float_bin_mode::<DEFAULT>(ahi, bhi, *op, *prec, false, interp_mxcsr::<DEFAULT>(cpu))
        }
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, base, 32),
    };
    cpu.xmm[*dst as usize] = rlo;
    cpu.ymm_hi[*dst as usize] = rhi;
    None
}

/// 256-bit `vsqrt{ps,pd}` (register source).
pub(crate) fn exec_v_float_unary256<const DEFAULT: bool>(
    cpu: &mut CpuState,
    dst: &u8,
    src: &u8,
    op: &FloatUnOp,
    prec: &FPrec,
) -> Option<InterpResult> {
    let (slo, shi) = (cpu.xmm[*src as usize], cpu.ymm_hi[*src as usize]);
    // `float_unary`'s first arg is the merge base (unused for packed), so 0 is fine.
    cpu.xmm[*dst as usize] =
        float_unary_mode::<DEFAULT>(0, slo, *op, *prec, false, interp_mxcsr::<DEFAULT>(cpu));
    cpu.ymm_hi[*dst as usize] =
        float_unary_mode::<DEFAULT>(0, shi, *op, *prec, false, interp_mxcsr::<DEFAULT>(cpu));
    None
}

/// 256-bit `vsqrt{ps,pd}` with a 32-byte memory source.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_float_unary256_m<const DEFAULT: bool, const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    addr: &Val,
    op: &FloatUnOp,
    prec: &FPrec,
) -> Option<InterpResult> {
    let base = read_val(*addr, &*temps);
    // Fault atomicity (§16) — see `exec_v_logic256_m`.
    let rlo = match vload(cpu, mem, cur_addr, base, 16) {
        Ok(slo) => {
            float_unary_mode::<DEFAULT>(0, slo, *op, *prec, false, interp_mxcsr::<DEFAULT>(cpu))
        }
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, base, 32),
    };
    let hi = base.wrapping_add(16);
    let rhi = match vload(cpu, mem, cur_addr, hi, 16) {
        Ok(shi) => {
            float_unary_mode::<DEFAULT>(0, shi, *op, *prec, false, interp_mxcsr::<DEFAULT>(cpu))
        }
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, base, 32),
    };
    cpu.xmm[*dst as usize] = rlo;
    cpu.ymm_hi[*dst as usize] = rhi;
    None
}

/// 256-bit lane-preserving `vcvt{dq2ps,ps2dq,tps2dq}` (register source).
pub(crate) fn exec_v_packed_cvt256<const DEFAULT: bool>(
    cpu: &mut CpuState,
    dst: &u8,
    src: &u8,
    kind: &PackedCvtKind,
) -> Option<InterpResult> {
    let (slo, shi) = (cpu.xmm[*src as usize], cpu.ymm_hi[*src as usize]);
    cpu.xmm[*dst as usize] =
        packed_cvt128_mode_specialized::<DEFAULT>(slo, kind, interp_mxcsr::<DEFAULT>(cpu));
    cpu.ymm_hi[*dst as usize] =
        packed_cvt128_mode_specialized::<DEFAULT>(shi, kind, interp_mxcsr::<DEFAULT>(cpu));
    None
}

/// 256-bit lane-preserving `vcvt{dq2ps,ps2dq,tps2dq}` with a 32-byte memory source.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_packed_cvt256_m<const DEFAULT: bool, const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    addr: &Val,
    kind: &PackedCvtKind,
) -> Option<InterpResult> {
    let base = read_val(*addr, &*temps);
    // Fault atomicity (§16) — see `exec_v_logic256_m`.
    let rlo = match vload(cpu, mem, cur_addr, base, 16) {
        Ok(slo) => {
            packed_cvt128_mode_specialized::<DEFAULT>(slo, kind, interp_mxcsr::<DEFAULT>(cpu))
        }
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, base, 32),
    };
    let hi = base.wrapping_add(16);
    let rhi = match vload(cpu, mem, cur_addr, hi, 16) {
        Ok(shi) => {
            packed_cvt128_mode_specialized::<DEFAULT>(shi, kind, interp_mxcsr::<DEFAULT>(cpu))
        }
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, base, 32),
    };
    cpu.xmm[*dst as usize] = rlo;
    cpu.ymm_hi[*dst as usize] = rhi;
    None
}

/// 256-bit `vshuf{ps,pd}` (register src2): per-128-lane dword shuffle, each half using its
/// own (dword-expanded) selector (`imm_lo`/`imm_hi`; equal for `vshufps`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_shufps256(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    imm_lo: &u8,
    imm_hi: &u8,
) -> Option<InterpResult> {
    let (alo, ahi) = (cpu.xmm[*a as usize], cpu.ymm_hi[*a as usize]);
    let (blo, bhi) = (cpu.xmm[*b as usize], cpu.ymm_hi[*b as usize]);
    cpu.xmm[*dst as usize] = shufps128(alo, blo, *imm_lo);
    cpu.ymm_hi[*dst as usize] = shufps128(ahi, bhi, *imm_hi);
    None
}

/// 256-bit `vshuf{ps,pd}` with a 32-byte memory src2.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_shufps256_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    a: &u8,
    addr: &Val,
    imm_lo: &u8,
    imm_hi: &u8,
) -> Option<InterpResult> {
    let base = read_val(*addr, &*temps);
    let (alo, ahi) = (cpu.xmm[*a as usize], cpu.ymm_hi[*a as usize]);
    // Fault atomicity (§16) — see `exec_v_logic256_m`.
    let rlo = match vload(cpu, mem, cur_addr, base, 16) {
        Ok(blo) => shufps128(alo, blo, *imm_lo),
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, base, 32),
    };
    let hi = base.wrapping_add(16);
    let rhi = match vload(cpu, mem, cur_addr, hi, 16) {
        Ok(bhi) => shufps128(ahi, bhi, *imm_hi),
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, base, 32),
    };
    cpu.xmm[*dst as usize] = rlo;
    cpu.ymm_hi[*dst as usize] = rhi;
    None
}

/// 256-bit `vunpck{l,h}p{s,d}` (register src2): per-128-lane float interleave over both halves.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_unpack256(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    lane: &u8,
    high: &bool,
) -> Option<InterpResult> {
    let (alo, ahi) = (cpu.xmm[*a as usize], cpu.ymm_hi[*a as usize]);
    let (blo, bhi) = (cpu.xmm[*b as usize], cpu.ymm_hi[*b as usize]);
    cpu.xmm[*dst as usize] = unpack_low(alo, blo, *lane, *high);
    cpu.ymm_hi[*dst as usize] = unpack_low(ahi, bhi, *lane, *high);
    None
}

/// 256-bit `vunpck{l,h}p{s,d}` with a 32-byte memory src2.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_unpack256_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    a: &u8,
    addr: &Val,
    lane: &u8,
    high: &bool,
) -> Option<InterpResult> {
    let base = read_val(*addr, &*temps);
    let (alo, ahi) = (cpu.xmm[*a as usize], cpu.ymm_hi[*a as usize]);
    // Fault atomicity (§16) — see `exec_v_logic256_m`.
    let rlo = match vload(cpu, mem, cur_addr, base, 16) {
        Ok(blo) => unpack_low(alo, blo, *lane, *high),
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, base, 32),
    };
    let hi = base.wrapping_add(16);
    let rhi = match vload(cpu, mem, cur_addr, hi, 16) {
        Ok(bhi) => unpack_low(ahi, bhi, *lane, *high),
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, base, 32),
    };
    cpu.xmm[*dst as usize] = rlo;
    cpu.ymm_hi[*dst as usize] = rhi;
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_h_float<const DEFAULT: bool>(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    op: &HFloatOp,
    prec: &FPrec,
    bytes: &u16,
) -> Option<InterpResult> {
    hfloat_reg_specialized::<DEFAULT>(cpu, *dst, *a, *b, *op, *prec, *bytes);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_h_float_m<const DEFAULT: bool, const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    a: &u8,
    addr: &Val,
    op: &HFloatOp,
    prec: &FPrec,
    bytes: &u16,
) -> Option<InterpResult> {
    let av = read_val(*addr, &*temps);
    // Load the `bytes`-wide (16/32) second source lane by 128-bit lane; a fault in either
    // lane traps on the faulting sub-address.
    let mut b = [0u128; 4];
    let lanes = *bytes as usize / 16;
    for (i, slot) in b.iter_mut().take(lanes).enumerate() {
        let la = av + (i as u64) * 16;
        match vload(cpu, mem, cur_addr, la, 16) {
            Ok(v) => *slot = v,
            Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, av, *bytes),
        }
    }
    hfloat_mem_specialized::<DEFAULT>(cpu, *dst, *a, b, *op, *prec, *bytes);
    None
}

pub(crate) fn exec_v_h_int(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    op: &HIntOp,
    bytes: &u16,
) -> Option<InterpResult> {
    hint_reg(cpu, *dst, *a, *b, *op, *bytes);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_h_int_m<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    a: &u8,
    addr: &Val,
    op: &HIntOp,
    bytes: &u16,
) -> Option<InterpResult> {
    let av = read_val(*addr, &*temps);
    // Per-128-bit lane: op1 comes from `a`, not from a lift-emitted pre-copy into `dst`,
    // so the destination is untouched if a load faults (fault atomicity, §16).
    // Load each lane's op2 and combine (phadd/phsub pair adjacent lanes within a 128-bit
    // lane; psadbw is per-64-bit). Results land in `out` and commit together.
    let lanes = (*bytes as usize) / 16;
    let mut out = [0u128; 2];
    for (l, o) in out.iter_mut().enumerate().take(lanes) {
        let ea = av.wrapping_add((l * 16) as u64);
        let cur = if l == 0 {
            cpu.xmm[*a as usize]
        } else {
            cpu.ymm_hi[*a as usize]
        };
        match vload(cpu, mem, cur_addr, ea, 16) {
            Ok(bv) => *o = hint(cur, bv, *op),
            Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, av, *bytes),
        }
    }
    cpu.xmm[*dst as usize] = out[0];
    if lanes > 1 {
        cpu.ymm_hi[*dst as usize] = out[1];
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_float_cmp_mask<const DEFAULT: bool>(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    prec: &FPrec,
    scalar: &bool,
    pred: &u8,
) -> Option<InterpResult> {
    let (va, vb) = (cpu.xmm[*a as usize], cpu.xmm[*b as usize]);
    // Scalar merges the upper lanes from the first source `a` (= `dst` for the
    // 2-operand SSE form; a distinct src1 for the 3-operand VEX form).
    cpu.xmm[*dst as usize] = float_cmp_mask_mode::<DEFAULT>(
        va,
        va,
        vb,
        *prec,
        *scalar,
        *pred,
        interp_mxcsr::<DEFAULT>(cpu),
    );
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_float_cmp_mask_m<const DEFAULT: bool, const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    src1: &u8,
    addr: &Val,
    prec: &FPrec,
    scalar: &bool,
    pred: &u8,
) -> Option<InterpResult> {
    let a = read_val(*addr, &*temps);
    // Scalar compares only touch lane 0 (`prec.bytes()`); packed reads the full 16.
    let size = if *scalar { prec.bytes() } else { 16 };
    match vload(cpu, mem, cur_addr, a, size) {
        Ok(bv) => {
            cpu.xmm[*dst as usize] = float_cmp_mask_mode::<DEFAULT>(
                cpu.xmm[*src1 as usize],
                cpu.xmm[*src1 as usize],
                bv,
                *prec,
                *scalar,
                *pred,
                interp_mxcsr::<DEFAULT>(cpu),
            )
        }
        Err(f) => {
            return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, a, u16::from(size))
        }
    }
    None
}

/// 256-bit `vcmp{ps,pd}` (register src2): per-lane compare over both 128-bit halves,
/// each producing an all-ones/zero mask. VEX.256 fills bits 255:128 (the ymm_hi half).
pub(crate) fn exec_v_float_cmp_mask256<const DEFAULT: bool>(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    b: &u8,
    prec: &FPrec,
    pred: &u8,
) -> Option<InterpResult> {
    let (alo, ahi) = (cpu.xmm[*a as usize], cpu.ymm_hi[*a as usize]);
    let (blo, bhi) = (cpu.xmm[*b as usize], cpu.ymm_hi[*b as usize]);
    cpu.xmm[*dst as usize] = float_cmp_mask_mode::<DEFAULT>(
        0,
        alo,
        blo,
        *prec,
        false,
        *pred,
        interp_mxcsr::<DEFAULT>(cpu),
    );
    cpu.ymm_hi[*dst as usize] = float_cmp_mask_mode::<DEFAULT>(
        0,
        ahi,
        bhi,
        *prec,
        false,
        *pred,
        interp_mxcsr::<DEFAULT>(cpu),
    );
    None
}

/// 256-bit `vcmp{ps,pd}` with a 32-byte memory second source. The two halves load
/// independently so a fault reports the exact faulting 16-byte access.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_float_cmp_mask256_m<
    const DEFAULT: bool,
    const ROUTED: bool,
    const ORDER: u8,
>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    a: &u8,
    addr: &Val,
    prec: &FPrec,
    pred: &u8,
) -> Option<InterpResult> {
    let base = read_val(*addr, &*temps);
    let (alo, ahi) = (cpu.xmm[*a as usize], cpu.ymm_hi[*a as usize]);
    // Fault atomicity (§16) — see `exec_v_logic256_m`.
    let rlo = match vload(cpu, mem, cur_addr, base, 16) {
        Ok(blo) => float_cmp_mask_mode::<DEFAULT>(
            0,
            alo,
            blo,
            *prec,
            false,
            *pred,
            interp_mxcsr::<DEFAULT>(cpu),
        ),
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, base, 32),
    };
    let hi = base.wrapping_add(16);
    let rhi = match vload(cpu, mem, cur_addr, hi, 16) {
        Ok(bhi) => float_cmp_mask_mode::<DEFAULT>(
            0,
            ahi,
            bhi,
            *prec,
            false,
            *pred,
            interp_mxcsr::<DEFAULT>(cpu),
        ),
        Err(f) => return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, base, 32),
    };
    cpu.xmm[*dst as usize] = rlo;
    cpu.ymm_hi[*dst as usize] = rhi;
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_float_cmp<const DEFAULT: bool>(
    cpu: &mut CpuState,
    temps: &mut [u64],
    a: &Val,
    b: &Val,
    prec: &FPrec,
) -> Option<InterpResult> {
    let (zf, pf, cf) = float_compare_mode::<DEFAULT>(
        read_val(*a, &*temps),
        read_val(*b, &*temps),
        *prec,
        interp_mxcsr::<DEFAULT>(cpu),
    );
    cpu.flags.zf = zf;
    cpu.flags.set_pf(pf);
    cpu.flags.cf = cf;
    cpu.flags.of = false;
    cpu.flags.sf = false;
    cpu.flags.set_af(false);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_cvt_from_int<const DEFAULT: bool>(
    cpu: &mut CpuState,
    temps: &mut [u64],
    dst: &u8,
    src: &Val,
    int_size: &u8,
    prec: &FPrec,
    signed: &bool,
) -> Option<InterpResult> {
    let raw = read_val(*src, &*temps);
    let bits = if interp_mxcsr::<DEFAULT>(cpu) & softfloat::MODE_MASK != 0 {
        let raw = if *signed {
            sign_extend(raw, *int_size)
        } else {
            raw & mask(*int_size)
        };
        softfloat::from_int(
            raw,
            *signed,
            *prec == FPrec::F64,
            interp_mxcsr::<DEFAULT>(cpu),
        ) as u128
    } else if *signed {
        let v = sign_extend(raw, *int_size) as i64;
        match prec {
            FPrec::F32 => (v as f32).to_bits() as u128,
            FPrec::F64 => (v as f64).to_bits() as u128,
        }
    } else {
        // Unsigned: keep only the low `int_size` bytes, cast without sign.
        let v = raw & mask(*int_size);
        match prec {
            FPrec::F32 => (v as f32).to_bits() as u128,
            FPrec::F64 => (v as f64).to_bits() as u128,
        }
    };
    let m = lane_mask(prec.bytes());
    cpu.xmm[*dst as usize] = (cpu.xmm[*dst as usize] & !m) | (bits & m);
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_cvt_to_int<const DEFAULT: bool>(
    cpu: &CpuState,
    temps: &mut [u64],
    dst: &Temp,
    src: &Val,
    int_size: &u8,
    prec: &FPrec,
    trunc: &bool,
    signed: &bool,
) -> Option<InterpResult> {
    let raw = read_val(*src, &*temps);
    let f = match prec {
        FPrec::F32 => widen_f32(f32::from_bits(raw as u32)),
        FPrec::F64 => f64::from_bits(raw),
    };
    let f = if interp_mxcsr::<DEFAULT>(cpu) & softfloat::MODE_MASK != 0 {
        let raw = softfloat::round(
            raw,
            *prec == FPrec::F64,
            if *trunc {
                3
            } else {
                (interp_mxcsr::<DEFAULT>(cpu) >> 13) & 3
            },
            interp_mxcsr::<DEFAULT>(cpu),
        );
        if *prec == FPrec::F64 {
            f64::from_bits(raw)
        } else {
            f32::from_bits(raw as u32) as f64
        }
    } else if *trunc {
        f
    } else {
        round_ties_even(f)
    };
    temps[*dst as usize] = float_to_int(f, *int_size, *signed, *trunc);
    None
}

/// SDM Vol 2A §3.3, CVTSS2SI/CVTSD2SI/CVTPS2DQ/CVTPD2DQ (and CVTT forms):
/// a masked invalid conversion returns the signed integer indefinite. Vol 2C
/// §5.2, VCVTSS2USI/VCVTSD2USI (and VCVTT forms): unsigned returns all ones.
/// Saturation already gives the indefinite for signed negative overflow and unsigned
/// positive overflow. Repair only the opposite bound and NaNs. `f` is rounded unless
/// `trunc`; the cast itself truncates, so unsigned inputs in (-1, 0) remain valid.
#[inline]
fn float_to_int(f: f64, int_size: u8, signed: bool, trunc: bool) -> u64 {
    if signed {
        let hi = if int_size == 8 {
            9223372036854775808.0
        } else {
            2147483648.0
        };
        if f < hi {
            if int_size == 8 {
                f as i64 as u64
            } else {
                f as i32 as u32 as u64
            }
        } else if int_size == 8 {
            1 << 63
        } else {
            1 << 31
        }
    } else {
        let valid = if trunc { f > -1.0 } else { f >= 0.0 };
        if valid {
            if int_size == 8 {
                f as u64
            } else {
                f as u32 as u64
            }
        } else if int_size == 8 {
            u64::MAX
        } else {
            u32::MAX as u64
        }
    }
}

#[allow(clippy::too_many_arguments)]
/// `cvtss2sd`/`cvtps2pd`: an f32→f64 widening that carries a NaN the way hardware does
/// rather than the way a Rust `as` cast happens to. Ordinary values are
/// exact in either direction, so only the NaN case needs the detour.
fn widen_f32(v: f32) -> f64 {
    if v.is_nan() {
        crate::interp::f32_nan_to_f64(v)
    } else {
        v as f64
    }
}

/// `cvtsd2ss`/`cvtpd2ps`: the narrowing counterpart of [`widen_f32`].
fn narrow_f64(v: f64) -> f32 {
    if v.is_nan() {
        crate::interp::f64_nan_to_f32(v)
    } else {
        v as f32
    }
}

pub(crate) fn exec_v_cvt_float<const DEFAULT: bool>(
    cpu: &mut CpuState,
    temps: &mut [u64],
    dst: &u8,
    src: &Val,
    from: &FPrec,
    to: &FPrec,
) -> Option<InterpResult> {
    let raw = read_val(*src, &*temps);
    let val = match from {
        FPrec::F32 => widen_f32(f32::from_bits(raw as u32)),
        FPrec::F64 => f64::from_bits(raw),
    };
    let bits = if interp_mxcsr::<DEFAULT>(cpu) & softfloat::MODE_MASK != 0 {
        softfloat::convert(
            raw,
            *from == FPrec::F64,
            *to == FPrec::F64,
            interp_mxcsr::<DEFAULT>(cpu),
        ) as u128
    } else {
        match to {
            FPrec::F32 => narrow_f64(val).to_bits() as u128,
            FPrec::F64 => val.to_bits() as u128,
        }
    };
    let m = lane_mask(to.bytes());
    cpu.xmm[*dst as usize] = (cpu.xmm[*dst as usize] & !m) | (bits & m);
    None
}

/// Packed float↔int convert `cvt*p*`, using the scalar range/indefinite rule per lane.
/// Non-truncating forms use MXCSR.RC; `cvtt*` always truncates (SDM Vol 2A §3.3 CVTPS2DQ/CVTTPS2DQ).
/// The narrowing forms write the low lanes and zero the upper 64 bits, matching the JIT.
/// One 128-bit `cvt*p*` lane group: convert the packed lanes of `s` per
/// `kind`. Shared by the 128-bit `VPackedCvt` and the lane-preserving 256-bit `VPackedCvt256`
/// (applied to each half). The width-changing pd forms remain 128-bit-only callers.
pub(super) fn packed_cvt128_mode_specialized<const DEFAULT: bool>(
    s: u128,
    kind: &PackedCvtKind,
    mode: u32,
) -> u128 {
    let mode = if DEFAULT { 0 } else { mode };
    if mode & softfloat::MODE_MASK != 0 {
        return packed_cvt_soft(s, kind, mode);
    }
    let i32_lane = |i: u32| (s >> (32 * i)) as u32 as i32;
    let f32_lane = |i: u32| f32::from_bits((s >> (32 * i)) as u32);
    let f64_lane = |i: u32| f64::from_bits((s >> (64 * i)) as u64);
    let to_i = |f: f64, trunc: bool| -> u128 {
        let r = if trunc { f } else { round_ties_even(f) };
        float_to_int(r, 4, true, trunc) as u128
    };
    let mut o = 0u128;
    match kind {
        PackedCvtKind::Dq2Ps => {
            for i in 0..4 {
                o |= ((i32_lane(i) as f32).to_bits() as u128) << (32 * i);
            }
        }
        PackedCvtKind::Ps2Dq => {
            for i in 0..4 {
                o |= to_i(f32_lane(i) as f64, false) << (32 * i);
            }
        }
        PackedCvtKind::Tps2Dq => {
            for i in 0..4 {
                o |= to_i(f32_lane(i) as f64, true) << (32 * i);
            }
        }
        PackedCvtKind::Dq2Pd => {
            for i in 0..2 {
                o |= ((i32_lane(i) as f64).to_bits() as u128) << (64 * i);
            }
        }
        PackedCvtKind::Ps2Pd => {
            for i in 0..2 {
                o |= (widen_f32(f32_lane(i)).to_bits() as u128) << (64 * i);
            }
        }
        PackedCvtKind::Pd2Ps => {
            for i in 0..2 {
                o |= (narrow_f64(f64_lane(i)).to_bits() as u128) << (32 * i);
            }
        }
        PackedCvtKind::Pd2Dq => {
            for i in 0..2 {
                o |= to_i(f64_lane(i), false) << (32 * i);
            }
        }
        PackedCvtKind::Tpd2Dq => {
            for i in 0..2 {
                o |= to_i(f64_lane(i), true) << (32 * i);
            }
        }
    }
    o
}

pub(crate) fn exec_v_packed_cvt<const DEFAULT: bool>(
    cpu: &mut CpuState,
    dst: &u8,
    src: &u8,
    kind: &PackedCvtKind,
) -> Option<InterpResult> {
    cpu.xmm[*dst as usize] = packed_cvt128_mode_specialized::<DEFAULT>(
        cpu.xmm[*src as usize],
        kind,
        interp_mxcsr::<DEFAULT>(cpu),
    );
    None
}

/// VEX.256 width-changing packed convert. Widening (`dq2pd`/`ps2pd`): read the
/// four lanes of the 128-bit `src` low half → four f64 across the 256-bit `dst`. Narrowing
/// (`pd2ps`/`pd2dq`/`tpd2dq`): read four f64 from the 256-bit `src` → four f32/i32 in the
/// 128-bit `dst`, clearing dst[255:128]. Bit-identical math to [`exec_v_packed_cvt`].
pub(crate) fn exec_v_packed_cvt_wide256<const DEFAULT: bool>(
    cpu: &mut CpuState,
    dst: &u8,
    src: &u8,
    kind: &PackedCvtKind,
) -> Option<InterpResult> {
    let slo = cpu.xmm[*src as usize];
    let shi = cpu.ymm_hi[*src as usize];
    match kind {
        PackedCvtKind::Dq2Pd | PackedCvtKind::Ps2Pd => {
            cpu.xmm[*dst as usize] =
                packed_cvt128_mode_specialized::<DEFAULT>(slo, kind, interp_mxcsr::<DEFAULT>(cpu));
            cpu.ymm_hi[*dst as usize] = packed_cvt128_mode_specialized::<DEFAULT>(
                slo >> 64,
                kind,
                interp_mxcsr::<DEFAULT>(cpu),
            );
        }
        PackedCvtKind::Pd2Ps | PackedCvtKind::Pd2Dq | PackedCvtKind::Tpd2Dq => {
            let lo =
                packed_cvt128_mode_specialized::<DEFAULT>(slo, kind, interp_mxcsr::<DEFAULT>(cpu));
            let hi =
                packed_cvt128_mode_specialized::<DEFAULT>(shi, kind, interp_mxcsr::<DEFAULT>(cpu));
            cpu.xmm[*dst as usize] = lo | (hi << 64);
            cpu.ymm_hi[*dst as usize] = 0;
        }
        _ => unreachable!("VPackedCvtWide256 requires width-changing kinds"),
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_float_unary<const DEFAULT: bool>(
    cpu: &mut CpuState,
    dst: &u8,
    a: &u8,
    src: &u8,
    op: &FloatUnOp,
    prec: &FPrec,
    scalar: &bool,
) -> Option<InterpResult> {
    cpu.xmm[*dst as usize] = float_unary_mode::<DEFAULT>(
        cpu.xmm[*a as usize],
        cpu.xmm[*src as usize],
        *op,
        *prec,
        *scalar,
        interp_mxcsr::<DEFAULT>(cpu),
    );
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_v_float_unary_m<const DEFAULT: bool, const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    dst: &u8,
    a: &u8,
    addr: &Val,
    op: &FloatUnOp,
    prec: &FPrec,
    scalar: &bool,
) -> Option<InterpResult> {
    // Read the merge base before dst is written so `a` aliasing dst is safe (VEX form).
    let base = cpu.xmm[*a as usize];
    let av = read_val(*addr, &*temps);
    // Scalar loads only the low element (prec bytes), packed loads the whole 16 bytes.
    let size = if *scalar { prec.bytes() } else { 16 };
    let src = match vload(cpu, mem, cur_addr, av, size) {
        Ok(v) => v,
        Err(f) => {
            return vec_trap_out_optional(cpu, cur_addr, f, AccessKind::Read, av, u16::from(size))
        }
    };
    // `float_unary` applies the op to lane 0 (scalar, keeping `base`'s upper) or to every
    // lane (packed, `base` unused). The loaded scalar sits in the low element of `src`.
    cpu.xmm[*dst as usize] =
        float_unary_mode::<DEFAULT>(base, src, *op, *prec, *scalar, interp_mxcsr::<DEFAULT>(cpu));
    None
}

fn packed_cvt_soft(s: u128, kind: &PackedCvtKind, mode: u32) -> u128 {
    use PackedCvtKind::*;
    let from_double = matches!(kind, Pd2Ps | Pd2Dq | Tpd2Dq);
    let to_double = matches!(kind, Dq2Pd | Ps2Pd);
    let input_bits = if from_double { 64 } else { 32 };
    let output_bits = if to_double { 64 } else { 32 };
    let n = if from_double || to_double { 2 } else { 4 };
    let mut out = 0;
    for i in 0..n {
        let raw = (s >> (input_bits * i)) as u64;
        let raw = if from_double { raw } else { raw as u32 as u64 };
        let bits = match kind {
            Dq2Ps | Dq2Pd => softfloat::from_int(raw as i32 as i64 as u64, true, to_double, mode),
            Ps2Pd | Pd2Ps => softfloat::convert(raw, from_double, to_double, mode),
            _ => {
                let rc = if matches!(kind, Tps2Dq | Tpd2Dq) {
                    3
                } else {
                    (mode >> 13) & 3
                };
                let rounded = softfloat::round(raw, from_double, rc, mode);
                let f = if from_double {
                    f64::from_bits(rounded)
                } else {
                    f32::from_bits(rounded as u32) as f64
                };
                float_to_int(f, 4, true, false)
            }
        };
        out |= (bits as u128) << (output_bits * i);
    }
    out
}
