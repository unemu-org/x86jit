use super::*;

impl Translator<'_, '_> {
    pub(crate) fn vector_chunk_offset(&self, reg: u8, chunk: u8) -> i32 {
        let base = match chunk / 2 {
            0 => self.offsets.xmm(reg as usize),
            1 => self.offsets.ymm_hi(reg as usize),
            n => self.offsets.zmm_hi(reg as usize, n as usize - 2),
        };
        base + i32::from(chunk % 2) * 8
    }

    fn load_vector_operand(&mut self, addr: Val, bytes: u16) -> Vec<Value> {
        let base = self.val(addr);
        let host = self.checked_addr(base, bytes as u8, 0);
        (0..usize::from(bytes) / 16)
            .map(|i| self.gload(types::I128, host, (i * 16) as i32))
            .collect()
    }

    pub(crate) fn emit_v_load(&mut self, dst: &u8, addr: &Val, size: &u8) -> bool {
        let a = self.val(*addr);
        let host = self.checked_addr(a, *size, 0);
        let v = match size {
            16 => self.gload(types::I128, host, 0),
            8 => {
                let x = self.gload(types::I64, host, 0);
                self.builder.ins().uextend(types::I128, x)
            }
            _ => {
                let x = self.gload(types::I32, host, 0);
                self.builder.ins().uextend(types::I128, x)
            }
        };
        self.store_xmm(*dst, v);
        false
    }

    pub(crate) fn emit_v_store(&mut self, addr: &Val, src: &u8, size: &u8) -> bool {
        let a = self.val(*addr);
        let host = self.checked_addr(a, *size, 1);
        let v = self.load_xmm(*src);
        match size {
            16 => {
                self.gstore(v, host, 0);
            }
            8 => {
                let x = self.builder.ins().ireduce(types::I64, v);
                self.gstore(x, host, 0);
            }
            _ => {
                let x = self.builder.ins().ireduce(types::I32, v);
                self.gstore(x, host, 0);
            }
        }
        self.note_store(a, *size);
        false
    }

    pub(crate) fn emit_v_mov(&mut self, dst: &u8, src: &u8) -> bool {
        let v = self.load_xmm(*src);
        self.store_xmm(*dst, v);
        false
    }

    /// ymm register copy: both 128-bit lanes.
    pub(crate) fn emit_v_mov256(&mut self, dst: &u8, src: &u8) -> bool {
        let lo = self.load_xmm(*src);
        let hi = self.load_ymm_hi(*src);
        self.store_xmm(*dst, lo);
        self.store_ymm_hi(*dst, hi);
        false
    }

    pub(crate) fn emit_v_load_wide(&mut self, dst: &u8, addr: &Val, bytes: &u16) -> bool {
        let a = self.val(*addr);
        let host = self.checked_addr(a, *bytes as u8, 0);
        let n = *bytes as usize / 16;
        // §16: a protected high lane must fault before any destination commits.
        let lanes: Vec<_> = (0..n)
            .map(|i| self.gload(types::I128, host, (i * 16) as i32))
            .collect();
        for (i, v) in lanes.into_iter().enumerate() {
            self.store_lane(*dst, i, v);
        }
        self.store_lanes_zeroed_above(*dst, n);
        false
    }

    pub(crate) fn emit_v_store_wide(&mut self, addr: &Val, src: &u8, bytes: &u16) -> bool {
        let a = self.val(*addr);
        let host = self.checked_addr(a, *bytes as u8, 1);
        for i in 0..*bytes as usize / 16 {
            let v = self.load_lane(*src, i);
            self.gstore(v, host, (i * 16) as i32);
        }
        self.note_store(a, *bytes as u8);
        false
    }

    pub(crate) fn emit_v_mov_wide(&mut self, dst: &u8, src: &u8, bytes: &u16) -> bool {
        let n = *bytes as usize / 16;
        for i in 0..n {
            let v = self.load_lane(*src, i);
            self.store_lane(*dst, i, v);
        }
        self.store_lanes_zeroed_above(*dst, n);
        false
    }

    pub(crate) fn emit_v_mask_mov(
        &mut self,
        dst: &u8,
        src: &u8,
        k: &u8,
        elem: &u8,
        zeroing: &bool,
        bytes: &u16,
    ) -> bool {
        // Delegate the per-element blend to the shared write_masked: masked ops aren't
        // hot, and this guarantees jit == interp. The helper writes the vector reg in
        // CpuState directly (vector state is memory-backed, so later load_xmm sees it);
        // GPRs untouched, so no flush/reload.
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let s = self.iconst(*src as u64);
        let kk = self.iconst(*k as u64);
        let el = self.iconst(*elem as u64);
        let z = self.iconst(*zeroing as u64);
        let by = self.iconst(*bytes as u64);
        self.call_helper(self.helpers.vmaskmov, &[cpu, d, s, kk, el, z, by]);
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_mask_load_mem(
        &mut self,
        dst: &u8,
        addr: &Val,
        k: &u8,
        elem: &u8,
        zeroing: &bool,
        bytes: &u16,
        broadcast: &Option<u8>,
    ) -> bool {
        // Masked memory move via the shared, fault-capable helper: element-wise so
        // masked-off lanes never fault, guaranteeing jit == interp. The helper writes
        // the dst vector in CpuState (memory-backed); on an active-lane fault it sets
        // RIP + fault fields and returns RET_UNMAPPED.
        let cpu = self.cpu;
        let mem = self.mem;
        let base = self.val(*addr);
        self.defer_mmio(base, broadcast.unwrap_or(*bytes as u8));
        let reg = self.iconst(*dst as u64);
        let kk = self.iconst(*k as u64);
        let el = self.iconst(*elem as u64);
        let z = self.iconst(*zeroing as u64);
        let by = self.iconst(*bytes as u64);
        let is_store = self.iconst(0);
        let broadcast_elem = self.iconst(u64::from(broadcast.unwrap_or(0)));
        let cur = self.iconst(self.cur_addr);
        self.flush_gprs(); // helper's fault path reads the committed CpuState
        let inst = self.call_memory_helper(
            self.helpers.vmaskmov_mem,
            &[
                cpu,
                mem,
                reg,
                base,
                kk,
                el,
                z,
                by,
                is_store,
                cur,
                broadcast_elem,
            ],
            Some(GuestAccessKind::Read),
        );
        self.trap_if_unmapped(inst);
        false
    }

    pub(crate) fn emit_v_mask_store_mem(
        &mut self,
        src: &u8,
        addr: &Val,
        k: &u8,
        elem: &u8,
        bytes: &u16,
    ) -> bool {
        let cpu = self.cpu;
        let mem = self.mem;
        let base = self.val(*addr);
        self.defer_mmio(base, *bytes as u8);
        let reg = self.iconst(*src as u64);
        let kk = self.iconst(*k as u64);
        let el = self.iconst(*elem as u64);
        let z = self.iconst(0);
        let by = self.iconst(*bytes as u64);
        let is_store = self.iconst(1);
        let broadcast_elem = self.iconst(0);
        let cur = self.iconst(self.cur_addr);
        self.flush_gprs();
        let inst = self.call_memory_helper(
            self.helpers.vmaskmov_mem,
            &[
                cpu,
                mem,
                reg,
                base,
                kk,
                el,
                z,
                by,
                is_store,
                cur,
                broadcast_elem,
            ],
            Some(GuestAccessKind::Write),
        );
        self.trap_if_unmapped(inst);
        false
    }

    pub(crate) fn emit_v_vecmask_load_mem(
        &mut self,
        dst: &u8,
        addr: &Val,
        mask: &u8,
        elem: &u8,
        bytes: &u16,
    ) -> bool {
        self.emit_v_vecmask_mem(*dst, addr, *mask, *elem, *bytes, 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_gather(
        &mut self,
        dst: u8,
        mask: u8,
        index: u8,
        base: &Val,
        segment: &Val,
        elem: u8,
        index_elem: u8,
        bytes: u16,
        scale: u8,
        addr32: bool,
    ) -> bool {
        // VSIB elements can reach any address independently of the scalar base.
        // RawStrMem checks each full element address, but cannot route Trap regions.
        if self.mmio.is_some() {
            let rip = self.iconst(self.cur_addr);
            self.store_cpu(self.offsets.rip, rip);
            self.ret(RET_MMIO_DEFER);
            return true;
        }
        let base = self.val(*base);
        let segment = self.val(*segment);
        let dst = self.iconst(u64::from(dst));
        let mask = self.iconst(u64::from(mask));
        let index = self.iconst(u64::from(index));
        let elem = self.iconst(u64::from(elem));
        let index_elem = self.iconst(u64::from(index_elem));
        let bytes = self.iconst(u64::from(bytes));
        let scale = self.iconst(u64::from(scale));
        let addr32 = self.iconst(u64::from(addr32));
        let cur = self.iconst(self.cur_addr);
        self.flush_gprs();
        let inst = self.call_memory_helper(
            self.helpers.gather,
            &[
                self.cpu, self.mem, dst, mask, index, base, segment, elem, index_elem, bytes,
                scale, addr32, cur,
            ],
            Some(GuestAccessKind::Read),
        );
        self.trap_if_unmapped(inst);
        false
    }

    pub(crate) fn emit_v_vecmask_store_mem(
        &mut self,
        src: &u8,
        addr: &Val,
        mask: &u8,
        elem: &u8,
        bytes: &u16,
    ) -> bool {
        self.emit_v_vecmask_mem(*src, addr, *mask, *elem, *bytes, 1)
    }

    /// AVX1 `vmaskmovps/pd`: element-wise masked memory move under a *vector* mask
    /// register (its element sign bits). Shares the fault-capable helper with the
    /// interpreter so masked-off lanes never fault and jit == interp.
    fn emit_v_vecmask_mem(
        &mut self,
        reg: u8,
        addr: &Val,
        mask: u8,
        elem: u8,
        bytes: u16,
        is_store_flag: i64,
    ) -> bool {
        let cpu = self.cpu;
        let mem = self.mem;
        let base = self.val(*addr);
        self.defer_mmio(base, bytes as u8);
        let reg = self.iconst(reg as u64);
        let m = self.iconst(mask as u64);
        let el = self.iconst(elem as u64);
        let by = self.iconst(bytes as u64);
        let is_store = self.iconst(is_store_flag as u64);
        let cur = self.iconst(self.cur_addr);
        self.flush_gprs(); // helper's fault path reads the committed CpuState
        let inst = self.call_memory_helper(
            self.helpers.vec_maskmov_mem,
            &[cpu, mem, reg, base, m, el, by, is_store, cur],
            Some(if is_store_flag != 0 {
                GuestAccessKind::Write
            } else {
                GuestAccessKind::Read
            }),
        );
        self.trap_if_unmapped(inst);
        false
    }

    pub(crate) fn emit_v_insert_lane_wide(
        &mut self,
        dst: &u8,
        src: &u8,
        ins: &u8,
        idx: &u8,
        num_lanes: &u8,
        bytes: &u16,
    ) -> bool {
        let n = *bytes as usize / 16;
        // Pre-read the inserted lanes: `dst` may alias `src` or `ins`.
        let insv: Vec<Value> = (0..*num_lanes as usize)
            .map(|j| self.load_lane(*ins, j))
            .collect();
        for i in 0..n {
            let v = self.load_lane(*src, i);
            self.store_lane(*dst, i, v);
        }
        let base = *idx as usize * *num_lanes as usize;
        for (j, v) in insv.into_iter().enumerate() {
            self.store_lane(*dst, base + j, v);
        }
        self.store_lanes_zeroed_above(*dst, n);
        false
    }

    pub(crate) fn emit_v_extract_lane_wide(
        &mut self,
        dst: &u8,
        src: &u8,
        idx: &u8,
        num_lanes: &u8,
    ) -> bool {
        let n = *num_lanes as usize;
        let base = *idx as usize * n;
        // Pre-read: `dst` may alias `src`.
        let ext: Vec<Value> = (0..n).map(|j| self.load_lane(*src, base + j)).collect();
        for (j, v) in ext.into_iter().enumerate() {
            self.store_lane(*dst, j, v);
        }
        self.store_lanes_zeroed_above(*dst, n);
        false
    }

    pub(crate) fn emit_v_extract_lane_wide_m(
        &mut self,
        src: &u8,
        addr: &Val,
        idx: &u8,
        num_lanes: &u8,
    ) -> bool {
        let n = *num_lanes as usize;
        let base = *idx as usize * n;
        let a = self.val(*addr);
        let host = self.checked_addr(a, (n * 16) as u8, 1);
        for j in 0..n {
            let v = self.load_lane(*src, base + j);
            self.gstore(v, host, (j * 16) as i32);
        }
        self.note_store(a, (n * 16) as u8);
        false
    }

    pub(crate) fn emit_v_pcmp_str(&mut self, a: &u8, b: &u8, imm: &u8, explicit: &bool) -> bool {
        // Index + flags from the shared pcmpstr_run (out-slot, like BMI): the
        // helper is read-only on cpu, and the JIT stores ECX + flags itself so its
        // cached GPR/flag state stays coherent.
        let cpu = self.cpu;
        let av = self.iconst(*a as u64);
        let bv = self.iconst(*b as u64);
        let im = self.iconst(*imm as u64);
        let ex = self.iconst(*explicit as u64);
        let (ss, _) = self.call_with_out_slot(self.helpers.pcmpstr, &[cpu, av, bv, im, ex]);
        let ecx = self.builder.ins().stack_load(types::I64, types::I64, ss, 0);
        let flags = self.builder.ins().stack_load(types::I64, types::I64, ss, 8);
        self.write_gpr(1, ecx, 4); // ECX (zero-extends RCX)
        for (bit, off) in [
            (0i64, self.offsets.cf),
            (1, self.offsets.zf),
            (2, self.offsets.sf),
            (3, self.offsets.of),
        ] {
            let shifted = self.builder.ins().ushr_imm_s(flags, bit);
            let one = self.builder.ins().band_imm_s(shifted, 1);
            let fb = self.builder.ins().icmp_imm_s(IntCC::NotEqual, one, 0);
            self.store_flag(off, fb);
        }
        let z8 = self.builder.ins().iconst(types::I8, 0);
        let pf0 = self.pf_src_const(false);
        self.store_flag(self.offsets.af_src, z8);
        self.store_flag(self.offsets.pf_src, pf0);
        false
    }

    pub(crate) fn emit_v_pcmp_str_m(
        &mut self,
        a: &u8,
        addr: &Val,
        imm: &u8,
        explicit: &bool,
    ) -> bool {
        // Memory source 2: load the 128-bit operand (faults trap here), then run
        // the shared pcmpstr with the loaded value. Same out-slot ECX+flags path
        // as VPcmpStr — the helper is read-only on cpu.
        let base = self.val(*addr);
        let host = self.checked_addr(base, 16, 0);
        let lo = self.gload(types::I64, host, 0);
        let hi = self.gload(types::I64, host, 8);
        let cpu = self.cpu;
        let av = self.iconst(*a as u64);
        let im = self.iconst(*imm as u64);
        let ex = self.iconst(*explicit as u64);
        let (ss, _) = self.call_with_out_slot(self.helpers.pcmpstr_mem, &[cpu, av, lo, hi, im, ex]);
        let ecx = self.builder.ins().stack_load(types::I64, types::I64, ss, 0);
        let flags = self.builder.ins().stack_load(types::I64, types::I64, ss, 8);
        self.write_gpr(1, ecx, 4); // ECX (zero-extends RCX)
        for (bit, off) in [
            (0i64, self.offsets.cf),
            (1, self.offsets.zf),
            (2, self.offsets.sf),
            (3, self.offsets.of),
        ] {
            let shifted = self.builder.ins().ushr_imm_s(flags, bit);
            let one = self.builder.ins().band_imm_s(shifted, 1);
            let fb = self.builder.ins().icmp_imm_s(IntCC::NotEqual, one, 0);
            self.store_flag(off, fb);
        }
        let z8 = self.builder.ins().iconst(types::I8, 0);
        let pf0 = self.pf_src_const(false);
        self.store_flag(self.offsets.af_src, z8);
        self.store_flag(self.offsets.pf_src, pf0);
        false
    }

    pub(crate) fn emit_v_pcmp_str_mask(
        &mut self,
        a: &u8,
        b: &u8,
        imm: &u8,
        explicit: &bool,
    ) -> bool {
        // Mask + flags from the shared pcmpstrm_run (helper writes XMM0 + flags via cpu;
        // the JIT stores the flags itself to keep its cached flag state coherent). XMM0 is
        // written directly by the helper so no cached-vector coherence issue.
        let cpu = self.cpu;
        let av = self.iconst(*a as u64);
        let bv = self.iconst(*b as u64);
        let im = self.iconst(*imm as u64);
        let ex = self.iconst(*explicit as u64);
        let (ss, _) = self.call_with_out_slot(self.helpers.pcmpstrm, &[cpu, av, bv, im, ex]);
        self.store_pcmpstrm_flags(ss);
        false
    }

    pub(crate) fn emit_v_pcmp_str_mask_m(
        &mut self,
        a: &u8,
        addr: &Val,
        imm: &u8,
        explicit: &bool,
    ) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, 16, 0);
        let lo = self.gload(types::I64, host, 0);
        let hi = self.gload(types::I64, host, 8);
        let cpu = self.cpu;
        let av = self.iconst(*a as u64);
        let im = self.iconst(*imm as u64);
        let ex = self.iconst(*explicit as u64);
        let (ss, _) =
            self.call_with_out_slot(self.helpers.pcmpstrm_mem, &[cpu, av, lo, hi, im, ex]);
        self.store_pcmpstrm_flags(ss);
        false
    }

    /// Store CF/ZF/SF/OF from a `pcmpstrm` helper out-slot (`out[1]` = cf|zf<<1|sf<<2|of<<3;
    /// `out[0]` unused — the helper wrote XMM0 directly). AF/PF cleared. Shared by the
    /// register and memory arms.
    fn store_pcmpstrm_flags(&mut self, ss: ir::StackSlot) {
        let flags = self.builder.ins().stack_load(types::I64, types::I64, ss, 8);
        for (bit, off) in [
            (0i64, self.offsets.cf),
            (1, self.offsets.zf),
            (2, self.offsets.sf),
            (3, self.offsets.of),
        ] {
            let shifted = self.builder.ins().ushr_imm_s(flags, bit);
            let one = self.builder.ins().band_imm_s(shifted, 1);
            let fb = self.builder.ins().icmp_imm_s(IntCC::NotEqual, one, 0);
            self.store_flag(off, fb);
        }
        let z8 = self.builder.ins().iconst(types::I8, 0);
        let pf0 = self.pf_src_const(false);
        self.store_flag(self.offsets.af_src, z8);
        self.store_flag(self.offsets.pf_src, pf0);
    }

    /// SSE4.1 `insertps` (register form): a byte shuffle inserts the selected src dword
    /// into the dst lane, then a second shuffle against a zero vector applies the
    /// imm[3:0] zero mask. Pure i8x16 ops → lowers on x86-64 and aarch64. Legacy SSE
    /// preserves 255:128, so only the low 128 bits (`store_xmm`) change.
    pub(crate) fn emit_v_insert_ps(&mut self, dst: &u8, src: &u8, imm: &u8) -> bool {
        let src_lane = ((*imm >> 6) & 3) as usize;
        let xd = self.load_xmm(*dst);
        let xs = self.load_xmm(*src);
        let vd = self.bitcast_v(xd, types::I8X16);
        let vs = self.bitcast_v(xs, types::I8X16);
        let inserted = self.insertps_shuffle(vd, vs, src_lane, *imm);
        let r = self.bitcast_i128(inserted);
        self.store_xmm(*dst, r);
        false
    }

    /// SSE4.1 `insertps xmm, m32, imm8`: the inserted dword comes from memory (imm[7:6]
    /// ignored). Load the dword into a zero vector's lane 0, then reuse the same
    /// insert+zero shuffle with source lane 0.
    pub(crate) fn emit_v_insert_ps_m(&mut self, dst: &u8, addr: &Val, imm: &u8) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, 4, 0);
        let dword = self.gload(types::I32, host, 0);
        // Zero-extend the dword to an i128 (occupies lane 0), bitcast to i8x16.
        let d64 = self.builder.ins().uextend(types::I64, dword);
        let d128 = self.builder.ins().uextend(types::I128, d64);
        let vs = self.bitcast_v(d128, types::I8X16);
        let xd = self.load_xmm(*dst);
        let vd = self.bitcast_v(xd, types::I8X16);
        let inserted = self.insertps_shuffle(vd, vs, 0, *imm);
        let r = self.bitcast_i128(inserted);
        self.store_xmm(*dst, r);
        false
    }

    /// AVX `vinsertps` (register form): the VEX 3-operand form of `insertps`. The merge
    /// base is `a` (op1), distinct from `dst`; the inserted dword comes from `src` (op2).
    /// Both are loaded before `dst` is stored, so either aliasing `dst` is safe. The lifter
    /// appends a `VZeroUpper` for the VEX.128 upper-lane clear.
    pub(crate) fn emit_v_insert_ps3(&mut self, dst: &u8, a: &u8, src: &u8, imm: &u8) -> bool {
        let src_lane = ((*imm >> 6) & 3) as usize;
        let xa = self.load_xmm(*a);
        let xs = self.load_xmm(*src);
        let vd = self.bitcast_v(xa, types::I8X16);
        let vs = self.bitcast_v(xs, types::I8X16);
        let inserted = self.insertps_shuffle(vd, vs, src_lane, *imm);
        let r = self.bitcast_i128(inserted);
        self.store_xmm(*dst, r);
        false
    }

    /// AVX `vinsertps xmm1, xmm2, m32, imm8`: the m32 3-operand form. The inserted dword
    /// comes from memory (imm[7:6] ignored); the merge base is `a` (op1). `a` is loaded
    /// before `dst` is stored, so `a` aliasing `dst` is safe.
    pub(crate) fn emit_v_insert_ps_m3(&mut self, dst: &u8, a: &u8, addr: &Val, imm: &u8) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, 4, 0);
        let dword = self.gload(types::I32, host, 0);
        let d64 = self.builder.ins().uextend(types::I64, dword);
        let d128 = self.builder.ins().uextend(types::I128, d64);
        let vs = self.bitcast_v(d128, types::I8X16);
        let xa = self.load_xmm(*a);
        let vd = self.bitcast_v(xa, types::I8X16);
        let inserted = self.insertps_shuffle(vd, vs, 0, *imm);
        let r = self.bitcast_i128(inserted);
        self.store_xmm(*dst, r);
        false
    }

    /// Shared insert-then-zero for `insertps`: `vd`/`vs` are i8x16; the dword at `src_lane`
    /// of `vs` replaces the imm[5:4] dst dword, then imm[3:0] zeroes dwords. Returns i8x16.
    fn insertps_shuffle(&mut self, vd: Value, vs: Value, src_lane: usize, imm: u8) -> Value {
        let dst_lane = ((imm >> 4) & 3) as usize;
        // Insert: dst bytes 0..16, src dword bytes 16 + src_lane*4 .. +4.
        let mut ins_mask = [0u8; 16];
        for (i, m) in ins_mask.iter_mut().enumerate() {
            *m = i as u8;
        }
        for k in 0..4 {
            ins_mask[dst_lane * 4 + k] = (16 + src_lane * 4 + k) as u8;
        }
        let inserted = self.shuffle(vd, vs, ins_mask);
        // Zero mask: for each dword i with imm[i] set, pull bytes from the zero vector
        // (indices 16..31); else keep `inserted` (0..15).
        if imm & 0x0f == 0 {
            return inserted;
        }
        let zero = self.zero_i128();
        let zv = self.bitcast_v(zero, types::I8X16);
        let mut zmask = [0u8; 16];
        for (i, m) in zmask.iter_mut().enumerate() {
            *m = i as u8;
        }
        for i in 0..4 {
            if imm & (1 << i) != 0 {
                for k in 0..4 {
                    zmask[i * 4 + k] = (16 + i * 4 + k) as u8;
                }
            }
        }
        self.shuffle(inserted, zv, zmask)
    }

    /// SSE4.1 `dpps`: horizontal FP sum, register source 2. `dst` is also source 1; only
    /// the low 128 bits change.
    pub(crate) fn emit_v_dpps(&mut self, dst: &u8, a: &u8, b: &u8, imm: &u8, bytes: &u16) -> bool {
        // The imm masks are compile-time, so unroll to per-lane scalar f32 ops in the SDM
        // tree order `(P0+P1)+(P2+P3)` — bit-identical to the `dpps` helper (interp/mod.rs),
        // so jit == interp and matches hardware. A deselected input lane contributes +0.0;
        // deselected output lanes are zeroed. The dot product runs per 128-bit lane, so
        // VEX.256 applies the imm8 to each half.
        let n = *bytes as usize / 16;
        for i in 0..n {
            let av = self.load_lane(*a, i);
            let bx = self.load_lane(*b, i);
            let r = self.dpps_native(av, bx, *imm);
            self.store_lane(*dst, i, r);
        }
        false
    }

    /// Shared native `dpps` body (see [`emit_v_dpps`]): `a`/`b` are 128-bit vectors, `imm`
    /// the SSE4.1 lane-select immediate. Returns the 128-bit result.
    fn dpps_native(&mut self, a: Value, b: Value, imm: u8) -> Value {
        let af = self.bitcast_v(a, types::F32X4);
        let bf = self.bitcast_v(b, types::F32X4);
        let prod = self.emit_fbin(af, bf, FloatBinOp::Mul);
        // Per-lane products; a lane deselected by imm[7:4] contributes +0.0 (SDM).
        let zero_f = {
            let zi = self.builder.ins().iconst(types::I32, 0);
            self.bitcast_scalar(types::F32, zi)
        };
        let mut p = [zero_f; 4];
        for (i, slot) in p.iter_mut().enumerate() {
            if imm & (0x10 << i) != 0 {
                *slot = self.builder.ins().extractlane(prod, i as u8);
            }
        }
        // SDM tree order: (P0+P1)+(P2+P3).
        let s01 = self.emit_fbin(p[0], p[1], FloatBinOp::Add);
        let s23 = self.emit_fbin(p[2], p[3], FloatBinOp::Add);
        let sum = self.emit_fbin(s01, s23, FloatBinOp::Add);
        let sum_bits = self.bitcast_scalar(types::I32, sum);
        // Broadcast the sum to output lanes selected by imm[3:0]; zero the rest.
        let zero_i = self.builder.ins().iconst(types::I32, 0);
        let mut acc = self.builder.ins().splat(types::I32X4, zero_i);
        for i in 0..4 {
            if imm & (1 << i) != 0 {
                acc = self.builder.ins().insertlane(acc, sum_bits, i as u8);
            }
        }
        self.bitcast_i128(acc)
    }

    /// SSE4.1 `dpps xmm, m128, imm8`: source 2 is loaded from `[addr]` (fault-checked
    /// here); source 1 is `a`. Same native body as
    /// the register form, per 128-bit lane.
    pub(crate) fn emit_v_dpps_m(
        &mut self,
        dst: &u8,
        a: &u8,
        addr: &Val,
        imm: &u8,
        bytes: &u16,
    ) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, *bytes as u8, 0);
        let n = *bytes as usize / 16;
        let mut results = Vec::with_capacity(n);
        for i in 0..n {
            let bv = self.gload(types::I128, host, (i * 16) as i32);
            let av = self.load_lane(*a, i);
            let r = self.dpps_native(av, bv, *imm);
            results.push(r);
        }
        for (i, result) in results.into_iter().enumerate() {
            self.store_lane(*dst, i, result);
        }
        false
    }

    /// SSE4.1 `dppd`: double-precision dot product. `dst` is also source 1; register
    /// source 2. Native, bit-identical to the `dppd` helper → jit == interp.
    pub(crate) fn emit_v_dppd(&mut self, dst: &u8, b: &u8, imm: &u8) -> bool {
        let a = self.load_xmm(*dst);
        let bx = self.load_xmm(*b);
        let r = self.dppd_native(a, bx, *imm);
        self.store_xmm(*dst, r);
        false
    }

    /// SSE4.1 `dppd xmm, m128, imm8`: source 2 loaded from memory (fault-checked).
    pub(crate) fn emit_v_dppd_m(&mut self, dst: &u8, addr: &Val, imm: &u8) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, 16, 0);
        let bv = self.gload(types::I128, host, 0);
        let a = self.load_xmm(*dst);
        let r = self.dppd_native(a, bv, *imm);
        self.store_xmm(*dst, r);
        false
    }

    /// Shared native `dppd` body (see [`emit_v_dppd`]): `a`/`b` are 128-bit vectors, `imm`
    /// the SSE4.1 lane-select immediate. `imm[5:4]` masks the two products; `imm[1:0]`
    /// broadcasts the sum. Bit-identical to the `dppd` helper (interp/mod.rs).
    fn dppd_native(&mut self, a: Value, b: Value, imm: u8) -> Value {
        let af = self.bitcast_v(a, types::F64X2);
        let bf = self.bitcast_v(b, types::F64X2);
        let prod = self.emit_fbin(af, bf, FloatBinOp::Mul);
        // Per-lane products; a lane deselected by imm[5:4] contributes +0.0 (SDM).
        let zero_f = {
            let zi = self.builder.ins().iconst(types::I64, 0);
            self.bitcast_scalar(types::F64, zi)
        };
        let mut p = [zero_f; 2];
        for (i, slot) in p.iter_mut().enumerate() {
            if imm & (0x10 << i) != 0 {
                *slot = self.builder.ins().extractlane(prod, i as u8);
            }
        }
        let sum = self.emit_fbin(p[0], p[1], FloatBinOp::Add);
        let sum_bits = self.bitcast_scalar(types::I64, sum);
        // Broadcast the sum to output qwords selected by imm[1:0]; zero the rest.
        let zero_i = self.builder.ins().iconst(types::I64, 0);
        let mut acc = self.builder.ins().splat(types::I64X2, zero_i);
        for i in 0..2 {
            if imm & (1 << i) != 0 {
                acc = self.builder.ins().insertlane(acc, sum_bits, i as u8);
            }
        }
        self.bitcast_i128(acc)
    }

    /// AVX `vdpps`/`vdppd`: the VEX 3-operand dot product with a distinct merge base `a`
    /// (op1), register src2. `prec` picks the f32/f64 native body. VEX.128 upper-zeroing
    /// is a trailing `VZeroUpper` op.
    pub(crate) fn emit_v_dp3(&mut self, dst: &u8, a: &u8, b: &u8, imm: &u8, prec: &FPrec) -> bool {
        let xa = self.load_xmm(*a);
        let xb = self.load_xmm(*b);
        let r = match prec {
            FPrec::F32 => self.dpps_native(xa, xb, *imm),
            FPrec::F64 => self.dppd_native(xa, xb, *imm),
        };
        self.store_xmm(*dst, r);
        false
    }

    /// As [`emit_v_dp3`] but src2 is loaded from `[addr]` (fault-checked).
    pub(crate) fn emit_v_dp3_m(
        &mut self,
        dst: &u8,
        a: &u8,
        addr: &Val,
        imm: &u8,
        prec: &FPrec,
    ) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, 16, 0);
        let xb = self.gload(types::I128, host, 0);
        let xa = self.load_xmm(*a);
        let r = match prec {
            FPrec::F32 => self.dpps_native(xa, xb, *imm),
            FPrec::F64 => self.dppd_native(xa, xb, *imm),
        };
        self.store_xmm(*dst, r);
        false
    }

    pub(crate) fn emit_v_align(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        shift: &u8,
        elem: &u8,
        bytes: &u16,
    ) -> bool {
        // Cross-lane byte shift via the shared helper (low-frequency, jit==interp).
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let bv = self.iconst(*b as u64);
        let sh = self.iconst(*shift as u64);
        let el = self.iconst(*elem as u64);
        let by = self.iconst(*bytes as u64);
        self.call_helper(self.helpers.valign, &[cpu, d, av, bv, sh, el, by]);
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_perm_t2(
        &mut self,
        dst: &u8,
        idx: &u8,
        tbl: &u8,
        elem: &u8,
        writemask: &Option<u8>,
        zeroing: &bool,
        bytes: &u16,
        imode: &bool,
    ) -> bool {
        // Two-table cross-lane permute via the shared helper (cold + masked,
        // jit==interp). Writes the dst vector in CpuState (memory-backed).
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let ix = self.iconst(*idx as u64);
        let tb = self.iconst(*tbl as u64);
        let el = self.iconst(*elem as u64);
        let k = self.iconst(writemask.unwrap_or(0) as u64);
        let masked = self.iconst(writemask.is_some() as u64);
        let z = self.iconst(*zeroing as u64);
        let by = self.iconst(*bytes as u64);
        let im = self.iconst(*imode as u64);
        self.call_helper(
            self.helpers.vpermt2,
            &[cpu, d, ix, tb, el, k, masked, z, by, im],
        );
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_perm_t2_m(
        &mut self,
        dst: &u8,
        idx: &u8,
        addr: &Val,
        elem: &u8,
        writemask: &Option<u8>,
        zeroing: &bool,
        bytes: &u16,
        imode: &bool,
    ) -> bool {
        // Memory-source table 1 via the fault-capable helper (flush GPRs, then
        // trap on an unmapped load). Vector state is memory-backed.
        let cpu = self.cpu;
        let mem = self.mem;
        let base = self.val(*addr);
        self.defer_mmio(base, *bytes as u8);
        let d = self.iconst(*dst as u64);
        let ix = self.iconst(*idx as u64);
        let el = self.iconst(*elem as u64);
        let k = self.iconst(writemask.unwrap_or(0) as u64);
        let masked = self.iconst(writemask.is_some() as u64);
        let z = self.iconst(*zeroing as u64);
        let by = self.memory_helper_bytes(*bytes);
        let im = self.iconst(*imode as u64);
        let cur = self.iconst(self.cur_addr);
        self.flush_gprs();
        let inst = self.call_memory_helper(
            self.helpers.vpermt2_mem,
            &[cpu, mem, d, ix, base, el, k, masked, z, by, im, cur],
            Some(GuestAccessKind::Read),
        );
        self.trap_if_unmapped(inst);
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_perm1(
        &mut self,
        dst: &u8,
        idx: &u8,
        src: &u8,
        elem: &u8,
        bytes: &u16,
        writemask: &Option<u8>,
        zeroing: &bool,
    ) -> bool {
        // Single-source cross-lane permute via the shared helper (jit == interp).
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let ix = self.iconst(*idx as u64);
        let s = self.iconst(*src as u64);
        let el = self.iconst(*elem as u64);
        let by = self.iconst(*bytes as u64);
        let k = self.iconst(writemask.unwrap_or(0) as u64);
        let masked = self.iconst(writemask.is_some() as u64);
        let z = self.iconst(*zeroing as u64);
        self.call_helper(self.helpers.vperm1, &[cpu, d, ix, s, el, by, k, masked, z]);
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_perm1_m(
        &mut self,
        dst: &u8,
        idx: &u8,
        addr: &Val,
        elem: &u8,
        bytes: &u16,
        writemask: &Option<u8>,
        zeroing: &bool,
    ) -> bool {
        // Memory-source table via the fault-capable helper (flush GPRs, trap on an
        // unmapped load). Vector state is memory-backed.
        let cpu = self.cpu;
        let mem = self.mem;
        let base = self.val(*addr);
        self.defer_mmio(base, *bytes as u8);
        let d = self.iconst(*dst as u64);
        let ix = self.iconst(*idx as u64);
        let el = self.iconst(*elem as u64);
        let k = self.iconst(writemask.unwrap_or(0) as u64);
        let masked = self.iconst(writemask.is_some() as u64);
        let z = self.iconst(*zeroing as u64);
        let by = self.memory_helper_bytes(*bytes);
        let cur = self.iconst(self.cur_addr);
        self.flush_gprs();
        let inst = self.call_memory_helper(
            self.helpers.vperm1_mem,
            &[cpu, mem, d, ix, base, el, k, masked, z, by, cur],
            Some(GuestAccessKind::Read),
        );
        self.trap_if_unmapped(inst);
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_masked_logic(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        op: &VLogicOp,
        k: &u8,
        elem: &u8,
        zeroing: &bool,
        bytes: &u16,
    ) -> bool {
        // Compute + masked writeback via the shared helper (like VMaskMov): masked
        // ops aren't hot, and delegating to write_masked guarantees jit == interp.
        let op_code = match op {
            VLogicOp::Xor => 0u64,
            VLogicOp::And => 1,
            VLogicOp::Or => 2,
            VLogicOp::Andn => 3,
        };
        let cpu = self.cpu;
        let oc = self.iconst(op_code);
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let bv = self.iconst(*b as u64);
        let kk = self.iconst(*k as u64);
        let el = self.iconst(*elem as u64);
        let z = self.iconst(*zeroing as u64);
        let by = self.iconst(*bytes as u64);
        self.call_helper(
            self.helpers.vmasked_logic,
            &[cpu, oc, d, av, bv, kk, el, z, by],
        );
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_masked_packed(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        op: &PackedBinOp,
        k: &u8,
        elem: &u8,
        zeroing: &bool,
        bytes: &u16,
    ) -> bool {
        // Compute + masked writeback via the shared helper (like VMaskedLogic):
        // masked ops aren't hot, and write_masked guarantees jit == interp.
        let op_code = match op {
            PackedBinOp::Add => 0u64,
            PackedBinOp::Sub => 1,
            PackedBinOp::MinU => 2,
            PackedBinOp::MaxU => 3,
            PackedBinOp::MinS => 4,
            PackedBinOp::MaxS => 5,
            PackedBinOp::MulLo32 => 6,
            PackedBinOp::MulLo64 => 9,
            PackedBinOp::CmpEq => 7,
            PackedBinOp::CmpGt => 8,
            PackedBinOp::MulU32 => 10,
            PackedBinOp::MulS32 => 11,
            PackedBinOp::MulLo16 => 12,
            PackedBinOp::MulHiU16 => 13,
            PackedBinOp::MulHiS16 => 14,
            PackedBinOp::AddSatS => 15,
            PackedBinOp::AddSatU => 16,
            PackedBinOp::SubSatS => 17,
            PackedBinOp::SubSatU => 18,
            PackedBinOp::AvgU => 19,
            PackedBinOp::MulHiRoundedS16 => 20,
        };
        let cpu = self.cpu;
        let oc = self.iconst(op_code);
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let bv = self.iconst(*b as u64);
        let kk = self.iconst(*k as u64);
        let el = self.iconst(*elem as u64);
        let z = self.iconst(*zeroing as u64);
        let by = self.iconst(*bytes as u64);
        self.call_helper(
            self.helpers.vmasked_packed,
            &[cpu, oc, d, av, bv, kk, el, z, by],
        );
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_masked_shift(
        &mut self,
        dst: &u8,
        a: &u8,
        imm: &u8,
        elem: &u8,
        right: &bool,
        arith: &bool,
        k: &u8,
        zeroing: &bool,
        bytes: &u16,
    ) -> bool {
        // Compute + write via the shared helper (like VMaskedPacked); shifts aren't hot,
        // and the shared exec_masked_shift guarantees jit == interp.
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let im = self.iconst(*imm as u64);
        let el = self.iconst(*elem as u64);
        let r = self.iconst(*right as u64);
        let ar = self.iconst(*arith as u64);
        let kk = self.iconst(*k as u64);
        let z = self.iconst(*zeroing as u64);
        let by = self.iconst(*bytes as u64);
        self.call_helper(
            self.helpers.vmasked_shift,
            &[cpu, d, av, im, el, r, ar, kk, z, by],
        );
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_shift_var(
        &mut self,
        dst: &u8,
        a: &u8,
        count: &u8,
        elem: &u8,
        right: &bool,
        arith: &bool,
        k: &u8,
        zeroing: &bool,
        bytes: &u16,
    ) -> bool {
        // Compute + write via the shared exec_var_shift helper (like emit_v_masked_shift):
        // per-element variable shifts aren't hot, and the shared path guarantees jit == interp.
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let cv = self.iconst(*count as u64);
        let el = self.iconst(*elem as u64);
        let r = self.iconst(*right as u64);
        let ar = self.iconst(*arith as u64);
        let kk = self.iconst(*k as u64);
        let z = self.iconst(*zeroing as u64);
        let by = self.iconst(*bytes as u64);
        self.call_helper(
            self.helpers.var_shift,
            &[cpu, d, av, cv, el, r, ar, kk, z, by],
        );
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_shift_var_m(
        &mut self,
        dst: &u8,
        a: &u8,
        addr: &Val,
        elem: &u8,
        right: &bool,
        arith: &bool,
        bytes: &u16,
    ) -> bool {
        let counts = self.load_vector_operand(*addr, *bytes);
        for (i, cv) in counts.into_iter().enumerate() {
            let (lo, hi) = self.builder.ins().isplit(cv);
            let d = self.iconst(u64::from(*dst));
            let av = self.iconst(u64::from(*a));
            let lane = self.iconst(i as u64);
            let el = self.iconst(u64::from(*elem));
            let r = self.iconst(u64::from(*right));
            let ar = self.iconst(u64::from(*arith));
            self.call_helper(
                self.helpers.var_shift_mem,
                &[self.cpu, d, av, lo, hi, lane, el, r, ar],
            );
        }
        self.store_lanes_zeroed_above(*dst, usize::from(*bytes) / 16);
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_shift_reg(
        &mut self,
        dst: &u8,
        a: &u8,
        count: &u8,
        elem: &u8,
        right: &bool,
        arith: &bool,
        k: &u8,
        zeroing: &bool,
        bytes: &u16,
    ) -> bool {
        // Native fast path: the unmasked 128-bit case (SSE `psll/psrl/psra {w,d,q} xmm,
        // xmm` — the Jaguar-reachable form) lowers to a vector shift by a scalar count →
        // NEON. EVEX-masked or 256/512-wide forms keep the helper below.
        // x86 over-shift (count ≥ lane width): logical → 0, arithmetic → sign fill; the
        // count is the full unsigned low qword of `count`. Matches `exec_shift_reg`.
        if *k == 0 && !*zeroing && *bytes == 16 {
            let xc = self.load_xmm(*count);
            let xa = self.load_xmm(*a);
            let r = self.shift_count_value(xa, xc, *elem, *right, *arith);
            self.store_xmm(*dst, r);
            return false;
        }
        // Scalar-register-count shift via the shared exec_shift_reg helper → jit == interp.
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let cv = self.iconst(*count as u64);
        let el = self.iconst(*elem as u64);
        let r = self.iconst(*right as u64);
        let ar = self.iconst(*arith as u64);
        let kk = self.iconst(*k as u64);
        let z = self.iconst(*zeroing as u64);
        let by = self.iconst(*bytes as u64);
        self.call_helper(
            self.helpers.shift_reg,
            &[cpu, d, av, cv, el, r, ar, kk, z, by],
        );
        false
    }

    pub(super) fn shift_count_value(
        &mut self,
        xa: Value,
        xc: Value,
        elem: u8,
        right: bool,
        arith: bool,
    ) -> Value {
        let vty = vec_ty(elem);
        let bits = elem as i64 * 8;
        let va = self.bitcast_v(xa, vty);
        let cvec = self.bitcast_v(xc, types::I64X2);
        let cnt = self.builder.ins().extractlane(cvec, 0); // full 64-bit count
        let widthv = self.builder.ins().iconst(types::I64, bits);
        let over = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, cnt, widthv);
        // In-range count fits I32 (bits ≤ 64); the over path selects a constant instead.
        let amt = self.builder.ins().ireduce(types::I32, cnt);
        let zero = {
            let z = self.iconst(0);
            let z128 = self.builder.ins().uextend(types::I128, z);
            self.bitcast_v(z128, vty)
        };
        let r = if !right {
            let sh = self.builder.ins().ishl(va, amt);
            self.builder.ins().select(over, zero, sh)
        } else if !arith {
            let sh = self.builder.ins().ushr(va, amt);
            self.builder.ins().select(over, zero, sh)
        } else {
            // Arithmetic: clamp the count to width-1 on over-shift (each lane → sign).
            let wm1 = self.builder.ins().iconst(types::I32, bits - 1);
            let eff = self.builder.ins().select(over, wm1, amt);
            self.builder.ins().sshr(va, eff)
        };
        self.bitcast_i128(r)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_shift_reg_m(
        &mut self,
        dst: &u8,
        a: &u8,
        addr: &Val,
        elem: &u8,
        right: &bool,
        arith: &bool,
        bytes: &u16,
    ) -> bool {
        let count = self.load_vector_operand(*addr, 16)[0];
        for i in 0..usize::from(*bytes) / 16 {
            let av = self.load_lane(*a, i);
            let r = self.shift_count_value(av, count, *elem, *right, *arith);
            self.store_lane(*dst, i, r);
        }
        if *bytes > 16 {
            self.store_lanes_zeroed_above(*dst, usize::from(*bytes) / 16);
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_gf2p8(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        imm: &u8,
        mode: &u8,
        k: &u8,
        zeroing: &bool,
        bytes: &u16,
    ) -> bool {
        // Wide/masked GFNI via the shared exec_gf2p8 helper → jit == interp (the VEX.128
        // path has its own inline lane math; the wide path isn't hot enough to unroll).
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let bv = self.iconst(*b as u64);
        let im = self.iconst(*imm as u64);
        let m = self.iconst(*mode as u64);
        let kk = self.iconst(*k as u64);
        let z = self.iconst(*zeroing as u64);
        let by = self.iconst(*bytes as u64);
        self.call_helper(self.helpers.gf2p8, &[cpu, d, av, bv, im, m, kk, z, by]);
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_gf2p8_m(
        &mut self,
        dst: &u8,
        a: &u8,
        addr: &Val,
        imm: &u8,
        mode: &u8,
        k: &u8,
        zeroing: &bool,
        bytes: &u16,
    ) -> bool {
        // Memory-source matrix via the fault-capable helper (reads the matrix from guest
        // memory, so dst == src1 needs no scratch). Flush GPRs, then trap on unmapped.
        let cpu = self.cpu;
        let mem = self.mem;
        let base = self.val(*addr);
        self.defer_mmio(base, *bytes as u8);
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let im = self.iconst(*imm as u64);
        let m = self.iconst(*mode as u64);
        let kk = self.iconst(*k as u64);
        let z = self.iconst(*zeroing as u64);
        let by = self.memory_helper_bytes(*bytes);
        let cur = self.iconst(self.cur_addr);
        self.flush_gprs();
        let inst = self.call_memory_helper(
            self.helpers.gf2p8_mem,
            &[cpu, mem, d, av, base, im, m, kk, z, by, cur],
            Some(GuestAccessKind::Read),
        );
        self.trap_if_unmapped(inst);
        false
    }

    pub(crate) fn emit_v_logic256(&mut self, dst: &u8, a: &u8, b: &u8, op: &VLogicOp) -> bool {
        let (alo, blo) = (self.load_xmm(*a), self.load_xmm(*b));
        let rlo = self.emit_vlogic(alo, blo, *op);
        self.store_xmm(*dst, rlo);
        let (ahi, bhi) = (self.load_ymm_hi(*a), self.load_ymm_hi(*b));
        let rhi = self.emit_vlogic(ahi, bhi, *op);
        self.store_ymm_hi(*dst, rhi);
        false
    }

    pub(crate) fn emit_v_logic_wide(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        op: &VLogicOp,
        bytes: &u16,
    ) -> bool {
        let n = *bytes as usize / 16;
        for i in 0..n {
            let (av, bv) = (self.load_lane(*a, i), self.load_lane(*b, i));
            let r = self.emit_vlogic(av, bv, *op);
            self.store_lane(*dst, i, r);
        }
        self.store_lanes_zeroed_above(*dst, n);
        false
    }

    pub(crate) fn emit_v_logic_wide_m(
        &mut self,
        dst: &u8,
        a: &u8,
        addr: &Val,
        op: &VLogicOp,
        bytes: &u16,
    ) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, *bytes as u8, 0);
        let n = *bytes as usize / 16;
        let mut results = Vec::with_capacity(n);
        for i in 0..n {
            let av = self.load_lane(*a, i);
            let bv = self.gload(types::I128, host, (i * 16) as i32);
            let r = self.emit_vlogic(av, bv, *op);
            results.push(r);
        }
        for (i, result) in results.into_iter().enumerate() {
            self.store_lane(*dst, i, result);
        }
        self.store_lanes_zeroed_above(*dst, n);
        false
    }

    pub(crate) fn emit_v_popcnt(&mut self, dst: &u8, a: &u8, lane: &u8, bytes: &u16) -> bool {
        let n = *bytes as usize / 16;
        for i in 0..n {
            let v = self.load_lane(*a, i);
            let r = self.emit_vpopcnt(v, *lane);
            self.store_lane(*dst, i, r);
        }
        self.store_lanes_zeroed_above(*dst, n);
        false
    }

    pub(crate) fn emit_v_popcnt_m(&mut self, dst: &u8, addr: &Val, lane: &u8, bytes: &u16) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, *bytes as u8, 0);
        let n = *bytes as usize / 16;
        let mut results = Vec::with_capacity(n);
        for i in 0..n {
            let v = self.gload(types::I128, host, (i * 16) as i32);
            let r = self.emit_vpopcnt(v, *lane);
            results.push(r);
        }
        for (i, result) in results.into_iter().enumerate() {
            self.store_lane(*dst, i, result);
        }
        self.store_lanes_zeroed_above(*dst, n);
        false
    }

    pub(crate) fn emit_v_p_mov_extend(
        &mut self,
        dst: &u8,
        src: &u8,
        from: &u8,
        to: &u8,
        signed: &bool,
    ) -> bool {
        let s = self.load_xmm(*src);
        let r = self.emit_pmov_extend(s, *from, *to, *signed);
        self.store_xmm(*dst, r);
        false
    }

    pub(crate) fn emit_v_p_mov_extend_m(
        &mut self,
        dst: &u8,
        addr: &Val,
        from: &u8,
        to: &u8,
        signed: &bool,
    ) -> bool {
        let nbytes = (16 / *to as usize) * *from as usize;
        let av = self.val(*addr);
        let host = self.checked_addr(av, nbytes as u8, 0);
        let load_ty = match nbytes {
            8 => types::I64,
            4 => types::I32,
            _ => types::I16, // bq: 2 bytes
        };
        let m = self.gload(load_ty, host, 0);
        let m128 = self.builder.ins().uextend(types::I128, m);
        let r = self.emit_pmov_extend(m128, *from, *to, *signed);
        self.store_xmm(*dst, r);
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_p_mov_extend_wide(
        &mut self,
        dst: &u8,
        src: &u8,
        from: &u8,
        to: &u8,
        signed: &bool,
        dst_width: &u16,
        writemask: &Option<u8>,
        zeroing: &bool,
    ) -> bool {
        // Wide/masked widening via the shared helper (cold + masked, jit == interp).
        // Writes the dst vector in CpuState (memory-backed).
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let s = self.iconst(*src as u64);
        let fr = self.iconst(*from as u64);
        let t = self.iconst(*to as u64);
        let sg = self.iconst(*signed as u64);
        let dw = self.iconst(*dst_width as u64);
        let k = self.iconst(writemask.unwrap_or(0) as u64);
        let masked = self.iconst(writemask.is_some() as u64);
        let z = self.iconst(*zeroing as u64);
        self.call_helper(
            self.helpers.vpmov_extend_wide,
            &[cpu, d, s, fr, t, sg, dw, k, masked, z],
        );
        false
    }

    pub(crate) fn emit_v_p_abs(
        &mut self,
        dst: &u8,
        src: &u8,
        elem: &u8,
        dst_width: &u16,
        writemask: &Option<u8>,
        zeroing: &bool,
    ) -> bool {
        // Packed abs via the shared helper (cold + masked, jit == interp).
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let s = self.iconst(*src as u64);
        let el = self.iconst(*elem as u64);
        let dw = self.iconst(*dst_width as u64);
        let k = self.iconst(writemask.unwrap_or(0) as u64);
        let masked = self.iconst(writemask.is_some() as u64);
        let z = self.iconst(*zeroing as u64);
        self.call_helper(self.helpers.vpabs, &[cpu, d, s, el, dw, k, masked, z]);
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_p_unary_lane(
        &mut self,
        dst: &u8,
        src: &u8,
        op: &VpUnaryOp,
        imm: &u8,
        elem: &u8,
        dst_width: &u16,
        writemask: &Option<u8>,
        zeroing: &bool,
    ) -> bool {
        // Masked EVEX unary lane op via the shared helper (cold + masked, jit == interp).
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let s = self.iconst(*src as u64);
        let o = self.iconst(*op as u64);
        let im = self.iconst(*imm as u64);
        let el = self.iconst(*elem as u64);
        let dw = self.iconst(*dst_width as u64);
        let k = self.iconst(writemask.unwrap_or(0) as u64);
        let masked = self.iconst(writemask.is_some() as u64);
        let z = self.iconst(*zeroing as u64);
        self.call_helper(
            self.helpers.vp_unary_lane,
            &[cpu, d, s, o, im, el, dw, k, masked, z],
        );
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_p_blendm(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        k: &u8,
        elem: &u8,
        dst_width: &u16,
        zeroing: &bool,
    ) -> bool {
        // Masked EVEX blend via the shared helper (cold + masked, jit == interp).
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let bv = self.iconst(*b as u64);
        let kk = self.iconst(*k as u64);
        let el = self.iconst(*elem as u64);
        let dw = self.iconst(*dst_width as u64);
        let z = self.iconst(*zeroing as u64);
        self.call_helper(self.helpers.vp_blendm, &[cpu, d, av, bv, kk, el, dw, z]);
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_shuf_lane(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        imm: &u8,
        elem: &u8,
        dst_width: &u16,
        writemask: &Option<u8>,
        zeroing: &bool,
    ) -> bool {
        // Masked EVEX 128-bit-lane shuffle via the shared helper (cold, jit == interp).
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let bv = self.iconst(*b as u64);
        let im = self.iconst(*imm as u64);
        let el = self.iconst(*elem as u64);
        let dw = self.iconst(*dst_width as u64);
        let k = self.iconst(writemask.unwrap_or(0) as u64);
        let masked = self.iconst(writemask.is_some() as u64);
        let z = self.iconst(*zeroing as u64);
        self.call_helper(
            self.helpers.vshuf_lane,
            &[cpu, d, av, bv, im, el, dw, k, masked, z],
        );
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_p_multishift(
        &mut self,
        dst: &u8,
        ctrl: &u8,
        data: &u8,
        dst_width: &u16,
        writemask: &Option<u8>,
        zeroing: &bool,
    ) -> bool {
        // Masked EVEX vpmultishiftqb via the shared helper (cold, jit == interp).
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let c = self.iconst(*ctrl as u64);
        let dt = self.iconst(*data as u64);
        let dw = self.iconst(*dst_width as u64);
        let k = self.iconst(writemask.unwrap_or(0) as u64);
        let masked = self.iconst(writemask.is_some() as u64);
        let z = self.iconst(*zeroing as u64);
        self.call_helper(
            self.helpers.vp_multishift,
            &[cpu, d, c, dt, dw, k, masked, z],
        );
        false
    }

    pub(crate) fn emit_v_p_blend_v(&mut self, dst: &u8, src: &u8, lane: &u8) -> bool {
        let (d, s, m) = (self.load_xmm(*dst), self.load_xmm(*src), self.load_xmm(0));
        let r = self.emit_blendv(d, s, m, *lane);
        self.store_xmm(*dst, r);
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_p_blend_v_x(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        mask: &u8,
        lane: &u8,
        bytes: &u16,
    ) -> bool {
        // Each 128-bit lane blends independently under its own mask lane.
        let n = *bytes as usize / 16;
        for c in 0..n {
            let (av, bv, m) = (
                self.load_lane(*a, c),
                self.load_lane(*b, c),
                self.load_lane(*mask, c),
            );
            let r = self.emit_blendv(av, bv, m, *lane);
            self.store_lane(*dst, c, r);
        }
        self.store_lanes_zeroed_above(*dst, n); // VEX clears bits above `bytes`
        false
    }

    pub(crate) fn emit_v_p_blend_v_m(&mut self, dst: &u8, addr: &Val, lane: &u8) -> bool {
        let av = self.val(*addr);
        let host = self.checked_addr(av, 16, 0);
        let s = self.gload(types::I128, host, 0);
        let (d, m) = (self.load_xmm(*dst), self.load_xmm(0));
        let r = self.emit_blendv(d, s, m, *lane);
        self.store_xmm(*dst, r);
        false
    }

    /// AVX `vblendv{ps,pd}`/`vpblendvb` with an m128/m256 src2: `a` (src1) and `mask` are
    /// explicit; src2 is loaded from `[addr]` (fault-checked). Each 128-bit lane blends
    /// independently; VEX clears bits above `bytes`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_p_blend_v_xm(
        &mut self,
        dst: &u8,
        a: &u8,
        addr: &Val,
        mask: &u8,
        lane: &u8,
        bytes: &u16,
    ) -> bool {
        let av = self.val(*addr);
        let host = self.checked_addr(av, *bytes as u8, 0);
        let n = *bytes as usize / 16;
        let mut results = Vec::with_capacity(n);
        for c in 0..n {
            let s = self.gload(types::I128, host, (c * 16) as i32);
            let (xa, m) = (self.load_lane(*a, c), self.load_lane(*mask, c));
            let r = self.emit_blendv(xa, s, m, *lane);
            results.push(r);
        }
        for (i, result) in results.into_iter().enumerate() {
            self.store_lane(*dst, i, result);
        }
        self.store_lanes_zeroed_above(*dst, n);
        false
    }

    /// SSE/AVX imm8 static blend `blendps`/`blendpd`/`vblend*` — register src2.
    /// Per lane of `lane` bytes, take it from `b` when `imm8[lane_index]` is set, else from
    /// the merge base `a` — a byte shuffle, bit-identical to the `blendi` helper. For the ymm
    /// form each 128-bit lane uses its own imm bits (high lane = `imm >> per_half`); `set_vec`-
    /// style upper-clear is `store_lanes_zeroed_above`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_blend_i(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        imm: &u8,
        lane: &u8,
        bytes: &u16,
    ) -> bool {
        let n = *bytes as usize / 16;
        let per_half = 16 / *lane;
        for c in 0..n {
            let xa = self.load_lane(*a, c);
            let xb = self.load_lane(*b, c);
            let r = self.blendi_shuffle(xa, xb, imm >> (c as u8 * per_half), *lane);
            self.store_lane(*dst, c, r);
        }
        // The 128-bit form's upper-clear is a trailing `VZeroUpper` (SSE form has none); the
        // ymm form clears nothing above 256. Only zero the lanes we didn't write for ymm.
        if n > 1 {
            self.store_lanes_zeroed_above(*dst, n);
        }
        false
    }

    /// As [`emit_v_blend_i`] but src2 is loaded from `[addr]` (fault-checked).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_blend_i_m(
        &mut self,
        dst: &u8,
        a: &u8,
        addr: &Val,
        imm: &u8,
        lane: &u8,
        bytes: &u16,
    ) -> bool {
        let av = self.val(*addr);
        let host = self.checked_addr(av, *bytes as u8, 0);
        let n = *bytes as usize / 16;
        let per_half = 16 / *lane;
        let mut results = Vec::with_capacity(n);
        for c in 0..n {
            let xb = self.gload(types::I128, host, (c * 16) as i32);
            let xa = self.load_lane(*a, c);
            let r = self.blendi_shuffle(xa, xb, imm >> (c as u8 * per_half), *lane);
            results.push(r);
        }
        for (i, result) in results.into_iter().enumerate() {
            self.store_lane(*dst, i, result);
        }
        if n > 1 {
            self.store_lanes_zeroed_above(*dst, n);
        }
        false
    }

    /// Shared imm8 static-blend body: select each `lane`-byte lane from `a` or `b` per
    /// `imm8[lane_index]` via a byte shuffle. Bit-identical to the `blendi` helper
    /// (interp/mod.rs), so jit == interp. `lane` is 4 (`blendps`) or 8 (`blendpd`).
    fn blendi_shuffle(&mut self, a: Value, b: Value, imm: u8, lane: u8) -> Value {
        let mut mask = [0u8; 16];
        let n = 16 / lane as usize;
        for i in 0..n {
            let from_b = (imm >> i) & 1 != 0;
            for k in 0..lane as usize {
                let byte = i * lane as usize + k;
                mask[byte] = if from_b {
                    (16 + byte) as u8
                } else {
                    byte as u8
                };
            }
        }
        let va = self.bitcast_v(a, types::I8X16);
        let vb = self.bitcast_v(b, types::I8X16);
        let r = self.shuffle(va, vb, mask);
        self.bitcast_i128(r)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_p_round(
        &mut self,
        dst: &u8,
        a: &u8,
        src: &u8,
        prec: &FPrec,
        mode: &u8,
        scalar: &bool,
        bytes: &u16,
    ) -> bool {
        // Per-128-bit lane round: `bytes` = 16 (xmm/scalar) or 32 (ymm packed).
        let n = *bytes as usize / 16;
        for i in 0..n {
            let (av, s) = (self.load_lane(*a, i), self.load_lane(*src, i));
            let r = self.emit_round(av, s, *prec, *mode, *scalar);
            self.store_lane(*dst, i, r);
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_p_round_m(
        &mut self,
        dst: &u8,
        src1: &u8,
        addr: &Val,
        prec: &FPrec,
        mode: &u8,
        scalar: &bool,
        bytes: &u16,
    ) -> bool {
        let av = self.val(*addr);
        if *scalar {
            let size = prec.bytes();
            let host = self.checked_addr(av, size, 0);
            // Scalar loads one element into the low lane.
            let s = if prec.bytes() == 8 {
                let e = self.gload(types::I64, host, 0);
                self.builder.ins().uextend(types::I128, e)
            } else {
                let e = self.gload(types::I32, host, 0);
                self.builder.ins().uextend(types::I128, e)
            };
            let d = self.load_xmm(*src1);
            let r = self.emit_round(d, s, *prec, *mode, true);
            self.store_xmm(*dst, r);
            return false;
        }
        // Packed: round each 128-bit lane loaded from memory.
        let host = self.checked_addr(av, *bytes as u8, 0);
        let n = *bytes as usize / 16;
        let mut results = Vec::with_capacity(n);
        for i in 0..n {
            let s = self.gload(types::I128, host, (i * 16) as i32);
            let d = self.load_lane(*src1, i);
            let r = self.emit_round(d, s, *prec, *mode, false);
            results.push(r);
        }
        for (i, result) in results.into_iter().enumerate() {
            self.store_lane(*dst, i, result);
        }
        false
    }

    pub(crate) fn emit_v_p_ternlog(
        &mut self,
        dst: &u8,
        b: &u8,
        c: &u8,
        imm: &u8,
        bytes: &u16,
    ) -> bool {
        let n = *bytes as usize / 16;
        for i in 0..n {
            // `dst` is also the first source.
            let (av, bv, cv) = (
                self.load_lane(*dst, i),
                self.load_lane(*b, i),
                self.load_lane(*c, i),
            );
            let r = self.emit_ternlog(av, bv, cv, *imm);
            self.store_lane(*dst, i, r);
        }
        self.store_lanes_zeroed_above(*dst, n);
        false
    }

    pub(crate) fn emit_v_p_ternlog_m(
        &mut self,
        dst: &u8,
        b: &u8,
        addr: &Val,
        imm: &u8,
        bytes: &u16,
    ) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, *bytes as u8, 0);
        let n = *bytes as usize / 16;
        let mut results = Vec::with_capacity(n);
        for i in 0..n {
            // `dst` is also the first source; `c` comes from memory.
            let av = self.load_lane(*dst, i);
            let bv = self.load_lane(*b, i);
            let cv = self.gload(types::I128, host, (i * 16) as i32);
            let r = self.emit_ternlog(av, bv, cv, *imm);
            results.push(r);
        }
        for (i, result) in results.into_iter().enumerate() {
            self.store_lane(*dst, i, result);
        }
        self.store_lanes_zeroed_above(*dst, n);
        false
    }

    pub(crate) fn emit_v_logic256_m(
        &mut self,
        dst: &u8,
        a: &u8,
        addr: &Val,
        op: &VLogicOp,
    ) -> bool {
        let av = self.val(*addr);
        let host = self.checked_addr(av, 32, 0);
        let mlo = self.gload(types::I128, host, 0);
        let mhi = self.gload(types::I128, host, 16);
        let alo = self.load_xmm(*a);
        let rlo = self.emit_vlogic(alo, mlo, *op);
        self.store_xmm(*dst, rlo);
        let ahi = self.load_ymm_hi(*a);
        let rhi = self.emit_vlogic(ahi, mhi, *op);
        self.store_ymm_hi(*dst, rhi);
        false
    }

    pub(crate) fn emit_v_packed_bin256(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        lane: &u8,
        op: &PackedBinOp,
    ) -> bool {
        let vty = vec_ty(*lane);
        let (xa, xb) = (self.load_xmm(*a), self.load_xmm(*b));
        let (va, vb) = (self.bitcast_v(xa, vty), self.bitcast_v(xb, vty));
        let rlo = self.emit_packed_bin(va, vb, *op);
        let rlo = self.bitcast_i128(rlo);
        self.store_xmm(*dst, rlo);
        let (ya, yb) = (self.load_ymm_hi(*a), self.load_ymm_hi(*b));
        let (va, vb) = (self.bitcast_v(ya, vty), self.bitcast_v(yb, vty));
        let rhi = self.emit_packed_bin(va, vb, *op);
        let rhi = self.bitcast_i128(rhi);
        self.store_ymm_hi(*dst, rhi);
        false
    }

    pub(crate) fn emit_v_packed_bin256_m(
        &mut self,
        dst: &u8,
        a: &u8,
        addr: &Val,
        lane: &u8,
        op: &PackedBinOp,
    ) -> bool {
        let av = self.val(*addr);
        let host = self.checked_addr(av, 32, 0);
        let (mlo, mhi) = (
            self.gload(types::I128, host, 0),
            self.gload(types::I128, host, 16),
        );
        let vty = vec_ty(*lane);
        let xa = self.load_xmm(*a);
        let (va, vm) = (self.bitcast_v(xa, vty), self.bitcast_v(mlo, vty));
        let rlo = self.emit_packed_bin(va, vm, *op);
        let rlo = self.bitcast_i128(rlo);
        self.store_xmm(*dst, rlo);
        let ya = self.load_ymm_hi(*a);
        let (va, vm) = (self.bitcast_v(ya, vty), self.bitcast_v(mhi, vty));
        let rhi = self.emit_packed_bin(va, vm, *op);
        let rhi = self.bitcast_i128(rhi);
        self.store_ymm_hi(*dst, rhi);
        false
    }

    pub(crate) fn emit_v_packed_wide(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        lane: &u8,
        op: &PackedBinOp,
        bytes: &u16,
    ) -> bool {
        let vty = vec_ty(*lane);
        let n = *bytes as usize / 16;
        for i in 0..n {
            let (xa, xb) = (self.load_lane(*a, i), self.load_lane(*b, i));
            let (va, vb) = (self.bitcast_v(xa, vty), self.bitcast_v(xb, vty));
            let r = self.emit_packed_bin(va, vb, *op);
            let r = self.bitcast_i128(r);
            self.store_lane(*dst, i, r);
        }
        self.store_lanes_zeroed_above(*dst, n);
        false
    }

    pub(crate) fn emit_v_packed_wide_m(
        &mut self,
        dst: &u8,
        a: &u8,
        addr: &Val,
        lane: &u8,
        op: &PackedBinOp,
        bytes: &u16,
    ) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, *bytes as u8, 0);
        let vty = vec_ty(*lane);
        let n = *bytes as usize / 16;
        let mut results = Vec::with_capacity(n);
        for i in 0..n {
            let xa = self.load_lane(*a, i);
            let m = self.gload(types::I128, host, (i * 16) as i32);
            let (va, vm) = (self.bitcast_v(xa, vty), self.bitcast_v(m, vty));
            let r = self.emit_packed_bin(va, vm, *op);
            let r = self.bitcast_i128(r);
            results.push(r);
        }
        for (i, result) in results.into_iter().enumerate() {
            self.store_lane(*dst, i, result);
        }
        self.store_lanes_zeroed_above(*dst, n);
        false
    }

    pub(crate) fn emit_v_move_mask_b256(&mut self, dst: &u32, src: &u8) -> bool {
        let lo = self.load_xmm(*src);
        let vlo = self.bitcast_v(lo, types::I8X16);
        let mlo = self.builder.ins().vhigh_bits(types::I32, vlo);
        let hi = self.load_ymm_hi(*src);
        let vhi = self.bitcast_v(hi, types::I8X16);
        let mhi = self.builder.ins().vhigh_bits(types::I32, vhi);
        let mhi = self.builder.ins().ishl_imm_s(mhi, 16);
        let combined = self.builder.ins().bor(mlo, mhi);
        let r = self.builder.ins().uextend(types::I64, combined);
        self.set(*dst, r);
        false
    }

    pub(crate) fn emit_v_broadcast_gpr(
        &mut self,
        dst: &u8,
        src: &Val,
        elem: &u8,
        width: &u16,
    ) -> bool {
        let (_ety, vty) = broadcast_types(*elem);
        let val = self.val(*src);
        let e = self.narrow(val, *elem);
        let splat = self.builder.ins().splat(vty, e);
        let v = self.bitcast_i128(splat);
        let z = self.builder.ins().iconst(types::I64, 0);
        let z128 = self.builder.ins().uextend(types::I128, z);
        self.store_xmm(*dst, v);
        self.store_ymm_hi(*dst, if *width >= 32 { v } else { z128 });
        let hi = if *width >= 64 { v } else { z128 };
        self.store_zmm_hi(*dst, 0, hi);
        self.store_zmm_hi(*dst, 1, hi);
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_p_cmp_to_mask(
        &mut self,
        k: &u8,
        a: &u8,
        b: &u8,
        elem: &u8,
        width: &u16,
        pred: &u8,
        signed: &bool,
        writemask: &Option<u8>,
    ) -> bool {
        self.emit_vpcmp_to_mask(*k, *a, *b, None, *elem, *width, *pred, *signed, *writemask);
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_p_cmp_to_mask_m(
        &mut self,
        k: &u8,
        a: &u8,
        addr: &Val,
        elem: &u8,
        width: &u16,
        pred: &u8,
        signed: &bool,
        writemask: &Option<u8>,
    ) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, *width as u8, 0);
        self.emit_vpcmp_to_mask(
            *k,
            *a,
            0,
            Some(host),
            *elem,
            *width,
            *pred,
            *signed,
            *writemask,
        );
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_p_test_to_mask(
        &mut self,
        k: &u8,
        a: &u8,
        b: &u8,
        elem: &u8,
        width: &u16,
        neg: &bool,
        writemask: &Option<u8>,
    ) -> bool {
        self.emit_vptest_to_mask(*k, *a, *b, None, *elem, *width, *neg, *writemask);
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_p_test_to_mask_m(
        &mut self,
        k: &u8,
        a: &u8,
        addr: &Val,
        elem: &u8,
        width: &u16,
        neg: &bool,
        writemask: &Option<u8>,
    ) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, *width as u8, 0);
        self.emit_vptest_to_mask(*k, *a, 0, Some(host), *elem, *width, *neg, *writemask);
        false
    }

    pub(crate) fn emit_v_k_or_test(&mut self, a: &u8, b: &u8, width: &u8) -> bool {
        let wmask = if *width >= 64 {
            u64::MAX
        } else {
            (1u64 << *width) - 1
        };
        let ka = self.load_cpu(self.offsets.kmask(*a as usize));
        let kb = self.load_cpu(self.offsets.kmask(*b as usize));
        let t = self.builder.ins().bor(ka, kb);
        let wm = self.builder.ins().iconst(types::I64, wmask as i64);
        let t = self.builder.ins().band(t, wm);
        let zero = self.builder.ins().iconst(types::I64, 0);
        let zf = self.builder.ins().icmp(IntCC::Equal, t, zero);
        let cf = self.builder.ins().icmp(IntCC::Equal, t, wm);
        self.store_flag(self.offsets.zf, zf);
        self.store_flag(self.offsets.cf, cf);
        let z8 = self.builder.ins().iconst(types::I8, 0);
        for off in [self.offsets.of, self.offsets.sf, self.offsets.af_src] {
            self.store_flag(off, z8);
        }
        // A zero PF SOURCE would mean PF=1; clearing PF needs an odd-parity byte.
        let pf0 = self.pf_src_const(false);
        self.store_flag(self.offsets.pf_src, pf0);
        false
    }

    pub(crate) fn emit_v_k_from_gpr(&mut self, k: &u8, src: &Val, width: &u8) -> bool {
        let v = self.val(*src);
        let m = self.mask_kwidth(v, *width);
        self.store_cpu(self.offsets.kmask(*k as usize), m);
        false
    }

    pub(crate) fn emit_v_k_to_gpr(&mut self, dst: &u32, k: &u8, width: &u8) -> bool {
        let v = self.load_cpu(self.offsets.kmask(*k as usize));
        let m = self.mask_kwidth(v, *width);
        self.set(*dst, m);
        false
    }

    pub(crate) fn emit_v_k_mov_k_k(&mut self, dst: &u8, src: &u8, width: &u8) -> bool {
        let v = self.load_cpu(self.offsets.kmask(*src as usize));
        let m = self.mask_kwidth(v, *width);
        self.store_cpu(self.offsets.kmask(*dst as usize), m);
        false
    }

    pub(crate) fn emit_v_k_unpack(&mut self, dst: &u8, a: &u8, b: &u8, half: &u8) -> bool {
        let va = self.load_cpu(self.offsets.kmask(*a as usize));
        let vb = self.load_cpu(self.offsets.kmask(*b as usize));
        let lo = self.mask_kwidth(vb, *half);
        let hi_masked = self.mask_kwidth(va, *half);
        let hi = self.builder.ins().ishl_imm_s(hi_masked, *half as i64);
        let r = self.builder.ins().bor(hi, lo);
        self.store_cpu(self.offsets.kmask(*dst as usize), r);
        false
    }

    pub(crate) fn emit_v_k_bin_op(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        op: &VKLogicOp,
        width: &u8,
    ) -> bool {
        let ka = self.load_cpu(self.offsets.kmask(*a as usize));
        let kb = self.load_cpu(self.offsets.kmask(*b as usize));
        let r = match op {
            VKLogicOp::Or => self.builder.ins().bor(ka, kb),
            VKLogicOp::And => self.builder.ins().band(ka, kb),
            // x86 kandn: `~SRC1 & SRC2` = `kb & ~ka` = band_not(kb, ka).
            VKLogicOp::Andn => self.builder.ins().band_not(kb, ka),
            VKLogicOp::Xor => self.builder.ins().bxor(ka, kb),
            VKLogicOp::Xnor => {
                let x = self.builder.ins().bxor(ka, kb);
                self.builder.ins().bnot(x)
            }
        };
        let m = self.mask_kwidth(r, *width);
        self.store_cpu(self.offsets.kmask(*dst as usize), m);
        false
    }

    pub(crate) fn emit_v_k_not(&mut self, dst: &u8, a: &u8, width: &u8) -> bool {
        let ka = self.load_cpu(self.offsets.kmask(*a as usize));
        let n = self.builder.ins().bnot(ka);
        let m = self.mask_kwidth(n, *width);
        self.store_cpu(self.offsets.kmask(*dst as usize), m);
        false
    }

    pub(crate) fn emit_v_k_shift(
        &mut self,
        dst: &u8,
        a: &u8,
        amount: &u8,
        width: &u8,
        left: &bool,
    ) -> bool {
        let ka = self.load_cpu(self.offsets.kmask(*a as usize));
        let s = self.mask_kwidth(ka, *width);
        // A shift ≥ 64 is UB in Cranelift; bake the imm result to 0 instead.
        let r = if *amount >= 64 {
            self.iconst(0)
        } else if *left {
            let sh = self.builder.ins().ishl_imm_s(s, *amount as i64);
            self.mask_kwidth(sh, *width)
        } else {
            self.builder.ins().ushr_imm_s(s, *amount as i64)
        };
        self.store_cpu(self.offsets.kmask(*dst as usize), r);
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_pmov_narrow(
        &mut self,
        dst: &u8,
        src: &u8,
        from: &u8,
        to: &u8,
        src_width: &u16,
        writemask: &Option<u8>,
        zeroing: &bool,
    ) -> bool {
        // Narrowing move via the shared helper (cold + masked, jit == interp).
        // Writes the dst vector in CpuState (memory-backed).
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let s = self.iconst(*src as u64);
        let fr = self.iconst(*from as u64);
        let t = self.iconst(*to as u64);
        let sw = self.iconst(*src_width as u64);
        let k = self.iconst(writemask.unwrap_or(0) as u64);
        let masked = self.iconst(writemask.is_some() as u64);
        let z = self.iconst(*zeroing as u64);
        self.call_helper(
            self.helpers.vpmov_narrow,
            &[cpu, d, s, fr, t, sw, k, masked, z],
        );
        false
    }

    pub(crate) fn emit_v_pmov_narrow_mem(
        &mut self,
        src: &u8,
        addr: &Val,
        from: &u8,
        to: &u8,
        src_width: &u16,
    ) -> bool {
        // Narrowing store to memory via the fault-capable helper (like the masked
        // memory move): flush GPRs, then trap on an unmapped store.
        let cpu = self.cpu;
        let mem = self.mem;
        let base = self.val(*addr);
        self.defer_mmio(base, (*src_width / u16::from(*from) * u16::from(*to)) as u8);
        let s = self.iconst(*src as u64);
        let fr = self.iconst(*from as u64);
        let t = self.iconst(*to as u64);
        let sw = self.iconst(*src_width as u64);
        let cur = self.iconst(self.cur_addr);
        self.flush_gprs();
        let inst = self.call_memory_helper(
            self.helpers.vpmov_narrow_mem,
            &[cpu, mem, s, base, fr, t, sw, cur],
            Some(GuestAccessKind::Write),
        );
        self.trap_if_unmapped(inst);
        false
    }

    pub(crate) fn emit_v_broadcast(&mut self, dst: &u8, src: &u8, elem: &u8, w256: &bool) -> bool {
        let x = self.load_xmm(*src);
        let (ety, vty) = broadcast_types(*elem);
        let e = self.builder.ins().ireduce(ety, x);
        let splat = self.builder.ins().splat(vty, e);
        let v = self.bitcast_i128(splat);
        self.store_xmm(*dst, v);
        if *w256 {
            self.store_ymm_hi(*dst, v);
        } else {
            self.store_ymm_hi_zero(*dst);
        }
        false
    }

    pub(crate) fn emit_v_broadcast_m(
        &mut self,
        dst: &u8,
        addr: &Val,
        elem: &u8,
        w256: &bool,
    ) -> bool {
        let a = self.val(*addr);
        let host = self.checked_addr(a, *elem, 0);
        let (ety, vty) = broadcast_types(*elem);
        let e = self.gload(ety, host, 0);
        let splat = self.builder.ins().splat(vty, e);
        let v = self.bitcast_i128(splat);
        self.store_xmm(*dst, v);
        if *w256 {
            self.store_ymm_hi(*dst, v);
        } else {
            self.store_ymm_hi_zero(*dst);
        }
        false
    }

    pub(crate) fn emit_v_insert128(&mut self, dst: &u8, src: &u8, ins: &u8, hi: &bool) -> bool {
        let (slo, shi) = (self.load_xmm(*src), self.load_ymm_hi(*src));
        let insv = self.load_xmm(*ins);
        if *hi {
            self.store_xmm(*dst, slo);
            self.store_ymm_hi(*dst, insv);
        } else {
            self.store_xmm(*dst, insv);
            self.store_ymm_hi(*dst, shi);
        }
        false
    }

    pub(crate) fn emit_v_insert128_m(&mut self, dst: &u8, src: &u8, addr: &Val, hi: &bool) -> bool {
        let a = self.val(*addr);
        let host = self.checked_addr(a, 16, 0);
        let insv = self.gload(types::I128, host, 0);
        let (slo, shi) = (self.load_xmm(*src), self.load_ymm_hi(*src));
        if *hi {
            self.store_xmm(*dst, slo);
            self.store_ymm_hi(*dst, insv);
        } else {
            self.store_xmm(*dst, insv);
            self.store_ymm_hi(*dst, shi);
        }
        false
    }

    pub(crate) fn emit_v_extract128(&mut self, dst: &u8, src: &u8, hi: &bool) -> bool {
        let v = if *hi {
            self.load_ymm_hi(*src)
        } else {
            self.load_xmm(*src)
        };
        self.store_xmm(*dst, v);
        self.store_ymm_hi_zero(*dst);
        false
    }

    pub(crate) fn emit_v_from_gpr(&mut self, dst: &u8, src: &Val, size: &u8) -> bool {
        let v = self.val(*src);
        let vm = self.mask(v, *size);
        let x = self.builder.ins().uextend(types::I128, vm);
        self.store_xmm(*dst, x);
        false
    }

    pub(crate) fn emit_v_to_gpr(&mut self, dst: &u32, src: &u8, size: &u8) -> bool {
        let v = self.load_xmm(*src);
        let lo = self.builder.ins().ireduce(types::I64, v);
        let r = self.mask(lo, *size);
        self.set(*dst, r);
        false
    }

    pub(crate) fn emit_v_logic(&mut self, dst: &u8, a: &u8, b: &u8, op: &VLogicOp) -> bool {
        let (va, vb) = (self.load_xmm(*a), self.load_xmm(*b));
        let r = self.emit_vlogic(va, vb, *op);
        self.store_xmm(*dst, r);
        false
    }

    pub(crate) fn emit_v_packed_bin(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        lane: &u8,
        op: &PackedBinOp,
    ) -> bool {
        let vty = vec_ty(*lane);
        let (xa, xb) = (self.load_xmm(*a), self.load_xmm(*b));
        let va = self.bitcast_v(xa, vty);
        let vb = self.bitcast_v(xb, vty);
        let r = self.emit_packed_bin(va, vb, *op);
        let r = self.bitcast_i128(r);
        self.store_xmm(*dst, r);
        false
    }

    pub(crate) fn emit_v_packed_bin_m(
        &mut self,
        dst: &u8,
        src1: &u8,
        addr: &Val,
        lane: &u8,
        op: &PackedBinOp,
    ) -> bool {
        let a = self.val(*addr);
        let host = self.checked_addr(a, 16, 0);
        let memv = self.gload(types::I128, host, 0);
        let vty = vec_ty(*lane);
        let xd = self.load_xmm(*src1);
        let vd = self.bitcast_v(xd, vty);
        let vm = self.bitcast_v(memv, vty);
        let r = self.emit_packed_bin(vd, vm, *op);
        let r = self.bitcast_i128(r);
        self.store_xmm(*dst, r);
        false
    }

    pub(crate) fn emit_v_logic_m(
        &mut self,
        dst: &u8,
        src1: &u8,
        addr: &Val,
        op: &VLogicOp,
    ) -> bool {
        let a = self.val(*addr);
        let host = self.checked_addr(a, 16, 0);
        let memv = self.gload(types::I128, host, 0);
        let vd = self.load_xmm(*src1);
        let r = self.emit_vlogic(vd, memv, *op);
        self.store_xmm(*dst, r);
        false
    }

    pub(crate) fn emit_v_packed_shift(
        &mut self,
        dst: &u8,
        a: &u8,
        imm: &u8,
        lane: &u8,
        right: &bool,
        arith: &bool,
    ) -> bool {
        let xa = self.load_xmm(*a);
        let r = self.emit_packed_shift_imm(xa, *imm, *lane, *right, *arith);
        self.store_xmm(*dst, r);
        false
    }

    pub(crate) fn emit_v_packed_shift256(
        &mut self,
        dst: &u8,
        a: &u8,
        imm: &u8,
        lane: &u8,
        right: &bool,
        arith: &bool,
    ) -> bool {
        let xa = self.load_xmm(*a);
        let rlo = self.emit_packed_shift_imm(xa, *imm, *lane, *right, *arith);
        self.store_xmm(*dst, rlo);
        let ya = self.load_ymm_hi(*a);
        let rhi = self.emit_packed_shift_imm(ya, *imm, *lane, *right, *arith);
        self.store_ymm_hi(*dst, rhi);
        false
    }

    pub(crate) fn emit_v_permq(&mut self, dst: &u8, src: &u8, imm: &u8) -> bool {
        let (xlo, xhi) = (self.load_xmm(*src), self.load_ymm_hi(*src));
        let lo_v = self.bitcast_v(xlo, types::I64X2);
        let hi_v = self.bitcast_v(xhi, types::I64X2);
        // Extract the four source quadwords (lane indices are compile-time).
        let q = [
            self.builder.ins().extractlane(lo_v, 0),
            self.builder.ins().extractlane(lo_v, 1),
            self.builder.ins().extractlane(hi_v, 0),
            self.builder.ins().extractlane(hi_v, 1),
        ];
        let sel = |i: u32| q[((*imm >> (2 * i)) & 3) as usize];
        let zero = self.builder.ins().iconst(types::I64, 0);
        let zv = self.builder.ins().splat(types::I64X2, zero);
        let lo0 = self.builder.ins().insertlane(zv, sel(0), 0);
        let lo1 = self.builder.ins().insertlane(lo0, sel(1), 1);
        let hi0 = self.builder.ins().insertlane(zv, sel(2), 0);
        let hi1 = self.builder.ins().insertlane(hi0, sel(3), 1);
        let rlo = self.bitcast_i128(lo1);
        let rhi = self.bitcast_i128(hi1);
        self.store_xmm(*dst, rlo);
        self.store_ymm_hi(*dst, rhi);
        false
    }

    pub(crate) fn emit_v_permd(&mut self, dst: &u8, ctrl: &u8, src: &u8) -> bool {
        self.emit_vpermd(*dst, *ctrl, *src);
        false
    }

    /// AVX `vpermilps`/`vpermilpd` variable-control: an IN-LANE permute — the control
    /// selects an element within the SAME 128-bit lane. `elem` = 4 (ps: control
    /// dword bits[1:0]) or 8 (pd: control qword bit[1]). Each 128-bit lane is gathered from
    /// its own bytes via a per-lane stack slot (bit-identical to the interp `permil_lane`).
    pub(crate) fn emit_v_permil_var(
        &mut self,
        dst: &u8,
        src: &u8,
        ctrl: &u8,
        elem: &u8,
        bytes: &u16,
    ) -> bool {
        for i in 0..usize::from(*bytes) / 16 {
            let av = self.load_lane(*src, i);
            let cv = self.load_lane(*ctrl, i);
            let r = self.permil_value(av, cv, *elem);
            self.store_lane(*dst, i, r);
        }
        self.store_lanes_zeroed_above(*dst, usize::from(*bytes) / 16);
        false
    }

    pub(crate) fn emit_v_permil_var_m(
        &mut self,
        dst: &u8,
        src: &u8,
        addr: &Val,
        elem: &u8,
        bytes: &u16,
    ) -> bool {
        let controls = self.load_vector_operand(*addr, *bytes);
        for (i, cv) in controls.into_iter().enumerate() {
            let av = self.load_lane(*src, i);
            let r = self.permil_value(av, cv, *elem);
            self.store_lane(*dst, i, r);
        }
        self.store_lanes_zeroed_above(*dst, usize::from(*bytes) / 16);
        false
    }

    fn permil_value(&mut self, s: Value, ctrl: Value, elem: u8) -> Value {
        let (vty, ety, esize, per_lane) = if elem == 4 {
            (types::I32X4, types::I32, 4i64, 4u8)
        } else {
            (types::I64X2, types::I64, 8i64, 2u8)
        };
        let flags = MemFlagsData::trusted();
        let ss = self.builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            16,
            4,
        ));
        self.builder.ins().stack_store(types::I64, s, ss, 0);
        let base = self.builder.ins().stack_addr(types::I64, ss, 0);
        let ctrl_v = self.bitcast_v(ctrl, vty);
        let mut out = {
            let z = self.builder.ins().iconst(ety, 0);
            self.builder.ins().splat(vty, z)
        };
        for i in 0..per_lane {
            let cw = self.builder.ins().extractlane(ctrl_v, i);
            // ps: sel = control[1:0]; pd: sel = control bit[1].
            let sel = if elem == 4 {
                self.builder.ins().band_imm_s(cw, 3)
            } else {
                let sh = self.builder.ins().ushr_imm_s(cw, 1);
                self.builder.ins().band_imm_s(sh, 1)
            };
            let sel64 = if elem == 4 {
                self.builder.ins().uextend(types::I64, sel)
            } else {
                sel
            };
            let off = self.builder.ins().imul_imm_s(sel64, esize);
            let addr = self.builder.ins().iadd(base, off);
            let v = self.builder.ins().load(ety, flags, addr, 0);
            out = self.builder.ins().insertlane(out, v, i);
        }
        self.bitcast_i128(out)
    }

    pub(crate) fn emit_v_perm2i128(&mut self, dst: &u8, a: &u8, b: &u8, imm: &u8) -> bool {
        let zero = self.builder.ins().iconst(types::I64, 0);
        let z128 = self.builder.ins().uextend(types::I128, zero);
        let halves = [
            self.load_xmm(*a),
            self.load_ymm_hi(*a),
            self.load_xmm(*b),
            self.load_ymm_hi(*b),
        ];
        let [lo, hi] = Self::perm2i128_values(halves, z128, *imm);
        self.store_xmm(*dst, lo);
        self.store_ymm_hi(*dst, hi);
        false
    }

    pub(crate) fn emit_v_perm2i128_m(&mut self, dst: &u8, a: &u8, addr: &Val, imm: &u8) -> bool {
        let bv = self.load_vector_operand(*addr, 32);
        let halves = [self.load_xmm(*a), self.load_ymm_hi(*a), bv[0], bv[1]];
        let zero = self.iconst(0);
        let z128 = self.builder.ins().uextend(types::I128, zero);
        let [lo, hi] = Self::perm2i128_values(halves, z128, *imm);
        self.store_xmm(*dst, lo);
        self.store_ymm_hi(*dst, hi);
        // SDM Vol 1 §15.5: VEX.256 zeroes ZMM bits 511:256.
        self.store_lanes_zeroed_above(*dst, 2);
        false
    }

    fn perm2i128_values(halves: [Value; 4], zero: Value, imm: u8) -> [Value; 2] {
        let lane = |s: u8| {
            if s & 8 != 0 {
                zero
            } else {
                halves[usize::from(s & 3)]
            }
        };
        [lane(imm), lane(imm >> 4)]
    }

    pub(crate) fn emit_v_palignr256(&mut self, dst: &u8, a: &u8, b: &u8, imm: &u8) -> bool {
        let (alo, blo) = (self.load_xmm(*a), self.load_xmm(*b));
        let rlo = self.emit_palignr(alo, blo, *imm);
        self.store_xmm(*dst, rlo);
        let (ahi, bhi) = (self.load_ymm_hi(*a), self.load_ymm_hi(*b));
        let rhi = self.emit_palignr(ahi, bhi, *imm);
        self.store_ymm_hi(*dst, rhi);
        false
    }

    pub(crate) fn emit_v_ptest(&mut self, a: &u8, b: &u8, w256: &bool) -> bool {
        let (alo, blo) = (self.load_xmm(*a), self.load_xmm(*b));
        let high = if *w256 {
            Some((self.load_ymm_hi(*a), self.load_ymm_hi(*b)))
        } else {
            None
        };
        self.ptest_values(alo, blo, high)
    }

    pub(crate) fn emit_v_ptest_m(&mut self, a: &u8, addr: &Val, bytes: &u16, elem: &u8) -> bool {
        let bv = self.load_vector_operand(*addr, *bytes);
        let mask = self.test_mask(*elem);
        let alo = self.load_xmm(*a);
        let alo = self.builder.ins().band(alo, mask);
        let blo = self.builder.ins().band(bv[0], mask);
        let high = if *bytes == 32 {
            let ahi = self.load_ymm_hi(*a);
            let ahi = self.builder.ins().band(ahi, mask);
            let bhi = self.builder.ins().band(bv[1], mask);
            Some((ahi, bhi))
        } else {
            None
        };
        self.ptest_values(alo, blo, high)
    }

    fn test_mask(&mut self, elem: u8) -> Value {
        if elem == 0 {
            let ones = self.iconst(u64::MAX);
            return self.builder.ins().iconcat(ones, ones);
        }
        let (vty, ety) = if elem == 8 {
            (types::I64X2, types::I64)
        } else {
            (types::I32X4, types::I32)
        };
        let msb = self.builder.ins().iconst(ety, 1i64 << (elem * 8 - 1));
        let mask = self.builder.ins().splat(vty, msb);
        self.bitcast_i128(mask)
    }

    fn ptest_values(&mut self, alo: Value, blo: Value, high: Option<(Value, Value)>) -> bool {
        let zero = self.builder.ins().iconst(types::I64, 0);
        let z128 = self.builder.ins().uextend(types::I128, zero);
        let and_lo = self.builder.ins().band(blo, alo);
        let nalo = self.builder.ins().bnot(alo);
        let andn_lo = self.builder.ins().band(blo, nalo);
        let mut zf = self.builder.ins().icmp(IntCC::Equal, and_lo, z128);
        let mut cf = self.builder.ins().icmp(IntCC::Equal, andn_lo, z128);
        if let Some((ahi, bhi)) = high {
            let and_hi = self.builder.ins().band(bhi, ahi);
            let nahi = self.builder.ins().bnot(ahi);
            let andn_hi = self.builder.ins().band(bhi, nahi);
            let zhi = self.builder.ins().icmp(IntCC::Equal, and_hi, z128);
            let chi = self.builder.ins().icmp(IntCC::Equal, andn_hi, z128);
            zf = self.builder.ins().band(zf, zhi);
            cf = self.builder.ins().band(cf, chi);
        }
        self.store_flag(self.offsets.zf, zf);
        self.store_flag(self.offsets.cf, cf);
        let z8 = self.builder.ins().iconst(types::I8, 0);
        for off in [self.offsets.of, self.offsets.sf, self.offsets.af_src] {
            self.store_flag(off, z8);
        }
        // A zero PF SOURCE would mean PF=1; clearing PF needs an odd-parity byte.
        let pf0 = self.pf_src_const(false);
        self.store_flag(self.offsets.pf_src, pf0);
        false
    }

    /// AVX `vtestps`/`vtestpd`: test only the per-element sign bits.
    /// `ZF = (a & b & signmask == 0)`, `CF = (b & !a & signmask == 0)`; others cleared.
    pub(crate) fn emit_v_test_fp(&mut self, a: &u8, b: &u8, elem: &u8, bytes: &u16) -> bool {
        let mask = self.test_mask(*elem);
        let (alo, blo) = (self.load_xmm(*a), self.load_xmm(*b));
        let alo = self.builder.ins().band(alo, mask);
        let blo = self.builder.ins().band(blo, mask);
        let high = if *bytes == 32 {
            let (ahi, bhi) = (self.load_ymm_hi(*a), self.load_ymm_hi(*b));
            let ahi = self.builder.ins().band(ahi, mask);
            let bhi = self.builder.ins().band(bhi, mask);
            Some((ahi, bhi))
        } else {
            None
        };
        self.ptest_values(alo, blo, high)
    }

    pub(crate) fn emit_v_pshufb256(&mut self, dst: &u8, a: &u8, idx: &u8) -> bool {
        let (alo, ilo) = (self.load_xmm(*a), self.load_xmm(*idx));
        let rlo = self.emit_pshufb(alo, ilo);
        self.store_xmm(*dst, rlo);
        let (ahi, ihi) = (self.load_ymm_hi(*a), self.load_ymm_hi(*idx));
        let rhi = self.emit_pshufb(ahi, ihi);
        self.store_ymm_hi(*dst, rhi);
        false
    }

    pub(crate) fn emit_v_pshufb_wide(
        &mut self,
        dst: &u8,
        a: &u8,
        idx: &u8,
        bytes: &u16,
        writemask: &Option<u8>,
        zeroing: &bool,
    ) -> bool {
        // EVEX per-lane byte shuffle via the shared helper (cold/masked, jit==interp).
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let ix = self.iconst(*idx as u64);
        let by = self.iconst(*bytes as u64);
        let k = self.iconst(writemask.unwrap_or(0) as u64);
        let masked = self.iconst(writemask.is_some() as u64);
        let z = self.iconst(*zeroing as u64);
        self.call_helper(
            self.helpers.vpshufb_wide,
            &[cpu, d, av, ix, by, k, masked, z],
        );
        false
    }

    pub(crate) fn emit_v_pshufb256_m(&mut self, dst: &u8, a: &u8, addr: &Val) -> bool {
        let av = self.val(*addr);
        let host = self.checked_addr(av, 32, 0);
        let (ilo, ihi) = (
            self.gload(types::I128, host, 0),
            self.gload(types::I128, host, 16),
        );
        let alo = self.load_xmm(*a);
        let rlo = self.emit_pshufb(alo, ilo);
        self.store_xmm(*dst, rlo);
        let ahi = self.load_ymm_hi(*a);
        let rhi = self.emit_pshufb(ahi, ihi);
        self.store_ymm_hi(*dst, rhi);
        false
    }

    pub(crate) fn emit_v_byte_shift(
        &mut self,
        dst: &u8,
        a: &u8,
        shift: &u8,
        right: &bool,
        width: &u16,
    ) -> bool {
        // Per-128-bit-lane byte shift: each half shifts independently.
        let n = *width as usize / 16;
        for c in 0..n {
            let v = self.load_lane(*a, c);
            let r = if *shift >= 16 {
                self.zero_i128()
            } else if *right {
                self.builder.ins().ushr_imm_s(v, *shift as i64 * 8)
            } else {
                self.builder.ins().ishl_imm_s(v, *shift as i64 * 8)
            };
            self.store_lane(*dst, c, r);
        }
        // The 128-bit form's upper-clear is a trailing `VZeroUpper` (VEX) / preserved (SSE);
        // the ymm form zeroes the lanes it didn't write.
        if n > 1 {
            self.store_lanes_zeroed_above(*dst, n);
        }
        false
    }

    pub(crate) fn emit_v_shuffle32(&mut self, dst: &u8, a: &u8, imm: &u8, bytes: &u16) -> bool {
        // In-lane dword shuffle applied to each 128-bit lane independently.
        let mut mask = [0u8; 16];
        for i in 0..4 {
            let sel = ((imm >> (2 * i)) & 3) as usize;
            for j in 0..4 {
                mask[i * 4 + j] = (sel * 4 + j) as u8;
            }
        }
        let n = *bytes as usize / 16;
        for c in 0..n {
            let x = self.load_lane(*a, c);
            let va = self.bitcast_v(x, types::I8X16);
            let r = self.shuffle(va, va, mask);
            let r = self.bitcast_i128(r);
            self.store_lane(*dst, c, r);
        }
        if n > 1 {
            self.store_lanes_zeroed_above(*dst, n);
        }
        false
    }

    pub(crate) fn emit_v_blend_w(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        imm: &u8,
        bytes: &u16,
    ) -> bool {
        let n = *bytes as usize / 16;
        for c in 0..n {
            let xa = self.load_lane(*a, c);
            let xb = self.load_lane(*b, c);
            let r = self.blend_w_value(xa, xb, *imm);
            self.store_lane(*dst, c, r);
        }
        if n > 1 {
            self.store_lanes_zeroed_above(*dst, n);
        }
        false
    }

    fn blend_w_value(&mut self, xa: Value, xb: Value, imm: u8) -> Value {
        // Per-word select via a byte shuffle: word i from a (bytes 2i,2i+1) or from
        // b (bytes 16+2i,16+2i+1) per imm8[i]. The same imm applies to each 128-bit lane.
        // VEX.128 upper-zeroing is a trailing op; ymm zeroes lanes above.
        let mut mask = [0u8; 16];
        for i in 0..8usize {
            let base = if (imm >> i) & 1 != 0 {
                16 + 2 * i
            } else {
                2 * i
            };
            mask[2 * i] = base as u8;
            mask[2 * i + 1] = (base + 1) as u8;
        }
        let va = self.bitcast_v(xa, types::I8X16);
        let vb = self.bitcast_v(xb, types::I8X16);
        let r = self.shuffle(va, vb, mask);
        self.bitcast_i128(r)
    }

    pub(crate) fn emit_v_blend_w_m(
        &mut self,
        dst: &u8,
        a: &u8,
        addr: &Val,
        imm: &u8,
        bytes: &u16,
    ) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, *bytes as u8, 0);
        // Load every lane before committing any destination, including dst == a.
        let bv: Vec<_> = (0..*bytes as usize / 16)
            .map(|c| self.gload(types::I128, host, (c * 16) as i32))
            .collect();
        for (c, xb) in bv.into_iter().enumerate() {
            let xa = self.load_lane(*a, c);
            let r = self.blend_w_value(xa, xb, *imm);
            self.store_lane(*dst, c, r);
        }
        if *bytes > 16 {
            self.store_lanes_zeroed_above(*dst, *bytes as usize / 16);
        }
        false
    }

    pub(crate) fn emit_v_blend_d(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        imm: &u8,
        bytes: &u16,
    ) -> bool {
        // Per-dword select via a byte shuffle per 128-bit chunk: dword i from a
        // (bytes 4i..4i+4) or b (16+4i..) per imm8[global dword index].
        let n = *bytes as usize / 16;
        for c in 0..n {
            let mut mask = [0u8; 16];
            for i in 0..4usize {
                let base = if (imm >> (c * 4 + i)) & 1 != 0 {
                    16 + 4 * i
                } else {
                    4 * i
                };
                for k in 0..4 {
                    mask[4 * i + k] = (base + k) as u8;
                }
            }
            let xa = self.load_lane(*a, c);
            let xb = self.load_lane(*b, c);
            let va = self.bitcast_v(xa, types::I8X16);
            let vb = self.bitcast_v(xb, types::I8X16);
            let r = self.shuffle(va, vb, mask);
            let r = self.bitcast_i128(r);
            self.store_lane(*dst, c, r);
        }
        self.store_lanes_zeroed_above(*dst, n);
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_fma(
        &mut self,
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
    ) -> bool {
        // FMA via the shared helper (fused single-rounding, jit == interp). `alt_sign`
        // selects the vfmaddsub/vfmsubadd per-lane sign family.
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let xv = self.iconst(*x as u64);
        let yv = self.iconst(*y as u64);
        let zv = self.iconst(*z as u64);
        let pf = self.iconst(matches!(prec, FPrec::F64) as u64);
        let sc = self.iconst(*scalar as u64);
        let np = self.iconst(*neg_prod as u64);
        let na = self.iconst(*neg_add as u64);
        let by = self.iconst(*bytes as u64);
        let alt = self.iconst(*alt_sign as u64);
        let k = self.iconst(writemask.unwrap_or(0) as u64);
        let masked = self.iconst(writemask.is_some() as u64);
        let z = self.iconst(*zeroing as u64);
        self.call_helper(
            self.helpers.fma,
            &[cpu, d, xv, yv, zv, pf, sc, np, na, by, alt, k, masked, z],
        );
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_fma_m(
        &mut self,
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
    ) -> bool {
        // Memory-source FMA via the fault-capable helper (flush GPRs, trap on
        // unmapped load). Vector state is memory-backed. `alt_sign` = vfmaddsub/subadd.
        let cpu = self.cpu;
        let mem = self.mem;
        let base = self.val(*addr);
        self.defer_mmio(
            base,
            if *scalar {
                if matches!(prec, FPrec::F64) {
                    8
                } else {
                    4
                }
            } else {
                *bytes as u8
            },
        );
        let d = self.iconst(*dst as u64);
        let xv = self.iconst(*x as u64);
        let yv = self.iconst(*y as u64);
        let zv = self.iconst(*z as u64);
        let mr = self.iconst(*mem_role as u64);
        let pf = self.iconst(matches!(prec, FPrec::F64) as u64);
        let sc = self.iconst(*scalar as u64);
        let np = self.iconst(*neg_prod as u64);
        let na = self.iconst(*neg_add as u64);
        let by = self.memory_helper_bytes(*bytes);
        let alt = self.iconst(*alt_sign as u64);
        let cur = self.iconst(self.cur_addr);
        let k = self.iconst(writemask.unwrap_or(0) as u64);
        let masked = self.iconst(writemask.is_some() as u64);
        let z = self.iconst(*zeroing as u64);
        self.flush_gprs();
        let inst = self.call_memory_helper(
            self.helpers.fma_mem,
            &[
                cpu, mem, d, xv, yv, zv, base, mr, pf, sc, np, na, by, alt, cur, k, masked, z,
            ],
            Some(GuestAccessKind::Read),
        );
        self.trap_if_unmapped(inst);
        false
    }

    // --- EVEX lane broadcast. Register → `broadcast_lane` helper; memory → the
    // fault-capable `broadcast_lane_mem` helper (loads the chunk, traps on unmapped). ---

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_broadcast_lane(
        &mut self,
        dst: &u8,
        src: &u8,
        chunk: &u8,
        elem: &u8,
        dst_width: &u16,
        writemask: &Option<u8>,
        zeroing: &bool,
    ) -> bool {
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let s = self.iconst(*src as u64);
        let ch = self.iconst(*chunk as u64);
        let el = self.iconst(*elem as u64);
        let dw = self.iconst(*dst_width as u64);
        let k = self.iconst(writemask.unwrap_or(0) as u64);
        let masked = self.iconst(writemask.is_some() as u64);
        let z = self.iconst(*zeroing as u64);
        self.call_helper(
            self.helpers.broadcast_lane,
            &[cpu, d, s, ch, el, dw, k, masked, z],
        );
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_v_broadcast_lane_m(
        &mut self,
        dst: &u8,
        addr: &Val,
        chunk: &u8,
        elem: &u8,
        dst_width: &u16,
        writemask: &Option<u8>,
        zeroing: &bool,
    ) -> bool {
        let cpu = self.cpu;
        let mem = self.mem;
        let base = self.val(*addr);
        self.defer_mmio(base, *chunk);
        let d = self.iconst(*dst as u64);
        let ch = self.iconst(*chunk as u64);
        let el = self.iconst(*elem as u64);
        let dw = self.iconst(*dst_width as u64);
        let k = self.iconst(writemask.unwrap_or(0) as u64);
        let masked = self.iconst(writemask.is_some() as u64);
        let z = self.iconst(*zeroing as u64);
        let cur = self.iconst(self.cur_addr);
        self.flush_gprs();
        let inst = self.call_memory_helper(
            self.helpers.broadcast_lane_mem,
            &[cpu, mem, d, base, ch, el, dw, k, masked, z, cur],
            Some(GuestAccessKind::Read),
        );
        self.trap_if_unmapped(inst);
        false
    }

    // --- AES-NI. Register form → `aes` helper; memory form loads the 128-bit operand
    // natively (checked_addr traps on unmapped) then calls `aes_mem`. ---

    pub(crate) fn emit_v_aes(&mut self, dst: &u8, a: &u8, b: &u8, op: &AesOp) -> bool {
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let bv = self.iconst(*b as u64);
        let o = self.iconst(*op as u64);
        let im = self.iconst(0);
        self.call_helper(self.helpers.aes, &[cpu, d, av, bv, o, im]);
        false
    }

    pub(crate) fn emit_v_aes_m(&mut self, dst: &u8, a: &u8, addr: &Val, op: &AesOp) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, 16, 0);
        let lo = self.gload(types::I64, host, 0);
        let hi = self.gload(types::I64, host, 8);
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let o = self.iconst(*op as u64);
        let im = self.iconst(0);
        self.call_helper(self.helpers.aes_mem, &[cpu, d, av, lo, hi, o, im]);
        false
    }

    pub(crate) fn emit_v_aes_imc(&mut self, dst: &u8, src: &u8) -> bool {
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let sv = self.iconst(*src as u64);
        let o = self.iconst(4); // imc
        let z = self.iconst(0);
        self.call_helper(self.helpers.aes, &[cpu, d, sv, z, o, z]);
        false
    }

    pub(crate) fn emit_v_aes_imc_m(&mut self, dst: &u8, addr: &Val) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, 16, 0);
        let lo = self.gload(types::I64, host, 0);
        let hi = self.gload(types::I64, host, 8);
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let z = self.iconst(0);
        let o = self.iconst(4); // imc
        self.call_helper(self.helpers.aes_mem, &[cpu, d, z, lo, hi, o, z]);
        false
    }

    pub(crate) fn emit_v_aes_keygen(&mut self, dst: &u8, src: &u8, imm: &u8) -> bool {
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let sv = self.iconst(*src as u64);
        let o = self.iconst(5); // keygen
        let im = self.iconst(*imm as u64);
        let z = self.iconst(0);
        self.call_helper(self.helpers.aes, &[cpu, d, sv, z, o, im]);
        false
    }

    pub(crate) fn emit_v_aes_keygen_m(&mut self, dst: &u8, addr: &Val, imm: &u8) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, 16, 0);
        let lo = self.gload(types::I64, host, 0);
        let hi = self.gload(types::I64, host, 8);
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let z = self.iconst(0);
        let o = self.iconst(5); // keygen
        let im = self.iconst(*imm as u64);
        self.call_helper(self.helpers.aes_mem, &[cpu, d, z, lo, hi, o, im]);
        false
    }

    // --- SHA-NI. Register form → `sha` helper; memory form loads the 128-bit op2
    // natively (checked_addr traps on unmapped) then calls `sha_mem`. `sha256rnds2`
    // reads xmm0 implicitly inside the helper. ---

    pub(crate) fn emit_v_sha(&mut self, dst: &u8, a: &u8, b: &u8, imm: &u8, op: &ShaOp) -> bool {
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let bv = self.iconst(*b as u64);
        let o = self.iconst(*op as u64);
        let im = self.iconst(*imm as u64);
        self.call_helper(self.helpers.sha, &[cpu, d, av, bv, o, im]);
        false
    }

    pub(crate) fn emit_v_sha_m(
        &mut self,
        dst: &u8,
        a: &u8,
        addr: &Val,
        imm: &u8,
        op: &ShaOp,
    ) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, 16, 0);
        let lo = self.gload(types::I64, host, 0);
        let hi = self.gload(types::I64, host, 8);
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let o = self.iconst(*op as u64);
        let im = self.iconst(*imm as u64);
        self.call_helper(self.helpers.sha_mem, &[cpu, d, av, lo, hi, o, im]);
        false
    }

    // --- GFNI. Register form → `gfni` helper; memory form loads the 128-bit op2
    // natively (checked_addr traps on unmapped) then calls `gfni_mem`. ---

    pub(crate) fn emit_v_gfni(&mut self, dst: &u8, a: &u8, b: &u8, imm: &u8, op: &GfniOp) -> bool {
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let bv = self.iconst(*b as u64);
        let o = self.iconst(*op as u64);
        let im = self.iconst(*imm as u64);
        self.call_helper(self.helpers.gfni, &[cpu, d, av, bv, o, im]);
        false
    }

    pub(crate) fn emit_v_gfni_m(
        &mut self,
        dst: &u8,
        a: &u8,
        addr: &Val,
        imm: &u8,
        op: &GfniOp,
    ) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, 16, 0);
        let lo = self.gload(types::I64, host, 0);
        let hi = self.gload(types::I64, host, 8);
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let o = self.iconst(*op as u64);
        let im = self.iconst(*imm as u64);
        self.call_helper(self.helpers.gfni_mem, &[cpu, d, av, lo, hi, o, im]);
        false
    }

    // --- PCLMULQDQ. Register form → `pclmul` helper; memory form loads the 128-bit op2
    // natively (checked_addr traps on unmapped) then calls `pclmul_mem`. ---

    pub(crate) fn emit_v_pclmul(&mut self, dst: &u8, a: &u8, b: &u8, imm: &u8) -> bool {
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let bv = self.iconst(*b as u64);
        let im = self.iconst(*imm as u64);
        self.call_helper(self.helpers.pclmul, &[cpu, d, av, bv, im]);
        false
    }

    pub(crate) fn emit_v_pclmul_m(&mut self, dst: &u8, a: &u8, addr: &Val, imm: &u8) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, 16, 0);
        let lo = self.gload(types::I64, host, 0);
        let hi = self.gload(types::I64, host, 8);
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let im = self.iconst(*imm as u64);
        self.call_helper(self.helpers.pclmul_mem, &[cpu, d, av, lo, hi, im]);
        false
    }

    // Physical MM slots: SDM Vol 3A §15.2.
    pub(crate) fn emit_movq2dq(&mut self, dst: &u8, src_mm: &u8) -> bool {
        let lo = self.mmx_read(*src_mm);
        let v = self.builder.ins().uextend(types::I128, lo);
        self.store_xmm(*dst, v);
        false
    }

    pub(crate) fn emit_movdq2q(&mut self, dst_mm: &u8, src_xmm: &u8) -> bool {
        let v = self.load_xmm(*src_xmm);
        let lo = self.builder.ins().ireduce(types::I64, v);
        self.mmx_write(*dst_mm, lo);
        false
    }

    // --- SSSE3 psign. Pure element-wise codegen (no helper):
    // `dst[i] = ctrl[i] < 0 ? -src[i] : (ctrl[i] == 0 ? 0 : src[i])`. ---

    /// Emit the psign transform on two i128 values at `lane`-byte granularity, returning
    /// the i128 result. Built from vector `icmp` masks + `bitselect`: pick `-src` where
    /// `ctrl < 0`, then zero where `ctrl == 0`, else keep `src`.
    pub(super) fn emit_psign(&mut self, src: Value, ctrl: Value, lane: u8) -> Value {
        let ty = match lane {
            1 => types::I8X16,
            2 => types::I16X8,
            _ => types::I32X4,
        };
        let s = self.bitcast_v(src, ty);
        let c = self.bitcast_v(ctrl, ty);
        let zero = self.builder.ins().iconst(ty.lane_type(), 0);
        let zeros = self.builder.ins().splat(ty, zero);
        let neg = self.builder.ins().ineg(s);
        let ltz = self.builder.ins().icmp(IntCC::SignedLessThan, c, zeros);
        let pick = self.builder.ins().bitselect(ltz, neg, s);
        let eqz = self.builder.ins().icmp(IntCC::Equal, c, zeros);
        let r = self.builder.ins().bitselect(eqz, zeros, pick);
        self.bitcast_i128(r)
    }

    pub(crate) fn emit_v_psign(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        lane: &u8,
        bytes: &u16,
    ) -> bool {
        // psign is element-wise → apply per 128-bit lane over `bytes` (16 or 32).
        let n = *bytes as usize / 16;
        for i in 0..n {
            let (src, ctrl) = (self.load_lane(*a, i), self.load_lane(*b, i));
            let r = self.emit_psign(src, ctrl, *lane);
            self.store_lane(*dst, i, r);
        }
        false
    }

    pub(crate) fn emit_v_psign_m(
        &mut self,
        dst: &u8,
        a: &u8,
        addr: &Val,
        lane: &u8,
        bytes: &u16,
    ) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, *bytes as u8, 0);
        let n = *bytes as usize / 16;
        let mut results = Vec::with_capacity(n);
        for i in 0..n {
            let ctrl = self.gload(types::I128, host, (i * 16) as i32);
            let src = self.load_lane(*a, i);
            let r = self.emit_psign(src, ctrl, *lane);
            results.push(r);
        }
        for (i, r) in results.into_iter().enumerate() {
            self.store_lane(*dst, i, r);
        }
        false
    }

    pub(crate) fn emit_v_pack_wide(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        from_elem: &u8,
        signed: &bool,
        bytes: &u16,
    ) -> bool {
        // Saturating pack via the shared helper (cold, jit == interp).
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let bv = self.iconst(*b as u64);
        let fe = self.iconst(*from_elem as u64);
        let sg = self.iconst(*signed as u64);
        let by = self.iconst(*bytes as u64);
        self.call_helper(self.helpers.vpack, &[cpu, d, av, bv, fe, sg, by]);
        false
    }

    pub(crate) fn emit_v_pack_wide_m(
        &mut self,
        dst: &u8,
        a: &u8,
        addr: &Val,
        from_elem: &u8,
        signed: &bool,
        bytes: &u16,
    ) -> bool {
        let bv = self.load_vector_operand(*addr, *bytes);
        for (i, b) in bv.into_iter().enumerate() {
            let (lo, hi) = self.builder.ins().isplit(b);
            let d = self.iconst(u64::from(*dst));
            let av = self.iconst(u64::from(*a));
            let fe = self.iconst(u64::from(*from_elem));
            let sg = self.iconst(u64::from(*signed));
            let lane = self.iconst(i as u64);
            self.call_helper(
                self.helpers.vpack_mem,
                &[self.cpu, d, av, lo, hi, fe, sg, lane],
            );
        }
        false
    }

    pub(crate) fn emit_v_pmaddwd(&mut self, dst: &u8, a: &u8, b: &u8) -> bool {
        // pmaddwd via the shared helper (cold, jit == interp): the pairwise multiply-add
        // needs a deinterleaving horizontal add that has no clean cross-arch Cranelift
        // lowering, so route through the interpreter's exec_pmaddwd.
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let bv = self.iconst(*b as u64);
        self.call_helper(self.helpers.pmaddwd, &[cpu, d, av, bv]);
        false
    }

    /// VEX `vpmaddwd`/`vpmaddubsw` register form: width-generic multiply-add via the
    /// shared `exec_v_pmadd` helper (cold, jit == interp — same deinterleave/saturate
    /// reasoning as pmaddwd). `ubsw` picks the byte-pair form, `bytes` the width (16/32).
    pub(crate) fn emit_v_pmadd(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        ubsw: &bool,
        bytes: &u16,
    ) -> bool {
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let bv = self.iconst(*b as u64);
        let ub = self.iconst(*ubsw as u64);
        let by = self.iconst(*bytes as u64);
        self.call_helper(self.helpers.vpmadd, &[cpu, d, av, bv, ub, by]);
        false
    }

    /// VEX `vpmaddwd`/`vpmaddubsw` memory form: pmadd is per-128-bit-lane, so load each
    /// 128-bit half of `[addr]` inline (fault-checked in JIT code) and call the shared
    /// per-lane helper `exec_v_pmadd_mem_lane` for each. VEX.128 upper-zeroing is a
    /// following `VZeroUpper`.
    pub(crate) fn emit_v_pmadd_m(
        &mut self,
        dst: &u8,
        a: &u8,
        addr: &Val,
        ubsw: &bool,
        bytes: &u16,
    ) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, *bytes as u8, 0);
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let ub = self.iconst(*ubsw as u64);
        // Low 128-bit lane (passed as two i64 halves, like vpack_mem).
        let llo = self.gload(types::I64, host, 0);
        let lhi = self.gload(types::I64, host, 8);
        let high = if *bytes == 32 {
            Some((
                self.gload(types::I64, host, 16),
                self.gload(types::I64, host, 24),
            ))
        } else {
            None
        };
        let half0 = self.iconst(0);
        self.call_helper(self.helpers.vpmadd_mem, &[cpu, d, av, llo, lhi, ub, half0]);
        if let Some((hlo, hhi)) = high {
            let half1 = self.iconst(1);
            self.call_helper(self.helpers.vpmadd_mem, &[cpu, d, av, hlo, hhi, ub, half1]);
        }
        false
    }

    pub(crate) fn emit_v_shuffle32_wide(
        &mut self,
        dst: &u8,
        a: &u8,
        imm: &u8,
        bytes: &u16,
        writemask: &Option<u8>,
        zeroing: &bool,
    ) -> bool {
        // EVEX/VEX-256 per-lane dword shuffle via the shared helper (jit==interp).
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let im = self.iconst(*imm as u64);
        let by = self.iconst(*bytes as u64);
        let k = self.iconst(writemask.unwrap_or(0) as u64);
        let masked = self.iconst(writemask.is_some() as u64);
        let z = self.iconst(*zeroing as u64);
        self.call_helper(
            self.helpers.vshuffle32_wide,
            &[cpu, d, av, im, by, k, masked, z],
        );
        false
    }

    pub(crate) fn emit_v_move_half(
        &mut self,
        dst: &u8,
        src: &u8,
        dst_high: &bool,
        src_high: &bool,
    ) -> bool {
        let (xs, xd) = (self.load_xmm(*src), self.load_xmm(*dst));
        let sv = self.bitcast_v(xs, types::I64X2);
        let s = self.builder.ins().extractlane(sv, *src_high as u8);
        let dv = self.bitcast_v(xd, types::I64X2);
        let r = self.builder.ins().insertlane(dv, s, *dst_high as u8);
        let r = self.bitcast_i128(r);
        self.store_xmm(*dst, r);
        false
    }

    pub(crate) fn emit_v_load_half(
        &mut self,
        dst: &u8,
        src1: &u8,
        addr: &Val,
        high: &bool,
    ) -> bool {
        let a = self.val(*addr);
        let host = self.checked_addr(a, 8, 0);
        let v = self.gload(types::I64, host, 0);
        let xd = self.load_xmm(*src1);
        let dv = self.bitcast_v(xd, types::I64X2);
        let r = self.builder.ins().insertlane(dv, v, *high as u8);
        let r = self.bitcast_i128(r);
        self.store_xmm(*dst, r);
        false
    }

    pub(crate) fn emit_v_store_half(&mut self, addr: &Val, src: &u8, high: &bool) -> bool {
        let a = self.val(*addr);
        let host = self.checked_addr(a, 8, 1);
        let xs = self.load_xmm(*src);
        let sv = self.bitcast_v(xs, types::I64X2);
        let s = self.builder.ins().extractlane(sv, *high as u8);
        self.gstore(s, host, 0);
        self.note_store(a, 8);
        false
    }

    pub(crate) fn emit_v_extract_w(&mut self, dst: &u32, src: &u8, index: &u8) -> bool {
        let x = self.load_xmm(*src);
        let vec = self.bitcast_v(x, types::I16X8);
        let w = self.builder.ins().extractlane(vec, *index & 7);
        let r = self.builder.ins().uextend(types::I64, w);
        self.set(*dst, r);
        false
    }

    pub(crate) fn emit_v_extract_lane(
        &mut self,
        dst: &u32,
        src: &u8,
        index: &u8,
        size: &u8,
    ) -> bool {
        let x = self.load_xmm(*src);
        let (ty, lanes) = match size {
            1 => (types::I8X16, 16),
            2 => (types::I16X8, 8),
            4 => (types::I32X4, 4),
            _ => (types::I64X2, 2),
        };
        let vec = self.bitcast_v(x, ty);
        let lane = self.builder.ins().extractlane(vec, *index % lanes);
        let r = if *size == 8 {
            lane
        } else {
            self.builder.ins().uextend(types::I64, lane)
        };
        self.set(*dst, r);
        false
    }

    pub(crate) fn emit_v_move_mask_b(&mut self, dst: &u32, src: &u8) -> bool {
        let x = self.load_xmm(*src);
        let v = self.bitcast_v(x, types::I8X16);
        let mask = self.builder.ins().vhigh_bits(types::I32, v);
        let r = self.builder.ins().uextend(types::I64, mask);
        self.set(*dst, r);
        false
    }

    /// movmskps/movmskpd: pack the per-lane sign bits of the packed floats in `src` into
    /// the low bits of GPR `dst` (upper zeroed). `elem` = 4 (ps) or 8 (pd);
    /// `vhigh_bits` on the matching lane type does exactly this.
    pub(crate) fn emit_v_move_mask_fp(
        &mut self,
        dst: &u32,
        src: &u8,
        elem: &u8,
        bytes: &u16,
    ) -> bool {
        // The 256-bit form ORs in the high lane's mask, shifted up by the per-128-lane
        // bit count (4 for ps, 2 for pd).
        let per_lane = 16 / *elem as u32; // 4 (ps) or 2 (pd)
        let lo = self.load_xmm(*src);
        let vlo = self.bitcast_v(lo, vec_ty(*elem));
        let mlo = self.builder.ins().vhigh_bits(types::I32, vlo);
        let mut r = self.builder.ins().uextend(types::I64, mlo);
        if *bytes == 32 {
            let hi = self.load_ymm_hi(*src);
            let vhi = self.bitcast_v(hi, vec_ty(*elem));
            let mhi = self.builder.ins().vhigh_bits(types::I32, vhi);
            let mhi64 = self.builder.ins().uextend(types::I64, mhi);
            let shifted = self.builder.ins().ishl_imm_s(mhi64, per_lane as i64);
            r = self.builder.ins().bor(r, shifted);
        }
        self.set(*dst, r);
        false
    }

    pub(crate) fn emit_v_zero_upper(&mut self, reg: &u8) -> bool {
        // A 128-bit write zeroes bits 511:128, not 255:128 — clear both zmm_hi halves as
        // well, matching `exec_v_zero_upper` in the interpreter and `emit_v_zero_upper_all`
        // below. Clearing only ymm_hi would leave bits 511:256 of a previously-dirtied ZMM
        // observable under the JIT alone, and no differential test catches that: it needs a
        // dirty zmm_hi BEFORE a VEX.128 write, which nothing in the corpus sets up.
        let z128 = self.zero_i128();
        self.store_ymm_hi_zero(*reg);
        self.store_zmm_hi(*reg, 0, z128);
        self.store_zmm_hi(*reg, 1, z128);
        false
    }

    pub(crate) fn emit_v_zero_upper_all(&mut self, clear_low: bool) -> bool {
        let zero = clear_low.then(|| self.builder.ins().iconst(types::I64, 0));
        let z128 = self.zero_i128();
        for r in 0..16u8 {
            // vzeroupper/vzeroall zero bits 511:128 — clear ymm_hi (255:128) and
            // both zmm_hi halves (511:256) so JIT matches the interp oracle.
            self.store_ymm_hi_zero(r);
            self.store_zmm_hi(r, 0, z128);
            self.store_zmm_hi(r, 1, z128);
            // vzeroall also zeros the low 128 bits (xmm); vzeroupper preserves them.
            if let Some(z) = zero {
                let off = self.offsets.xmm(r as usize);
                self.builder
                    .ins()
                    .store(MemFlagsData::trusted(), z, self.cpu, off);
                self.builder
                    .ins()
                    .store(MemFlagsData::trusted(), z, self.cpu, off + 8);
            }
        }
        false
    }

    pub(crate) fn emit_v_pshufb(&mut self, dst: &u8, a: &u8, idx: &u8) -> bool {
        let (xa, xi) = (self.load_xmm(*a), self.load_xmm(*idx));
        let r = self.emit_pshufb(xa, xi);
        self.store_xmm(*dst, r);
        false
    }

    pub(crate) fn emit_v_pshufb_m(&mut self, dst: &u8, src1: &u8, addr: &Val) -> bool {
        let a = self.val(*addr);
        let host = self.checked_addr(a, 16, 0);
        let iv = self.gload(types::I128, host, 0);
        let xd = self.load_xmm(*src1);
        let r = self.emit_pshufb(xd, iv);
        self.store_xmm(*dst, r);
        false
    }

    pub(crate) fn emit_v_alignr(&mut self, dst: &u8, a: &u8, src: &u8, imm: &u8) -> bool {
        let (xa, xs) = (self.load_xmm(*a), self.load_xmm(*src));
        let r = self.emit_palignr(xa, xs, *imm);
        self.store_xmm(*dst, r);
        false
    }

    pub(crate) fn emit_v_alignr_m(
        &mut self,
        dst: &u8,
        a: &u8,
        addr: &Val,
        imm: &u8,
        bytes: &u16,
    ) -> bool {
        let bv = self.load_vector_operand(*addr, *bytes);
        for (i, b) in bv.into_iter().enumerate() {
            let av = self.load_lane(*a, i);
            let r = self.emit_palignr(av, b, *imm);
            self.store_lane(*dst, i, r);
        }
        if *bytes > 16 {
            self.store_lanes_zeroed_above(*dst, usize::from(*bytes) / 16);
        }
        false
    }

    pub(crate) fn emit_v_shufps(&mut self, dst: &u8, a: &u8, b: &u8, imm: &u8) -> bool {
        let mut mask = [0u8; 16];
        for i in 0..4 {
            let sel = ((imm >> (2 * i)) & 3) as usize;
            let base = if i < 2 { sel * 4 } else { 16 + sel * 4 };
            for j in 0..4 {
                mask[i * 4 + j] = (base + j) as u8;
            }
        }
        let (xa, xb) = (self.load_xmm(*a), self.load_xmm(*b));
        let va = self.bitcast_v(xa, types::I8X16);
        let vb = self.bitcast_v(xb, types::I8X16);
        let r = self.shuffle(va, vb, mask);
        let r = self.bitcast_i128(r);
        self.store_xmm(*dst, r);
        false
    }

    /// As [`emit_v_shufps`] but src2 is a 128-bit memory operand. Lanes 0,1 come from `a`,
    /// lanes 2,3 from `[addr]`, per the imm8. `a` is loaded before `dst` is stored, so `a`
    /// aliasing `dst` is safe; a fault on the load traps via `checked_addr`.
    pub(crate) fn emit_v_shufps_m(&mut self, dst: &u8, a: &u8, addr: &Val, imm: &u8) -> bool {
        let mut mask = [0u8; 16];
        for i in 0..4 {
            let sel = ((imm >> (2 * i)) & 3) as usize;
            let base = if i < 2 { sel * 4 } else { 16 + sel * 4 };
            for j in 0..4 {
                mask[i * 4 + j] = (base + j) as u8;
            }
        }
        let addr_base = self.val(*addr);
        let host = self.checked_addr(addr_base, 16, 0);
        let memv = self.gload(types::I128, host, 0);
        let xa = self.load_xmm(*a);
        let va = self.bitcast_v(xa, types::I8X16);
        let vb = self.bitcast_v(memv, types::I8X16);
        let r = self.shuffle(va, vb, mask);
        let r = self.bitcast_i128(r);
        self.store_xmm(*dst, r);
        false
    }

    pub(crate) fn emit_v_shuffle16(
        &mut self,
        dst: &u8,
        a: &u8,
        imm: &u8,
        high: &bool,
        bytes: &u16,
    ) -> bool {
        let n = *bytes as usize / 16;
        for c in 0..n {
            let x = self.load_lane(*a, c);
            let r = self.shuffle16_value(x, *imm, *high);
            self.store_lane(*dst, c, r);
        }
        if n > 1 {
            self.store_lanes_zeroed_above(*dst, n);
        }
        false
    }

    fn shuffle16_value(&mut self, x: Value, imm: u8, high: bool) -> Value {
        // The imm8 shuffles the low/high 4 words within EACH 128-bit lane independently —
        // NOT cross-lane. Same mask per lane.
        let mut mask = [0u8; 16];
        for (b, m) in mask.iter_mut().enumerate() {
            *m = b as u8; // identity for the untouched half
        }
        let base: usize = if high { 8 } else { 0 };
        for i in 0..4 {
            let sel = ((imm >> (2 * i)) & 3) as usize;
            mask[base + i * 2] = (base + sel * 2) as u8;
            mask[base + i * 2 + 1] = (base + sel * 2 + 1) as u8;
        }
        let va = self.bitcast_v(x, types::I8X16);
        let r = self.shuffle(va, va, mask);
        self.bitcast_i128(r)
    }

    pub(crate) fn emit_v_shuffle16_m(
        &mut self,
        dst: &u8,
        addr: &Val,
        imm: &u8,
        high: &bool,
    ) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, 16, 0);
        let x = self.gload(types::I128, host, 0);
        let r = self.shuffle16_value(x, *imm, *high);
        self.store_xmm(*dst, r);
        false
    }

    pub(crate) fn emit_v_unpack_low(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        lane: &u8,
        high: &bool,
    ) -> bool {
        let mask = unpack_low_mask(*lane, *high);
        let (xa, xb) = (self.load_xmm(*a), self.load_xmm(*b));
        let va = self.bitcast_v(xa, types::I8X16);
        let vb = self.bitcast_v(xb, types::I8X16);
        let r = self.shuffle(va, vb, mask);
        let r = self.bitcast_i128(r);
        self.store_xmm(*dst, r);
        false
    }

    pub(crate) fn emit_v_unpack_low_m(
        &mut self,
        dst: &u8,
        a: &u8,
        addr: &Val,
        lane: &u8,
        high: &bool,
    ) -> bool {
        // Source 1 is `a` (explicit, §16 — not pre-copied into `dst`, which would write
        // the destination before this load can fault); the second source is the 128-bit
        // memory operand (faults trap on the load).
        let base = self.val(*addr);
        let host = self.checked_addr(base, 16, 0);
        let memv = self.gload(types::I128, host, 0);
        let mask = unpack_low_mask(*lane, *high);
        let xa = self.load_xmm(*a);
        let va = self.bitcast_v(xa, types::I8X16);
        let vb = self.bitcast_v(memv, types::I8X16);
        let r = self.shuffle(va, vb, mask);
        let r = self.bitcast_i128(r);
        self.store_xmm(*dst, r);
        false
    }

    pub(crate) fn emit_v_pack_us_w_b(&mut self, dst: &u8, a: &u8, b: &u8) -> bool {
        let (xa, xb) = (self.load_xmm(*a), self.load_xmm(*b));
        let va = self.bitcast_v(xa, types::I16X8);
        let vb = self.bitcast_v(xb, types::I16X8);
        let c255 = self.builder.ins().iconst(types::I16, 255);
        let hi = self.builder.ins().splat(types::I16X8, c255);
        let c0 = self.builder.ins().iconst(types::I16, 0);
        let lo = self.builder.ins().splat(types::I16X8, c0);
        // Clamp each i16 lane to [0,255], then take the low byte of each
        // (uunarrow isn't lowered on x64, but the clamped value fits a byte).
        let ac = {
            let m = self.builder.ins().smin(va, hi);
            self.builder.ins().smax(m, lo)
        };
        let bc = {
            let m = self.builder.ins().smin(vb, hi);
            self.builder.ins().smax(m, lo)
        };
        let (aci, bci) = (self.bitcast_i128(ac), self.bitcast_i128(bc));
        let ab = self.bitcast_v(aci, types::I8X16);
        let bb = self.bitcast_v(bci, types::I8X16);
        let mask = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30];
        let packed = self.shuffle(ab, bb, mask);
        let r = self.bitcast_i128(packed);
        self.store_xmm(*dst, r);
        false
    }

    pub(crate) fn emit_v_insert_w(&mut self, dst: &u8, src: &Val, index: &u8) -> bool {
        let x = self.load_xmm(*dst);
        let vec = self.bitcast_v(x, types::I16X8);
        let val = self.val(*src);
        let v16 = self.builder.ins().ireduce(types::I16, val);
        let r = self.builder.ins().insertlane(vec, v16, *index & 7);
        let r = self.bitcast_i128(r);
        self.store_xmm(*dst, r);
        false
    }

    pub(crate) fn emit_v_insert_lane(
        &mut self,
        dst: &u8,
        base: &u8,
        src: &Val,
        index: &u8,
        size: &u8,
    ) -> bool {
        let vty = match size {
            1 => types::I8X16,
            2 => types::I16X8,
            4 => types::I32X4,
            _ => types::I64X2,
        };
        let x = self.load_xmm(*base);
        let vec = self.bitcast_v(x, vty);
        let val = self.val(*src);
        let ev = self.narrow(val, *size);
        let lanes = 16 / *size;
        let r = self.builder.ins().insertlane(vec, ev, *index % lanes);
        let r = self.bitcast_i128(r);
        self.store_xmm(*dst, r);
        false
    }

    pub(crate) fn emit_v_float_mov(&mut self, dst: &u8, a: &u8, src: &u8, prec: &FPrec) -> bool {
        // Merge the low lane preserving `a`'s upper bytes (integer lane insert).
        let lty = lane_int_vec_ty(*prec);
        let (xa, xs) = (self.load_xmm(*a), self.load_xmm(*src));
        let dv = self.bitcast_v(xa, lty);
        let sv = self.bitcast_v(xs, lty);
        let s0 = self.builder.ins().extractlane(sv, 0);
        let r = self.builder.ins().insertlane(dv, s0, 0);
        let r = self.bitcast_i128(r);
        self.store_xmm(*dst, r);
        false
    }

    pub(crate) fn emit_v_float_bin(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        op: &FloatBinOp,
        prec: &FPrec,
        scalar: &bool,
    ) -> bool {
        let fty = float_vec_ty(*prec);
        let (xa, xb) = (self.load_xmm(*a), self.load_xmm(*b));
        let va = self.bitcast_v(xa, fty);
        let vb = self.bitcast_v(xb, fty);
        let r = if *scalar {
            let x = self.builder.ins().extractlane(va, 0);
            let y = self.builder.ins().extractlane(vb, 0);
            let z = self.emit_fbin(x, y, *op);
            self.builder.ins().insertlane(va, z, 0)
        } else {
            self.emit_fbin(va, vb, *op)
        };
        let r = self.bitcast_i128(r);
        self.store_xmm(*dst, r);
        false
    }

    pub(crate) fn emit_v_float_bin_m(
        &mut self,
        dst: &u8,
        src1: &u8,
        addr: &Val,
        op: &FloatBinOp,
        prec: &FPrec,
        scalar: &bool,
    ) -> bool {
        let a = self.val(*addr);
        let fty = float_vec_ty(*prec);
        let xd = self.load_xmm(*src1);
        let vd = self.bitcast_v(xd, fty);
        let r = if *scalar {
            let host = self.checked_addr(a, prec.bytes(), 0);
            let y = self.gload(scalar_fty(*prec), host, 0);
            let x = self.builder.ins().extractlane(vd, 0);
            let z = self.emit_fbin(x, y, *op);
            self.builder.ins().insertlane(vd, z, 0)
        } else {
            let host = self.checked_addr(a, 16, 0);
            let memv = self.gload(types::I128, host, 0);
            let vb = self.bitcast_v(memv, fty);
            self.emit_fbin(vd, vb, *op)
        };
        let r = self.bitcast_i128(r);
        self.store_xmm(*dst, r);
        false
    }

    // --- 256-bit VEX packed float: each 128-bit half lowered with the same
    // primitives as the VEX.128 path; VEX.256 writes the WHOLE register (xmm low + ymm_hi),
    // no upper-zeroing. Non-destructive ops load both source halves before storing dst. ---

    /// 256-bit `v{add,sub,mul,div,min,max}{ps,pd}` (register src2).
    pub(crate) fn emit_v_float_bin256(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        op: &FloatBinOp,
        prec: &FPrec,
    ) -> bool {
        let fty = float_vec_ty(*prec);
        // Load both source halves before writing dst so a src aliasing dst is safe.
        let (xa, xb) = (self.load_xmm(*a), self.load_xmm(*b));
        let (ya, yb) = (self.load_ymm_hi(*a), self.load_ymm_hi(*b));
        let (va, vb) = (self.bitcast_v(xa, fty), self.bitcast_v(xb, fty));
        let rlo = self.emit_fbin(va, vb, *op);
        let rlo = self.bitcast_i128(rlo);
        self.store_xmm(*dst, rlo);
        let (va, vb) = (self.bitcast_v(ya, fty), self.bitcast_v(yb, fty));
        let rhi = self.emit_fbin(va, vb, *op);
        let rhi = self.bitcast_i128(rhi);
        self.store_ymm_hi(*dst, rhi);
        false
    }

    /// 256-bit `v{add,…}{ps,pd}` with a 32-byte memory src2.
    pub(crate) fn emit_v_float_bin256_m(
        &mut self,
        dst: &u8,
        a: &u8,
        addr: &Val,
        op: &FloatBinOp,
        prec: &FPrec,
    ) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, 32, 0);
        let (mlo, mhi) = (
            self.gload(types::I128, host, 0),
            self.gload(types::I128, host, 16),
        );
        let fty = float_vec_ty(*prec);
        let (xa, ya) = (self.load_xmm(*a), self.load_ymm_hi(*a));
        let (va, vb) = (self.bitcast_v(xa, fty), self.bitcast_v(mlo, fty));
        let rlo = self.emit_fbin(va, vb, *op);
        let rlo = self.bitcast_i128(rlo);
        self.store_xmm(*dst, rlo);
        let (va, vb) = (self.bitcast_v(ya, fty), self.bitcast_v(mhi, fty));
        let rhi = self.emit_fbin(va, vb, *op);
        let rhi = self.bitcast_i128(rhi);
        self.store_ymm_hi(*dst, rhi);
        false
    }

    /// 256-bit `vsqrt{ps,pd}` (register source).
    pub(crate) fn emit_v_float_unary256(
        &mut self,
        dst: &u8,
        src: &u8,
        op: &FloatUnOp,
        prec: &FPrec,
    ) -> bool {
        let fty = float_vec_ty(*prec);
        let (xs, ys) = (self.load_xmm(*src), self.load_ymm_hi(*src));
        let vlo = self.bitcast_v(xs, fty);
        let rlo = self.emit_funary(vlo, *op);
        let rlo = self.bitcast_i128(rlo);
        self.store_xmm(*dst, rlo);
        let vhi = self.bitcast_v(ys, fty);
        let rhi = self.emit_funary(vhi, *op);
        let rhi = self.bitcast_i128(rhi);
        self.store_ymm_hi(*dst, rhi);
        false
    }

    /// 256-bit `vsqrt{ps,pd}` with a 32-byte memory source.
    pub(crate) fn emit_v_float_unary256_m(
        &mut self,
        dst: &u8,
        addr: &Val,
        op: &FloatUnOp,
        prec: &FPrec,
    ) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, 32, 0);
        let (mlo, mhi) = (
            self.gload(types::I128, host, 0),
            self.gload(types::I128, host, 16),
        );
        let fty = float_vec_ty(*prec);
        let vlo = self.bitcast_v(mlo, fty);
        let rlo = self.emit_funary(vlo, *op);
        let rlo = self.bitcast_i128(rlo);
        self.store_xmm(*dst, rlo);
        let vhi = self.bitcast_v(mhi, fty);
        let rhi = self.emit_funary(vhi, *op);
        let rhi = self.bitcast_i128(rhi);
        self.store_ymm_hi(*dst, rhi);
        false
    }

    /// 256-bit lane-preserving `vcvt{dq2ps,ps2dq,tps2dq}` (register source).
    pub(crate) fn emit_v_packed_cvt256(
        &mut self,
        dst: &u8,
        src: &u8,
        kind: &PackedCvtKind,
    ) -> bool {
        let (xs, ys) = (self.load_xmm(*src), self.load_ymm_hi(*src));
        let rlo = self.packed_cvt_ps_dq_half(xs, kind);
        self.store_xmm(*dst, rlo);
        let rhi = self.packed_cvt_ps_dq_half(ys, kind);
        self.store_ymm_hi(*dst, rhi);
        false
    }

    /// 256-bit lane-preserving `vcvt{dq2ps,ps2dq,tps2dq}` with a 32-byte memory source.
    pub(crate) fn emit_v_packed_cvt256_m(
        &mut self,
        dst: &u8,
        addr: &Val,
        kind: &PackedCvtKind,
    ) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, 32, 0);
        let (mlo, mhi) = (
            self.gload(types::I128, host, 0),
            self.gload(types::I128, host, 16),
        );
        let rlo = self.packed_cvt_ps_dq_half(mlo, kind);
        self.store_xmm(*dst, rlo);
        let rhi = self.packed_cvt_ps_dq_half(mhi, kind);
        self.store_ymm_hi(*dst, rhi);
        false
    }

    /// One 128-bit lane group of a lane-preserving ps↔dq convert (i128 in → i128 out). Only
    /// the ps↔dq kinds reach here (the 256-bit lift restricts to those); the width-changing
    /// pd kinds are unreachable and panic to catch a mis-wire.
    fn packed_cvt_ps_dq_half(&mut self, x: Value, kind: &PackedCvtKind) -> Value {
        use PackedCvtKind::*;
        let r = match kind {
            Dq2Ps => {
                let iv = self.bitcast_v(x, types::I32X4);
                let f = self.builder.ins().fcvt_from_sint(types::F32X4, iv);
                self.bitcast_i128(f)
            }
            Ps2Dq | Tps2Dq => {
                let f = self.bitcast_v(x, types::F32X4);
                let f = self.daz(f);
                let f = if matches!(kind, Ps2Dq) {
                    self.round_mxcsr(f)
                } else {
                    f
                };
                let iv = self.float_to_int(f, types::I32X4, true, matches!(kind, Tps2Dq));
                self.bitcast_i128(iv)
            }
            _ => unreachable!("256-bit VPackedCvt256 only lifts the lane-preserving ps<->dq kinds"),
        };
        r
    }

    /// 256-bit `vshuf{ps,pd}` (register src2): per-128-lane dword shuffle, each half using its
    /// own byte mask (`imm_lo`/`imm_hi`; equal for vshufps).
    pub(crate) fn emit_v_shufps256(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        imm_lo: &u8,
        imm_hi: &u8,
    ) -> bool {
        let (xa, xb) = (self.load_xmm(*a), self.load_xmm(*b));
        let (ya, yb) = (self.load_ymm_hi(*a), self.load_ymm_hi(*b));
        let rlo = self.shufps_half(xa, xb, *imm_lo);
        self.store_xmm(*dst, rlo);
        let rhi = self.shufps_half(ya, yb, *imm_hi);
        self.store_ymm_hi(*dst, rhi);
        false
    }

    /// 256-bit `vshuf{ps,pd}` with a 32-byte memory src2.
    pub(crate) fn emit_v_shufps256_m(
        &mut self,
        dst: &u8,
        a: &u8,
        addr: &Val,
        imm_lo: &u8,
        imm_hi: &u8,
    ) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, 32, 0);
        let (mlo, mhi) = (
            self.gload(types::I128, host, 0),
            self.gload(types::I128, host, 16),
        );
        let (xa, ya) = (self.load_xmm(*a), self.load_ymm_hi(*a));
        let rlo = self.shufps_half(xa, mlo, *imm_lo);
        self.store_xmm(*dst, rlo);
        let rhi = self.shufps_half(ya, mhi, *imm_hi);
        self.store_ymm_hi(*dst, rhi);
        false
    }

    /// One 128-bit `shufps` lane (i128 `va`/`vb` in → i128 out) per the dword-expanded imm.
    fn shufps_half(&mut self, xa: Value, xb: Value, imm: u8) -> Value {
        let mut mask = [0u8; 16];
        for i in 0..4 {
            let sel = ((imm >> (2 * i)) & 3) as usize;
            let base = if i < 2 { sel * 4 } else { 16 + sel * 4 };
            for j in 0..4 {
                mask[i * 4 + j] = (base + j) as u8;
            }
        }
        let va = self.bitcast_v(xa, types::I8X16);
        let vb = self.bitcast_v(xb, types::I8X16);
        let r = self.shuffle(va, vb, mask);
        self.bitcast_i128(r)
    }

    /// 256-bit `vunpck{l,h}p{s,d}` (register src2): per-128-lane float interleave over both halves.
    pub(crate) fn emit_v_unpack256(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        lane: &u8,
        high: &bool,
    ) -> bool {
        let mask = unpack_low_mask(*lane, *high);
        let (xa, xb) = (self.load_xmm(*a), self.load_xmm(*b));
        let (ya, yb) = (self.load_ymm_hi(*a), self.load_ymm_hi(*b));
        let rlo = self.unpack_half(xa, xb, mask);
        self.store_xmm(*dst, rlo);
        let rhi = self.unpack_half(ya, yb, mask);
        self.store_ymm_hi(*dst, rhi);
        false
    }

    /// 256-bit `vunpck{l,h}p{s,d}` with a 32-byte memory src2.
    pub(crate) fn emit_v_unpack256_m(
        &mut self,
        dst: &u8,
        a: &u8,
        addr: &Val,
        lane: &u8,
        high: &bool,
    ) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, 32, 0);
        let (mlo, mhi) = (
            self.gload(types::I128, host, 0),
            self.gload(types::I128, host, 16),
        );
        let mask = unpack_low_mask(*lane, *high);
        let (xa, ya) = (self.load_xmm(*a), self.load_ymm_hi(*a));
        let rlo = self.unpack_half(xa, mlo, mask);
        self.store_xmm(*dst, rlo);
        let rhi = self.unpack_half(ya, mhi, mask);
        self.store_ymm_hi(*dst, rhi);
        false
    }

    /// One 128-bit interleave lane (i128 in → i128 out) per a byte shuffle mask.
    fn unpack_half(&mut self, xa: Value, xb: Value, mask: [u8; 16]) -> Value {
        let va = self.bitcast_v(xa, types::I8X16);
        let vb = self.bitcast_v(xb, types::I8X16);
        let r = self.shuffle(va, vb, mask);
        self.bitcast_i128(r)
    }

    pub(crate) fn emit_v_h_float(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        op: &HFloatOp,
        prec: &FPrec,
        bytes: &u16,
    ) -> bool {
        // Lane-combining packed float (haddp/hsubp/addsubp), xmm or per-128-lane ymm, via
        // the shared `hfloat` helper (cold, jit == interp).
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let bv = self.iconst(*b as u64);
        let o = self.iconst(hfloat_op_code(*op));
        let p = self.iconst((*prec == FPrec::F64) as u64);
        let by = self.iconst(*bytes as u64);
        self.call_helper(self.helpers.vhfloat, &[cpu, d, av, bv, o, p, by]);
        false
    }

    pub(crate) fn emit_v_h_float_m(
        &mut self,
        dst: &u8,
        a: &u8,
        addr: &Val,
        op: &HFloatOp,
        prec: &FPrec,
        bytes: &u16,
    ) -> bool {
        // Second source is the `bytes`-wide (16/32) memory operand: load it (faults trap
        // here) as up-to-four i64 halves, pass op1 in `a` (no pre-copy), and combine per
        // 128-bit lane in the shared helper (jit == interp).
        let base = self.val(*addr);
        let host = self.checked_addr(base, *bytes as u8, 0);
        let lo0 = self.gload(types::I64, host, 0);
        let hi0 = self.gload(types::I64, host, 8);
        let (lo1, hi1) = if *bytes >= 32 {
            (
                self.gload(types::I64, host, 16),
                self.gload(types::I64, host, 24),
            )
        } else {
            let z = self.iconst(0);
            (z, z)
        };
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let o = self.iconst(hfloat_op_code(*op));
        let p = self.iconst((*prec == FPrec::F64) as u64);
        let by = self.iconst(*bytes as u64);
        self.call_helper(
            self.helpers.vhfloat_mem,
            &[cpu, d, av, lo0, hi0, lo1, hi1, o, p, by],
        );
        false
    }

    pub(crate) fn emit_v_h_int(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        op: &HIntOp,
        bytes: &u16,
    ) -> bool {
        // Packed-integer horizontal (phaddw/d/sw, phsubw/d/sw, psadbw) via the shared `hint`
        // helper per 128-bit lane (cold, jit == interp). `bytes` = 16 (xmm) or 32 (ymm).
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let bv = self.iconst(*b as u64);
        let o = self.iconst(hint_op_code(*op));
        let by = self.iconst(*bytes as u64);
        self.call_helper(self.helpers.vhint, &[cpu, d, av, bv, o, by]);
        false
    }

    pub(crate) fn emit_v_h_int_m(
        &mut self,
        dst: &u8,
        a: &u8,
        addr: &Val,
        op: &HIntOp,
        bytes: &u16,
    ) -> bool {
        // op1 is `a` (explicit, §16 — not pre-copied into `dst`, which would write the
        // destination before this load can fault); the second source is the 128/256-bit
        // memory operand. Load it (faults trap here), pass as four i64 halves to the shared
        // helper (the high lane is loaded but ignored for the 128-bit form).
        let base = self.val(*addr);
        let host = self.checked_addr(base, *bytes as u8, 0);
        let lo0 = self.gload(types::I64, host, 0);
        let hi0 = self.gload(types::I64, host, 8);
        let (lo1, hi1) = if *bytes == 32 {
            (
                self.gload(types::I64, host, 16),
                self.gload(types::I64, host, 24),
            )
        } else {
            let z = self.iconst(0);
            (z, z)
        };
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let av = self.iconst(*a as u64);
        let o = self.iconst(hint_op_code(*op));
        let by = self.iconst(*bytes as u64);
        self.call_helper(
            self.helpers.vhint_mem,
            &[cpu, d, av, lo0, hi0, lo1, hi1, o, by],
        );
        false
    }

    pub(crate) fn emit_v_float_cmp(&mut self, a: &Val, b: &Val, prec: &FPrec) -> bool {
        let (av, bv) = (self.val(*a), self.val(*b));
        let (x, y) = match prec {
            FPrec::F64 => (
                self.bitcast_scalar(types::F64, av),
                self.bitcast_scalar(types::F64, bv),
            ),
            FPrec::F32 => {
                let (ai, bi) = (
                    self.builder.ins().ireduce(types::I32, av),
                    self.builder.ins().ireduce(types::I32, bv),
                );
                (
                    self.bitcast_scalar(types::F32, ai),
                    self.bitcast_scalar(types::F32, bi),
                )
            }
        };
        let x = self.daz(x);
        let y = self.daz(y);
        let un = self.builder.ins().fcmp(FloatCC::Unordered, x, y);
        let lt = self.builder.ins().fcmp(FloatCC::LessThan, x, y);
        let eq = self.builder.ins().fcmp(FloatCC::Equal, x, y);
        let zf = self.builder.ins().bor(un, eq);
        let cf = self.builder.ins().bor(un, lt);
        let zero = self.builder.ins().iconst(types::I8, 0);
        self.store_flag(self.offsets.cf, cf);
        // PF = unordered. Stored as a SOURCE byte, so invert: even parity means PF=1.
        let pf_src = self.pf_src_from_bool(un);
        self.store_flag(self.offsets.pf_src, pf_src);
        self.store_flag(self.offsets.zf, zf);
        self.store_flag(self.offsets.af_src, zero);
        self.store_flag(self.offsets.sf, zero);
        self.store_flag(self.offsets.of, zero);
        false
    }

    /// Per-lane compare of two float vectors `va`/`vb` (type `float_vec_ty(prec)`)
    /// under the imm8 `pred`, producing an all-ones/0 mask. Only the FloatCC variants
    /// every host lowers — Equal/LessThan/LessThanOrEqual/GreaterThan/GreaterThanOrEqual
    /// — are handed to `fcmp`; the "N"/UNORD/ORD/UQ forms are derived by bit-negation,
    /// AND/OR, and self-compares (ordered ⇔ a==a && b==b), matching `float_pred` in the
    /// core. AArch64's vector fcmp can't lower the UnorderedOr*/OrderedNotEqual
    /// predicates directly, so we never hand it one.
    ///
    /// Covers the full VEX/AVX 5-bit predicate set (imm[4:0], 0..31): the extra bits
    /// select the GE/GT/TRUE/FALSE orderings and the signaling (`_S`) vs quiet (`_Q`)
    /// #IA-on-QNaN nuance, which our NaN-unaware model doesn't distinguish — so the 32
    /// predicates collapse to the eight boolean outcomes below (matching `float_pred`).
    fn build_float_cmp_mask(&mut self, va: Value, vb: Value, pred: u8) -> Value {
        let va = self.daz(va);
        let vb = self.daz(vb);
        let eq = |s: &mut Self| s.builder.ins().fcmp(FloatCC::Equal, va, vb);
        let lt = |s: &mut Self| s.builder.ins().fcmp(FloatCC::LessThan, va, vb);
        let le = |s: &mut Self| s.builder.ins().fcmp(FloatCC::LessThanOrEqual, va, vb);
        let gt = |s: &mut Self| s.builder.ins().fcmp(FloatCC::GreaterThan, va, vb);
        let ge = |s: &mut Self| s.builder.ins().fcmp(FloatCC::GreaterThanOrEqual, va, vb);
        // ordered ⇔ neither operand is NaN ⇔ a==a && b==b.
        let ord = |s: &mut Self| {
            let ao = s.builder.ins().fcmp(FloatCC::Equal, va, va);
            let bo = s.builder.ins().fcmp(FloatCC::Equal, vb, vb);
            s.builder.ins().band(ao, bo)
        };
        match pred & 31 {
            // low 8 (legacy SSE) and 16..23 (same booleans, differ only in S/Q).
            0x00 | 0x10 => eq(self),
            0x01 | 0x11 => lt(self),
            0x02 | 0x12 => le(self),
            0x03 | 0x13 => {
                let o = ord(self);
                self.builder.ins().bnot(o)
            }
            0x04 | 0x14 => {
                let e = eq(self);
                self.builder.ins().bnot(e)
            }
            0x05 | 0x15 => {
                let l = lt(self);
                self.builder.ins().bnot(l)
            }
            0x06 | 0x16 => {
                let l = le(self);
                self.builder.ins().bnot(l)
            }
            0x07 | 0x17 => ord(self),
            // extended 8..15 and 24..31.
            0x08 | 0x18 => {
                // EQ_UQ: equal OR unordered.
                let e = eq(self);
                let o = ord(self);
                let u = self.builder.ins().bnot(o);
                self.builder.ins().bor(e, u)
            }
            0x09 | 0x19 => {
                // NGE_US = !(a>=b): true when less-than OR unordered.
                let g = ge(self);
                self.builder.ins().bnot(g)
            }
            0x0A | 0x1A => {
                // NGT_US = !(a>b): true when <=, ==, or unordered.
                let g = gt(self);
                self.builder.ins().bnot(g)
            }
            0x0B | 0x1B => {
                // FALSE: all zeros.
                let e = eq(self);
                let n = self.builder.ins().bnot(e);
                self.builder.ins().band(e, n)
            }
            0x0C | 0x1C => {
                // NEQ_OQ: ordered AND not-equal.
                let e = eq(self);
                let ne = self.builder.ins().bnot(e);
                let o = ord(self);
                self.builder.ins().band(ne, o)
            }
            0x0D | 0x1D => ge(self),
            0x0E | 0x1E => gt(self),
            // 0x0F | 0x1F => TRUE: all ones.
            _ => {
                let e = eq(self);
                let n = self.builder.ins().bnot(e);
                self.builder.ins().bor(e, n)
            }
        }
    }

    /// Merge the compare `mask` into the result: scalar keeps `base`'s upper lanes and
    /// writes only lane 0; packed replaces the whole register. `base` is the first
    /// source (= `dst` for the 2-operand SSE form; a distinct src1 for 3-operand VEX).
    /// Returns the i128 to store.
    fn merge_cmp_mask(&mut self, base: u8, mask: Value, prec: FPrec, scalar: bool) -> Value {
        let ity = lane_int_vec_ty(prec);
        if scalar {
            let mi = self.bitcast_v(mask, ity);
            let m0 = self.builder.ins().extractlane(mi, 0);
            let xd = self.load_xmm(base);
            let dv = self.bitcast_v(xd, ity);
            let merged = self.builder.ins().insertlane(dv, m0, 0);
            self.bitcast_i128(merged)
        } else {
            let mi = self.bitcast_v(mask, ity);
            self.bitcast_i128(mi)
        }
    }

    pub(crate) fn emit_v_float_cmp_mask(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        prec: &FPrec,
        scalar: &bool,
        pred: &u8,
    ) -> bool {
        let fty = float_vec_ty(*prec);
        let (xa, xb) = (self.load_xmm(*a), self.load_xmm(*b));
        let va = self.bitcast_v(xa, fty);
        let vb = self.bitcast_v(xb, fty);
        let mask = self.build_float_cmp_mask(va, vb, *pred);
        // Scalar merges the upper lanes from src1 (`a`), which is `dst` for SSE.
        let r = self.merge_cmp_mask(*a, mask, *prec, *scalar);
        self.store_xmm(*dst, r);
        false
    }

    pub(crate) fn emit_v_float_cmp_mask_m(
        &mut self,
        dst: &u8,
        src1: &u8,
        addr: &Val,
        prec: &FPrec,
        scalar: &bool,
        pred: &u8,
    ) -> bool {
        let base = self.val(*addr);
        let fty = float_vec_ty(*prec);
        // The scalar form compares only the low element: load just `prec.bytes()`
        // into lane 0 (upper lanes are don't-care — scalar merges only lane 0 back);
        // packed loads the full 16 bytes. Faults trap at the load.
        let xd = self.load_xmm(*src1);
        let va = self.bitcast_v(xd, fty);
        let vb = if *scalar {
            let host = self.checked_addr(base, prec.bytes(), 0);
            let y = self.gload(scalar_fty(*prec), host, 0);
            // Only lane 0 is compared/merged for the scalar form, so splatting the
            // loaded element across all lanes is harmless and avoids a zero const.
            self.builder.ins().splat(fty, y)
        } else {
            let host = self.checked_addr(base, 16, 0);
            let memv = self.gload(types::I128, host, 0);
            self.bitcast_v(memv, fty)
        };
        let mask = self.build_float_cmp_mask(va, vb, *pred);
        let r = self.merge_cmp_mask(*src1, mask, *prec, *scalar);
        self.store_xmm(*dst, r);
        false
    }

    /// 256-bit `vcmp{ps,pd}` (register src2): compare each 128-bit half independently
    /// (`dst = cmp(a, b)`), producing an all-ones/zero mask. VEX.256 fills bits 255:128.
    pub(crate) fn emit_v_float_cmp_mask256(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        prec: &FPrec,
        pred: &u8,
    ) -> bool {
        let fty = float_vec_ty(*prec);
        let ity = lane_int_vec_ty(*prec);
        // Low half.
        let (xa, xb) = (self.load_xmm(*a), self.load_xmm(*b));
        let (va, vb) = (self.bitcast_v(xa, fty), self.bitcast_v(xb, fty));
        let mlo = self.build_float_cmp_mask(va, vb, *pred);
        let mlo = self.bitcast_v(mlo, ity);
        let rlo = self.bitcast_i128(mlo);
        self.store_xmm(*dst, rlo);
        // High half.
        let (ya, yb) = (self.load_ymm_hi(*a), self.load_ymm_hi(*b));
        let (va, vb) = (self.bitcast_v(ya, fty), self.bitcast_v(yb, fty));
        let mhi = self.build_float_cmp_mask(va, vb, *pred);
        let mhi = self.bitcast_v(mhi, ity);
        let rhi = self.bitcast_i128(mhi);
        self.store_ymm_hi(*dst, rhi);
        false
    }

    /// 256-bit `vcmp{ps,pd}` with a 32-byte memory second source.
    pub(crate) fn emit_v_float_cmp_mask256_m(
        &mut self,
        dst: &u8,
        a: &u8,
        addr: &Val,
        prec: &FPrec,
        pred: &u8,
    ) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, 32, 0);
        let (mlo_mem, mhi_mem) = (
            self.gload(types::I128, host, 0),
            self.gload(types::I128, host, 16),
        );
        let fty = float_vec_ty(*prec);
        let ity = lane_int_vec_ty(*prec);
        // Low half.
        let xa = self.load_xmm(*a);
        let (va, vb) = (self.bitcast_v(xa, fty), self.bitcast_v(mlo_mem, fty));
        let mlo = self.build_float_cmp_mask(va, vb, *pred);
        let mlo = self.bitcast_v(mlo, ity);
        let rlo = self.bitcast_i128(mlo);
        self.store_xmm(*dst, rlo);
        // High half.
        let ya = self.load_ymm_hi(*a);
        let (va, vb) = (self.bitcast_v(ya, fty), self.bitcast_v(mhi_mem, fty));
        let mhi = self.build_float_cmp_mask(va, vb, *pred);
        let mhi = self.bitcast_v(mhi, ity);
        let rhi = self.bitcast_i128(mhi);
        self.store_ymm_hi(*dst, rhi);
        false
    }

    pub(crate) fn emit_v_cvt_from_int(
        &mut self,
        dst: &u8,
        src: &Val,
        int_size: &u8,
        prec: &FPrec,
        signed: &bool,
    ) -> bool {
        let raw = self.val(*src);
        let f = if *signed {
            let sv = self.sign_extend(raw, *int_size);
            self.builder.ins().fcvt_from_sint(scalar_fty(*prec), sv)
        } else {
            // Zero-extend the low `int_size` bytes, then unsigned convert.
            let uv = if *int_size == 8 {
                raw
            } else {
                self.builder.ins().band_imm_s(raw, 0xffff_ffff)
            };
            self.builder.ins().fcvt_from_uint(scalar_fty(*prec), uv)
        };
        let fbits = self.bitcast_scalar(lane_int_ty(*prec), f);
        let xd = self.load_xmm(*dst);
        let dv = self.bitcast_v(xd, lane_int_vec_ty(*prec));
        let r = self.builder.ins().insertlane(dv, fbits, 0);
        let r = self.bitcast_i128(r);
        self.store_xmm(*dst, r);
        false
    }

    /// SDM Vol 2A §3.3, CVTSS2SI/CVTSD2SI/CVTPS2DQ/CVTPD2DQ (and CVTT forms);
    /// Vol 2C §5.2, VCVTSS2USI/VCVTSD2USI (and VCVTT forms): masked invalid
    /// conversions return the integer indefinite after rounding. Use identical IR
    /// on every host. Saturation already gives the indefinite at one bound; repair
    /// only signed positive overflow / unsigned negative overflow and NaNs. `f` is
    /// rounded unless `trunc`; fcvt_to_*int_sat itself truncates toward zero.
    fn float_to_int(&mut self, f: Value, ity: Type, signed: bool, trunc: bool) -> Value {
        let fty = self.builder.func.dfg.value_type(f);
        let bits = ity.lane_bits();
        let (cc, bound) = if signed {
            (FloatCC::LessThan, 2.0_f64.powi((bits - 1) as i32))
        } else if trunc {
            (FloatCC::GreaterThan, -1.0)
        } else {
            (FloatCC::GreaterThanOrEqual, 0.0)
        };
        let bound = if fty.lane_type() == types::F64 {
            self.builder.ins().f64const(bound)
        } else {
            self.builder.ins().f32const(bound as f32)
        };
        let bound = if fty.is_vector() {
            self.builder.ins().splat(fty, bound)
        } else {
            bound
        };
        // Use the ordered complement and swap select arms: Cranelift 0.115's
        // AArch64 scalar lowering does not implement the unordered conditions.
        let valid = self.builder.ins().fcmp(cc, f, bound);
        let converted = if signed {
            self.builder.ins().fcvt_to_sint_sat(ity, f)
        } else {
            self.builder.ins().fcvt_to_uint_sat(ity, f)
        };
        let indefinite = if signed { 1u64 << (bits - 1) } else { u64::MAX };
        let mut indefinite = self
            .builder
            .ins()
            .iconst(ity.lane_type(), indefinite as i64);
        if ity.is_vector() {
            indefinite = self.builder.ins().splat(ity, indefinite);
            self.builder.ins().bitselect(valid, converted, indefinite)
        } else {
            self.builder.ins().select(valid, converted, indefinite)
        }
    }

    pub(crate) fn emit_v_cvt_to_int(
        &mut self,
        dst: &u32,
        src: &Val,
        int_size: &u8,
        prec: &FPrec,
        trunc: &bool,
        signed: &bool,
    ) -> bool {
        let raw = self.val(*src);
        let f = match prec {
            FPrec::F64 => self.bitcast_scalar(types::F64, raw),
            FPrec::F32 => {
                let i = self.builder.ins().ireduce(types::I32, raw);
                self.bitcast_scalar(types::F32, i)
            }
        };
        let f = self.daz(f);
        // SDM Vol 2A §3.3 CVTSD2SI/CVTTSD2SI: MXCSR.RC versus truncation.
        let f = if *trunc { f } else { self.round_mxcsr(f) };
        let ity = if *int_size == 8 {
            types::I64
        } else {
            types::I32
        };
        let iv = self.float_to_int(f, ity, *signed, *trunc);
        let iv64 = if *int_size == 8 {
            iv
        } else {
            self.builder.ins().uextend(types::I64, iv)
        };
        self.set(*dst, iv64);
        false
    }

    pub(crate) fn emit_v_cvt_float(
        &mut self,
        dst: &u8,
        src: &Val,
        from: &FPrec,
        to: &FPrec,
    ) -> bool {
        let raw = self.val(*src);
        let f = match from {
            FPrec::F64 => self.bitcast_scalar(types::F64, raw),
            FPrec::F32 => {
                let i = self.builder.ins().ireduce(types::I32, raw);
                self.bitcast_scalar(types::F32, i)
            }
        };
        let f = self.daz(f);
        let g = match to {
            FPrec::F64 => self.builder.ins().fpromote(types::F64, f),
            FPrec::F32 => self.builder.ins().fdemote(types::F32, f),
        };
        let g = if *to == FPrec::F32 {
            self.ftz_conversion(f, g)
        } else {
            g
        };
        let gbits = self.bitcast_scalar(lane_int_ty(*to), g);
        let xd = self.load_xmm(*dst);
        let dv = self.bitcast_v(xd, lane_int_vec_ty(*to));
        let r = self.builder.ins().insertlane(dv, gbits, 0);
        let r = self.bitcast_i128(r);
        self.store_xmm(*dst, r);
        false
    }

    /// Packed float↔int convert `cvt*p*`. The 4-lane packed-single forms lower to native
    /// vector Cranelift ops (→ NEON); the two f64→i32 forms scalarise the 2 lanes
    /// (Cranelift has no f64x2→i32x2 convert). Every lane uses the scalar range/indefinite rule.
    pub(crate) fn emit_v_packed_cvt(&mut self, dst: &u8, src: &u8, kind: &PackedCvtKind) -> bool {
        let x = self.load_xmm(*src);
        let r = self.packed_cvt_value(x, kind);
        self.store_xmm(*dst, r);
        false
    }

    pub(super) fn packed_cvt_value(&mut self, x: Value, kind: &PackedCvtKind) -> Value {
        use PackedCvtKind::*;
        match kind {
            Dq2Ps => {
                let iv = self.bitcast_v(x, types::I32X4);
                let f = self.builder.ins().fcvt_from_sint(types::F32X4, iv);
                self.bitcast_i128(f)
            }
            Ps2Dq | Tps2Dq => {
                let f = self.bitcast_v(x, types::F32X4);
                let f = self.daz(f);
                let f = if matches!(kind, Ps2Dq) {
                    self.round_mxcsr(f)
                } else {
                    f
                };
                let iv = self.float_to_int(f, types::I32X4, true, matches!(kind, Tps2Dq));
                self.bitcast_i128(iv)
            }
            Dq2Pd => {
                let iv = self.bitcast_v(x, types::I32X4);
                let w = self.builder.ins().swiden_low(iv); // low 2 i32 → i64x2
                let f = self.builder.ins().fcvt_from_sint(types::F64X2, w);
                self.bitcast_i128(f)
            }
            Ps2Pd => {
                let f = self.bitcast_v(x, types::F32X4);
                let f = self.daz(f);
                let g = self.builder.ins().fvpromote_low(f); // low 2 f32 → f64x2
                self.bitcast_i128(g)
            }
            Pd2Ps => {
                let f = self.bitcast_v(x, types::F64X2);
                let f = self.daz(f);
                let g = self.builder.ins().fvdemote(f);
                let g = self.ftz_conversion(f, g); // f64x2 → f32x4, high 2 lanes zero
                self.bitcast_i128(g)
            }
            Pd2Dq | Tpd2Dq => {
                let f = self.bitcast_v(x, types::F64X2);
                let f = self.daz(f);
                let zero = self.builder.ins().iconst(types::I32, 0);
                let mut acc = self.builder.ins().splat(types::I32X4, zero);
                for i in 0..2u8 {
                    let lane = self.builder.ins().extractlane(f, i);
                    let lane = if matches!(kind, Pd2Dq) {
                        self.round_mxcsr(lane)
                    } else {
                        lane
                    };
                    let iv = self.float_to_int(lane, types::I32, true, matches!(kind, Tpd2Dq));
                    acc = self.builder.ins().insertlane(acc, iv, i);
                }
                self.bitcast_i128(acc)
            }
        }
    }

    /// VEX.256 width-changing packed convert. Lane-wise so the result is bit-identical
    /// to [`exec_v_packed_cvt_wide256`] (jit == interp). Widening reads the four
    /// lanes of the 128-bit `src` low half → four f64 across the 256-bit `dst`; narrowing
    /// reads four f64 from the 256-bit `src` → four f32/i32 in the 128-bit `dst`.
    pub(crate) fn emit_v_packed_cvt_wide256(
        &mut self,
        dst: &u8,
        src: &u8,
        kind: &PackedCvtKind,
    ) -> bool {
        use PackedCvtKind::*;
        match kind {
            Dq2Pd | Ps2Pd => {
                // Four input lanes from the 128-bit low half.
                let x = self.load_xmm(*src);
                let build = |s: &mut Self, i0: u8, i1: u8| -> Value {
                    let zero = s.builder.ins().iconst(types::I64, 0);
                    let zf = s.bitcast_scalar(types::F64, zero);
                    let mut acc = s.builder.ins().splat(types::F64X2, zf);
                    for (lane, i) in [(0u8, i0), (1u8, i1)] {
                        let f = if matches!(kind, Dq2Pd) {
                            let iv = s.bitcast_v(x, types::I32X4);
                            let e = s.builder.ins().extractlane(iv, i);
                            s.builder.ins().fcvt_from_sint(types::F64, e)
                        } else {
                            let fv = s.bitcast_v(x, types::F32X4);
                            let e = s.builder.ins().extractlane(fv, i);
                            {
                                let e = s.daz(e);
                                s.builder.ins().fpromote(types::F64, e)
                            }
                        };
                        acc = s.builder.ins().insertlane(acc, f, lane);
                    }
                    s.bitcast_i128(acc)
                };
                let lo = build(self, 0, 1);
                let hi = build(self, 2, 3);
                self.store_xmm(*dst, lo);
                self.store_ymm_hi(*dst, hi);
            }
            Pd2Ps | Pd2Dq | Tpd2Dq => {
                // Four f64 from the 256-bit source: low half = src.xmm, high half = ymm_hi.
                let slo = self.load_xmm(*src);
                let shi = self.load_ymm_hi(*src);
                let flo = self.bitcast_v(slo, types::F64X2);
                let fhi = self.bitcast_v(shi, types::F64X2);
                let zero = self.builder.ins().iconst(types::I32, 0);
                let mut acc = self.builder.ins().splat(types::I32X4, zero);
                for i in 0..4u8 {
                    let (v, lane) = if i < 2 { (flo, i) } else { (fhi, i - 2) };
                    let f = self.builder.ins().extractlane(v, lane);
                    let f = self.daz(f);
                    let bits = match kind {
                        Pd2Ps => {
                            let g = self.builder.ins().fdemote(types::F32, f);
                            let g = self.ftz_conversion(f, g);
                            self.bitcast_scalar(types::I32, g)
                        }
                        Pd2Dq => {
                            let r = self.round_mxcsr(f);
                            self.float_to_int(r, types::I32, true, false)
                        }
                        _ => self.float_to_int(f, types::I32, true, true),
                    };
                    acc = self.builder.ins().insertlane(acc, bits, i);
                }
                let r = self.bitcast_i128(acc);
                self.store_xmm(*dst, r);
                self.store_ymm_hi_zero(*dst); // VEX xmm dest clears bits 255:128
            }
            _ => unreachable!("VPackedCvt256 only carries width-changing kinds"),
        }
        false
    }

    /// SSE4.1 `phminposuw` via the shared helper (cold, jit == interp).
    pub(crate) fn emit_v_phminposuw(&mut self, dst: &u8, src: &u8) -> bool {
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let s = self.iconst(*src as u64);
        self.call_helper(self.helpers.phminposuw, &[cpu, d, s]);
        false
    }

    /// SSE4.1 `mpsadbw`/`vmpsadbw` via the shared helper (cold, jit == interp).
    pub(crate) fn emit_v_mpsadbw(
        &mut self,
        dst: &u8,
        a: &u8,
        b: &u8,
        imm: &u8,
        bytes: &u16,
    ) -> bool {
        let bv: Vec<_> = (0..*bytes as usize / 16)
            .map(|c| self.load_lane(*b, c))
            .collect();
        self.mpsadbw_values(*dst, *a, &bv, *imm);
        false
    }

    pub(crate) fn emit_v_mpsadbw_m(
        &mut self,
        dst: &u8,
        a: &u8,
        addr: &Val,
        imm: &u8,
        bytes: &u16,
    ) -> bool {
        let base = self.val(*addr);
        let host = self.checked_addr(base, *bytes as u8, 0);
        let bv: Vec<_> = (0..*bytes as usize / 16)
            .map(|c| self.gload(types::I128, host, (c * 16) as i32))
            .collect();
        self.mpsadbw_values(*dst, *a, &bv, *imm);
        false
    }

    fn mpsadbw_values(&mut self, dst: u8, a: u8, bv: &[Value], imm: u8) {
        let cpu = self.cpu;
        let d = self.iconst(dst as u64);
        let av = self.iconst(a as u64);
        for (c, v) in bv.iter().enumerate() {
            let lo = self.builder.ins().ireduce(types::I64, *v);
            let hi = self.builder.ins().ushr_imm_s(*v, 64);
            let hi = self.builder.ins().ireduce(types::I64, hi);
            let im = self.iconst(if c == 0 { imm } else { (imm >> 3) & 7 } as u64);
            let half = self.iconst(c as u64);
            self.call_helper(self.helpers.mpsadbw, &[cpu, d, av, lo, hi, im, half]);
        }
    }

    /// F16C `vcvtph2ps` via the shared `cvtph2ps` helper (jit == interp — soft
    /// half↔single conversion is fiddly to lower directly and not perf-critical).
    pub(crate) fn emit_v_cvt_ph2ps(&mut self, dst: &u8, src: &u8, lanes: &u8) -> bool {
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let s = self.iconst(*src as u64);
        let n = self.iconst(*lanes as u64);
        self.call_helper(self.helpers.cvtph2ps, &[cpu, d, s, n]);
        false
    }

    /// F16C `vcvtps2ph` via the shared `cvtps2ph` helper (jit == interp).
    pub(crate) fn emit_v_cvtps2ph_m(&mut self, addr: &Val, src: &u8, lanes: &u8, rc: &u8) -> bool {
        let base = self.val(*addr);
        let size = lanes * 2;
        let host = self.checked_addr(base, size, 1);
        // Conversion stores retain recovery preflight independently of the
        // optional split-store policy: gstore(I128) can emit two host stores.
        let host = self.preflight_split_store(base, host, size);
        let ss = self.builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            16,
            4,
        ));
        let out = self.builder.ins().stack_addr(types::I64, ss, 0);
        let s = self.iconst(u64::from(*src));
        let n = self.iconst(u64::from(*lanes));
        let r = self.iconst(u64::from(*rc));
        self.call_helper(self.helpers.cvtps2ph_value, &[self.cpu, s, n, r, out]);
        let ty = if size == 8 { types::I64 } else { types::I128 };
        let value = self.builder.ins().stack_load(types::I64, ty, ss, 0);
        self.gstore(value, host, 0);
        self.note_store(base, size);
        false
    }

    pub(crate) fn emit_v_cvt_ps2ph(&mut self, dst: &u8, src: &u8, lanes: &u8, rc: &u8) -> bool {
        let cpu = self.cpu;
        let d = self.iconst(*dst as u64);
        let s = self.iconst(*src as u64);
        let n = self.iconst(*lanes as u64);
        let r = self.iconst(if rc & 4 != 0 {
            u64::from((self.helpers.mxcsr_mode >> 13) & 3)
        } else {
            u64::from(*rc)
        });
        self.call_helper(self.helpers.cvtps2ph, &[cpu, d, s, n, r]);
        false
    }

    pub(crate) fn emit_v_float_unary(
        &mut self,
        dst: &u8,
        a: &u8,
        src: &u8,
        op: &FloatUnOp,
        prec: &FPrec,
        scalar: &bool,
    ) -> bool {
        let fty = float_vec_ty(*prec);
        let xs = self.load_xmm(*src);
        let vs = self.bitcast_v(xs, fty);
        let r = if *scalar {
            let s0 = self.builder.ins().extractlane(vs, 0);
            let z = self.emit_funary(s0, *op);
            // Preserve the merge base's upper lane(s).
            let xa = self.load_xmm(*a);
            let va = self.bitcast_v(xa, fty);
            self.builder.ins().insertlane(va, z, 0)
        } else {
            self.emit_funary(vs, *op)
        };
        let r = self.bitcast_i128(r);
        self.store_xmm(*dst, r);
        false
    }

    /// As [`emit_v_float_unary`] but the source is a memory operand. The scalar form loads
    /// `prec.bytes()` into lane 0, applies the op, and keeps the merge base `a`'s upper
    /// lane(s); the packed form loads the whole 16 bytes and applies the op lane-wise (`a`
    /// unused). `a` is loaded before `dst` is stored, so `a` aliasing `dst` is safe; a fault
    /// on the load traps via `checked_addr`.
    pub(crate) fn emit_v_float_unary_m(
        &mut self,
        dst: &u8,
        a: &u8,
        addr: &Val,
        op: &FloatUnOp,
        prec: &FPrec,
        scalar: &bool,
    ) -> bool {
        let fty = float_vec_ty(*prec);
        let base = self.val(*addr);
        let r = if *scalar {
            let host = self.checked_addr(base, prec.bytes(), 0);
            let s0 = self.gload(scalar_fty(*prec), host, 0);
            let z = self.emit_funary(s0, *op);
            // Preserve the merge base's upper lane(s).
            let xa = self.load_xmm(*a);
            let va = self.bitcast_v(xa, fty);
            self.builder.ins().insertlane(va, z, 0)
        } else {
            let host = self.checked_addr(base, 16, 0);
            let memv = self.gload(types::I128, host, 0);
            let vs = self.bitcast_v(memv, fty);
            self.emit_funary(vs, *op)
        };
        let r = self.bitcast_i128(r);
        self.store_xmm(*dst, r);
        false
    }
}
