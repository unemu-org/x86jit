# Sealed VM API migration

This breaking API change requires embedder updates before upgrading. Guest execution
semantics and the compiled-block ABI are unchanged.

| Before | Replacement |
| --- | --- |
| `Memory::from_host_ram(model, ram)` | `unsafe { Memory::from_host_ram(model, ram) }`, after proving the documented host-backing contract |
| `Vm::with_backend_host_ram(config, backend, ram)` | The same call in an `unsafe` block with a backing-ownership justification |
| `CompiledPtr::new(address)` | `unsafe { CompiledPtr::new(address) }`, after proving executable-code ABI, lifetime and immutability |
| `ptr.0` | `ptr.address()`; the tuple fields are private |
| `CodeUnit::new(start, len)` / `CodeLifetime::register(entry, len)` | Unsafe calls with extent ownership, alignment, finalization and grace-period guarantees |
| `CodeUnit { generation, host_start, host_len }` | `unsafe { CodeUnit::with_generation(host_start, host_len, generation) }` for a provider's previously reserved identity |
| `unit.generation`, `unit.host_start`, `unit.host_len` | `unit.generation()`, `unit.host_start()`, `unit.host_len()` |
| `impl Backend for MyBackend` | `unsafe impl Backend for MyBackend`, with a `SAFETY` comment covering its returned entries, lifetime domain and worker shutdown |
| `vm.mem.is_sparse()` | `vm.memory().is_sparse()` |
| `vm.mem.is_code_page(page)` | `vm.memory().is_code_page(page)` |
| `vm.backend.compiles_machine()` | `vm.backend().compiles_machine()` |
| `vm.backend = Box::new(Probe)` | `vm.set_backend(Box::new(Probe))` |
| `vm.mem.map(...)` / `vm.mem.unmap(...)` | `vm.map(...)` / `vm.unmap(...)` |
| `vm.mem.read_bytes(...)` / `vm.mem.write_bytes(...)` | `vm.read_bytes(...)` / `vm.write_bytes(...)` |
| `vm.mem.set_host_fault_recovery(enabled)` | `vm.set_host_fault_recovery(enabled)`; existing translations are invalidated |
| `vm.mem.watch_range(...)`, `unwatch_range(...)`, `take_dirty_ranges()` | Existing methods with those names on `Vm` |
| `vm.cache` counters | `vm.cache_stats()` for a value snapshot; `vm.memory_stats().cache` also remains available |

`Vm::memory()` returns `&Memory`. Mapping changes require exclusive VM access;
code-tag clearing and draining pending code writes are crate-private. Ordinary
Memory stores still notify code invalidation. The accessor also permits existing
inspection and alias-registration APIs; it provides no mutable backing replacement.
Host-backed RAM must remain reserved, sized and aligned as documented until destruction;
only VM memory APIs may write it after adoption. The destructor must release exactly
the transferred allocation, including when construction fails.

`set_backend` stops submissions and joins the old compiler workers, invalidates all
compiled/interpreted publications and pending work, clears code tags and link slots,
and rebinds the emptied cache to the replacement's lifetime domain. Idle vCPUs can be
reused: their old compiled predictions are refused on the next run. Cache counters
remain cumulative. Tiering and timing settings and existing dispatch-word registrations
are forwarded; stale code-space notifications are cleared and each replacement
gets its own notification lifetime. Old lifetime domains are retained for deferred reclamation and joined
by `Vm::shutdown`; diagnostic shutdown errors do not prevent replacement. No vCPU
can run during replacement because it requires `&mut Vm`.

A probe backend that returns `None` from `materialize_machine` may continue to do so;
its unsafe implementation can justify safety by returning no executable code. Install
it with `set_backend` even in tests.

Invariant tests that directly manipulate translations use the explicitly unsafe,
hidden `test_support_cache` and `test_support_replace_cache` hooks. Tag-clearing and
write-draining witnesses have corresponding unsafe `Memory::test_support_*` hooks;
backing-replacement witnesses use `test_support_replace_memory` or
`test_support_swap_memory` with `test-hooks`.
These hooks require the test to uphold invalidation and lifetime invariants before
resuming execution. Production embedders should use the VM methods above.
