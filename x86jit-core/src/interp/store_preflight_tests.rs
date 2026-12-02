use super::preflight_store_pages;
#[test]
fn later_region_fault_precedes_all_host_probes() {
    for trap in [crate::MemTrap::Unmapped, crate::MemTrap::NonCanonical] {
        let fault = preflight_store_pages(
            0x1000,
            u64::MAX,
            8,
            16,
            0,
            0,
            (
                |at, _| if at >= 0x1008 { Err(trap) } else { Ok(()) },
                |_, _| panic!("region failure must precede host probes"),
            ),
        );
        assert_eq!(fault, Err((0x1008, trap)));
    }
}

#[test]
fn selected_store_probes_each_touched_page_once() {
    let page = crate::memory::host_page_size() as u64;
    for (mask, elem, expected) in [
        (u64::MAX, 8, vec![page - 4, page]),
        (1, 4, vec![]),
        (0x10, 4, vec![]),
        (0, 1, vec![]),
    ] {
        let mut probes = Vec::new();
        preflight_store_pages(
            page - 4,
            mask,
            elem,
            32,
            0,
            0,
            (
                |_, _| Ok(()),
                |at, n| {
                    assert_eq!(n, 1);
                    probes.push(at);
                    Ok(page * 2)
                },
            ),
        )
        .unwrap();
        assert_eq!(probes, expected);
    }
}
