use x86jit_tests::fuzz::v4;

#[test]
fn every_v4_menu_form_matches_interp() {
    if !v4::native_available() {
        eprintln!("native v4 oracle skipped: needs Linux x86-64 AVX-512F/BW/DQ/VL; Unicorn cannot decode opmask/EVEX forms");
    }
    let mut failures = Vec::new();
    for &code in v4::CODES {
        for seed in 0..8 {
            let input = v4::input(&[code], seed);
            if let Err(diff) = v4::check(&input) {
                failures.push(format!("{code:?}, seed={seed}: {diff}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn v4_mixed_programs_match_interp() {
    for seed in 0..8 {
        let codes: Vec<_> = (0..24)
            .map(|n| v4::CODES[(seed as usize + n * 17) % v4::CODES.len()])
            .collect();
        v4::check(&v4::input(&codes, seed))
            .unwrap_or_else(|diff| panic!("seed={seed}, {codes:?}: {diff}"));
    }
}
