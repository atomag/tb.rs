use super::*;

#[test]
fn periodic_wgsl_validates() {
    let module = naga::front::wgsl::parse_str(PERIODIC_WGSL)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(PERIODIC_WGSL)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap();
    assert!(PERIODIC_ENTRIES
        .iter()
        .all(|entry| module.entry_points.iter().any(|e| e.name == *entry)));
}
