use super::*;

#[test]
fn wgsl_graph_validates_without_optional_capabilities() {
    let module =
        naga::front::wgsl::parse_str(WGSL).unwrap_or_else(|e| panic!("{}", e.emit_to_string(WGSL)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap();
    assert_eq!(module.entry_points.len(), 5);
    assert_eq!(std::mem::size_of::<Config>(), 80);
    assert_eq!(std::mem::size_of::<Atom>(), 64);
}
