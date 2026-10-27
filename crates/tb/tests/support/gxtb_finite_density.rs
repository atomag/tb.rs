//! Explicit loader for frozen atom-only invariant residual coefficients.
pub fn table(mode:&str)->tb::xtb::gxtb::LocalResponseTable {
    use tb::xtb::gxtb::LocalResponseTable;
    assert!(matches!(mode,"protected"|"teacher"|"raw"));
    let path=std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/gxtb-anchored-density-20261013/tables.json");
    let data:serde_json::Value=serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let entries:Vec<_>=data["tables"][mode].as_array().unwrap().iter().map(|r|{
        let z=r["atomic_number"].as_u64().unwrap() as usize;
        let a=r["coefficients"].as_array().unwrap();assert_eq!(a.len(),40);
        (z,std::array::from_fn(|i|a[i].as_f64().unwrap()))
    }).collect();
    LocalResponseTable::new(entries.iter().map(|(z,_)|(*z,[0.0;4])).collect()).unwrap()
        .with_density_polynomials(entries).unwrap()
}
