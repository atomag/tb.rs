//! Export immutable atom-only radial data for the revgxtb product operator.
//! No molecular reference energy, target density, or voltage enters this file.
use serde_json::json;
use sha2::{Digest, Sha256};
use tb::xtb::qvszp::{gxtb_qvszp_basis_table, qvszp_primitive_gaussian_normalization};

#[test]
#[ignore = "offline generation of immutable radial-operator inputs"]
fn export_product_basis() {
    let table = gxtb_qvszp_basis_table();
    let mut elements = Vec::new();
    for z in [1_usize, 3, 6, 8] {
        let descriptors = table.gxtb_element_shell_descriptors(z).unwrap();
        let mut hash = Sha256::new();
        hash.update((z as u64).to_le_bytes());
        let mut shells = Vec::new();
        for desc in descriptors {
            assert!(desc.angular <= 1, "unsupported angular momentum");
            hash.update((desc.angular as u64).to_le_bytes());
            hash.update((desc.primitives.len() as u64).to_le_bytes());
            let mut exponents = Vec::new();
            let mut c0 = Vec::new();
            let mut c1 = Vec::new();
            for p in &desc.primitives {
                hash.update(p.exponent.to_le_bytes());
                hash.update(p.base_coefficient.to_le_bytes());
                hash.update(p.charge_coefficient.to_le_bytes());
                let norm = qvszp_primitive_gaussian_normalization(desc.angular, p.exponent).unwrap();
                exponents.push(p.exponent);
                c0.push(p.base_coefficient / norm);
                c1.push(p.charge_coefficient / norm);
            }
            let probes: Vec<_> = [-1.1, -0.3, 0.0, 0.8, 2.0].map(|q| {
                let state = desc.normalization_state(q).unwrap();
                json!({"q":q,"normalization":state.normalization})
            }).into();
            shells.push(json!({"angular":desc.angular,"exponents":exponents,
                "primitive_normalized_c0":c0,"primitive_normalized_c1":c1,"normalization_probes":probes}));
        }
        elements.push(json!({"atomic_number":z,"shells":shells,
            "descriptor_sha256":format!("{:x}",hash.finalize())}));
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/revgxtb-native-20261014");
    std::fs::create_dir_all(&root).unwrap();
    let result = json!({"schema":1,"source":"native q-vSZP SCF-basis descriptors",
        "energy_fitting":false,"elements":elements});
    std::fs::write(root.join("basis.json"),serde_json::to_string_pretty(&result).unwrap()+"\n").unwrap();
    println!("REV_PRODUCT_BASIS {}",json!({"elements":[1,3,6,8],"path":root.join("basis.json")}));
}
