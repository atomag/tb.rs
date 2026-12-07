use super::super::*;

fn assert_block_gate(label: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{label} extent");
    let mut delta2 = 0.0_f64;
    let mut reference2 = 0.0_f64;
    let mut max_delta = 0.0_f32;
    let mut max_reference = 0.0_f32;
    for (&value, &reference) in actual.iter().zip(expected) {
        let delta = value - reference;
        delta2 += f64::from(delta) * f64::from(delta);
        reference2 += f64::from(reference) * f64::from(reference);
        max_delta = max_delta.max(delta.abs());
        max_reference = max_reference.max(reference.abs());
    }
    let relative = delta2.sqrt() / reference2.sqrt().max(1.0e-20);
    assert!(
        relative <= 1.0e-3,
        "{label}: relative Frobenius error {relative:.6e} exceeds 1e-3"
    );
    let max_tolerance = 3.0e-5 + 1.0e-3 * max_reference;
    assert!(
        max_delta <= max_tolerance,
        "{label}: max error {max_delta:.6e} exceeds {max_tolerance:.6e}"
    );
}

fn synthetic_fixture() -> (
    Vec<GxtbQvszpAtomF32>,
    Vec<GxtbQvszpShellInputF32>,
    Vec<GxtbEhtShellF32>,
    Vec<GxtbQvszpH0AtomPairF32>,
) {
    let atoms = vec![
        GxtbQvszpAtomF32 {
            charge: -0.23,
            coordination_number: 1.7,
            eeqbc_charge: -0.18,
            parameters: [1.04, 0.13, 0.08, -0.025],
        },
        GxtbQvszpAtomF32 {
            charge: 0.31,
            coordination_number: 3.2,
            eeqbc_charge: 0.27,
            parameters: [0.97, -0.06, 0.11, 0.018],
        },
    ];
    let mut shells = Vec::new();
    let mut eht_shells = Vec::new();
    for atom in 0..2u32 {
        for angular in 0..=3u32 {
            shells.push(GxtbQvszpShellInputF32 {
                angular,
                atom,
                primitives: vec![
                    GxtbQvszpPrimitiveF32 {
                        exponent: 0.72 + 0.19 * angular as f32 + 0.07 * atom as f32,
                        base_coefficient: 0.46 - 0.025 * angular as f32,
                        charge_coefficient: 0.031 + 0.006 * angular as f32,
                    },
                    GxtbQvszpPrimitiveF32 {
                        exponent: 1.31 + 0.13 * angular as f32 + 0.05 * atom as f32,
                        base_coefficient: -0.18 + 0.017 * angular as f32,
                        charge_coefficient: -0.014 + 0.003 * angular as f32,
                    },
                ],
            });
            eht_shells.push(GxtbEhtShellF32 {
                base_level: -0.61 + 0.075 * angular as f32 + 0.021 * atom as f32,
                cn_coefficient: 0.012 - 0.002 * angular as f32,
                coordination_number: atoms[atom as usize].coordination_number,
                radius: 1.08 + 0.09 * atom as f32,
                shell_polynomial: [
                    0.014 * (angular + 1) as f32,
                    -0.009 * (angular + 1) as f32,
                    0.0017 * (angular + 1) as f32,
                ],
            });
        }
    }
    let hscale = (0..16).map(|index| 1.42 + 0.019 * index as f32).collect();
    let atom_pairs = vec![GxtbQvszpH0AtomPairF32 {
        row_atom: 1,
        col_atom: 0,
        displacement: [1.17, -0.63, 0.48],
        diatomic_scales: [1.09, 0.87, 1.21],
        hscale,
        intcut: 1.0e12,
    }];
    (atoms, shells, eht_shells, atom_pairs)
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_resident_gxtb_h0_pipeline_matches_cpu_through_f_shells_on_metal() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping resident g-xTB H0 Metal correctness test: {error}");
            return;
        }
    };
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);
    context.validate_all_pipelines_blocking().unwrap();

    let (atoms, shells, eht_shells, pairs) = synthetic_fixture();
    let cpu = gxtb_qvszp_h0_atom_pairs_f32(&atoms, &shells, &eht_shells, &pairs).unwrap();
    let gpu = context
        .gxtb_qvszp_h0_atom_pairs_f32(&atoms, &shells, &eht_shells, &pairs)
        .unwrap();
    assert_block_gate(
        "resident Metal s/p/d/f H0",
        &gpu[0].hamiltonian,
        &cpu[0].hamiltonian,
    );
}

