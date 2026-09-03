use super::super::*;
use crate::xtb::h0::{gxtb_h0_pair_block_contributions, CoreHamiltonian};
use crate::xtb::qvszp::{gxtb_qvszp_basis_table, QvszpShellDescriptor};
use mctc::io::{Element, Structure};
use nalgebra::Point3;

fn shell_input(atom: u32, descriptor: &QvszpShellDescriptor) -> GxtbQvszpShellInputF32 {
    GxtbQvszpShellInputF32 {
        angular: descriptor.angular as u32,
        atom,
        primitives: descriptor
            .primitives
            .iter()
            .map(|primitive| GxtbQvszpPrimitiveF32 {
                exponent: primitive.exponent as f32,
                base_coefficient: primitive.base_coefficient as f32,
                charge_coefficient: primitive.charge_coefficient as f32,
            })
            .collect(),
    }
}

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

fn water_fixture() -> (
    Vec<GxtbQvszpAtomF32>,
    Vec<GxtbQvszpShellInputF32>,
    Vec<GxtbEhtShellF32>,
    Vec<GxtbQvszpH0AtomPairF32>,
    Vec<f32>,
) {
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
            Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
        ],
    )
    .unwrap();
    let effective_charges = [-0.03702146994098871, 0.3062218254099106, 0.3062218254099106];
    let table = gxtb_qvszp_basis_table();
    let basis = table
        .gxtb_h0_basis_set(&structure, &effective_charges)
        .unwrap();
    let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).unwrap();
    let shell_selfenergy = (0..basis.nsh)
        .map(|shell| {
            let atom = basis.sh2at[shell];
            h0.get_selfenergy(basis.atom_types[atom], shell - basis.ish_at[atom])
        })
        .collect::<Vec<_>>();
    let contributions =
        gxtb_h0_pair_block_contributions(&h0, &structure, &basis, &shell_selfenergy).unwrap();
    let anchor = contributions
        .iter()
        .find(|contribution| {
            contribution.translation_index == 0
                && contribution.iat != contribution.jat
                && (structure.elements[contribution.iat] == Element::Oxygen
                    || structure.elements[contribution.jat] == Element::Oxygen)
        })
        .expect("water must contain a central O-H H0 block");

    let mut atoms = Vec::with_capacity(structure.natoms);
    let mut qvszp_shells = Vec::new();
    let mut eht_shells = Vec::new();
    for atom in 0..structure.natoms {
        atoms.push(GxtbQvszpAtomF32 {
            charge: effective_charges[atom] as f32,
            coordination_number: 0.0,
            eeqbc_charge: 0.0,
            parameters: [1.0, 0.0, 0.0, 0.0],
        });
        let atomic_number = structure.elements[atom].atomic_number() as usize;
        for descriptor in table
            .gxtb_h0_element_shell_descriptors(atomic_number)
            .unwrap()
        {
            qvszp_shells.push(shell_input(atom as u32, &descriptor));
        }
        let type_index = basis.atom_types[atom];
        for local_shell in 0..basis.nsh_at[atom] {
            let shell = basis.ish_at[atom] + local_shell;
            eht_shells.push(GxtbEhtShellF32 {
                base_level: shell_selfenergy[shell] as f32,
                cn_coefficient: 0.0,
                coordination_number: 0.0,
                radius: h0.rad[type_index] as f32,
                shell_polynomial: [
                    h0.shpoly[[local_shell, type_index]] as f32,
                    h0.shpoly2[[local_shell, type_index]] as f32,
                    h0.shpoly4[[local_shell, type_index]] as f32,
                ],
            });
        }
    }

    let type_i = basis.atom_types[anchor.iat];
    let type_j = basis.atom_types[anchor.jat];
    let row_shell_count = basis.nsh_at[anchor.jat];
    let col_shell_count = basis.nsh_at[anchor.iat];
    let mut hscale = Vec::with_capacity(row_shell_count * col_shell_count);
    for local_row in 0..row_shell_count {
        for local_col in 0..col_shell_count {
            hscale.push(h0.hscale[[local_row, local_col, type_j, type_i]] as f32);
        }
    }
    let atom_pairs = vec![GxtbQvszpH0AtomPairF32 {
        row_atom: anchor.jat as u32,
        col_atom: anchor.iat as u32,
        displacement: [
            anchor.vector[0] as f32,
            anchor.vector[1] as f32,
            anchor.vector[2] as f32,
        ],
        diatomic_scales: [
            h0.ksig[[type_j, type_i]] as f32,
            h0.kpi[[type_j, type_i]] as f32,
            h0.kdel[[type_j, type_i]] as f32,
        ],
        hscale,
        intcut: basis.intcut as f32,
    }];

    let rows = row_shell_count * row_shell_count;
    let cols = col_shell_count * col_shell_count;
    let mut expected = vec![0.0_f32; rows * cols];
    for contribution in contributions.iter().filter(|contribution| {
        contribution.iat == anchor.iat
            && contribution.jat == anchor.jat
            && contribution.translation_index == anchor.translation_index
    }) {
        let row_offset = contribution.local_row_shell * contribution.local_row_shell;
        let col_offset = contribution.local_col_shell * contribution.local_col_shell;
        for row in 0..contribution.nrows {
            for col in 0..contribution.ncols {
                expected[(row_offset + row) * cols + col_offset + col] =
                    contribution.value(row, col) as f32;
            }
        }
    }
    (atoms, qvszp_shells, eht_shells, atom_pairs, expected)
}

#[test]
fn resident_gxtb_h0_pipeline_matches_maintained_water_pair_block() {
    let (atoms, shells, eht_shells, pairs, expected) = water_fixture();
    let actual = gxtb_qvszp_h0_atom_pairs_f32(&atoms, &shells, &eht_shells, &pairs).unwrap();
    assert_eq!(actual.len(), 1);
    assert_block_gate("resident CPU water H0", &actual[0].hamiltonian, &expected);
}

#[test]
fn resident_gxtb_h0_pipeline_rejects_noncontiguous_shell_sequence() {
    let (atoms, mut shells, eht_shells, pairs) = synthetic_fixture();
    shells.retain(|shell| !(shell.atom == 0 && shell.angular == 1));
    assert!(gxtb_qvszp_h0_atom_pairs_f32(&atoms, &shells, &eht_shells, &pairs).is_err());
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

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_resident_gxtb_h0_pipeline_matches_maintained_water_pair_block() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping resident water H0 Metal correctness test: {error}");
            return;
        }
    };
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);

    let (atoms, shells, eht_shells, pairs, expected) = water_fixture();
    let gpu = context
        .gxtb_qvszp_h0_atom_pairs_f32(&atoms, &shells, &eht_shells, &pairs)
        .unwrap();
    assert_block_gate("resident Metal water H0", &gpu[0].hamiltonian, &expected);
}
