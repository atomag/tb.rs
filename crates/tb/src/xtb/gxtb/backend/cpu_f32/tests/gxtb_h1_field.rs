use super::super::*;
use crate::xtb::h0::{
    gxtb_h0_binary_anisotropy_field, gxtb_h0_binary_anisotropy_pair_scale,
    gxtb_h0_binary_anisotropy_reference_distance,
};
use mctc::io::{Element, Structure};
use nalgebra::Point3;

fn close(label: &str, actual: f32, expected: f32, tolerance: f32) {
    super::assert_close(label, actual, expected, tolerance);
}

fn synthetic_fixture() -> GxtbH1FieldInputF32 {
    GxtbH1FieldInputF32 {
        atom_count: 3,
        offsets: vec![0, 2, 4, 6],
        terms: vec![
            GxtbH1FieldTermF32 {
                displacement: [1.2, -0.4, 0.7],
                pair_scale: 0.31,
                reference_distance: 2.1,
                sign: -1.0,
            },
            GxtbH1FieldTermF32 {
                displacement: [-0.8, 1.1, 0.3],
                pair_scale: -0.22,
                reference_distance: 1.7,
                sign: 1.0,
            },
            GxtbH1FieldTermF32 {
                displacement: [1.2, -0.4, 0.7],
                pair_scale: 0.31,
                reference_distance: 2.1,
                sign: 1.0,
            },
            GxtbH1FieldTermF32 {
                displacement: [0.5, 0.9, -1.3],
                pair_scale: 0.47,
                reference_distance: 2.4,
                sign: -1.0,
            },
            GxtbH1FieldTermF32 {
                displacement: [-0.8, 1.1, 0.3],
                pair_scale: -0.22,
                reference_distance: 1.7,
                sign: -1.0,
            },
            GxtbH1FieldTermF32 {
                displacement: [0.5, 0.9, -1.3],
                pair_scale: 0.47,
                reference_distance: 2.4,
                sign: 1.0,
            },
        ],
        steepness: 1.5,
    }
}

fn water_structure() -> Structure {
    Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
            Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
        ],
    )
    .unwrap()
}

fn finite_structure_adjacency(structure: &Structure) -> GxtbH1FieldInputF32 {
    let mut per_atom = vec![Vec::new(); structure.natoms];
    for iat in 0..structure.natoms {
        for jat in 0..iat {
            let pair_scale = gxtb_h0_binary_anisotropy_pair_scale(
                structure.elements[iat].atomic_number() as usize,
                structure.elements[jat].atomic_number() as usize,
            )
            .unwrap() as f32;
            let reference_distance = gxtb_h0_binary_anisotropy_reference_distance(
                structure.elements[iat].atomic_number() as usize,
                structure.elements[jat].atomic_number() as usize,
            )
            .unwrap() as f32;
            let displacement = [
                (structure.positions[iat].x - structure.positions[jat].x) as f32,
                (structure.positions[iat].y - structure.positions[jat].y) as f32,
                (structure.positions[iat].z - structure.positions[jat].z) as f32,
            ];
            per_atom[iat].push(GxtbH1FieldTermF32 {
                displacement,
                pair_scale,
                reference_distance,
                sign: -1.0,
            });
            per_atom[jat].push(GxtbH1FieldTermF32 {
                displacement,
                pair_scale,
                reference_distance,
                sign: 1.0,
            });
        }
    }
    let mut offsets = Vec::with_capacity(structure.natoms + 1);
    let mut terms = Vec::new();
    offsets.push(0);
    for atom_terms in per_atom {
        terms.extend(atom_terms);
        offsets.push(terms.len() as u32);
    }
    GxtbH1FieldInputF32 {
        atom_count: structure.natoms as u32,
        offsets,
        terms,
        steepness: 1.5,
    }
}

#[test]
fn released_gxtb_static_h1_field_conserves_pair_sum() {
    let input = synthetic_fixture();
    let field = gxtb_h1_binary_field_f32(&input).unwrap();
    for component in 0..3 {
        let total = field.iter().map(|value| value[component]).sum::<f32>();
        close(
            &format!("released static H1 field total component {component}"),
            total,
            0.0,
            2.0e-7,
        );
    }
}

#[test]
fn released_gxtb_static_h1_field_cancels_opposite_image_terms() {
    let input = GxtbH1FieldInputF32 {
        atom_count: 1,
        offsets: vec![0, 2],
        terms: vec![
            GxtbH1FieldTermF32 {
                displacement: [1.3, -0.7, 0.2],
                pair_scale: 0.41,
                reference_distance: 2.0,
                sign: 1.0,
            },
            GxtbH1FieldTermF32 {
                displacement: [-1.3, 0.7, -0.2],
                pair_scale: 0.41,
                reference_distance: 2.0,
                sign: 1.0,
            },
        ],
        steepness: 1.5,
    };
    let field = gxtb_h1_binary_field_f32(&input).unwrap();
    for component in 0..3 {
        close(
            &format!("opposite image component {component}"),
            field[0][component],
            0.0,
            1.0e-7,
        );
    }
}

#[test]
fn released_gxtb_static_h1_field_matches_production_water() {
    let structure = water_structure();
    let input = finite_structure_adjacency(&structure);
    let actual = gxtb_h1_binary_field_f32(&input).unwrap();
    let expected = gxtb_h0_binary_anisotropy_field(&structure).unwrap();
    for atom in 0..structure.natoms {
        for component in 0..3 {
            close(
                &format!("production water field atom {atom} component {component}"),
                actual[atom][component],
                expected[[atom, component]] as f32,
                2.0e-5,
            );
        }
    }
}

#[test]
fn released_gxtb_static_h1_field_rejects_nonmonotone_offsets() {
    let mut input = synthetic_fixture();
    input.offsets[1] = 5;
    input.offsets[2] = 3;
    assert!(gxtb_h1_binary_field_f32(&input).is_err());
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_released_gxtb_static_h1_field_matches_cpu_f32_on_metal() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping released g-xTB static H1 field Metal test: {error}");
            return;
        }
    };
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);
    context.validate_all_pipelines_blocking().unwrap();

    let input = synthetic_fixture();
    let cpu = gxtb_h1_binary_field_f32(&input).unwrap();
    let gpu = context.gxtb_h1_binary_field_f32(&input).unwrap();
    for atom in 0..input.atom_count as usize {
        for component in 0..3 {
            close(
                &format!("Metal static H1 field atom {atom} component {component}"),
                gpu[atom][component],
                cpu[atom][component],
                2.0e-6,
            );
        }
    }
}
