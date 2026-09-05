use super::super::*;
use crate::scf::geometry::build_integral_bundle_and_local_centered_vector_matrix_for_structure;
use crate::xtb::gxtb::Model as GxtbModel;
use crate::xtb::h0::gxtb_h0_binary_anisotropy_field;
use mctc::io::{Element, Structure};
use nalgebra::Point3;

fn close(label: &str, actual: f32, expected: f32, tolerance: f32) {
    super::assert_close(label, actual, expected, tolerance);
}

fn fixture() -> GxtbH1LocalCenteredInputF32 {
    let nao = 5usize;
    let atom_count = 3usize;
    let overlap = (0..nao)
        .flat_map(|row| {
            (0..nao).map(move |col| {
                if row == col {
                    1.0
                } else {
                    0.08 * (row + col + 1) as f32 - 0.013 * (row * col) as f32
                }
            })
        })
        .collect::<Vec<_>>();
    let dipole_col = (0..nao)
        .flat_map(|row| {
            (0..nao).map(move |col| {
                [
                    0.031 * (row + 1) as f32 - 0.017 * (col + 1) as f32,
                    -0.023 * (row + 1) as f32 + 0.019 * (col + 1) as f32,
                    0.011 * (row + col + 1) as f32,
                ]
            })
        })
        .collect::<Vec<_>>();
    GxtbH1LocalCenteredInputF32 {
        nao: nao as u32,
        atom_count: atom_count as u32,
        ao_atoms: vec![0, 0, 1, 2, 2],
        positions: vec![[0.2, -0.1, 0.3], [1.4, 0.5, -0.2], [-0.7, 1.1, 0.8]],
        field: vec![[0.3, -0.4, 0.5], [-0.2, 0.7, -0.6], [0.11, -0.09, 0.17]],
        overlap,
        dipole_col,
    }
}

fn f64_reference(input: &GxtbH1LocalCenteredInputF32) -> Vec<f32> {
    let nao = input.nao as usize;
    let mut directed = vec![0.0_f64; nao * nao];
    for row in 0..nao {
        let row_atom = input.ao_atoms[row] as usize;
        for col in 0..nao {
            let col_atom = input.ao_atoms[col] as usize;
            let index = row * nao + col;
            let shift = [
                f64::from(input.positions[col_atom][0] - input.positions[row_atom][0]),
                f64::from(input.positions[col_atom][1] - input.positions[row_atom][1]),
                f64::from(input.positions[col_atom][2] - input.positions[row_atom][2]),
            ];
            let overlap = f64::from(input.overlap[index]);
            let mut correction = 0.0_f64;
            for component in 0..3 {
                let dipole_col = f64::from(input.dipole_col[index][component]);
                let dipole_row = dipole_col + shift[component] * overlap;
                correction -= 0.5
                    * (f64::from(input.field[col_atom][component]) * dipole_col
                        + f64::from(input.field[row_atom][component]) * dipole_row);
            }
            directed[index] = correction;
        }
    }
    let mut output = vec![0.0_f32; nao * nao];
    for row in 0..nao {
        for col in 0..nao {
            output[row * nao + col] =
                (0.5 * (directed[row * nao + col] + directed[col * nao + row])) as f32;
        }
    }
    output
}

fn ao_atom_map(basis: &crate::basis::BasisSet, natoms: usize) -> Vec<u32> {
    let mut owners = vec![u32::MAX; basis.nao()];
    for atom in 0..natoms {
        for local_shell in 0..basis.nsh_at[atom] {
            let shell = basis.ish_at[atom] + local_shell;
            for local_ao in 0..basis.nao_sh[shell] {
                owners[basis.iao_sh[shell] + local_ao] = atom as u32;
            }
        }
    }
    assert!(owners.iter().all(|&owner| owner != u32::MAX));
    owners
}

#[test]
fn released_gxtb_static_h1_matches_independent_f64_and_is_symmetric() {
    let input = fixture();
    let actual = gxtb_h1_local_centered_matrix_f32(&input).unwrap();
    let expected = f64_reference(&input);
    let nao = input.nao as usize;
    for row in 0..nao {
        for col in 0..nao {
            let index = row * nao + col;
            close(
                &format!("released static H1 ({row},{col})"),
                actual[index],
                expected[index],
                2.0e-6,
            );
            close(
                &format!("released static H1 symmetry ({row},{col})"),
                actual[index],
                actual[col * nao + row],
                0.0,
            );
        }
    }
}

#[test]
fn released_gxtb_static_h1_is_invariant_to_common_position_translation() {
    let input = fixture();
    let reference = gxtb_h1_local_centered_matrix_f32(&input).unwrap();
    let mut translated = input.clone();
    for position in &mut translated.positions {
        position[0] += 4.25;
        position[1] -= 3.5;
        position[2] += 1.75;
    }
    let actual = gxtb_h1_local_centered_matrix_f32(&translated).unwrap();
    for (index, (&value, &expected)) in actual.iter().zip(&reference).enumerate() {
        close(
            &format!("translated released static H1 value {index}"),
            value,
            expected,
            2.0e-7,
        );
    }
}

#[test]
fn released_gxtb_static_h1_matches_production_water_normal_basis() {
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
            Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
        ],
    )
    .unwrap();
    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let field = gxtb_h0_binary_anisotropy_field(&structure).unwrap();
    let (integrals, expected) =
        build_integral_bundle_and_local_centered_vector_matrix_for_structure(
            &prepared.acp_basis,
            &structure,
            field.view(),
        )
        .unwrap();
    let dipole = integrals.materialize_dipole_dense(prepared.acp_basis.nao());
    let nao = prepared.acp_basis.nao();
    let input = GxtbH1LocalCenteredInputF32 {
        nao: nao as u32,
        atom_count: structure.natoms as u32,
        ao_atoms: ao_atom_map(&prepared.acp_basis, structure.natoms),
        positions: structure
            .positions
            .iter()
            .map(|position| [position.x as f32, position.y as f32, position.z as f32])
            .collect(),
        field: (0..structure.natoms)
            .map(|atom| {
                [
                    field[[atom, 0]] as f32,
                    field[[atom, 1]] as f32,
                    field[[atom, 2]] as f32,
                ]
            })
            .collect(),
        overlap: integrals
            .overlap
            .iter()
            .map(|value| *value as f32)
            .collect(),
        dipole_col: (0..nao)
            .flat_map(|row| {
                let dipole = &dipole;
                (0..nao).map(move |col| {
                    [
                        dipole[0][[row, col]] as f32,
                        dipole[1][[row, col]] as f32,
                        dipole[2][[row, col]] as f32,
                    ]
                })
            })
            .collect(),
    };
    let actual = gxtb_h1_local_centered_matrix_f32(&input).unwrap();
    for ((row, col), &reference) in expected.indexed_iter() {
        close(
            &format!("production water released static H1 ({row},{col})"),
            actual[row * nao + col],
            reference as f32,
            3.0e-5,
        );
    }
    for ((row, col), &reference) in prepared.one_electron.h_h1_anisotropy.indexed_iter() {
        close(
            &format!("prepared water released static H1 ({row},{col})"),
            actual[row * nao + col],
            reference as f32,
            3.0e-5,
        );
    }
}

#[test]
fn released_gxtb_static_h1_rejects_invalid_ao_owner() {
    let mut input = fixture();
    input.ao_atoms[0] = input.atom_count;
    assert!(gxtb_h1_local_centered_matrix_f32(&input).is_err());
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_released_gxtb_static_h1_matches_cpu_f32_on_metal() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping released g-xTB static H1 Metal correctness test: {error}");
            return;
        }
    };
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);
    context.validate_all_pipelines_blocking().unwrap();

    let input = fixture();
    let cpu = gxtb_h1_local_centered_matrix_f32(&input).unwrap();
    let gpu = context.gxtb_h1_local_centered_matrix_f32(&input).unwrap();
    for (index, (&actual, &expected)) in gpu.iter().zip(&cpu).enumerate() {
        close(
            &format!("Metal released static H1 value {index}"),
            actual,
            expected,
            2.0e-6,
        );
    }
}
