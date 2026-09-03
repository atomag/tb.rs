use super::super::*;
use crate::xtb::h0::{gxtb_h0_pair_block_contributions, CoreHamiltonian};
use crate::xtb::qvszp::gxtb_qvszp_basis_table;
use mctc::io::{Element, Structure};
use nalgebra::Point3;

fn close(label: &str, actual: f32, expected: f32, tolerance: f32) {
    super::assert_close(label, actual, expected, tolerance);
}

fn patterned_values(rows: usize, cols: usize, seed: f32) -> Vec<f32> {
    (0..rows)
        .flat_map(|row| {
            (0..cols).map(move |col| {
                seed + 0.021 * (row + 1) as f32 - 0.016 * (col + 1) as f32
                    + 0.0017 * (row * col) as f32
            })
        })
        .collect()
}

fn fixture() -> Vec<GxtbEhtAoBlockF32> {
    vec![
        GxtbEhtAoBlockF32 {
            row_shell_count: 1,
            col_shell_count: 1,
            scaled_overlap: vec![0.48],
            shell_factors: vec![-0.73],
        },
        GxtbEhtAoBlockF32 {
            row_shell_count: 3,
            col_shell_count: 2,
            scaled_overlap: patterned_values(9, 4, 0.04),
            shell_factors: vec![0.7, -0.4, 1.1, 0.3, -0.8, 1.6],
        },
        GxtbEhtAoBlockF32 {
            row_shell_count: 4,
            col_shell_count: 4,
            scaled_overlap: patterned_values(16, 16, -0.09),
            shell_factors: (0..16).map(|index| 0.17 * (index + 1) as f32).collect(),
        },
    ]
}

fn shell_index(ao: usize) -> usize {
    if ao >= 9 {
        3
    } else if ao >= 4 {
        2
    } else if ao >= 1 {
        1
    } else {
        0
    }
}

#[test]
fn gxtb_eht_ao_assembly_uses_the_complete_local_shell_factor_map() {
    let blocks = fixture();
    let actual = gxtb_eht_assemble_ao_blocks_f32(&blocks).unwrap();
    for (block_index, block) in blocks.iter().enumerate() {
        let rows = gxtb_diatomic_dimension_f32(block.row_shell_count).unwrap();
        let cols = gxtb_diatomic_dimension_f32(block.col_shell_count).unwrap();
        for row in 0..rows {
            for col in 0..cols {
                let factor = block.shell_factors
                    [shell_index(row) * block.col_shell_count as usize + shell_index(col)];
                let expected = block.scaled_overlap[row * cols + col] * factor;
                close(
                    &format!("g-xTB EHT AO block {block_index} ({row},{col})"),
                    actual[block_index][row * cols + col],
                    expected,
                    0.0,
                );
            }
        }
    }
}

#[test]
fn gxtb_eht_ao_assembly_matches_a_production_water_pair_block() {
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
    let basis = gxtb_qvszp_basis_table()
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
                && (basis.nsh_at[contribution.iat] > 1 || basis.nsh_at[contribution.jat] > 1)
        })
        .expect("water must contain an O-H g-xTB H0 pair block");
    let group = contributions
        .iter()
        .filter(|contribution| {
            contribution.iat == anchor.iat
                && contribution.jat == anchor.jat
                && contribution.translation_index == anchor.translation_index
        })
        .collect::<Vec<_>>();

    let row_shell_count = basis.nsh_at[anchor.jat];
    let col_shell_count = basis.nsh_at[anchor.iat];
    let rows = row_shell_count * row_shell_count;
    let cols = col_shell_count * col_shell_count;
    let mut scaled_overlap = vec![0.0_f32; rows * cols];
    let mut shell_factors = vec![0.0_f32; row_shell_count * col_shell_count];
    let mut expected = vec![0.0_f32; rows * cols];
    for contribution in group {
        let factor_index =
            contribution.local_row_shell * col_shell_count + contribution.local_col_shell;
        shell_factors[factor_index] = contribution.hfactor as f32;
        let row_offset = contribution.local_row_shell * contribution.local_row_shell;
        let col_offset = contribution.local_col_shell * contribution.local_col_shell;
        for row_local in 0..contribution.nrows {
            for col_local in 0..contribution.ncols {
                let target = (row_offset + row_local) * cols + col_offset + col_local;
                let value = contribution.value(row_local, col_local);
                expected[target] = value as f32;
                scaled_overlap[target] = (value / contribution.hfactor) as f32;
            }
        }
    }

    let block = GxtbEhtAoBlockF32 {
        row_shell_count: row_shell_count as u32,
        col_shell_count: col_shell_count as u32,
        scaled_overlap,
        shell_factors,
    };
    let actual = gxtb_eht_assemble_ao_blocks_f32(&[block]).unwrap();
    for (index, (&value, &reference)) in actual[0].iter().zip(&expected).enumerate() {
        close(
            &format!("production water g-xTB H0 AO value {index}"),
            value,
            reference,
            2.0e-6,
        );
    }
}

#[test]
fn gxtb_eht_ao_assembly_rejects_wrong_factor_extent() {
    let invalid = GxtbEhtAoBlockF32 {
        row_shell_count: 2,
        col_shell_count: 2,
        scaled_overlap: vec![0.0; 16],
        shell_factors: vec![0.0; 3],
    };
    assert!(gxtb_eht_assemble_ao_blocks_f32(&[invalid]).is_err());
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn webgpu_gxtb_eht_ao_assembly_matches_cpu_f32_on_metal() {
    let context = match WebGpuContext::request_blocking() {
        Ok(context) => context,
        Err(error) => {
            eprintln!("skipping g-xTB EHT AO Metal correctness test: {error}");
            return;
        }
    };
    #[cfg(target_os = "macos")]
    assert_eq!(context.adapter_info().backend, wgpu::Backend::Metal);
    context.validate_all_pipelines_blocking().unwrap();

    let blocks = fixture();
    let cpu = gxtb_eht_assemble_ao_blocks_f32(&blocks).unwrap();
    let gpu = context.gxtb_eht_assemble_ao_blocks_f32(&blocks).unwrap();
    for (block_index, (actual, expected)) in gpu.iter().zip(&cpu).enumerate() {
        for (value_index, (&value, &reference)) in actual.iter().zip(expected).enumerate() {
            close(
                &format!("Metal g-xTB EHT AO block {block_index} value {value_index}"),
                value,
                reference,
                2.0e-7,
            );
        }
    }
}
