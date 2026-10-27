//! Historical raw-BvK kernel diagnostic, independent of SCF branch selection.
//! Production now uses WS regularization; this audit retains the old alias evidence.
//! Enlarging the lattice while retaining one local shell probes the self-image
//! diagonal of the corresponding full supercell exactly: shell hardness and R0
//! depend on element/shell, not on the population or the replicated atom count.
//! This does not construct a phase energy or certify a voltage error bound.
#![cfg(feature = "gxtb-audit")]
use mctc::io::{read_poscar, CoordinateUnit, Lattice, Structure};
use serde_json::json;
use std::{fs::File, path::PathBuf};
use tb::audit::exchange::{
    gxtb_kfock_default_parameter_table, gxtb_mfx_effective_pair_hardness,
    gxtb_mfx_reference_distances_from_tables, gxtb_mfx_shell_hardness,
    mfx_screened_gamma_from_effective_hardness,
};
use tb::basis::BasisSet;
use tb::xtb::gxtb::exchange::mulliken::Kernel;
fn input(name: &str) -> Structure {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives")
        .join(format!("{name}.poscar"));
    read_poscar(File::open(p).unwrap(), CoordinateUnit::Angstrom).unwrap()
}

#[test]
fn gamma_self_image_scalar_sum_is_counted_once() {
    let s = input("liBcc");
    let basis = BasisSet::new_gfn2(&s).unwrap();
    let mut table = gxtb_kfock_default_parameter_table(&s, &basis).unwrap();
    table.density=tb::audit::exchange::gxtb_mfx_untruncated_lattice_sum(&s,&basis,None).unwrap().0;
    let refs = gxtb_mfx_reference_distances_from_tables(&s).unwrap();
    let k = Kernel::gxtb_2025_defaults();
    let mut rows = Vec::new();
    for local in 0..basis.nsh_at[0] {
        let u = gxtb_mfx_shell_hardness(3, local).unwrap();
        let image_u = gxtb_mfx_effective_pair_hardness(u, u, 1., local, local, false).unwrap();
        let center_u = gxtb_mfx_effective_pair_hardness(u, u, 1., local, local, true).unwrap();
        let center =
            mfx_screened_gamma_from_effective_hardness(0., refs[[0, 0]], center_u, k).unwrap();
        let mut summed = 0.;
        // Independent rectangular integer lattice traversal; neither the production
        // translation generator nor the production tail/switch algorithm is reused.
        for x in -40..=40 {
            for y in -40..=40 {
                for z in -40..=40 {
                    if x == 0 && y == 0 && z == 0 {
                        continue;
                    }
                    let t = s.lattice.as_ref().unwrap().vectors
                        * nalgebra::Vector3::new(x as f64, y as f64, z as f64);
                    let r = t.norm();
                    let beta =
                        k.screening_intercept + k.screening_reference_distance_slope * refs[[0, 0]];
                    let numerator = k.fock_exchange_fraction
                        + (1. - k.fock_exchange_fraction) * libm::erf(k.range_separation * r);
                    summed += numerator / (r + (-beta * r).exp() / image_u);
                }
            }
        }
        let actual = table.density[[local, local]] - center;
        assert!(
            (summed - actual).abs() < 1e-9,
            "shell {local} sum={summed:e} actual={actual:e}"
        );
        rows.push(json!({"shell":local,"image_sum_hartree":summed,"production_image_sum_hartree":actual,"absolute_error":(summed-actual).abs()}));
    }
    println!(
        "GAMMA_SAMPLING {}",
        json!({"kind":"independent_self_image_sum","rows":rows,"double_count_detected":false})
    );
}

#[test]
fn gamma_self_image_alias_is_resolved_by_lattice_size() {
    let mut report = Vec::new();
    for phase in ["liBcc", "graphite", "lic6", "lic12"] {
        let original = input(phase);
        let basis = BasisSet::new_gfn2(&original).unwrap();
        let mut isolated = original.clone();
        isolated.periodic = mctc::io::PeriodicBoundary::None;
        isolated.lattice = None;
        let central = gxtb_kfock_default_parameter_table(&isolated, &basis).unwrap();
        let mut previous_nested: Option<Vec<f64>> = None;
        let mut rows = Vec::new();
        for mesh in [
            [1, 1, 1],
            [2, 2, 2],
            [3, 3, 3],
            [4, 4, 4],
            [6, 6, 6],
            [8, 8, 8],
            [12, 12, 12],
        ] {
            let mut cell = original.clone();
            let mut lattice = cell.lattice.as_ref().unwrap().vectors;
            for a in 0..3 {
                lattice.column_mut(a).scale_mut(mesh[a] as f64);
            }
            cell.lattice = Some(Lattice::new(lattice));
            let mut table = gxtb_kfock_default_parameter_table(&cell, &basis).unwrap();
            table.density=tb::audit::exchange::gxtb_mfx_untruncated_lattice_sum(&cell,&basis,None).unwrap().0;
            let alias = &table.density - &central.density;
            let diagonal: Vec<_> = (0..basis.nsh).map(|i| alias[[i, i]]).collect();
            assert!(diagonal.iter().all(|&x| x >= -1e-12 && x.is_finite()));
            // The cubic nested meshes 1->2,2->4,4->8 have an exact subset relation.
            if matches!(mesh[0], 1 | 2 | 4 | 8) {
                if let Some(old) = &previous_nested {
                    assert!(diagonal
                        .iter()
                        .zip(old)
                        .all(|(new, old)| *new <= old + 1e-10));
                }
                previous_nested = Some(diagonal.clone());
            }
            let max = diagonal.iter().copied().fold(0., f64::max);
            rows.push(json!({"mesh":mesh,"self_image_diagonal_hartree":diagonal,"max_self_image_diagonal_hartree":max,
      "full_supercell_atoms":original.natoms*mesh.iter().product::<usize>()}));
        }
        assert!(
            rows.last().unwrap()["max_self_image_diagonal_hartree"]
                .as_f64()
                .unwrap()
                < rows[0]["max_self_image_diagonal_hartree"].as_f64().unwrap() * 1e-3
        );
        report.push(json!({"phase":phase,"rows":rows}));
    }
    println!(
        "GAMMA_SAMPLING {}",
        json!({"kind":"self_image_alias_ladder","phase_energy_evaluated":false,
   "voltage_error_bound":null,"phases":report})
    );
}
