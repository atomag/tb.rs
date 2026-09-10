use super::*;
use crate::basis::BasisSet;
use crate::scf::potential::ScfPotentialScratch;
use crate::xtb::gxtb::multipole::electrostatics::{Electrostatics, DampingParameters, TermWeights};
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3};
use ndarray::{array, Array2};

#[test]
fn periodic_resident_ewald_matches_independent_f64_nonzero_multipoles() {
    let context = WebGpuContext::request_blocking().expect("native WebGPU required");
    let charges = [0.31_f32, -0.27];
    let dipoles = [[0.18_f32, -0.07, 0.05], [-0.11, 0.16, 0.09]];
    let quadrupoles = [[0.21_f32, 0.03, -0.11, 0.07, -0.04, -0.10],
                       [-0.14, 0.08, 0.19, -0.05, 0.06, -0.05]];
    for skew in [0.0, 2.3] {
        let structure = Structure::new(vec![Element::Oxygen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.7, 0.4, -0.2)]).unwrap()
            .with_lattice(Lattice::new(Matrix3::new(12.0, skew, 0.0,
                0.0, 11.0, 0.7, 0.0, 0.0, 13.0)), PeriodicBoundary::Bulk);
        let model = Electrostatics::from_reference_distances_with_dipole_response_scales(
            array![[0.0, 1.1], [1.1, 0.0]], DampingParameters::gxtb_2025_defaults(),
            TermWeights::all_paper_terms(), vec![0.73, 1.24]).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut expected = ScfPotentialScratch::new(&structure, &basis, 1);
        model.accumulate_potential_into(&structure, &charges.map(f64::from),
            &Array2::from_shape_fn((3, 2), |(c, a)| f64::from(dipoles[a][c])),
            &Array2::from_shape_fn((6, 2), |(c, a)| f64::from(quadrupoles[a][c])),
            &mut expected, 0).unwrap();
        let values = model.resident_periodic_kernel_f32(&structure).unwrap();
        assert_eq!(values.len(), 2 * 2 * 18);
        assert!(values[3..12].iter().any(|value| value.abs() > 1.0e-8), "nonzero Ewald self term");
        let mut atoms = vec![[[0.0_f32; 4]; 7]; 2];
        for a in 0..2 {
            atoms[a][0][0] = charges[a];
            atoms[a][1][..3].copy_from_slice(&dipoles[a]);
            atoms[a][3].copy_from_slice(&quadrupoles[a][..4]);
            atoms[a][4][..2].copy_from_slice(&quadrupoles[a][4..]);
        }
        let base = [[[0.125_f32; 4]; 6]; 2];
        let params = context.create_uniform("PBC AES test params", &[2_u32, 0, 0, 0]);
        let state = context.create_storage("PBC AES test multipoles", &atoms).unwrap();
        let matrix = context.create_storage("PBC AES test Ewald matrix", &values).unwrap();
        let prior = context.create_storage("PBC AES prior potential", &base).unwrap();
        let scalar = context.create_mutable_readback_storage("PBC AES poisoned scalar", &[f32::NAN; 2]).unwrap();
        let output = context.create_mutable_readback_storage("PBC AES poisoned output", &[[[f32::NAN; 4]; 6]; 2]).unwrap();
        context.dispatch(find_kernel("gxtb_scf_periodic_atom_potential_main").unwrap(),
            &[(0, &params), (2, &state), (4, &matrix), (5, &prior), (6, &scalar), (7, &output)], [1, 1, 1]);
        let actual_scalar: Vec<f32> = context.readback(&scalar, 2, "PBC AES scalar").unwrap();
        let actual: Vec<[[f32; 4]; 6]> = context.readback(&output, 2, "PBC AES multipoles").unwrap();
        let close = |x: f32, y: f64| {
            assert!(x.is_finite() && y.is_finite() && (f64::from(x) - y).abs() < 2.0e-7,
                "periodic AES f32/f64 {x:e} / {y:e}");
        };
        for a in 0..2 {
            close(actual_scalar[a], expected.vat[[a, 0]]);
            for c in 0..3 { close(actual[a][0][c], 0.125 + expected.vdp[[c, a, 0]]); }
            for c in 0..6 {
                let (slot, index) = if c < 4 { (2, c) } else { (3, c - 4) };
                close(actual[a][slot][index], 0.125 + expected.vqp[[c, a, 0]]);
            }
            assert_eq!(actual[a][1], base[a][1]);
            assert_eq!(actual[a][4], base[a][4]);
            assert_eq!(actual[a][5], base[a][5]);
        }
    }
    assert!(context.install_gxtb_periodic_aes(&[f32::NAN; 18], 1).is_err());
    assert!(context.install_gxtb_periodic_aes(&[], 0).is_err());
}

#[test]
fn periodic_crossover_resolves_capability_before_dimension() {
    use crate::xtb::gxtb::scf::{ScfGxtbOneElectronPolicy as H, ScfGxtbScfPolicy as F};
    for n in [34, 263, 264, 612, 1088] {
        for pbc in [PeriodicBoundary::Chain, PeriodicBoundary::Slab, PeriodicBoundary::Bulk] {
            assert_eq!(H::MeasuredCrossover.resolve_for_geometry(n, pbc), H::CpuF64);
            assert_eq!(F::MeasuredCrossover.resolve_for_geometry(n, pbc), F::CpuF64);
            assert_eq!(F::WebGpuF32ResidentScfRequired.resolve_for_geometry(n, pbc),
                F::WebGpuF32ResidentScfRequired);
        }
        assert_eq!(H::MeasuredCrossover.resolve_for_geometry(n, PeriodicBoundary::None),
            H::MeasuredCrossover.resolve_for_nao(n));
        assert_eq!(F::MeasuredCrossover.resolve_for_geometry(n, PeriodicBoundary::None),
            F::MeasuredCrossover.resolve_for_nao(n));
    }
}
