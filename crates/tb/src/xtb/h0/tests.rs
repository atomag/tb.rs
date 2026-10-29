#![allow(dead_code)]

use super::*;
use crate::scf::dense_fock::{DenseFockContribution, DenseFockInput};
use crate::scf::fock::{
    apply_prepared_density_dependent_potential_from_scratch_integrals,
    prepare_shell_potential_for_fock,
};
use crate::scf::geometry::build_integral_bundle_for_structure;
use crate::scf::potential::{Potential, ScfPotentialScratch};
use crate::xtb::gfn2::parameters::Parameters;
use crate::xtb::gxtb;
use crate::xtb::qvszp::{gxtb_qvszp_basis_table, QvszpBasisTable};
#[cfg(feature = "diagnostic-tests")]
use crate::xtb::qvszp::{parse_qvszp_basis_table, QvszpDescriptorState};
use mctc::data::atomic_radius;
use mctc::io::{read_structure, CoordinateUnit, Element, Lattice, PeriodicBoundary};
use nalgebra::{Matrix3, Point3};
use ndarray::{array, Array1, Array2, ArrayView1, ArrayView2};
use std::fs;
use std::path::{Path, PathBuf};

#[test]
fn gxtb_eht_image_capture_matches_folded_production_matrix() {
    let structure = Structure::new(vec![Element::C,Element::Hydrogen],
        vec![Point3::new(0.2,0.3,0.1),Point3::new(2.0,0.6,0.4)]).unwrap()
        .with_lattice(Lattice::new(Matrix3::new(8.0,0.4,0.2,0.0,9.0,0.3,0.0,0.0,10.0)),PeriodicBoundary::Bulk);
    let basis=BasisSet::new_gfn2(&structure).unwrap();
    let h0=CoreHamiltonian::new_gxtb(&structure,&basis).unwrap();
    let energies:Vec<_>=(0..basis.nsh).map(|i| -0.3-0.02*i as f64).collect();
    let cutoff=12.0;
    let reference=h0.build_gxtb_hamiltonian_only_at_cutoff(&structure,&basis,&energies,cutoff).unwrap();
    let(folded,images)=h0.build_gxtb_hamiltonian_images_at_cutoff(&structure,&basis,&energies,cutoff).unwrap();
    let mut sum=Array2::<Real>::zeros(reference.dim());
    assert!(images.keys().any(|r|*r != [0;3]));
    for(r,a)in &images{
        sum+=a;
        let reverse=&images[&r.map(|v|-v)];
        assert!(a.indexed_iter().all(|((i,j),v)|(v-reverse[[j,i]]).abs()<1e-12));
    }
    assert!(folded.iter().zip(&reference).all(|(a,b)|a==b));
    assert!(sum.iter().zip(&reference).all(|(a,b)|(a-b).abs()<1e-12));
    let mesh=[3,1,1];
    let densities:Vec<_>=(0..3).map(|r|Array2::from_shape_fn((basis.nao,basis.nao),|(i,j)|{
        let raw=|r:usize,i:usize,j:usize|0.02*((r*7+i*3+j*5+1) as f64).sin();
        0.5*(raw(r,i,j)+raw((3-r)%3,j,i))+if r==0 && i==j {0.7}else{0.0}
    })).collect();
    let density=HamiltonianMatrixInput::periodic(&densities,mesh).unwrap();
    let context=build_hamiltonian_derivative_context_with_cutoff(&structure,&basis,cutoff).unwrap();
    let response=h0.gxtb_fixed_density_eht_derivative_components(&structure,&context,&basis,density,&energies,&vec![0.0;basis.nsh]).unwrap();
    let scalar=|s:&Structure|{
        let(_,images)=h0.build_gxtb_hamiltonian_images_at_cutoff(s,&basis,&energies,cutoff).unwrap();
        images.iter().map(|(r,a)|{
            let p=&densities[r[0].rem_euclid(3) as usize];(a*p).sum()
        }).sum::<f64>()
    };
    let h=1e-5;let mut plus=structure.clone();plus.positions[1].x+=h;
    let mut minus=structure.clone();minus.positions[1].x-=h;
    let fd=(scalar(&plus)-scalar(&minus))/(2.0*h);
    let analytic=response.scaled_overlap.gradient[[1,0]]+response.shell_distance_polynomial.gradient[[1,0]];
    assert!((fd-analytic).abs()<1e-8,"image EHT derivative {fd:e} != {analytic:e}");
}

/// Pins the two invariants the s/p/d forward kernel's index narrowing relies
/// on: no Cartesian exponent component of an angular-`L` shell exceeds `L`
/// (so the moment-cube clamp never fires), and no s/p/d Cartesian block offset
/// reaches the block capacity (so [`h0_forward_cart_index`] never fires).
#[test]
fn test_h0_forward_index_clamps_are_no_ops() {
    for (angular, &cart_count) in MLAO.iter().enumerate().take(3) {
        for cart in 0..cart_count {
            let idx = cart + LMAP[angular];
            let exponents = [LX[0][idx], LX[1][idx], LX[2][idx]];
            assert_eq!(
                exponents[0] + exponents[1] + exponents[2],
                angular,
                "angular={angular} cart={cart} exponents={exponents:?}"
            );
            for &component in &exponents {
                assert!(
                    component < H0_FORWARD_ONE_DIM_CACHE_ANGULAR,
                    "angular={angular} cart={cart} component={component}"
                );
            }
        }
    }

    for (lj, &cart_rows) in MLAO.iter().enumerate().take(3) {
        for (li, &cart_cols) in MLAO.iter().enumerate().take(3) {
            assert!(cart_rows <= H0_FORWARD_MAX_CART_ROWS);
            assert!(cart_cols <= H0_FORWARD_MAX_CART_ROWS);
            for mlj in 0..cart_rows {
                for mli in 0..cart_cols {
                    let flat = mlj * cart_cols + mli;
                    assert!(
                        flat < H0_FORWARD_MAX_CART_BLOCK,
                        "lj={lj} li={li} mlj={mlj} mli={mli} flat={flat}"
                    );
                    assert_eq!(h0_forward_cart_index(flat), flat);
                }
            }
        }
    }
}

fn zeroed_test_multipole_block(span: AoShellBlockSpan) -> (SparseMultipoleBlock, Vec<Real>) {
    let mut values = Vec::new();
    let block = SparseMultipoleBlock::zeroed(span, &mut values);
    (block, values)
}

fn screening_test_cgto(exponents: &[Real]) -> Cgto {
    Cgto {
        angular: 0,
        nprim: exponents.len(),
        exponents: exponents.to_vec(),
        coefficients: vec![1.0; exponents.len()],
        gamma: 0.0,
    }
}

#[test]
fn test_shell_pair_screening_respects_cutoff_boundary() {
    let cgto_i = screening_test_cgto(&[1.0, 4.0]);
    let cgto_j = screening_test_cgto(&[2.0]);
    let intcut = 10.0;

    assert!(!cgto_pair_all_primitives_screened(
        &cgto_j, &cgto_i, 15.0, intcut,
    ));
    assert!(cgto_pair_all_primitives_screened(
        &cgto_j, &cgto_i, 20.0, intcut,
    ));
}

#[test]
fn test_shell_pair_screening_cutoff_matches_primitive_screening() {
    let cgto_i = screening_test_cgto(&[0.4, 1.7]);
    let cgto_j = screening_test_cgto(&[0.8, 2.1]);
    let intcut = 10.0;
    let cutoff2 = cgto_pair_screening_cutoff2(&cgto_j, &cgto_i, intcut);

    assert!(!cgto_pair_all_primitives_screened(
        &cgto_j, &cgto_i, cutoff2, intcut,
    ));
    assert!(cgto_pair_all_primitives_screened(
        &cgto_j,
        &cgto_i,
        Real::from_bits(cutoff2.to_bits() + 1),
        intcut,
    ));
}

#[test]
fn test_hamiltonian_creation() {
    let structure =
        Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

    assert_eq!(h0.element_map.len(), 1);
    assert_eq!(h0.element_map[0], Element::Hydrogen);
    assert_eq!(h0.selfenergy.nrows(), 1);
}

#[test]
fn test_global_origin_multipole_materialization_shifts_column_origin_descriptors() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.2, -0.3, 0.4), Point3::new(1.1, 0.5, -0.7)],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let nao = basis.nao();
    assert_eq!(nao, 2, "test assumes one s AO per hydrogen");

    let overlap = Array2::from_shape_vec((2, 2), vec![1.0, 0.21, 0.34, 1.2]).unwrap();
    let dipole = [
        Array2::from_shape_vec((2, 2), vec![0.01, 0.02, -0.03, 0.04]).unwrap(),
        Array2::from_shape_vec((2, 2), vec![0.05, -0.06, 0.07, -0.08]).unwrap(),
        Array2::from_shape_vec((2, 2), vec![-0.09, 0.10, 0.11, -0.12]).unwrap(),
    ];
    let quadrupole = [
        Array2::from_shape_vec((2, 2), vec![0.13, -0.14, 0.15, -0.16]).unwrap(),
        Array2::from_shape_vec((2, 2), vec![0.17, 0.18, -0.19, -0.20]).unwrap(),
        Array2::from_shape_vec((2, 2), vec![-0.21, 0.22, 0.23, -0.24]).unwrap(),
        Array2::from_shape_vec((2, 2), vec![0.25, -0.26, 0.27, -0.28]).unwrap(),
        Array2::from_shape_vec((2, 2), vec![-0.29, 0.30, 0.31, -0.32]).unwrap(),
        Array2::from_shape_vec((2, 2), vec![0.33, -0.34, 0.35, -0.36]).unwrap(),
    ];
    let integrals = HamiltonianIntegrals::from_dense(
        &basis,
        overlap.clone(),
        dipole.clone(),
        quadrupole.clone(),
    );

    let local_dipole = integrals.materialize_dipole_dense(nao);
    let local_quadrupole = integrals.materialize_quadrupole_dense(nao);
    let (global_dipole, global_quadrupole) = integrals
        .materialize_global_origin_multipoles_dense(&basis, &structure)
        .unwrap();
    let ao_atom = h0_ao_atom_map(&basis, structure.natoms).unwrap();

    for row in 0..nao {
        for col in 0..nao {
            let atom = ao_atom[col];
            let position = structure.positions[atom];
            let r = [position.x, position.y, position.z];
            let s = overlap[[row, col]];
            let d = [
                local_dipole[0][[row, col]],
                local_dipole[1][[row, col]],
                local_dipole[2][[row, col]],
            ];

            for component in 0..3 {
                let expected = d[component] + r[component] * s;
                assert!(
                    (global_dipole[component][[row, col]] - expected).abs() < 1.0e-12,
                    "global dipole component {component} mismatch at ({row}, {col})"
                );
            }

            let qxx_shift = 2.0 * r[0] * d[0] + r[0] * r[0] * s;
            let qxy_shift = r[0] * d[1] + r[1] * d[0] + r[0] * r[1] * s;
            let qxz_shift = r[0] * d[2] + r[2] * d[0] + r[0] * r[2] * s;
            let qyy_shift = 2.0 * r[1] * d[1] + r[1] * r[1] * s;
            let qyz_shift = r[1] * d[2] + r[2] * d[1] + r[1] * r[2] * s;
            let qzz_shift = 2.0 * r[2] * d[2] + r[2] * r[2] * s;
            let trace_shift = 0.5 * (qxx_shift + qyy_shift + qzz_shift);
            let q_shift = [
                1.5 * qxx_shift - trace_shift,
                1.5 * qxy_shift,
                1.5 * qxz_shift,
                1.5 * qyy_shift - trace_shift,
                1.5 * qyz_shift,
                1.5 * qzz_shift - trace_shift,
            ];

            for component in 0..6 {
                let expected = local_quadrupole[component][[row, col]] + q_shift[component];
                assert!(
                    (global_quadrupole[component][[row, col]] - expected).abs() < 1.0e-12,
                    "global quadrupole component {component} mismatch at ({row}, {col})"
                );
            }
        }
    }
}

#[test]
fn test_gfn2_rad_matches_atomic_radius_table() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Oxygen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

    for (type_idx, element) in h0.element_map.iter().enumerate() {
        let z = element.atomic_number() as usize;
        assert!((h0.rad[type_idx] - atomic_radius(z)).abs() < 1.0e-12);
    }
}

#[test]
fn test_gfn2_basis_is_spd_only_for_h0_derivative_fast_path() {
    for z in 1..=parameters::basis::MAX_ELEM {
        for shell in 0..parameters::basis::NSHELL[z] {
            assert!(
                parameters::basis::ANG_SHELL[z][shell] <= 2,
                "GFN2 shell basis exceeded direct H0 derivative support: z={z} shell={shell} l={}",
                parameters::basis::ANG_SHELL[z][shell]
            );
        }
    }
}

#[test]
fn test_gfn2_shell_parameter_mapping_uses_angular_momentum() {
    // Mn has local shell order (d, s, p), i.e. l=(2,0,1).
    let structure =
        Structure::new(vec![Element::Manganese], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
    let params = Parameters::default();
    let z = Element::Manganese.atomic_number() as usize;
    let type_idx = h0
        .element_map
        .iter()
        .position(|&e| e == Element::Manganese)
        .unwrap();
    let nsh = basis.nsh_id[type_idx];
    let ntyp = basis.nsh_id.len();

    for shell in 0..nsh {
        let idx = shell * ntyp + type_idx;
        let l = basis.cgtos[idx][0].angular;
        assert!((h0.kcn[[shell, type_idx]] - params.kcn[z][l]).abs() < 1.0e-12);
        assert!((h0.shpoly[[shell, type_idx]] - params.shpoly[z][l]).abs() < 1.0e-12);
        assert!((h0.refocc[[shell, type_idx]] - params.refocc[z][l]).abs() < 1.0e-12);
    }
}

#[test]
fn test_gfn2_direct_static_h0_matches_reference_parameter_tables() {
    let structure = Structure::new(
        vec![
            Element::Manganese,
            Element::Oxygen,
            Element::Lithium,
            Element::Oxygen,
        ],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(2.1, 0.1, -0.2),
            Point3::new(-0.3, 0.4, 1.7),
            Point3::new(0.5, -0.2, -1.4),
        ],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let direct = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
    let params = Parameters::default();
    let legacy = CoreHamiltonian::from_parameter_tables(
        &structure,
        &basis,
        H0ParameterTables {
            method: CoreMethod::Gfn2,
            selfenergy: &params.selfenergy,
            kcn: &params.kcn,
            kq1: &params.kq1,
            kq2: &params.kq2,
            hscale: &params.hscale,
            shpoly: &params.shpoly,
            refocc: &params.refocc,
            ksig: &params.ksig,
            kpi: &params.kpi,
            kdel: &params.kdel,
            angular_shell_values: true,
        },
    )
    .unwrap();

    assert_eq!(direct.element_map, legacy.element_map);
    assert_eq!(direct.selfenergy, legacy.selfenergy);
    assert_eq!(direct.kcn, legacy.kcn);
    assert_eq!(direct.kq1, legacy.kq1);
    assert_eq!(direct.kq2, legacy.kq2);
    assert_eq!(direct.shpoly, legacy.shpoly);
    assert_eq!(direct.shpoly2, legacy.shpoly2);
    assert_eq!(direct.shpoly4, legacy.shpoly4);
    assert_eq!(direct.refocc, legacy.refocc);
    assert_eq!(direct.ksig, legacy.ksig);
    assert_eq!(direct.kpi, legacy.kpi);
    assert_eq!(direct.kdel, legacy.kdel);
    assert!(direct
        .hscale
        .iter()
        .zip(legacy.hscale.iter())
        .all(|(lhs, rhs)| (lhs - rhs).abs() < 1.0e-15));
}

#[test]
fn test_gxtb_h0_constructor_uses_explicit_tables_and_angular_shell_values() {
    let structure =
        Structure::new(vec![Element::Oxygen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
    let basis = BasisSet::from_atom_cgtos(
        &structure,
        vec![vec![
            Cgto {
                angular: 1,
                nprim: 1,
                exponents: vec![1.2],
                coefficients: vec![1.0],
                gamma: 0.0,
            },
            Cgto {
                angular: 0,
                nprim: 1,
                exponents: vec![2.4],
                coefficients: vec![1.0],
                gamma: 0.0,
            },
        ]],
    )
    .unwrap();

    let zmax = Element::Oxygen.atomic_number() as usize + 1;
    let mut selfenergy = vec![vec![]; zmax];
    let mut kcn = vec![vec![]; zmax];
    let mut kq1 = vec![vec![]; zmax];
    let mut kq2 = vec![vec![]; zmax];
    let mut hscale = vec![vec![vec![vec![0.0; 2]; 2]; zmax]; zmax];
    let mut shpoly = vec![vec![]; zmax];
    let mut shpoly2 = vec![vec![]; zmax];
    let mut shpoly4 = vec![vec![]; zmax];
    let mut refocc = vec![vec![]; zmax];
    let mut ksig = vec![vec![1.0; zmax]; zmax];
    let mut kpi = vec![vec![1.0; zmax]; zmax];
    let mut kdel = vec![vec![1.0; zmax]; zmax];
    let oxygen = Element::Oxygen.atomic_number() as usize;

    selfenergy[oxygen] = vec![-0.7, -0.3];
    kcn[oxygen] = vec![10.0, 20.0];
    kq1[oxygen] = vec![0.1, 0.2];
    kq2[oxygen] = vec![0.01, 0.02];
    shpoly[oxygen] = vec![30.0, 40.0];
    shpoly2[oxygen] = vec![50.0, 60.0];
    shpoly4[oxygen] = vec![70.0, 80.0];
    refocc[oxygen] = vec![2.0, 4.0];
    hscale[oxygen][oxygen] = vec![vec![1.0, 1.1], vec![1.2, 1.3]];
    ksig[oxygen][oxygen] = 1.4;
    kpi[oxygen][oxygen] = 1.5;
    kdel[oxygen][oxygen] = 1.6;

    let h0 = CoreHamiltonian::new_gxtb_from_tables(
        &structure,
        &basis,
        GxtbH0ParameterTables {
            selfenergy: &selfenergy,
            kcn: &kcn,
            kq1: &kq1,
            kq2: &kq2,
            hscale: &hscale,
            shpoly: &shpoly,
            shpoly2: &shpoly2,
            shpoly4: &shpoly4,
            refocc: &refocc,
            ksig: &ksig,
            kpi: &kpi,
            kdel: &kdel,
            angular_shell_values: true,
        },
    )
    .unwrap();

    assert!(h0.is_gxtb());
    assert_eq!(h0.element_map, vec![Element::Oxygen]);
    assert_eq!(h0.selfenergy[[0, 0]], -0.7);
    assert_eq!(h0.selfenergy[[1, 0]], -0.3);
    assert_eq!(h0.kcn[[0, 0]], 20.0);
    assert_eq!(h0.kcn[[1, 0]], 10.0);
    assert_eq!(h0.shpoly[[0, 0]], 40.0);
    assert_eq!(h0.shpoly[[1, 0]], 30.0);
    assert_eq!(h0.shpoly2[[0, 0]], 60.0);
    assert_eq!(h0.shpoly2[[1, 0]], 50.0);
    assert_eq!(h0.shpoly4[[0, 0]], 80.0);
    assert_eq!(h0.shpoly4[[1, 0]], 70.0);
    assert_eq!(h0.refocc[[0, 0]], 4.0);
    assert_eq!(h0.refocc[[1, 0]], 2.0);
    assert_eq!(h0.kq1[[0, 0]], 0.1);
    assert_eq!(h0.kq2[[1, 0]], 0.02);
    assert_eq!(h0.hscale[[0, 1, 0, 0]], 1.1);
    assert_eq!(h0.ksig[[0, 0]], 1.4);
    assert_eq!(h0.kpi[[0, 0]], 1.5);
    assert_eq!(h0.kdel[[0, 0]], 1.6);
}
#[test]
fn test_selfenergy() {
    let mut h0 = CoreHamiltonian::new_gfn2(&Structure::default(), &BasisSet::default()).unwrap();
    h0.selfenergy[[0, 0]] = -10.0;
    h0.element_map = vec![Element::Hydrogen];
    let h0: &dyn HamiltonianSpec = &h0;
    assert_eq!(h0.get_selfenergy(Element::Hydrogen, 0), -10.0);
}

#[test]
fn test_cn_shift() {
    let mut h0 = CoreHamiltonian::new_gfn2(&Structure::default(), &BasisSet::default()).unwrap();
    h0.kcn[[0, 0]] = 2.5;
    h0.element_map = vec![Element::Hydrogen];
    let h0: &dyn HamiltonianSpec = &h0;
    assert_eq!(h0.get_cnshift(4.0, Element::Hydrogen, 0), 10.0);
}

#[test]
fn test_charge_shift() {
    let mut h0 = CoreHamiltonian::new_gfn2(&Structure::default(), &BasisSet::default()).unwrap();
    h0.kq1[[0, 0]] = 1.0;
    h0.kq2[[0, 0]] = 0.5;
    h0.element_map = vec![Element::Hydrogen];
    let h0: &dyn HamiltonianSpec = &h0;
    assert_eq!(h0.get_q1shift(2.0, Element::Hydrogen, 0), 2.0);
    assert_eq!(h0.get_q2shift(2.0, Element::Hydrogen, 0), 2.0);
}

#[test]
fn test_unique_elements_preserves_first_seen_order() {
    let structure = Structure::new(
        vec![
            Element::Oxygen,
            Element::Hydrogen,
            Element::Oxygen,
            Element::Carbon,
        ],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.8, 0.0, 0.0),
            Point3::new(-0.8, 0.0, 0.0),
            Point3::new(0.0, 1.2, 0.0),
        ],
    )
    .unwrap();

    let unique = get_unique_elements(&structure);
    assert_eq!(
        unique,
        vec![Element::Oxygen, Element::Hydrogen, Element::Carbon]
    );
}

#[test]
fn test_selfenergy_batch_with_derivatives() {
    let mut h0 = CoreHamiltonian::new_gfn2(&Structure::default(), &BasisSet::default()).unwrap();
    h0.element_map = vec![Element::Hydrogen];
    h0.selfenergy[[0, 0]] = -0.5;
    h0.kcn[[0, 0]] = 0.2;
    h0.kcn_en[[0, 0]] = 0.3;
    h0.kq1[[0, 0]] = 0.4;
    h0.kq2[[0, 0]] = 0.5;

    let mut dsedcn = vec![0.0];
    let mut dsedq = vec![0.0];
    let values = h0.get_selfenergy_batch(
        &[Element::Hydrogen],
        &[0],
        Some(&[2.0]),
        Some(&[1.5]),
        Some(&[0.1]),
        Some(&mut dsedcn),
        Some(&mut dsedq),
    );

    let expected = -0.5 - 0.2 * 2.0 - 0.3 * 2.0 * 1.5 - 0.4 * 0.1 - 0.5 * 0.1 * 0.1;
    assert!((values[0] - expected).abs() < 1e-12);
    assert!((dsedcn[0] - (-0.2 - 0.3 * 1.5)).abs() < 1e-12);
    assert!((dsedq[0] - (-0.4 - 2.0 * 0.5 * 0.1)).abs() < 1e-12);
}

#[test]
fn test_selfenergy_batch_into_matches_allocating_wrapper() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Carbon],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.5, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let mut h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
    h0.selfenergy[[0, 0]] = -0.5;
    h0.selfenergy[[1, 1]] = -0.8;
    h0.kcn[[0, 0]] = 0.2;
    h0.kcn[[1, 1]] = 0.4;
    h0.kcn_en[[0, 0]] = 0.3;
    h0.kcn_en[[1, 1]] = 0.1;
    h0.kq1[[0, 0]] = 0.4;
    h0.kq1[[1, 1]] = 0.6;
    h0.kq2[[0, 0]] = 0.5;
    h0.kq2[[1, 1]] = 0.2;

    let elements = [Element::Hydrogen, Element::Carbon];
    let shells = [0, 1];
    let cn = [2.0, 1.5];
    let en = [1.5, 0.7];
    let q = [0.1, -0.3];

    let mut expected_dsedcn = vec![0.0; 2];
    let mut expected_dsedq = vec![0.0; 2];
    let expected = h0.get_selfenergy_batch(
        &elements,
        &shells,
        Some(&cn),
        Some(&en),
        Some(&q),
        Some(&mut expected_dsedcn),
        Some(&mut expected_dsedq),
    );

    let mut actual = vec![1.0; 2];
    let mut actual_dsedcn = vec![1.0; 2];
    let mut actual_dsedq = vec![1.0; 2];
    h0.get_selfenergy_batch_into(
        &elements,
        &shells,
        Some(&cn),
        Some(&en),
        Some(&q),
        &mut actual,
        Some(&mut actual_dsedcn),
        Some(&mut actual_dsedq),
    )
    .unwrap();

    assert_eq!(actual, expected);
    assert_eq!(actual_dsedcn, expected_dsedcn);
    assert_eq!(actual_dsedq, expected_dsedq);
}

#[test]
fn test_assemble_hamiltonian_applies_selfenergy_and_distance_scaling() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let nao = basis.nao();

    let mut h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
    h0.selfenergy[[0, 0]] = 1.25;
    h0.hscale[[0, 0, 0, 0]] = 1.8;
    h0.shpoly[[0, 0]] = 0.4;
    // Set radii for the test (Array1 type)
    h0.rad = Array1::from_elem(h0.ntyp, 1.0);

    let mut overlap = Array2::eye(nao);
    let ao0 = basis
        .ao2at
        .iter()
        .position(|&at| at == 0)
        .expect("atom 0 AO not found");
    let ao1 = basis
        .ao2at
        .iter()
        .position(|&at| at == 1)
        .expect("atom 1 AO not found");
    overlap[[ao0, ao1]] = 0.2;
    overlap[[ao1, ao0]] = 0.2;

    let zeros = Array2::zeros((nao, nao));
    let assembly = h0
        .assemble_hamiltonian(
            None,
            HamiltonianIntegrals::from_dense(
                &basis,
                overlap.clone(),
                [zeros.clone(), zeros.clone(), zeros.clone()],
                [
                    zeros.clone(),
                    zeros.clone(),
                    zeros.clone(),
                    zeros.clone(),
                    zeros.clone(),
                    zeros.clone(),
                ],
            ),
            &structure,
            &basis,
        )
        .unwrap();

    let onsite_overlap_0 = overlap_cgto(
        basis.cgtos[0].first().unwrap(),
        basis.cgtos[0].first().unwrap(),
        0.0,
        &[0.0, 0.0, 0.0],
        basis.intcut,
    )[[0, 0]];
    let onsite_overlap_1 = overlap_cgto(
        basis.cgtos[0].first().unwrap(),
        basis.cgtos[0].first().unwrap(),
        0.0,
        &[0.0, 0.0, 0.0],
        basis.intcut,
    )[[0, 0]];
    assert!((assembly.hamiltonian[[ao0, ao0]] - 1.25 * onsite_overlap_0).abs() < 1e-12);
    assert!((assembly.hamiltonian[[ao1, ao1]] - 1.25 * onsite_overlap_1).abs() < 1e-12);

    // Fortran-accurate shell coupling:
    // rr = sqrt(r / (rad_i + rad_j)) = sqrt(2.0 / (1.0 + 1.0)) = 1.0
    // shpoly = (1 + 0.4*1)^2 = 1.96
    // hij = 0.5*(se_i+se_j) * hscale * shpoly = 1.25 * 1.8 * 1.96 = 4.41
    let distance = (structure.positions[0] - structure.positions[1]).norm();
    let rr = (distance / (1.0 + 1.0)).sqrt(); // rad_i = 1.0, rad_j = 1.0
    let shpoly_i = 0.4;
    let shpoly_j = 0.4;
    let shpoly = (1.0 + shpoly_i * rr) * (1.0 + shpoly_j * rr);
    let expected_hij = 0.5 * (1.25 + 1.25) * 1.8 * shpoly;
    let offdiag_overlap = overlap_cgto(
        basis.cgtos[0].first().unwrap(),
        basis.cgtos[0].first().unwrap(),
        distance * distance,
        &[distance, 0.0, 0.0],
        basis.intcut,
    )[[0, 0]];
    let expected_offdiag = expected_hij * offdiag_overlap;
    assert!((assembly.hamiltonian[[ao0, ao1]] - expected_offdiag).abs() < 1e-12);
    assert!((assembly.hamiltonian[[ao1, ao0]] - expected_offdiag).abs() < 1e-12);
}

#[test]
fn test_gxtb_hamiltonian_uses_diatomic_sigma_scaled_overlap() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.7, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let nao = basis.nao();

    let mut h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
    h0.method = CoreMethod::Gxtb;
    h0.selfenergy[[0, 0]] = -0.4;
    h0.hscale[[0, 0, 0, 0]] = 1.25;
    h0.shpoly[[0, 0]] = 0.0;
    h0.ksig[[0, 0]] = 2.0;
    h0.kpi[[0, 0]] = 1.0;
    h0.kdel[[0, 0]] = 1.0;
    h0.rad = Array1::from_elem(h0.ntyp, 1.0);

    let integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
    let assembly = h0
        .assemble_hamiltonian(None, integrals, &structure, &basis)
        .unwrap();

    let ao0 = basis
        .ao2at
        .iter()
        .position(|&at| at == 0)
        .expect("atom 0 AO not found");
    let ao1 = basis
        .ao2at
        .iter()
        .position(|&at| at == 1)
        .expect("atom 1 AO not found");
    let distance = (structure.positions[0] - structure.positions[1]).norm();
    let ordinary_overlap = overlap_cgto(
        basis.cgtos[0].first().unwrap(),
        basis.cgtos[0].first().unwrap(),
        distance * distance,
        &[distance, 0.0, 0.0],
        basis.intcut,
    )[[0, 0]];
    let expected_hij = 0.5 * (-0.4 + -0.4) * 1.25;
    let expected = expected_hij * 2.0 * ordinary_overlap;

    assert_eq!(nao, 2);
    assert!((assembly.hamiltonian[[ao0, ao1]] - expected).abs() < 1.0e-12);
    assert!((assembly.hamiltonian[[ao1, ao0]] - expected).abs() < 1.0e-12);
}

#[test]
fn test_gxtb_fused_h0_uses_diatomic_scaled_overlap_like_binary_path() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.7, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();

    let mut h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
    h0.method = CoreMethod::Gxtb;
    h0.selfenergy[[0, 0]] = -0.4;
    h0.hscale[[0, 0, 0, 0]] = 1.25;
    h0.shpoly[[0, 0]] = 0.0;
    h0.shpoly2[[0, 0]] = 0.0;
    h0.shpoly4[[0, 0]] = 0.0;
    h0.ksig[[0, 0]] = 2.0;
    h0.kpi[[0, 0]] = 1.0;
    h0.kdel[[0, 0]] = 1.0;
    h0.rad = Array1::from_elem(h0.ntyp, 1.0);

    let integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
    let assembled = h0
        .assemble_hamiltonian(None, integrals, &structure, &basis)
        .unwrap()
        .hamiltonian;
    let fused = h0
        .build_h0_dense_reference(&structure, &basis, None)
        .unwrap()
        .hamiltonian;

    let max_diff = assembled
        .iter()
        .zip(fused.iter())
        .map(|(lhs, rhs)| (lhs - rhs).abs())
        .fold(0.0, Real::max);

    assert!(
            max_diff < 1.0e-12,
            "g-xTB fused H0 must use the same diatomic-frame scaled overlap as get_hamiltonian; max diff={max_diff:.16e}"
        );
}

#[test]
fn test_gxtb_hamiltonian_uses_linear_shell_polynomial_distance() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();

    let mut h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
    h0.method = CoreMethod::Gxtb;
    h0.selfenergy[[0, 0]] = -0.3;
    h0.hscale[[0, 0, 0, 0]] = 1.1;
    h0.shpoly[[0, 0]] = 0.0;
    h0.shpoly2[[0, 0]] = 0.5;
    h0.shpoly4[[0, 0]] = 0.0;
    h0.ksig[[0, 0]] = 1.0;
    h0.rad = Array1::from_elem(h0.ntyp, 2.0);

    let integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
    let assembly = h0
        .assemble_hamiltonian(None, integrals, &structure, &basis)
        .unwrap();

    let ao0 = basis
        .ao2at
        .iter()
        .position(|&at| at == 0)
        .expect("atom 0 AO not found");
    let ao1 = basis
        .ao2at
        .iter()
        .position(|&at| at == 1)
        .expect("atom 1 AO not found");
    let distance = (structure.positions[0] - structure.positions[1]).norm();
    let ordinary_overlap = overlap_cgto(
        basis.cgtos[0].first().unwrap(),
        basis.cgtos[0].first().unwrap(),
        distance * distance,
        &[distance, 0.0, 0.0],
        basis.intcut,
    )[[0, 0]];
    let shell_polynomial = 1.0 + 0.5 * distance / (2.0 + 2.0);
    let expected_hij = -0.3 * 1.1 * shell_polynomial * shell_polynomial;
    let expected = expected_hij * ordinary_overlap;

    assert!((assembly.hamiltonian[[ao0, ao1]] - expected).abs() < 1.0e-12);
    assert!((assembly.hamiltonian[[ao1, ao0]] - expected).abs() < 1.0e-12);
}

#[test]
fn test_gxtb_h0_paper_linear_mode_uses_released_shpoly2_source() {
    let mut h0 = CoreHamiltonian::new_gfn2(&Structure::default(), &BasisSet::default()).unwrap();
    h0.method = CoreMethod::Gxtb;
    h0.ntyp = 1;
    h0.mshell = 1;
    h0.shpoly = Array2::from_elem((1, 1), 100.0);
    h0.shpoly2 = Array2::from_elem((1, 1), 0.5);
    h0.shpoly4 = Array2::from_elem((1, 1), 7.0);

    let value = h0.paper_linear_shell_polynomial_value(0, 0, 2.0);
    let derivative = h0.paper_linear_shell_polynomial_radial_derivative(0, 0, 17.0);

    assert!((value - 2.0).abs() < 1.0e-14);
    assert!((derivative - 8.5).abs() < 1.0e-14);
}

#[test]
fn test_gxtb_h0_default_shell_polynomial_uses_released_generic_binary_slots() {
    let mut h0 = CoreHamiltonian::new_gfn2(&Structure::default(), &BasisSet::default()).unwrap();
    h0.method = CoreMethod::Gxtb;
    h0.ntyp = 1;
    h0.mshell = 1;
    h0.shpoly = Array2::from_elem((1, 1), 0.25);
    h0.shpoly2 = Array2::from_elem((1, 1), 0.5);
    h0.shpoly4 = Array2::from_elem((1, 1), 0.125);

    let value = h0.shell_polynomial_value(0, 0, 4.0, 2.0, 3.0);
    let derivative = h0.shell_polynomial_radial_derivative(0, 0, 11.0, 13.0, 17.0);

    let expected_value = 1.0 + 0.25 * 4.0 + 0.5 * 2.0 + 0.125 * 3.0;
    let expected_derivative = 0.25 * 11.0 + 0.5 * 13.0 + 0.125 * 17.0;

    assert!(
            (value - expected_value).abs() < 1.0e-14,
            "default g-xTB H0 shell polynomial must consume the recovered sqrt, linear, and quadratic binary slots"
        );
    assert!(
        (derivative - expected_derivative).abs() < 1.0e-14,
        "default g-xTB H0 shell-polynomial derivative must consume the same recovered binary slots"
    );
}

#[test]
fn test_gxtb_hamiltonian_uses_quadratic_shell_polynomial_slot() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(3.0, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();

    let mut h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
    h0.method = CoreMethod::Gxtb;
    h0.selfenergy[[0, 0]] = -0.3;
    h0.hscale[[0, 0, 0, 0]] = 1.1;
    h0.shpoly[[0, 0]] = 0.0;
    h0.shpoly2[[0, 0]] = 0.0;
    h0.shpoly4[[0, 0]] = 0.25;
    h0.ksig[[0, 0]] = 1.0;
    h0.rad = Array1::from_elem(h0.ntyp, 2.0);

    let integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
    let assembly = h0
        .assemble_hamiltonian(None, integrals, &structure, &basis)
        .unwrap();

    let ao0 = basis
        .ao2at
        .iter()
        .position(|&at| at == 0)
        .expect("atom 0 AO not found");
    let ao1 = basis
        .ao2at
        .iter()
        .position(|&at| at == 1)
        .expect("atom 1 AO not found");
    let distance = (structure.positions[0] - structure.positions[1]).norm();
    let ordinary_overlap = overlap_cgto(
        basis.cgtos[0].first().unwrap(),
        basis.cgtos[0].first().unwrap(),
        distance * distance,
        &[distance, 0.0, 0.0],
        basis.intcut,
    )[[0, 0]];
    let rad_sum = 2.0 + 2.0;
    let shell_polynomial = 1.0 + 0.25 * distance * distance / rad_sum;
    let expected_hij = -0.3 * 1.1 * shell_polynomial * shell_polynomial;
    let expected = expected_hij * ordinary_overlap;

    assert!((assembly.hamiltonian[[ao0, ao1]] - expected).abs() < 1.0e-12);
    assert!((assembly.hamiltonian[[ao1, ao0]] - expected).abs() < 1.0e-12);
}

#[derive(Debug, Clone)]
struct GxtbH0SourceBlockFit {
    qeff_o: Real,
    qeff_h: Real,
    max_abs_error: Real,
    oh1: [Real; 4],
    oh2: [Real; 4],
    hh: Real,
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/tb should be two levels below workspace root")
        .to_path_buf()
}

fn gxtb_h0_water_structure_bohr() -> Structure {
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

#[test]
#[cfg(feature = "diagnostic-tests")]
// Opt-in: diagnostic parity reducer for g-xTB H0 overlap_cgto output before diat_trafo
fn diagnose_gxtb_h0_overlap_cgto_raw_outputs_against_binary() {
    let table = parse_qvszp_basis_table(
        &fs::read_to_string(workspace_root().join("ref/qvSZP/q-vSZP_basis/basisq_gxtb"))
            .expect("basisq_gxtb should be readable"),
    )
    .expect("parse real q-vSZP gxtb basis table");
    let structure = gxtb_h0_water_structure_bohr();
    let basis = table
        .gxtb_h0_basis_set(&structure, &[3.01, 0.7175, 0.7175])
        .expect("build H0-adapted q-vSZP basis");
    let oxygen_shells = basis.get_atom_shells(0);
    let hydrogen_shells = basis.get_atom_shells(1);
    let rvec_oh = [
        structure.positions[1].x - structure.positions[0].x,
        structure.positions[1].y - structure.positions[0].y,
        structure.positions[1].z - structure.positions[0].z,
    ];
    let r2_oh = rvec_oh.iter().map(|value| value * value).sum::<Real>();
    let os_hs = overlap_cgto(
        &oxygen_shells[0].cgto,
        &hydrogen_shells[0].cgto,
        r2_oh,
        &rvec_oh,
        basis.intcut,
    );
    let op_hs = overlap_cgto(
        &oxygen_shells[1].cgto,
        &hydrogen_shells[0].cgto,
        r2_oh,
        &rvec_oh,
        basis.intcut,
    );
    let rvec_hh = [
        structure.positions[1].x - structure.positions[2].x,
        structure.positions[1].y - structure.positions[2].y,
        structure.positions[1].z - structure.positions[2].z,
    ];
    let r2_hh = rvec_hh.iter().map(|value| value * value).sum::<Real>();
    let hs_hs = overlap_cgto(
        &hydrogen_shells[0].cgto,
        &basis.get_atom_shells(2)[0].cgto,
        r2_hh,
        &rvec_hh,
        basis.intcut,
    );

    println!("Rust O(s)-H(s) overlap = {:.15}", os_hs[[0, 0]]);
    println!(
        "Rust O(p)-H(s) overlap = [{:.15}, {:.15}, {:.15}]",
        op_hs[[0, 0]],
        op_hs[[1, 0]],
        op_hs[[2, 0]]
    );
    println!("Rust H(s)-H(s) overlap = {:.15}", hs_hs[[0, 0]]);

    assert!(
        (os_hs[[0, 0]] - 0.5095849069868829).abs() < 3.0e-12,
        "O(s)-H(s) H0 overlap_cgto output mismatch"
    );
    assert!(
        op_hs[[0, 0]].abs() < 3.0e-12,
        "O(p_x)-H(s) H0 overlap_cgto output mismatch"
    );
    assert!(
        (op_hs[[1, 0]] - 0.23588876067932163).abs() < 3.0e-12,
        "O(p_y)-H(s) H0 overlap_cgto output mismatch"
    );
    assert!(
        (op_hs[[2, 0]] - 0.35485100782268475).abs() < 3.0e-12,
        "O(p_z)-H(s) H0 overlap_cgto output mismatch"
    );
    assert!(
        (hs_hs[[0, 0]] - 0.22394101782707865).abs() < 3.0e-12,
        "H(s)-H(s) H0 overlap_cgto output mismatch"
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
// Opt-in: q-vSZP source-table recovery audit; run with --features diagnostic-tests
fn gxtb_h0_qvszp_descriptor_states_reproduce_binary_overlap_source_block() {
    let table = parse_qvszp_basis_table(
        &fs::read_to_string(workspace_root().join("ref/qvSZP/q-vSZP_basis/basisq_gxtb"))
            .expect("basisq_gxtb should be readable"),
    )
    .expect("parse real q-vSZP gxtb table");
    let structure = gxtb_h0_water_structure_bohr();
    let oxygen = table
        .gxtb_h0_element_shell_descriptors(8)
        .expect("O H0 q-vSZP descriptors");
    let hydrogen = table
        .gxtb_h0_element_shell_descriptors(1)
        .expect("H H0 q-vSZP descriptors");

    let oxygen_state = QvszpDescriptorState {
        effective_charge: -0.03702146994098871,
        normalization: 1.1824487781924267,
        normalization_derivative: 0.045465854370721,
    };
    let oxygen_p_state = QvszpDescriptorState {
        normalization: 0.6325434351211138,
        normalization_derivative: 0.03808697473148575,
        ..oxygen_state
    };
    let hydrogen_state = QvszpDescriptorState {
        effective_charge: 0.3062218254099106,
        normalization: 0.5975241203560478,
        normalization_derivative: 0.1272014444471808,
    };

    let oxygen_s = oxygen[0]
        .materialized_cgto(oxygen_state)
        .expect("materialize O(s) H0 descriptor");
    let oxygen_p = oxygen[1]
        .materialized_cgto(oxygen_p_state)
        .expect("materialize O(p) H0 descriptor");
    let hydrogen_s = hydrogen[0]
        .materialized_cgto(hydrogen_state)
        .expect("materialize H(s) H0 descriptor");

    let rvec_oh = [
        structure.positions[1].x - structure.positions[0].x,
        structure.positions[1].y - structure.positions[0].y,
        structure.positions[1].z - structure.positions[0].z,
    ];
    let r2_oh = rvec_oh.iter().map(|value| value * value).sum::<Real>();
    let os_hs = overlap_cgto(&oxygen_s, &hydrogen_s, r2_oh, &rvec_oh, 25.0);
    let op_hs = overlap_cgto(&oxygen_p, &hydrogen_s, r2_oh, &rvec_oh, 25.0);

    let rvec_hh = [
        structure.positions[1].x - structure.positions[2].x,
        structure.positions[1].y - structure.positions[2].y,
        structure.positions[1].z - structure.positions[2].z,
    ];
    let r2_hh = rvec_hh.iter().map(|value| value * value).sum::<Real>();
    let hs_hs = overlap_cgto(&hydrogen_s, &hydrogen_s, r2_hh, &rvec_hh, 25.0);

    assert!(
        (os_hs[[0, 0]] - 0.5095849069868829).abs() < 3.0e-12,
        "O(s)-H(s) binary H0 source mismatch: got {}",
        os_hs[[0, 0]]
    );
    assert!(
        op_hs[[0, 0]].abs() < 3.0e-12,
        "O(p_x)-H(s) binary H0 source mismatch: got {}",
        op_hs[[0, 0]]
    );
    assert!(
        (op_hs[[1, 0]] - 0.23588876067932163).abs() < 3.0e-12,
        "O(p_y)-H(s) binary H0 source mismatch: got {}",
        op_hs[[1, 0]]
    );
    assert!(
        (op_hs[[2, 0]] - 0.35485100782268475).abs() < 3.0e-12,
        "O(p_z)-H(s) binary H0 source mismatch: got {}",
        op_hs[[2, 0]]
    );
    assert!(
        (hs_hs[[0, 0]] - 0.22394101782707865).abs() < 3.0e-12,
        "H(s)-H(s) binary H0 source mismatch: got {}",
        hs_hs[[0, 0]]
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
// Opt-in: q-vSZP source-table recovery audit; run with --features diagnostic-tests
fn gxtb_h0_basis_set_reproduces_binary_overlap_source_block_from_qeff_state() {
    let table = parse_qvszp_basis_table(
        &fs::read_to_string(workspace_root().join("ref/qvSZP/q-vSZP_basis/basisq_gxtb"))
            .expect("basisq_gxtb should be readable"),
    )
    .expect("parse real q-vSZP gxtb table");
    let structure = gxtb_h0_water_structure_bohr();
    let basis = table
        .gxtb_h0_basis_set(
            &structure,
            &[-0.03702146994098871, 0.3062218254099106, 0.3062218254099106],
        )
        .expect("build H0 q-vSZP basis with probed qeff state");
    let oxygen_shells = basis.get_atom_shells(0);
    let hydrogen_shells = basis.get_atom_shells(1);

    let rvec_oh = [
        structure.positions[1].x - structure.positions[0].x,
        structure.positions[1].y - structure.positions[0].y,
        structure.positions[1].z - structure.positions[0].z,
    ];
    let r2_oh = rvec_oh.iter().map(|value| value * value).sum::<Real>();
    let os_hs = overlap_cgto(
        &oxygen_shells[0].cgto,
        &hydrogen_shells[0].cgto,
        r2_oh,
        &rvec_oh,
        basis.intcut,
    );
    let op_hs = overlap_cgto(
        &oxygen_shells[1].cgto,
        &hydrogen_shells[0].cgto,
        r2_oh,
        &rvec_oh,
        basis.intcut,
    );

    let rvec_hh = [
        structure.positions[1].x - structure.positions[2].x,
        structure.positions[1].y - structure.positions[2].y,
        structure.positions[1].z - structure.positions[2].z,
    ];
    let r2_hh = rvec_hh.iter().map(|value| value * value).sum::<Real>();
    let hs_hs = overlap_cgto(
        &hydrogen_shells[0].cgto,
        &basis.get_atom_shells(2)[0].cgto,
        r2_hh,
        &rvec_hh,
        basis.intcut,
    );

    assert!(
        (os_hs[[0, 0]] - 0.5095849069868829).abs() < 3.0e-12,
        "O(s)-H(s) binary H0 source mismatch: got {}",
        os_hs[[0, 0]]
    );
    assert!(
        op_hs[[0, 0]].abs() < 3.0e-12,
        "O(p_x)-H(s) binary H0 source mismatch: got {}",
        op_hs[[0, 0]]
    );
    assert!(
        (op_hs[[1, 0]] - 0.23588876067932163).abs() < 3.0e-12,
        "O(p_y)-H(s) binary H0 source mismatch: got {}",
        op_hs[[1, 0]]
    );
    assert!(
        (op_hs[[2, 0]] - 0.35485100782268475).abs() < 3.0e-12,
        "O(p_z)-H(s) binary H0 source mismatch: got {}",
        op_hs[[2, 0]]
    );
    assert!(
        (hs_hs[[0, 0]] - 0.22394101782707865).abs() < 3.0e-12,
        "H(s)-H(s) binary H0 source mismatch: got {}",
        hs_hs[[0, 0]]
    );
}

fn first_four_source_values(block: &Array2<Real>) -> [Real; 4] {
    let mut values = [0.0; 4];
    for (idx, value) in block.iter().take(4).enumerate() {
        values[idx] = *value;
    }
    values
}

fn gxtb_h0_source_block_fit_error(
    table: &QvszpBasisTable,
    qeff_o: Real,
    qeff_h: Real,
) -> Option<GxtbH0SourceBlockFit> {
    const TARGET_OH1: [Real; 4] = [
        1.3096083758802068,
        0.0,
        0.6062226186961875,
        0.9119497961231474,
    ];
    const TARGET_OH2: [Real; 4] = [
        1.3096083758802068,
        0.0,
        0.6062226186961875,
        -0.9119497961231474,
    ];
    const TARGET_HH: Real = 0.6938730506311249;

    let structure = gxtb_h0_water_structure_bohr();
    let basis = table
        .gxtb_h0_basis_set(&structure, &[qeff_o, qeff_h, qeff_h])
        .ok()?;
    let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).ok()?;

    let source_block = |iat: usize, jat: usize| -> Option<Array2<Real>> {
        let pi = structure.positions[iat];
        let pj = structure.positions[jat];
        let rvec = [pi.x - pj.x, pi.y - pj.y, pi.z - pj.z];
        let r2 = rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2];
        gxtb_diatomic_scaled_overlap_block(
            &basis,
            iat,
            jat,
            basis.atom_types[iat],
            basis.atom_types[jat],
            r2,
            &rvec,
            &h0,
        )
        .ok()
    };

    let oh1 = first_four_source_values(&source_block(0, 1)?);
    let oh2 = first_four_source_values(&source_block(0, 2)?);
    let hh = source_block(1, 2)?[[0, 0]];

    let mut max_abs_error: Real = (hh - TARGET_HH).abs();
    for idx in 0..4 {
        max_abs_error = max_abs_error.max((oh1[idx] - TARGET_OH1[idx]).abs());
        max_abs_error = max_abs_error.max((oh2[idx] - TARGET_OH2[idx]).abs());
    }

    Some(GxtbH0SourceBlockFit {
        qeff_o,
        qeff_h,
        max_abs_error,
        oh1,
        oh2,
        hh,
    })
}

fn update_gxtb_h0_source_block_best(
    best: &mut Option<GxtbH0SourceBlockFit>,
    candidate: GxtbH0SourceBlockFit,
) {
    if best
        .as_ref()
        .map(|current| candidate.max_abs_error < current.max_abs_error)
        .unwrap_or(true)
    {
        *best = Some(candidate);
    }
}

#[test]
#[cfg(feature = "diagnostic-tests")]
// Opt-in: diagnostic parity reducer for g-xTB H0-adapted q-vSZP source blocks
fn diagnose_gxtb_h0_qvszp_source_blocks_against_binary() {
    let table = parse_qvszp_basis_table(
        &fs::read_to_string(workspace_root().join("ref/qvSZP/q-vSZP_basis/basisq_gxtb"))
            .expect("basisq_gxtb should be readable"),
    )
    .expect("parse real q-vSZP gxtb basis table");
    let mut best: Option<GxtbH0SourceBlockFit> = None;
    update_gxtb_h0_source_block_best(
        &mut best,
        gxtb_h0_source_block_fit_error(&table, -0.03702146994098871, 0.3062218254099106)
            .expect("probed binary H0 q-vSZP state should form a valid source block"),
    );

    for io in -160..=160 {
        let qeff_o = io as Real * 0.05;
        for ih in -160..=160 {
            let qeff_h = ih as Real * 0.05;
            if let Some(candidate) = gxtb_h0_source_block_fit_error(&table, qeff_o, qeff_h) {
                update_gxtb_h0_source_block_best(&mut best, candidate);
            }
        }
    }

    let coarse = best
        .clone()
        .expect("coarse qeff scan should find at least one valid H0 source block");
    for io in -20..=20 {
        let qeff_o = coarse.qeff_o + io as Real * 0.0025;
        for ih in -20..=20 {
            let qeff_h = coarse.qeff_h + ih as Real * 0.0025;
            if let Some(candidate) = gxtb_h0_source_block_fit_error(&table, qeff_o, qeff_h) {
                update_gxtb_h0_source_block_best(&mut best, candidate);
            }
        }
    }

    let best = best.expect("qeff scan should find a valid H0 source block");
    println!(
        "best H0 q-vSZP source-block fit: qeff_O={:.8}, qeff_H={:.8}, max_abs_error={:.12e}",
        best.qeff_o, best.qeff_h, best.max_abs_error
    );
    println!("  O-H1 source={:?}", best.oh1);
    println!("  O-H2 source={:?}", best.oh2);
    println!("  H-H  source={:.12e}", best.hh);

    assert!(
            best.max_abs_error < 3.0e-12,
            "current H0-adapted q-vSZP source-block lowering does not reproduce binary water source blocks; best={best:?}"
        );
}

fn gxtb_h0_pair_gradient_test_model(z_axis: bool) -> (Structure, BasisSet, CoreHamiltonian) {
    let h_pos = if z_axis {
        Point3::new(0.0, 0.0, 1.45)
    } else {
        Point3::new(0.62, -0.31, 1.18)
    };
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), h_pos],
    )
    .unwrap();
    let basis = BasisSet::from_atom_cgtos(
        &structure,
        vec![
            vec![
                Cgto {
                    angular: 0,
                    nprim: 2,
                    exponents: vec![5.20, 1.15],
                    coefficients: vec![0.68, 0.42],
                    gamma: 0.0,
                },
                Cgto {
                    angular: 1,
                    nprim: 2,
                    exponents: vec![3.10, 0.82],
                    coefficients: vec![0.61, 0.37],
                    gamma: 0.0,
                },
            ],
            vec![Cgto {
                angular: 0,
                nprim: 2,
                exponents: vec![1.30, 0.32],
                coefficients: vec![0.79, 0.31],
                gamma: 0.0,
            }],
        ],
    )
    .unwrap();

    let zmax = Element::Oxygen.atomic_number() as usize + 1;
    let mut selfenergy = vec![vec![]; zmax];
    let mut kcn = vec![vec![]; zmax];
    let mut kq1 = vec![vec![]; zmax];
    let mut kq2 = vec![vec![]; zmax];
    let mut hscale = vec![vec![vec![vec![1.0; 2]; 2]; zmax]; zmax];
    let mut shpoly = vec![vec![]; zmax];
    let mut shpoly2 = vec![vec![]; zmax];
    let mut shpoly4 = vec![vec![]; zmax];
    let mut refocc = vec![vec![]; zmax];
    let mut ksig = vec![vec![1.0; zmax]; zmax];
    let mut kpi = vec![vec![1.0; zmax]; zmax];
    let mut kdel = vec![vec![1.0; zmax]; zmax];

    let o = Element::Oxygen.atomic_number() as usize;
    let h = Element::Hydrogen.atomic_number() as usize;
    selfenergy[o] = vec![-0.62, -0.27];
    selfenergy[h] = vec![-0.41];
    kcn[o] = vec![0.0, 0.0];
    kcn[h] = vec![0.0];
    kq1[o] = vec![0.0, 0.0];
    kq1[h] = vec![0.0];
    kq2[o] = vec![0.0, 0.0];
    kq2[h] = vec![0.0];
    shpoly[o] = vec![0.08, -0.03];
    shpoly[h] = vec![0.05];
    shpoly2[o] = vec![-0.02, 0.04];
    shpoly2[h] = vec![0.01];
    shpoly4[o] = vec![0.015, -0.006];
    shpoly4[h] = vec![-0.004];
    refocc[o] = vec![2.0, 4.0];
    refocc[h] = vec![1.0];

    for &za in &[o, h] {
        for &zb in &[o, h] {
            hscale[za][zb] = vec![vec![1.05, 0.91], vec![1.12, 0.83]];
            ksig[za][zb] = 1.27;
            kpi[za][zb] = 0.76;
            kdel[za][zb] = 1.03;
        }
    }

    let h0 = CoreHamiltonian::new_gxtb_from_tables(
        &structure,
        &basis,
        GxtbH0ParameterTables {
            selfenergy: &selfenergy,
            kcn: &kcn,
            kq1: &kq1,
            kq2: &kq2,
            hscale: &hscale,
            shpoly: &shpoly,
            shpoly2: &shpoly2,
            shpoly4: &shpoly4,
            refocc: &refocc,
            ksig: &ksig,
            kpi: &kpi,
            kdel: &kdel,
            angular_shell_values: true,
        },
    )
    .unwrap();

    (structure, basis, h0)
}

fn gxtb_scaled_overlap_block_for_structure(
    structure: &Structure,
    basis: &BasisSet,
    h0: &CoreHamiltonian,
    iat: usize,
    jat: usize,
) -> Array2<Real> {
    let pi = structure.positions[iat];
    let pj = structure.positions[jat];
    let rvec = [pi.x - pj.x, pi.y - pj.y, pi.z - pj.z];
    let r2 = rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2];
    let type_i = h0
        .element_map
        .iter()
        .position(|&element| element == structure.elements[iat])
        .unwrap();
    let type_j = h0
        .element_map
        .iter()
        .position(|&element| element == structure.elements[jat])
        .unwrap();
    gxtb_diatomic_scaled_overlap_block(basis, iat, jat, type_i, type_j, r2, &rvec, h0).unwrap()
}

fn assert_gxtb_scaled_overlap_gradient_matches_central_difference(z_axis: bool) {
    let (structure, basis, h0) = gxtb_h0_pair_gradient_test_model(z_axis);
    let iat = 1;
    let jat = 0;
    let pi = structure.positions[iat];
    let pj = structure.positions[jat];
    let rvec = [pi.x - pj.x, pi.y - pj.y, pi.z - pj.z];
    let r2 = rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2];
    let type_i = h0
        .element_map
        .iter()
        .position(|&element| element == structure.elements[iat])
        .unwrap();
    let type_j = h0
        .element_map
        .iter()
        .position(|&element| element == structure.elements[jat])
        .unwrap();

    let (reference, analytic) = gxtb_diatomic_scaled_overlap_block_with_gradient(
        &basis, iat, jat, type_i, type_j, r2, &rvec, &h0,
    )
    .unwrap();

    let step = 1.0e-5;
    let mut max_error: Real = 0.0;
    let mut max_reference: Real = 0.0;
    let mut worst = (0usize, 0usize, 0usize, 0.0, 0.0);
    for dir in 0..3 {
        let mut plus = structure.clone();
        let mut minus = structure.clone();
        plus.positions[iat][dir] += step;
        minus.positions[iat][dir] -= step;
        let plus_block = gxtb_scaled_overlap_block_for_structure(&plus, &basis, &h0, iat, jat);
        let minus_block = gxtb_scaled_overlap_block_for_structure(&minus, &basis, &h0, iat, jat);

        for row in 0..reference.nrows() {
            for col in 0..reference.ncols() {
                let numerical = (plus_block[[row, col]] - minus_block[[row, col]]) / (2.0 * step);
                let exact = analytic[[dir, row, col]];
                let error = (exact - numerical).abs();
                if error > max_error {
                    max_error = error;
                    worst = (dir, row, col, exact, numerical);
                }
                max_reference = max_reference.max(numerical.abs());
            }
        }
    }

    assert!(
            max_error < 2.0e-6,
            "g-xTB diatomic-frame overlap gradient mismatch: z_axis={z_axis}, max_error={max_error:.3e}, max_reference={max_reference:.3e}, worst=(dir={}, row={}, col={}, analytic={:.12e}, numerical={:.12e})",
            worst.0,
            worst.1,
            worst.2,
            worst.3,
            worst.4,
        );
}

#[test]
fn test_gxtb_h0_diatomic_scaled_overlap_gradient_matches_central_difference_hcno_pair() {
    assert_gxtb_scaled_overlap_gradient_matches_central_difference(false);
}

#[test]
fn test_gxtb_h0_diatomic_scaled_overlap_gradient_handles_z_axis_singularity() {
    assert_gxtb_scaled_overlap_gradient_matches_central_difference(true);
}

fn gxtb_h0_test_shell_selfenergy(
    structure: &Structure,
    basis: &BasisSet,
    h0: &CoreHamiltonian,
) -> Vec<Real> {
    let mut values = vec![0.0; basis.nsh];
    for atom in 0..structure.natoms {
        let type_idx = h0
            .element_map
            .iter()
            .position(|&element| element == structure.elements[atom])
            .unwrap();
        let is = basis.ish_at[atom];
        for local_shell in 0..basis.nsh_at[atom] {
            values[is + local_shell] = h0.get_selfenergy(type_idx, local_shell);
        }
    }
    values
}

fn gxtb_h0_pulay_test_density_xmat(nao: usize) -> (Array2<Real>, Array2<Real>) {
    let mut density = Array2::zeros((nao, nao));
    let mut xmat = Array2::zeros((nao, nao));
    for row in 0..nao {
        for col in row..nao {
            let delta = if row == col { 1.0 } else { 0.0 };
            let p = 0.011 * (1 + row + 3 * col) as Real + 0.17 * delta;
            let w = -0.019 * (2 + 5 * row + col) as Real + 0.23 * delta;
            density[[row, col]] = p;
            density[[col, row]] = p;
            xmat[[row, col]] = w;
            xmat[[col, row]] = w;
        }
    }
    (density, xmat)
}

fn gxtb_h0_fixed_basis_lagrangian_scalar(
    structure: &Structure,
    basis: &BasisSet,
    h0: &CoreHamiltonian,
    shell_selfenergy: &[Real],
    density: &Array2<Real>,
    xmat: &Array2<Real>,
) -> Real {
    let assembly = h0
        .build_h0_dense_reference_impl(
            structure,
            basis,
            Some(shell_selfenergy),
            None,
            None,
            true,
            None,
            None,
        )
        .expect("assemble displaced g-xTB H0/S block");
    let mut value = 0.0;
    for row in 0..basis.nao {
        for col in 0..basis.nao {
            value += density[[row, col]] * assembly.hamiltonian[[row, col]];
            value -= xmat[[row, col]] * assembly.overlap[[row, col]];
        }
    }
    value
}

#[test]
fn test_gxtb_h0_pulay_lagrangian_uses_raw_overlap_derivative() {
    let (structure, basis, h0) = gxtb_h0_pair_gradient_test_model(false);
    let shell_selfenergy = gxtb_h0_test_shell_selfenergy(&structure, &basis, &h0);
    let dsedcn = vec![0.0; basis.nsh];
    let (density, xmat) = gxtb_h0_pulay_test_density_xmat(basis.nao);
    let spin_inputs = HamiltonianSpinInputs::restricted(&density, &xmat);
    let potential = Potential::new(&structure, &basis, 1, false);
    let potential_view = FinalizedScfPotential::from_owned(&potential);
    let context = build_hamiltonian_derivative_context_with_cutoff(
        &structure,
        &basis,
        basis.realspace_cutoff(None),
    )
    .expect("build H0 derivative context");

    let mut gradient = Array2::zeros((structure.natoms, 3));
    let mut sigma = Array2::zeros((3, 3));
    let mut d_edcn = Array1::zeros(structure.natoms);
    let mut workspace = HamiltonianGradientWorkspace::default();
    h0.get_hamiltonian_gradient_into(
        &structure,
        &context,
        &basis,
        &spin_inputs,
        &potential_view,
        &shell_selfenergy,
        &dsedcn,
        &mut d_edcn,
        &mut gradient,
        &mut sigma,
        &mut workspace,
    )
    .expect("evaluate analytical H0/Pulay gradient");

    let step = 1.0e-5;
    let mut max_error: Real = 0.0;
    let mut max_reference: Real = 0.0;
    for atom in 0..structure.natoms {
        for cart in 0..3 {
            let mut plus = structure.clone();
            let mut minus = structure.clone();
            plus.positions[atom][cart] += step;
            minus.positions[atom][cart] -= step;
            let eplus = gxtb_h0_fixed_basis_lagrangian_scalar(
                &plus,
                &basis,
                &h0,
                &shell_selfenergy,
                &density,
                &xmat,
            );
            let eminus = gxtb_h0_fixed_basis_lagrangian_scalar(
                &minus,
                &basis,
                &h0,
                &shell_selfenergy,
                &density,
                &xmat,
            );
            let numerical = (eplus - eminus) / (2.0 * step);
            let analytic = gradient[[atom, cart]];
            max_error = max_error.max((analytic - numerical).abs());
            max_reference = max_reference.max(numerical.abs());
        }
    }

    assert!(
            max_error < 1.0e-6,
            "g-xTB H0/Pulay Lagrangian mismatch: max_error={max_error:.3e}, max_reference={max_reference:.3e}, gradient={gradient:?}"
        );
}

#[test]
fn test_hamiltonian_derivative_context_preserves_column_lattice_vectors() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.1, 0.0, 0.0)],
    )
    .unwrap()
    .with_lattice(
        Lattice::new(Matrix3::new(2.0, 0.5, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0)),
        PeriodicBoundary::Bulk,
    );

    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let ctx = build_hamiltonian_derivative_context_with_cutoff(&structure, &basis, 2.2).unwrap();
    let mut has_pos_a = false;
    let mut has_neg_a = false;
    let mut has_wrong_a = false;
    for &pair in ctx.atom_pairs_for_atom(1) {
        let (_jat, [vx, vy, vz]) = ctx.atom_pair_vector(&structure, 1, pair);
        has_pos_a |= (vx - 2.1).abs() < 1.0e-12 && vy.abs() < 1.0e-12 && vz.abs() < 1.0e-12;
        has_neg_a |= (vx + 1.9).abs() < 1.0e-12 && vy.abs() < 1.0e-12 && vz.abs() < 1.0e-12;
        has_wrong_a |=
            (vx + 1.9).abs() < 1.0e-12 && (vy + 0.5).abs() < 1.0e-12 && vz.abs() < 1.0e-12;
    }
    assert!(has_pos_a);
    assert!(has_neg_a);
    assert!(!has_wrong_a);
}

#[test]
fn released_qvszp_h0_adjoint_matches_per_atom_matrix_replay() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.7, 0.2, -0.1)],
    )
    .unwrap();
    let effective_charges = [0.17, -0.09];
    let table = gxtb_qvszp_basis_table();
    let basis = table
        .gxtb_h0_basis_set(&structure, &effective_charges)
        .unwrap();
    let derivative_cgtos = (0..structure.natoms)
        .map(|atom| {
            table
                .gxtb_h0_element_shell_descriptors(1)
                .unwrap()
                .iter()
                .map(|descriptor| {
                    let state = descriptor
                        .normalization_state(effective_charges[atom])
                        .unwrap();
                    Cgto {
                        angular: descriptor.angular,
                        nprim: descriptor.primitives.len(),
                        exponents: descriptor
                            .primitives
                            .iter()
                            .map(|primitive| primitive.exponent)
                            .collect(),
                        coefficients: descriptor
                            .materialized_coefficient_derivatives(state)
                            .unwrap()
                            .to_vec(),
                        gamma: 0.0,
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).unwrap();
    let shell_selfenergy = (0..basis.nsh)
        .map(|shell| {
            let atom = basis.sh2at[shell];
            h0.get_selfenergy(basis.atom_types[atom], shell - basis.ish_at[atom])
        })
        .collect::<Vec<_>>();
    let density = Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
        ((row + col + 3) as Real).sin() * 0.07
    });
    let expected = Array1::from_iter((0..structure.natoms).map(|atom| {
        let derivative = gxtb_h0_qvszp_released_offsite_basis_derivative_hamiltonian(
            &h0,
            &structure,
            &basis,
            &shell_selfenergy,
            atom,
            &derivative_cgtos,
        )
        .unwrap();
        density
            .iter()
            .zip(derivative.iter())
            .map(|(density, derivative)| density * derivative)
            .sum::<Real>()
    }));

    let actual = gxtb_h0_qvszp_released_offsite_basis_derivative_adjoint(
        &h0,
        &structure,
        &basis,
        &shell_selfenergy,
        &derivative_cgtos,
        density.view(),
    )
    .unwrap();

    let context = build_hamiltonian_derivative_context_with_cutoff(
        &structure,
        &basis,
        basis.realspace_cutoff(None),
    )
    .unwrap();
    let xmat = Array2::zeros((basis.nao, basis.nao));
    let spin_inputs = HamiltonianSpinInputs::restricted(&density, &xmat);
    let potential = Potential::new(&structure, &basis, 1, false);
    let potential = FinalizedScfPotential::from_owned(&potential);
    let dsedcn = vec![0.0; basis.nsh];
    let mut fused = Array1::zeros(structure.natoms);
    let mut gradient = Array2::zeros((structure.natoms, 3));
    let mut sigma = Array2::zeros((3, 3));
    let mut d_edcn = Array1::zeros(structure.natoms);
    let mut workspace = HamiltonianGradientWorkspace::default();
    h0.get_gxtb_hamiltonian_gradient_and_qvszp_adjoint_into_dual_basis(
        &structure,
        &context,
        &basis,
        &basis,
        &spin_inputs,
        &potential,
        &shell_selfenergy,
        &dsedcn,
        &derivative_cgtos,
        &mut fused,
        &mut d_edcn,
        &mut gradient,
        &mut sigma,
        &mut workspace,
    )
    .unwrap();

    for atom in 0..structure.natoms {
        assert!(
            (actual[atom] - expected[atom]).abs() <= 1.0e-14,
            "atom {atom}: direct={} matrix={}",
            actual[atom],
            expected[atom]
        );
        assert!(
            (fused[atom] - actual[atom]).abs() <= 1.0e-14,
            "atom {atom}: fused={} direct={}",
            fused[atom],
            actual[atom]
        );
    }
}

#[test]
fn periodic_context_retains_same_atom_images_for_complete_adjoint() {
    let structure = Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)])
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::new(2.4, 0.0, 0.0, 0.0, 2.6, 0.0, 0.0, 0.0, 2.8)),
            PeriodicBoundary::Bulk,
        );
    let table = gxtb_qvszp_basis_table();
    let effective_charge = 0.17;
    let basis = table
        .gxtb_h0_basis_set(&structure, &[effective_charge])
        .unwrap();
    let descriptors = table.gxtb_h0_element_shell_descriptors(1).unwrap();
    let derivative_cgtos = vec![descriptors
        .iter()
        .map(|descriptor| {
            let state = descriptor.normalization_state(effective_charge).unwrap();
            Cgto {
                angular: descriptor.angular,
                nprim: descriptor.primitives.len(),
                exponents: descriptor
                    .primitives
                    .iter()
                    .map(|primitive| primitive.exponent)
                    .collect(),
                coefficients: descriptor
                    .materialized_coefficient_derivatives(state)
                    .unwrap()
                    .to_vec(),
                gamma: 0.0,
            }
        })
        .collect::<Vec<_>>()];
    let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).unwrap();
    let shell_selfenergy = (0..basis.nsh_at[0])
        .map(|shell| h0.get_selfenergy(basis.atom_types[0], shell))
        .collect::<Vec<_>>();

    let context =
        build_hamiltonian_derivative_context_with_cutoff(&structure, &basis, 4.0).unwrap();
    assert!(
        !context.atom_pairs_for_atom(0).is_empty(),
        "the shared periodic traversal must retain nonzero same-atom images"
    );
    assert!(context
        .atom_pairs_for_atom(0)
        .iter()
        .all(|pair| pair.iat == 0 && pair.jat == 0 && !pair.is_central_self()));

    let released = gxtb_h0_qvszp_released_offsite_basis_derivative_hamiltonian(
        &h0,
        &structure,
        &basis,
        &shell_selfenergy,
        0,
        &derivative_cgtos,
    )
    .unwrap();
    let complete = gxtb_h0_qvszp_basis_derivative_hamiltonian(
        &h0,
        &structure,
        &basis,
        &shell_selfenergy,
        0,
        &derivative_cgtos,
    )
    .unwrap();
    assert!(released.iter().all(|value| value.abs() <= 1.0e-15));
    assert!(
        complete.iter().any(|value| value.abs() > 1.0e-8),
        "fixture must be non-vacuous and distinguish the mathematical same-atom response"
    );
}

#[test]
fn test_hamiltonian_derivative_context_atom_pairs_are_exactly_sized() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.6, 0.0, 0.0),
            Point3::new(0.0, 0.7, 0.0),
        ],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();

    let ctx = build_hamiltonian_derivative_context_with_cutoff(&structure, &basis, 2.0).unwrap();

    assert_eq!(ctx.atom_pairs.len(), 3);
    assert_eq!(ctx.atom_pairs.capacity(), ctx.atom_pairs.len());
}

#[test]
fn test_hamiltonian_derivative_context_uses_canonical_periodic_pair_records() {
    assert!(
            std::mem::size_of::<PeriodicPair>() <= 48,
            "canonical periodic-pair records should retain integer image and multiplicity without Cartesian vectors"
        );
    let pair = PeriodicPair {
        iat: 3,
        jat: 1,
        translation_index: 17,
        image: [-1, 2, 0],
        multiplicity: 2.0,
    };
    assert_eq!(pair.iat, 3);
    assert_eq!(pair.jat, 1);
    assert_eq!(pair.translation_index, 17);
    assert_eq!(pair.image, [-1, 2, 0]);
    assert_eq!(pair.multiplicity, 2.0);
}

#[test]
fn test_fused_h0_uses_direct_lattice_point_array_without_vec_translation_copy() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.7, 0.1, 0.0)],
    )
    .unwrap()
    .with_lattice(
        Lattice::new(Matrix3::new(2.0, 0.5, 0.0, 0.0, 2.2, 0.0, 0.0, 0.0, 2.4)),
        PeriodicBoundary::Bulk,
    );
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

    mctc::lattice::testing::reset();
    h0.build_integrals_and_hamiltonian_fused(&structure, &basis, None)
        .unwrap();

    assert_eq!(
            mctc::lattice::testing::calls(),
            0,
            "fused H0 should consume the lattice point matrix directly instead of copying through Vec<[Real; 3]>"
        );
}

#[test]
fn test_hamiltonian_derivative_context_keeps_only_traversal_storage() {
    assert!(
        std::mem::size_of::<HamiltonianDerivativeContext>() <= 160,
        "HamiltonianDerivativeContext should not retain bulky translation/adjacency storage"
    );
}

#[test]
fn test_hamiltonian_gradient_into_matches_wrapper() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.9, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
    let context = build_hamiltonian_derivative_context_with_cutoff(
        &structure,
        &basis,
        basis.realspace_cutoff(None),
    )
    .unwrap();
    let mut density = Array2::zeros((basis.nao, basis.nao));
    let mut xmat = Array2::zeros((basis.nao, basis.nao));
    density[[0, 0]] = 1.0;
    density[[0, 1]] = 0.25;
    density[[1, 0]] = 0.25;
    xmat[[0, 0]] = 0.5;
    let spin_inputs = HamiltonianSpinInputs::restricted(&density, &xmat);
    let potential = Potential::new(&structure, &basis, 1, false);
    let shell_selfenergy = vec![0.0; basis.nsh];
    let dsedcn = vec![0.0; basis.nsh];

    let mut wrapper_workspace = HamiltonianGradientWorkspace::default();
    let potential_view = FinalizedScfPotential::from_owned(&potential);
    let wrapper = h0
        .get_hamiltonian_gradient(
            &structure,
            &context,
            &basis,
            &spin_inputs,
            &potential_view,
            &shell_selfenergy,
            &dsedcn,
            &mut wrapper_workspace,
        )
        .unwrap();

    let mut gradient = Array2::zeros((structure.natoms, 3));
    let mut sigma = Array2::zeros((3, 3));
    let mut d_edcn = Array1::zeros(structure.natoms);
    let mut into_workspace = HamiltonianGradientWorkspace::default();
    h0.get_hamiltonian_gradient_into(
        &structure,
        &context,
        &basis,
        &spin_inputs,
        &potential_view,
        &shell_selfenergy,
        &dsedcn,
        &mut d_edcn,
        &mut gradient,
        &mut sigma,
        &mut into_workspace,
    )
    .unwrap();

    assert_eq!(gradient, wrapper.gradient);
    assert_eq!(sigma, wrapper.sigma);
    assert_eq!(d_edcn, wrapper.d_edcn);
}

#[test]
fn test_hamiltonian_gradient_into_matches_wrapper_uhf() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.9, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
    let context = build_hamiltonian_derivative_context_with_cutoff(
        &structure,
        &basis,
        basis.realspace_cutoff(None),
    )
    .unwrap();
    let mut charge_density = Array2::zeros((basis.nao, basis.nao));
    let mut magnet_density = Array2::zeros((basis.nao, basis.nao));
    let mut xmat = Array2::zeros((basis.nao, basis.nao));
    charge_density[[0, 0]] = 1.0;
    charge_density[[0, 1]] = 0.25;
    charge_density[[1, 0]] = 0.25;
    magnet_density[[0, 0]] = 0.15;
    magnet_density[[0, 1]] = -0.05;
    magnet_density[[1, 0]] = -0.05;
    xmat[[0, 0]] = 0.5;
    let spin_inputs = HamiltonianSpinInputs::unrestricted(&charge_density, &magnet_density, &xmat);
    let potential = Potential::new(&structure, &basis, 2, false);
    let shell_selfenergy = vec![0.0; basis.nsh];
    let dsedcn = vec![0.0; basis.nsh];

    let mut wrapper_workspace = HamiltonianGradientWorkspace::default();
    let potential_view = FinalizedScfPotential::from_owned(&potential);
    let wrapper = h0
        .get_hamiltonian_gradient(
            &structure,
            &context,
            &basis,
            &spin_inputs,
            &potential_view,
            &shell_selfenergy,
            &dsedcn,
            &mut wrapper_workspace,
        )
        .unwrap();

    let mut gradient = Array2::zeros((structure.natoms, 3));
    let mut sigma = Array2::zeros((3, 3));
    let mut d_edcn = Array1::zeros(structure.natoms);
    let mut into_workspace = HamiltonianGradientWorkspace::default();
    h0.get_hamiltonian_gradient_into(
        &structure,
        &context,
        &basis,
        &spin_inputs,
        &potential_view,
        &shell_selfenergy,
        &dsedcn,
        &mut d_edcn,
        &mut gradient,
        &mut sigma,
        &mut into_workspace,
    )
    .unwrap();

    assert_eq!(gradient, wrapper.gradient);
    assert_eq!(sigma, wrapper.sigma);
    assert_eq!(d_edcn, wrapper.d_edcn);
}

#[test]
fn test_factorized_uhf_spin_contraction_combines_density_and_overlap_force() {
    let alpha = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let beta = Array2::from_shape_vec((2, 2), vec![0.25, 0.5, 0.75, 1.0]).unwrap();
    let spin = H0UnrestrictedSpinContraction {
        charge_density: HamiltonianMatrixInput::sum(&alpha, &beta),
        magnet_density: HamiltonianMatrixInput::difference(&alpha, &beta),
        vao_charge: &[0.2, -0.3],
        vao_magnet: &[0.5, 0.7],
    };

    let (charge_density, overlap_force) = spin.density_and_overlap_force_at(1, 0);

    let expected_charge = alpha[[1, 0]] + beta[[1, 0]];
    let expected_magnet = alpha[[1, 0]] - beta[[1, 0]];
    let expected_force = -expected_charge * (0.2 - 0.3) - expected_magnet * (0.5 + 0.7);
    assert!((charge_density - expected_charge).abs() < 1.0e-12);
    assert!((overlap_force - expected_force).abs() < 1.0e-12);
}

#[test]
fn composite_matrix_input_adds_an_adjoint_without_materialization() {
    let alpha = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let beta = Array2::from_shape_vec((2, 2), vec![0.25, 0.5, 0.75, 1.0]).unwrap();
    let adjoint = Array2::from_shape_vec((2, 2), vec![-0.5, 0.2, 0.3, -0.4]).unwrap();

    let input = HamiltonianMatrixInput::sum(&alpha, &beta).plus(&adjoint);

    for row in 0..2 {
        for col in 0..2 {
            assert_eq!(
                input.value(row, col),
                alpha[[row, col]] + beta[[row, col]] + adjoint[[row, col]]
            );
        }
    }
}

#[test]
fn test_fused_h0_forward_transform_matches_component_transform_for_spd_pairs() {
    for lj in 0..=2 {
        for li in 0..=2 {
            let rows = MSAO[lj];
            let cols = MSAO[li];
            let cart_rows = MLAO[lj];
            let cart_cols = MLAO[li];
            let mut cart = [[0.0; H0_FORWARD_MAX_CART_BLOCK]; H0_FORWARD_MULTIPOLE_COMPONENTS];
            for (component, block) in cart.iter_mut().enumerate() {
                for row in 0..cart_rows {
                    for col in 0..cart_cols {
                        let idx = row * cart_cols + col;
                        block[idx] = 0.125 * (component as Real + 1.0) + 0.25 * row as Real
                            - 0.375 * col as Real;
                    }
                }
            }

            let mut expected = [[0.0; H0_FORWARD_MAX_SPH_BLOCK]; H0_FORWARD_MULTIPOLE_COMPONENTS];
            for component in 0..H0_FORWARD_MULTIPOLE_COMPONENTS {
                h0_forward_transform0_into(lj, li, &cart[component], &mut expected[component]);
            }

            let mut actual = [[0.0; H0_FORWARD_MAX_SPH_BLOCK]; H0_FORWARD_MULTIPOLE_COMPONENTS];
            let mut row_terms = [H0ForwardTrafoTerms::default(); 5];
            let mut col_terms = [H0ForwardTrafoTerms::default(); 5];
            let direct_copy = lj <= 1 && li <= 1;
            if !direct_copy {
                h0_forward_fill_shell_trafo_terms(lj, rows, &mut row_terms);
                h0_forward_fill_shell_trafo_terms(li, cols, &mut col_terms);
            }
            let mut values = [0.0; H0_FORWARD_MULTIPOLE_COMPONENTS];
            for row in 0..rows {
                for col in 0..cols {
                    let out = row * cols + col;
                    if direct_copy {
                        let src = row * cart_cols + col;
                        for component in 0..H0_FORWARD_MULTIPOLE_COMPONENTS {
                            actual[component][out] = cart[component][src];
                        }
                    } else {
                        h0_forward_transform_cart_block_values(
                            cart_cols,
                            &row_terms[row],
                            &col_terms[col],
                            &cart,
                            &mut values,
                        );
                        for component in 0..H0_FORWARD_MULTIPOLE_COMPONENTS {
                            actual[component][out] = values[component];
                        }
                    }
                }
            }

            for component in 0..H0_FORWARD_MULTIPOLE_COMPONENTS {
                for idx in 0..rows * cols {
                    assert!(
                        (actual[component][idx] - expected[component][idx]).abs() < 1.0e-12,
                        "component={component} li={li} lj={lj} idx={idx}: actual={} expected={}",
                        actual[component][idx],
                        expected[component][idx]
                    );
                }
                for idx in rows * cols..H0_FORWARD_MAX_SPH_BLOCK {
                    assert_eq!(actual[component][idx], 0.0);
                }
            }
        }
    }
}

#[test]
fn test_fused_geometry_builder_matches_reference_nonperiodic_path() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

    let legacy_integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
    let legacy_h0 = h0
        .assemble_hamiltonian_with_shell_selfenergy_ref(
            None,
            &legacy_integrals,
            &structure,
            &basis,
            None,
        )
        .unwrap()
        .hamiltonian;

    let (fused_integrals, fused_h0) = h0
        .build_integrals_and_hamiltonian_fused(&structure, &basis, None)
        .unwrap();
    let legacy_dipole = legacy_integrals.materialize_dipole_dense(basis.nao());
    let fused_dipole = fused_integrals.materialize_dipole_dense(basis.nao());
    let legacy_quadrupole = legacy_integrals.materialize_quadrupole_dense(basis.nao());
    let fused_quadrupole = fused_integrals.materialize_quadrupole_dense(basis.nao());

    let max_abs_diff = |a: &Array2<Real>, b: &Array2<Real>| -> Real {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, Real::max)
    };

    assert!(max_abs_diff(&legacy_integrals.overlap, &fused_integrals.overlap) < 1.0e-10);
    for k in 0..3 {
        assert!(max_abs_diff(&legacy_dipole[k], &fused_dipole[k]) < 1.0e-10);
    }
    for k in 0..6 {
        assert!(max_abs_diff(&legacy_quadrupole[k], &fused_quadrupole[k]) < 1.0e-10);
    }
    assert!(max_abs_diff(&legacy_h0, &fused_h0) < 1.0e-10);
}

#[test]
fn test_fused_geometry_builder_matches_reference_tio2_periodic_path() {
    let mut path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("../../tests/parity_systems/TiO2_rutile.poscar");
    let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

    let legacy_integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
    let legacy_h0 = h0
        .assemble_hamiltonian_with_shell_selfenergy_ref(
            None,
            &legacy_integrals,
            &structure,
            &basis,
            None,
        )
        .unwrap()
        .hamiltonian;

    let (fused_integrals, fused_h0) = h0
        .build_integrals_and_hamiltonian_fused(&structure, &basis, None)
        .unwrap();
    let legacy_dipole = legacy_integrals.materialize_dipole_dense(basis.nao());
    let fused_dipole = fused_integrals.materialize_dipole_dense(basis.nao());
    let legacy_quadrupole = legacy_integrals.materialize_quadrupole_dense(basis.nao());
    let fused_quadrupole = fused_integrals.materialize_quadrupole_dense(basis.nao());

    let max_abs_diff = |a: &Array2<Real>, b: &Array2<Real>| -> Real {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, Real::max)
    };

    let overlap_diff = max_abs_diff(&legacy_integrals.overlap, &fused_integrals.overlap);
    let h0_diff = max_abs_diff(&legacy_h0, &fused_h0);
    eprintln!("TiO2 periodic fused diff overlap={overlap_diff:.16e} h0={h0_diff:.16e}");
    assert!(overlap_diff < 1.0e-10);
    for k in 0..3 {
        let diff = max_abs_diff(&legacy_dipole[k], &fused_dipole[k]);
        eprintln!("TiO2 periodic fused dipole[{k}] diff={diff:.16e}");
        assert!(diff < 1.0e-10);
    }
    for k in 0..6 {
        let diff = max_abs_diff(&legacy_quadrupole[k], &fused_quadrupole[k]);
        eprintln!("TiO2 periodic fused quadrupole[{k}] diff={diff:.16e}");
        assert!(diff < 1.0e-10);
    }
    assert!(h0_diff < 1.0e-10);
}

#[test]
fn test_dense_first_h0_builder_matches_fused_builder() {
    let mut path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("../../tests/parity_systems/TiO2_rutile.poscar");
    let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

    let dense = h0
        .build_h0_dense_reference(&structure, &basis, None)
        .unwrap();
    let dense_dipole = dense
        .dipole
        .clone()
        .expect("dense reference path must include dipole matrices");
    let dense_quadrupole = dense
        .quadrupole
        .clone()
        .expect("dense reference path must include quadrupole matrices");
    let integrals_from_dense = HamiltonianIntegrals::from_dense(
        &basis,
        dense.overlap.clone(),
        dense_dipole,
        dense_quadrupole,
    );
    let (fused_integrals, fused_h0) = h0
        .build_integrals_and_hamiltonian_fused(&structure, &basis, None)
        .unwrap();

    let max_abs_diff = |a: &Array2<Real>, b: &Array2<Real>| -> Real {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, Real::max)
    };

    assert!(max_abs_diff(&dense.overlap, &fused_integrals.overlap) < 1.0e-10);
    assert!(max_abs_diff(&dense.hamiltonian, &fused_h0) < 1.0e-10);

    let dense_dipole = integrals_from_dense.materialize_dipole_dense(basis.nao());
    let fused_dipole = fused_integrals.materialize_dipole_dense(basis.nao());
    let dense_quadrupole = integrals_from_dense.materialize_quadrupole_dense(basis.nao());
    let fused_quadrupole = fused_integrals.materialize_quadrupole_dense(basis.nao());

    for k in 0..3 {
        assert!(max_abs_diff(&dense_dipole[k], &fused_dipole[k]) < 1.0e-10);
    }
    for k in 0..6 {
        assert!(max_abs_diff(&dense_quadrupole[k], &fused_quadrupole[k]) < 1.0e-10);
    }
}

#[test]
fn test_fused_accumulator_preserves_diagonal_reverse_links_like_from_dense() {
    let mut path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("../../tests/parity_systems/TiO2_rutile.poscar");
    let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

    let dense = h0
        .build_h0_dense_reference(&structure, &basis, None)
        .unwrap();
    let dense_dipole = dense
        .dipole
        .clone()
        .expect("dense reference path must include dipole matrices");
    let dense_quadrupole = dense
        .quadrupole
        .clone()
        .expect("dense reference path must include quadrupole matrices");
    let from_dense =
        HamiltonianIntegrals::from_dense(&basis, dense.overlap, dense_dipole, dense_quadrupole);
    let (fused, _) = h0
        .build_integrals_and_hamiltonian_fused(&structure, &basis, None)
        .unwrap();

    let from_dense_diag_without_reverse = from_dense
        .multipole_blocks
        .iter()
        .filter(|block| {
            block.span.row_shell == block.span.col_shell && block.reverse_block.is_none()
        })
        .count();
    let fused_diag_without_reverse = fused
        .multipole_blocks
        .iter()
        .filter(|block| {
            block.span.row_shell == block.span.col_shell && block.reverse_block.is_none()
        })
        .count();

    assert_eq!(
        fused_diag_without_reverse, from_dense_diag_without_reverse,
        "fused accumulator diagonal reverse-link count drifted: fused={} from_dense={}",
        fused_diag_without_reverse, from_dense_diag_without_reverse
    );
}

#[test]
fn test_direct_forward_h0_assembly_is_already_symmetric() {
    let mut path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("../../tests/parity_systems/TiO2_rutile.poscar");
    let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

    let dense = h0
        .build_h0_dense_reference_without_symmetrize(&structure, &basis, None)
        .unwrap();
    let asym = dense
        .hamiltonian
        .iter()
        .zip(dense.hamiltonian.t().iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, Real::max);
    assert!(
        asym < 1.0e-12,
        "unexpected forward H0 asymmetry: {asym:.3e}"
    );
}

#[test]
fn test_dense_reference_symmetrize_is_numerical_noop() {
    let mut path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("../../tests/parity_systems/TiO2_rutile.poscar");
    let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

    let with_sym = h0
        .build_h0_dense_reference(&structure, &basis, None)
        .unwrap();
    let without_sym = h0
        .build_h0_dense_reference_without_symmetrize(&structure, &basis, None)
        .unwrap();
    let max_diff = with_sym
        .hamiltonian
        .iter()
        .zip(without_sym.hamiltonian.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, Real::max);

    assert!(
        max_diff < 1.0e-14,
        "post-pass symmetrization changed dense H0 by {max_diff:.3e}"
    );
}

#[test]
fn test_dense_reference_onsite_traverses_unique_shell_pairs() {
    let structure = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96, 0.0, 0.0),
            Point3::new(-0.24, 0.93, 0.0),
        ],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

    assert!(
        basis.nsh_at.iter().any(|&nsh| nsh > 1),
        "test structure must include at least one atom with multiple shells"
    );

    let mut timing = H0ForwardTimingSummary::default();
    h0.build_h0_dense_reference_impl(
        &structure,
        &basis,
        None,
        None,
        None,
        false,
        None,
        Some(&mut timing),
    )
    .unwrap();

    let expected_unique_pairs: usize = basis.nsh_at.iter().map(|&nsh| nsh * (nsh + 1) / 2).sum();

    assert_eq!(
        timing.dense_onsite_shell_pairs, expected_unique_pairs,
        "onsite shell traversal should use per-atom triangular pairs; nsh_at={:?}",
        basis.nsh_at
    );
}

#[test]
#[cfg(feature = "fixtures")]
#[cfg(feature = "diagnostic-tests")]
// Opt-in: diagnostic comparison of the MnO2 H0 q-vSZP source block at the released diat_trafo boundary
fn diagnose_mno2_h0_raw_block_against_released_diat_trafo_entry() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/gxtb/component_boundary/mno2_diat_trafo_dd.json"
    ))
    .expect("released MnO2 diat_trafo fixture");
    let mut path = workspace_root();
    path.push("tests/parity_systems/MnO2_pyrolusite.poscar");
    let mut structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
    structure.num_unpaired = 6;
    let model = gxtb::Model::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
        .unwrap();
    let basis = &prepared.h0_basis;
    let vec_values = fixture["vec"].as_array().expect("released vector");
    let vec = [
        vec_values[0].as_f64().unwrap(),
        vec_values[1].as_f64().unwrap(),
        vec_values[2].as_f64().unwrap(),
    ];
    let r2 = vec.iter().map(|value| value * value).sum::<Real>();
    let ntyp_basis = basis.nsh_id.len().max(1);
    let mut actual = Array2::<Real>::zeros((9, 9));
    for local_ish in 0..basis.nsh_at[0] {
        let ish = basis.ish_at[0] + local_ish;
        let idx_i = local_ish * ntyp_basis + basis.sh2type[ish];
        let cgto_i = &basis.cgtos[idx_i][0];
        for local_jsh in 0..basis.nsh_at[0] {
            let jsh = basis.ish_at[0] + local_jsh;
            let idx_j = local_jsh * ntyp_basis + basis.sh2type[jsh];
            let cgto_j = &basis.cgtos[idx_j][0];
            let block = overlap_cgto(cgto_j, cgto_i, r2, &vec, basis.intcut);
            let row_offset = SMAP[local_jsh];
            let col_offset = SMAP[local_ish];
            for col in 0..block.ncols() {
                for row in 0..block.nrows() {
                    actual[[row_offset + row, col_offset + col]] = block[[row, col]];
                }
            }
        }
    }

    let expected = fixture["input_fortran_column_major"]
        .as_array()
        .expect("released input block");
    let mut by_shell = [[0.0_f64; 3]; 3];
    let mut worst = (0, 0, 0.0_f64, 0.0_f64);
    for col in 0..9 {
        for row in 0..9 {
            let released = expected[col * 9 + row].as_f64().unwrap();
            let error = (actual[[row, col]] - released).abs();
            let row_shell = if row < 1 {
                0
            } else if row < 4 {
                1
            } else {
                2
            };
            let col_shell = if col < 1 {
                0
            } else if col < 4 {
                1
            } else {
                2
            };
            by_shell[row_shell][col_shell] = by_shell[row_shell][col_shell].max(error);
            if error > worst.2 {
                worst = (row, col, error, actual[[row, col]] - released);
            }
        }
    }
    eprintln!("MnO2 released diat_trafo input raw-overlap errors by shell: {by_shell:?}");
    eprintln!(
        "MnO2 released diat_trafo input worst row={} col={} abs={:.16e} signed={:.16e}",
        worst.0, worst.1, worst.2, worst.3
    );
    assert!(
        worst.2 <= 2.0e-14,
        "raw overlap mismatch; see diagnostic output"
    );
}

#[test]
fn test_sparse_integral_bundle_materializes_reference_dense_multipoles() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let legacy_integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
    let nao = basis.nao();

    let sparse_dipole = legacy_integrals.materialize_dipole_dense(nao);
    let sparse_quadrupole = legacy_integrals.materialize_quadrupole_dense(nao);
    let dense_roundtrip = HamiltonianIntegrals::from_dense(
        &basis,
        legacy_integrals.overlap.clone(),
        sparse_dipole.clone(),
        sparse_quadrupole.clone(),
    );
    let dense_dipole = dense_roundtrip.materialize_dipole_dense(nao);
    let dense_quadrupole = dense_roundtrip.materialize_quadrupole_dense(nao);

    let max_abs_diff = |a: &Array2<Real>, b: &Array2<Real>| -> Real {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, Real::max)
    };

    for k in 0..3 {
        assert!(max_abs_diff(&dense_dipole[k], &sparse_dipole[k]) < 1.0e-12);
    }
    for k in 0..6 {
        assert!(max_abs_diff(&dense_quadrupole[k], &sparse_quadrupole[k]) < 1.0e-12);
    }
}

#[test]
fn test_shell_column_index_flattens_columns_and_preserves_access() {
    let index = ShellColumnIndex::from_columns(vec![vec![1_u32, 2_u32], Vec::new(), vec![3_u32]]);

    assert_eq!(index.len(), 3);
    assert_eq!(index.total_entries(), 3);
    assert_eq!(index.column(0), &[1_u32, 2_u32]);
    assert_eq!(index.column(1), &[] as &[u32]);
    assert_eq!(index.column(2), &[3_u32]);
}

#[test]
fn test_sparse_multipole_block_accumulates_directly_into_packed_storage() {
    let span = AoShellBlockSpan {
        row_shell: 1,
        col_shell: 0,
        row_start: 3,
        col_start: 1,
        nrows: 2,
        ncols: 2,
    };
    let (block, mut values) = zeroed_test_multipole_block(span);

    block.add_dipole_value(&mut values, 0, 0, 0, 1.5);
    block.add_dipole_value(&mut values, 0, 0, 0, -0.25);
    block.add_dipole_value(&mut values, 2, 1, 1, 3.0);
    block.add_quadrupole_value(&mut values, 4, 1, 0, -2.5);
    block.add_quadrupole_value(&mut values, 4, 1, 0, 0.5);

    assert!((block.dipole_value(&values, 0, 0, 0) - 1.25).abs() < 1.0e-12);
    assert!((block.dipole_value(&values, 2, 1, 1) - 3.0).abs() < 1.0e-12);
    assert!((block.quadrupole_value(&values, 4, 1, 0) + 2.0).abs() < 1.0e-12);
}

#[test]
fn test_sparse_multipole_block_metadata_omits_owned_value_vector() {
    assert!(
        std::mem::size_of::<SparseMultipoleBlock>() <= 72,
        "SparseMultipoleBlock should not retain a per-block Vec allocation handle"
    );
}

#[test]
fn test_sparse_integral_accumulator_preallocates_small_block_metadata_exactly() {
    let nsh = 34;
    let small = SparseIntegralAccumulator::new(nsh, 86);
    assert!(
        nsh * nsh * std::mem::size_of::<SparseMultipoleBlock>() <= 1024 * 1024,
        "test fixture should stay under the metadata preallocation threshold"
    );
    assert_eq!(small.multipole_blocks.capacity(), nsh * nsh);

    let large_nsh = 512;
    let large = SparseIntegralAccumulator::new(large_nsh, 0);
    assert!(
        large_nsh * large_nsh * std::mem::size_of::<SparseMultipoleBlock>() > 1024 * 1024,
        "large fixture should exceed the metadata preallocation threshold"
    );
    assert_eq!(large.multipole_blocks.capacity(), 0);
}

#[test]
fn test_sparse_kernel_cache_does_not_duplicate_fock_descriptors() {
    assert!(
        std::mem::size_of::<SparseIntegralKernelCache>() <= 48,
        "SparseIntegralKernelCache should keep only compact column descriptors"
    );
}

#[test]
fn test_finalize_multipole_blocks_keeps_only_real_nonzero_blocks() {
    let span = AoShellBlockSpan {
        row_shell: 1,
        col_shell: 0,
        row_start: 1,
        col_start: 0,
        nrows: 1,
        ncols: 1,
    };
    let (block, mut values) = zeroed_test_multipole_block(span);
    let mut blocks = vec![block];
    blocks[0].add_dipole_value(&mut values, 0, 0, 0, 2.0);

    finalize_multipole_blocks(3, &mut blocks);

    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0].span, span);
    assert_eq!(blocks[0].reverse_block, None);
    assert!((blocks[0].dipole_value(&values, 0, 0, 0) - 2.0).abs() < 1.0e-12);
}

#[test]
fn test_multipole_fock_index_reflects_missing_reverse_without_stored_zero_block() {
    let span = AoShellBlockSpan {
        row_shell: 2,
        col_shell: 0,
        row_start: 4,
        col_start: 0,
        nrows: 2,
        ncols: 1,
    };
    let (block, mut values) = zeroed_test_multipole_block(span);
    let mut blocks = vec![block];
    blocks[0].add_dipole_value(&mut values, 1, 1, 0, -3.0);

    finalize_multipole_blocks(3, &mut blocks);
    let actual_index = build_multipole_shell_index(3, &blocks);
    let fock_index = build_multipole_fock_index(3, &blocks);

    assert_eq!(blocks.len(), 1);
    assert_eq!(actual_index.column(0), &[0]);
    assert_eq!(actual_index.column(1), &[] as &[usize]);
    assert_eq!(actual_index.column(2), &[] as &[usize]);
    assert_eq!(
        fock_index.column(0),
        &[MultipoleFockRef {
            block_idx: 0,
            transposed: false,
        }]
    );
    assert_eq!(fock_index.column(1), &[] as &[MultipoleFockRef]);
    assert_eq!(
        fock_index.column(2),
        &[MultipoleFockRef {
            block_idx: 0,
            transposed: true,
        }]
    );
}

#[test]
fn test_multipole_fock_index_uses_real_reverse_partner_without_reflected_duplicate() {
    let forward_span = AoShellBlockSpan {
        row_shell: 1,
        col_shell: 0,
        row_start: 2,
        col_start: 0,
        nrows: 1,
        ncols: 1,
    };
    let reverse_span = AoShellBlockSpan {
        row_shell: 0,
        col_shell: 1,
        row_start: 0,
        col_start: 2,
        nrows: 1,
        ncols: 1,
    };
    let mut values = Vec::new();
    let mut blocks = vec![
        SparseMultipoleBlock::zeroed(forward_span, &mut values),
        SparseMultipoleBlock::zeroed(reverse_span, &mut values),
    ];

    finalize_multipole_blocks(2, &mut blocks);
    let fock_index = build_multipole_fock_index(2, &blocks);

    assert_eq!(fock_index.column(0).len(), 1);
    assert!(!fock_index.column(0)[0].transposed);
    assert_eq!(fock_index.column(1).len(), 1);
    assert!(!fock_index.column(1)[0].transposed);
}

#[test]
fn test_sparse_kernel_cache_tracks_reflected_fock_entry_metadata() {
    let span = AoShellBlockSpan {
        row_shell: 2,
        col_shell: 0,
        row_start: 4,
        col_start: 0,
        nrows: 2,
        ncols: 1,
    };
    let (block, mut values) = zeroed_test_multipole_block(span);
    let mut blocks = vec![block];
    blocks[0].add_dipole_value(&mut values, 1, 1, 0, -3.0);

    finalize_multipole_blocks(3, &mut blocks);
    let overlap_shells = ShellColumnIndex::from_columns(vec![vec![], vec![], vec![]]);
    let multipole_shells = build_multipole_shell_index(3, &blocks);
    let multipole_fock_shells = build_multipole_fock_index(3, &blocks);
    let integrals = HamiltonianIntegrals {
        overlap: Array2::zeros((6, 6)),
        overlap_shells,
        multipole_blocks: blocks,
        multipole_values: values,
        multipole_shells,
        multipole_fock_shells,
    };

    let _cache = SparseIntegralKernelCache::from_integrals(&integrals);
    let shell2_refs = integrals.multipole_fock_refs(2);
    assert_eq!(shell2_refs.len(), 1);
    let reflected = integrals
        .multipole_fock_descriptor(shell2_refs[0])
        .expect("reflected descriptor");
    assert!(reflected.transposed);
    assert_eq!(reflected.reverse_idx, None);
    assert_eq!(reflected.col_start, span.row_start);
    assert_eq!(reflected.col_len, span.nrows);
    assert_eq!(reflected.row_start, span.col_start);
    assert_eq!(reflected.row_len, span.ncols);
}

#[test]
fn test_mulliken_projection_cache_filters_invalid_targets() {
    let cache = MullikenProjectionCache::from_layout(&[0, 2], &[0, 2], 2, 2, 1, 4);

    assert_eq!(cache.shell_of_ao(0), Some(0));
    assert_eq!(cache.charge_shell_of_ao(0), Some(0));
    assert_eq!(cache.dipole_atom_of_ao(0), Some(0));
    assert_eq!(cache.quadrupole_atom_of_ao(0), Some(0));

    assert_eq!(cache.shell_of_ao(1), Some(2));
    assert_eq!(cache.charge_shell_of_ao(1), None);
    assert_eq!(cache.dipole_atom_of_ao(1), None);
    assert_eq!(cache.quadrupole_atom_of_ao(1), None);

    assert_eq!(cache.shell_of_ao(3), None);
    assert_eq!(cache.charge_shell_of_ao(3), None);
    assert_eq!(cache.dipole_atom_of_ao(3), None);
    assert_eq!(cache.quadrupole_atom_of_ao(3), None);
}

fn fe3o4_fieldgen_test_structure() -> Structure {
    let a = 15.8;
    let lattice = Lattice::new(Matrix3::new(a, 0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, a));
    let mut structure = Structure::new(
        vec![
            Element::Iron,
            Element::Iron,
            Element::Iron,
            Element::Oxygen,
            Element::Oxygen,
            Element::Oxygen,
            Element::Oxygen,
        ],
        vec![
            Point3::new(0.000 * a, 0.000 * a, 0.000 * a),
            Point3::new(0.500 * a, 0.500 * a, 0.500 * a),
            Point3::new(0.250 * a, 0.250 * a, 0.250 * a),
            Point3::new(0.125 * a, 0.125 * a, 0.375 * a),
            Point3::new(0.375 * a, 0.875 * a, 0.125 * a),
            Point3::new(0.875 * a, 0.375 * a, 0.875 * a),
            Point3::new(0.625 * a, 0.625 * a, 0.625 * a),
        ],
    )
    .unwrap()
    .with_lattice(lattice, PeriodicBoundary::Bulk);
    structure.num_unpaired = 4;
    structure
}

fn fe3o4_shell_selfenergy_for_state(
    h0: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    state: &crate::xtb::gxtb::environment::AtomicEnvironment,
) -> Vec<Real> {
    let cn = state.coordination_numbers().internal();
    let mut shell_selfenergy = vec![0.0; basis.nsh];
    for iat in 0..structure.natoms {
        let type_idx = basis.atom_types[iat];
        let shell_start = basis.ish_at[iat];
        let shell_count = basis.nsh_at[iat];
        for local_shell in 0..shell_count {
            let shell = shell_start + local_shell;
            shell_selfenergy[shell] =
                h0.selfenergy[[local_shell, type_idx]] - h0.kcn[[local_shell, type_idx]] * cn[iat];
        }
    }
    shell_selfenergy
}

fn matrix_stats_for_diag(label: &str, matrix: ArrayView2<'_, Real>) {
    let (n, m) = matrix.dim();
    let mut frob: Real = 0.0;
    let mut max_abs: Real = 0.0;
    let mut trace: Real = 0.0;
    let mut sym: Real = 0.0;
    for i in 0..n {
        for j in 0..m {
            let v = matrix[[i, j]];
            frob += v * v;
            max_abs = max_abs.max(v.abs());
            if i == j {
                trace += v;
            }
            if i < m && j < n {
                sym = sym.max((v - matrix[[j, i]]).abs());
            }
        }
    }
    println!(
        "{label}: trace={:.16e} frob={:.16e} max={:.16e} sym={:.16e}",
        trace,
        frob.sqrt(),
        max_abs,
        sym
    );
    println!(
        "{label}[18,19]={:.16e} [18,20]={:.16e} [18,21]={:.16e}",
        matrix[[18, 19]],
        matrix[[18, 20]],
        matrix[[18, 21]]
    );
}

#[test]
#[cfg(feature = "diagnostic-tests")]
// Opt-in: diagnostic Fe3O4/PBC H0 field generator comparison
fn diagnose_fe3o4_h0_binary_field_generator_variants() {
    let structure = fe3o4_fieldgen_test_structure();
    let model = gxtb::Model::from_gxtb_tables(&structure).unwrap();
    let translations = crate::xtb::gxtb::gxtb_lattice_translations(&structure, 30.0).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_explicit_translations(&structure, 0.0, translations.view())
        .unwrap();
    let h0 = CoreHamiltonian::new_gxtb(&structure, &prepared.h0_basis).unwrap();
    let shell_selfenergy =
        fe3o4_shell_selfenergy_for_state(&h0, &prepared.h0_basis, &structure, &prepared.state);
    let integrals = build_integral_bundle_for_structure(&prepared.h0_basis, &structure).unwrap();
    let full = h0
        .assemble_hamiltonian_with_shell_selfenergy_and_translations(
            None,
            integrals,
            &structure,
            &prepared.h0_basis,
            Some(&shell_selfenergy),
            translations.view(),
        )
        .unwrap()
        .hamiltonian;
    let fused = h0
        .build_h0_dense_reference(&structure, &prepared.h0_basis, Some(&shell_selfenergy))
        .unwrap()
        .hamiltonian;

    matrix_stats_for_diag("prepared", prepared.one_electron.h_eht.view());
    matrix_stats_for_diag("full", full.view());
    matrix_stats_for_diag("fused", fused.view());
    let delta = &fused - &full;
    matrix_stats_for_diag("fused_minus_full", delta.view());

    if let Ok(dir) = std::env::var("TB_GXTB_FIELDGEN_DUMP_DIR") {
        use std::io::Write;
        let out = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&out).unwrap();
        fn write_matrix(path: &std::path::Path, matrix: ArrayView2<'_, Real>) {
            let mut f = std::fs::File::create(path).unwrap();
            let (n, m) = matrix.dim();
            writeln!(f, "{n} {m}").unwrap();
            for i in 0..n {
                for j in 0..m {
                    if j > 0 {
                        write!(f, " ").unwrap();
                    }
                    write!(f, "{:.17e}", matrix[[i, j]]).unwrap();
                }
                writeln!(f).unwrap();
            }
        }
        write_matrix(
            &out.join("prepared_h_eht.txt"),
            prepared.one_electron.h_eht.view(),
        );
        write_matrix(&out.join("full_h_eht.txt"), full.view());
        write_matrix(&out.join("fused_h_eht.txt"), fused.view());
        write_matrix(&out.join("fused_minus_full.txt"), delta.view());
        let nao = prepared.h0_basis.nao();
        let dipole = prepared.integrals.materialize_dipole_dense(nao);
        for (component, matrix) in dipole.iter().enumerate() {
            let name = match component {
                0 => "dipole_x.txt",
                1 => "dipole_y.txt",
                _ => "dipole_z.txt",
            };
            write_matrix(&out.join(name), matrix.view());
        }
        let mut meta = std::fs::File::create(out.join("state_meta.txt")).unwrap();
        writeln!(meta, "natoms {}", structure.natoms).unwrap();
        writeln!(meta, "nao {}", nao).unwrap();
        writeln!(meta, "nsh {}", prepared.h0_basis.nsh).unwrap();
        writeln!(meta, "translations {}", translations.nrows()).unwrap();
        write!(meta, "elements").unwrap();
        for element in &structure.elements {
            write!(meta, " {}", element.atomic_number()).unwrap();
        }
        writeln!(meta).unwrap();
        write!(meta, "eeqbc_charges").unwrap();
        for value in prepared.state.eeqbc_charges() {
            write!(meta, " {:.17e}", value).unwrap();
        }
        writeln!(meta).unwrap();
        write!(meta, "qvszp_charges").unwrap();
        for value in prepared.state.qvszp_charges() {
            write!(meta, " {:.17e}", value).unwrap();
        }
        writeln!(meta).unwrap();
        write!(meta, "internal_cn").unwrap();
        for value in prepared.state.coordination_numbers().internal() {
            write!(meta, " {:.17e}", value).unwrap();
        }
        writeln!(meta).unwrap();
        write!(meta, "qvszp_cn").unwrap();
        for value in prepared.state.coordination_numbers().qvszp() {
            write!(meta, " {:.17e}", value).unwrap();
        }
        writeln!(meta).unwrap();
        writeln!(meta, "ao_atom_shell_l").unwrap();
        for atom in 0..structure.natoms {
            let ish0 = prepared.h0_basis.ish_at[atom];
            let nsh = prepared.h0_basis.nsh_at[atom];
            for local_shell in 0..nsh {
                let sh = ish0 + local_shell;
                let iao = prepared.h0_basis.iao_sh[sh];
                let nao_sh = prepared.h0_basis.nao_sh[sh];
                let cgto_idx = prepared.h0_basis.sh2type[sh];
                for local_ao in 0..nao_sh {
                    writeln!(meta, "{} {} {} {}", iao + local_ao, atom, sh, cgto_idx).unwrap();
                }
            }
        }
    }
}

fn residual_stats(
    lhs: ArrayView2<'_, Real>,
    rhs: ArrayView2<'_, Real>,
) -> (Real, Real, (usize, usize)) {
    let (n, m) = lhs.dim();
    assert_eq!((n, m), rhs.dim());
    let mut frob: Real = 0.0;
    let mut max_abs: Real = 0.0;
    let mut imax = (0usize, 0usize);
    for i in 0..n {
        for j in 0..m {
            let delta = lhs[[i, j]] - rhs[[i, j]];
            frob += delta * delta;
            if delta.abs() > max_abs {
                max_abs = delta.abs();
                imax = (i, j);
            }
        }
    }
    (frob.sqrt(), max_abs, imax)
}

fn read_fortran_f64_square_matrix(path: &std::path::Path, n: usize) -> Array2<Real> {
    use std::io::Read;
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .unwrap_or_else(|err| panic!("failed to open {}: {err}", path.display()))
        .read_to_end(&mut bytes)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()));
    assert_eq!(bytes.len(), n * n * 8, "unexpected binary matrix size");
    let mut matrix = Array2::zeros((n, n));
    for col in 0..n {
        for row in 0..n {
            let idx = 8 * (row + n * col);
            let value = Real::from_le_bytes(bytes[idx..idx + 8].try_into().unwrap());
            matrix[[row, col]] = value;
        }
    }
    matrix
}

#[test]
#[cfg(feature = "binary-audit-tests")]
// Opt-in: requires TB_GXTB_BINARY_H0_MATRIX pointing at the recovered 43x43 binary H0 dump
fn fe3o4_binary_anisotropy_field_reduces_h0_matrix_residual() {
    let binary_path = std::env::var("TB_GXTB_BINARY_H0_MATRIX")
        .expect("set TB_GXTB_BINARY_H0_MATRIX to the recovered binary H0 matrix dump");
    let structure = fe3o4_fieldgen_test_structure();
    let model = gxtb::Model::from_gxtb_tables(&structure).unwrap();
    let translations = crate::xtb::gxtb::gxtb_lattice_translations(&structure, 30.0).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_explicit_translations(&structure, 0.0, translations.view())
        .unwrap();
    let h0 = CoreHamiltonian::new_gxtb(&structure, &prepared.h0_basis).unwrap();
    let shell_selfenergy =
        fe3o4_shell_selfenergy_for_state(&h0, &prepared.h0_basis, &structure, &prepared.state);
    let mut fused = h0
        .build_h0_dense_reference(&structure, &prepared.h0_basis, Some(&shell_selfenergy))
        .unwrap()
        .hamiltonian;
    let binary = read_fortran_f64_square_matrix(std::path::Path::new(&binary_path), fused.nrows());

    let (before_frob, before_max, before_imax) = residual_stats(fused.view(), binary.view());
    let dipole = prepared.integrals.materialize_dipole_dense(fused.nrows());
    let field = gxtb_h0_anisotropy_field(&structure).unwrap();
    apply_gxtb_h0_anisotropy_field(&mut fused, &prepared.h0_basis, field.view(), &dipole).unwrap();
    let (after_frob, after_max, after_imax) = residual_stats(fused.view(), binary.view());

    println!(
            "Fe3O4 binary H0 anisotropy residual: before_frob={before_frob:.16e} before_max={before_max:.16e} before_imax={before_imax:?} after_frob={after_frob:.16e} after_max={after_max:.16e} after_imax={after_imax:?}"
        );

    assert!(before_max > 3.0e-3, "baseline residual unexpectedly small");
    assert!(
            before_frob / after_frob > 7.0,
            "recovered anisotropy field did not reduce Frobenius residual enough: before={before_frob:e} after={after_frob:e}"
        );
    assert!(
            before_max / after_max > 9.0,
            "recovered anisotropy field did not reduce max residual enough: before={before_max:e} after={after_max:e}"
        );
    assert!(
            after_frob < 2.30e-3,
            "corrected Frobenius residual too large for recovered get_anisotropy semantics: {after_frob:e}"
        );
    assert!(
        after_max < 3.60e-4,
        "corrected max residual too large for recovered get_anisotropy semantics: {after_max:e}"
    );
}

#[test]
fn fe3o4_gxtb_h0_pair_blocks_reassemble_fused_h0() {
    let structure = fe3o4_fieldgen_test_structure();
    let model = gxtb::Model::from_gxtb_tables(&structure).unwrap();
    let translations = crate::xtb::gxtb::gxtb_lattice_translations(&structure, 30.0).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_explicit_translations(&structure, 0.0, translations.view())
        .unwrap();
    let h0 = CoreHamiltonian::new_gxtb(&structure, &prepared.h0_basis).unwrap();
    let shell_selfenergy =
        fe3o4_shell_selfenergy_for_state(&h0, &prepared.h0_basis, &structure, &prepared.state);
    let fused = h0
        .build_h0_dense_reference(&structure, &prepared.h0_basis, Some(&shell_selfenergy))
        .unwrap()
        .hamiltonian;
    let contributions =
        gxtb_h0_pair_block_contributions(&h0, &structure, &prepared.h0_basis, &shell_selfenergy)
            .unwrap();

    let mut reconstructed = Array2::<Real>::zeros(fused.dim());
    for contribution in &contributions {
        for row_local in 0..contribution.nrows {
            for col_local in 0..contribution.ncols {
                let row = contribution.row_start + row_local;
                let col = contribution.col_start + col_local;
                let value = contribution.value(row_local, col_local);
                reconstructed[[row, col]] += value;
                if contribution.mirrors_to_transpose() {
                    reconstructed[[col, row]] += value;
                }
            }
        }
    }
    for idx in 0..fused.nrows() {
        reconstructed[[idx, idx]] = fused[[idx, idx]];
    }

    let (frob, max_abs, imax) = residual_stats(reconstructed.view(), fused.view());
    assert!(
            frob < 1.0e-13 && max_abs < 1.0e-14,
            "pair/block contributions do not reassemble fused H0: frob={frob:e} max={max_abs:e} imax={imax:?}"
        );
    assert!(
        contributions.len() > 1000,
        "Fe3O4/PBC pair/block diagnostic should expose explicit image shell blocks"
    );
}

#[test]
#[cfg(feature = "binary-audit-tests")]
// Opt-in: requires TB_GXTB_BINARY_H0_MATRIX pointing at the recovered 43x43 binary H0 dump
fn fe3o4_h0_pair_block_accumulation_rejects_central_only_shortcut() {
    let binary_path = std::env::var("TB_GXTB_BINARY_H0_MATRIX")
        .expect("set TB_GXTB_BINARY_H0_MATRIX to the recovered binary H0 matrix dump");
    let structure = fe3o4_fieldgen_test_structure();
    let model = gxtb::Model::from_gxtb_tables(&structure).unwrap();
    let translations = crate::xtb::gxtb::gxtb_lattice_translations(&structure, 30.0).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_explicit_translations(&structure, 0.0, translations.view())
        .unwrap();
    let h0 = CoreHamiltonian::new_gxtb(&structure, &prepared.h0_basis).unwrap();
    let shell_selfenergy =
        fe3o4_shell_selfenergy_for_state(&h0, &prepared.h0_basis, &structure, &prepared.state);
    let mut fused = h0
        .build_h0_dense_reference(&structure, &prepared.h0_basis, Some(&shell_selfenergy))
        .unwrap()
        .hamiltonian;
    let binary = read_fortran_f64_square_matrix(std::path::Path::new(&binary_path), fused.nrows());
    let dipole = prepared.integrals.materialize_dipole_dense(fused.nrows());
    let field = gxtb_h0_anisotropy_field(&structure).unwrap();
    apply_gxtb_h0_anisotropy_field(&mut fused, &prepared.h0_basis, field.view(), &dipole).unwrap();
    let (fused_frob, fused_max, _) = residual_stats(fused.view(), binary.view());

    let contributions =
        gxtb_h0_pair_block_contributions(&h0, &structure, &prepared.h0_basis, &shell_selfenergy)
            .unwrap();
    let mut central_only = Array2::<Real>::zeros(fused.dim());
    for contribution in &contributions {
        if contribution.translation_index != 0 {
            continue;
        }
        for row_local in 0..contribution.nrows {
            for col_local in 0..contribution.ncols {
                let row = contribution.row_start + row_local;
                let col = contribution.col_start + col_local;
                let value = contribution.value(row_local, col_local);
                central_only[[row, col]] += value;
                if contribution.mirrors_to_transpose() {
                    central_only[[col, row]] += value;
                }
            }
        }
    }
    for idx in 0..fused.nrows() {
        central_only[[idx, idx]] = fused[[idx, idx]] - (fused[[idx, idx]] - binary[[idx, idx]]);
    }
    central_only =
        central_only + &field_operator_from_dense_dipole(&prepared.h0_basis, field.view(), &dipole);
    let (central_frob, central_max, central_imax) =
        residual_stats(central_only.view(), binary.view());

    println!(
            "Fe3O4 H0 pair/block central-only rejection: fused_frob={fused_frob:.16e} fused_max={fused_max:.16e} central_frob={central_frob:.16e} central_max={central_max:.16e} central_imax={central_imax:?}"
        );
    assert!(
            central_frob > 50.0 * fused_frob,
            "central-only image shortcut was not strongly rejected: central={central_frob:e} fused={fused_frob:e}"
        );
    assert!(
            central_max > 100.0 * fused_max,
            "central-only image shortcut max residual was not strongly rejected: central={central_max:e} fused={fused_max:e}"
        );
}

fn field_operator_from_dense_dipole(
    basis: &BasisSet,
    field: ndarray::ArrayView2<'_, Real>,
    dipole: &[Array2<Real>; 3],
) -> Array2<Real> {
    let mut matrix = Array2::<Real>::zeros(dipole[0].dim());
    apply_gxtb_h0_anisotropy_field(&mut matrix, basis, field, dipole).unwrap();
    matrix
}

fn trace_of_product(lhs: ArrayView2<'_, Real>, rhs: ArrayView2<'_, Real>) -> Real {
    let (n, m) = lhs.dim();
    assert_eq!((n, m), rhs.dim());
    let mut trace = 0.0;
    for i in 0..n {
        for j in 0..m {
            trace += lhs[[i, j]] * rhs[[j, i]];
        }
    }
    trace
}

fn s_orthonormality_residual(
    coeff: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
) -> (Real, Real) {
    let n = coeff.ncols();
    let sc = overlap.dot(&coeff);
    let gram = coeff.t().dot(&sc);
    let mut frob: Real = 0.0;
    let mut max_abs: Real = 0.0;
    for i in 0..n {
        for j in 0..n {
            let target = if i == j { 1.0 } else { 0.0 };
            let delta = gram[[i, j]] - target;
            frob += delta * delta;
            max_abs = max_abs.max(delta.abs());
        }
    }
    (frob.sqrt(), max_abs)
}

fn generalized_roothaan_residual(
    fock: ArrayView2<'_, Real>,
    overlap: ArrayView2<'_, Real>,
    coeff: ArrayView2<'_, Real>,
    eigenvalues: &Array1<Real>,
) -> (Real, Real, (usize, usize)) {
    let fc = fock.dot(&coeff);
    let sc = overlap.dot(&coeff);
    let mut frob: Real = 0.0;
    let mut max_abs: Real = 0.0;
    let mut imax = (0usize, 0usize);
    for i in 0..fc.nrows() {
        for j in 0..fc.ncols() {
            let delta = fc[[i, j]] - sc[[i, j]] * eigenvalues[j];
            frob += delta * delta;
            if delta.abs() > max_abs {
                max_abs = delta.abs();
                imax = (i, j);
            }
        }
    }
    (frob.sqrt(), max_abs, imax)
}

fn density_from_coeff_and_occ(coeff: ArrayView2<'_, Real>, occ: &[Real]) -> Array2<Real> {
    let (nrows, ncols) = coeff.dim();
    assert_eq!(ncols, occ.len());
    let mut scratch = Array2::<Real>::zeros((nrows, ncols));
    for col in 0..ncols {
        for row in 0..nrows {
            scratch[[row, col]] = coeff[[row, col]] * occ[col];
        }
    }
    scratch.dot(&coeff.t())
}

fn aufbau_spin_occupation(norb: usize, electrons: Real) -> Vec<Real> {
    let mut occ = vec![0.0; norb];
    let mut remaining = electrons;
    for value in &mut occ {
        if remaining <= 0.0 {
            break;
        }
        let fill = remaining.min(1.0);
        *value = fill;
        remaining -= fill;
    }
    occ
}

fn add_vec(lhs: &[Real], rhs: &[Real]) -> Vec<Real> {
    assert_eq!(lhs.len(), rhs.len());
    lhs.iter().zip(rhs.iter()).map(|(a, b)| a + b).collect()
}

fn mul_vec(lhs: &[Real], rhs: &[Real]) -> Vec<Real> {
    assert_eq!(lhs.len(), rhs.len());
    lhs.iter().zip(rhs.iter()).map(|(a, b)| a * b).collect()
}

fn max_abs_slice_delta(lhs: &[Real], rhs: &[Real]) -> Real {
    assert_eq!(lhs.len(), rhs.len());
    lhs.iter()
        .zip(rhs.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, Real::max)
}

fn fe3o4_binary_mode_h0_overlap() -> (Structure, BasisSet, Array2<Real>, Array2<Real>) {
    let structure = fe3o4_fieldgen_test_structure();
    let model = gxtb::Model::from_gxtb_tables(&structure).unwrap();
    let translations = crate::xtb::gxtb::gxtb_lattice_translations(&structure, 30.0).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_explicit_translations(&structure, 0.0, translations.view())
        .unwrap();
    let h0 = CoreHamiltonian::new_gxtb(&structure, &prepared.h0_basis).unwrap();
    let shell_selfenergy =
        fe3o4_shell_selfenergy_for_state(&h0, &prepared.h0_basis, &structure, &prepared.state);
    let mut hamiltonian = h0
        .build_h0_dense_reference(&structure, &prepared.h0_basis, Some(&shell_selfenergy))
        .unwrap()
        .hamiltonian;
    let dipole = prepared
        .integrals
        .materialize_dipole_dense(hamiltonian.nrows());
    let field = gxtb_h0_anisotropy_field(&structure).unwrap();
    apply_gxtb_h0_anisotropy_field(&mut hamiltonian, &prepared.h0_basis, field.view(), &dipole)
        .unwrap();
    (
        structure,
        prepared.h0_basis,
        hamiltonian,
        prepared.integrals.overlap,
    )
}

#[test]
fn fe3o4_pbc_h0_roothaan_hall_sygvd_invariants_hold() {
    let (structure, basis, hamiltonian, overlap) = fe3o4_binary_mode_h0_overlap();
    let n = hamiltonian.nrows();
    assert_eq!(n, 43);
    assert_eq!(overlap.dim(), (n, n));

    let mut solver = crate::scf::solver::GeneralizedEigenSolver::with_algorithm(
        n,
        crate::scf::solver::ScfEigensolver::Sygvd,
    )
    .unwrap();
    let (eigenvalues, coeff) = solver.solve(&hamiltonian, &overlap).unwrap();

    let (orth_frob, orth_max) = s_orthonormality_residual(coeff.view(), overlap.view());
    let (rh_frob, rh_max, rh_imax) = generalized_roothaan_residual(
        hamiltonian.view(),
        overlap.view(),
        coeff.view(),
        &eigenvalues,
    );

    let target_electrons = crate::scf::guess::reference_electron_count(
        &CoreHamiltonian::new_gxtb(&structure, &basis).unwrap(),
        &basis,
        &structure,
    );
    let [nalpha, nbeta] = crate::electronic::ElectronicState::alpha_beta_electrons(
        target_electrons as Real,
        structure.num_unpaired as Real,
    );
    let occ_alpha = aufbau_spin_occupation(n, nalpha);
    let occ_beta = aufbau_spin_occupation(n, nbeta);
    let occ_total = add_vec(&occ_alpha, &occ_beta);
    let density = density_from_coeff_and_occ(coeff.view(), &occ_total);
    let electron_count = trace_of_product(density.view(), overlap.view());

    let weighted_occ = mul_vec(&occ_total, eigenvalues.as_slice().unwrap());
    let xmat = density_from_coeff_and_occ(coeff.view(), &weighted_occ);
    let band_energy_from_density = trace_of_product(density.view(), hamiltonian.view());
    let band_energy_from_orbitals: Real = weighted_occ.iter().sum();
    let weighted_trace = trace_of_product(xmat.view(), overlap.view());

    println!(
            "Fe3O4/PBC Roothaan-Hall Sygvd: n={n} target_electrons={target_electrons} nalpha={nalpha:.8} nbeta={nbeta:.8} eig_min={:.16e} eig_max={:.16e} orth_frob={orth_frob:.16e} orth_max={orth_max:.16e} rh_frob={rh_frob:.16e} rh_max={rh_max:.16e} rh_imax={rh_imax:?} electron_count={electron_count:.16e} band_density={band_energy_from_density:.16e} band_orbitals={band_energy_from_orbitals:.16e} weighted_trace={weighted_trace:.16e}",
            eigenvalues[0],
            eigenvalues[n - 1],
        );

    assert!(
        orth_frob < 1.0e-12 && orth_max < 1.0e-13,
        "C^T S C != I: frob={orth_frob:e} max={orth_max:e}"
    );
    assert!(
        rh_frob < 1.0e-12 && rh_max < 1.0e-13,
        "F C != S C eps: frob={rh_frob:e} max={rh_max:e} imax={rh_imax:?}"
    );
    assert!(
            (electron_count - target_electrons as Real).abs() < 1.0e-10,
            "density trace(P S) does not conserve valence electrons: got={electron_count:e} expected={target_electrons}"
        );
    assert!(
            (band_energy_from_density - band_energy_from_orbitals).abs() < 1.0e-11,
            "Tr(P H) and sum_i occ_i eps_i disagree: density={band_energy_from_density:e} orbital={band_energy_from_orbitals:e}"
        );
    assert!(
            (weighted_trace - band_energy_from_orbitals).abs() < 1.0e-11,
            "Tr(X S) and sum_i occ_i eps_i disagree: xmat={weighted_trace:e} orbital={band_energy_from_orbitals:e}"
        );
}

#[test]
fn fe3o4_pbc_roothaan_hall_prepared_in_place_matches_direct_sygvd() {
    let (_structure, _basis, hamiltonian, overlap) = fe3o4_binary_mode_h0_overlap();
    let n = hamiltonian.nrows();

    let mut direct_solver = crate::scf::solver::GeneralizedEigenSolver::with_algorithm(
        n,
        crate::scf::solver::ScfEigensolver::Sygvd,
    )
    .unwrap();
    let (direct_eigenvalues, direct_coeff) = direct_solver.solve(&hamiltonian, &overlap).unwrap();

    let mut prepared_solver = crate::scf::solver::GeneralizedEigenSolver::with_algorithm(
        n,
        crate::scf::solver::ScfEigensolver::Sygvd,
    )
    .unwrap();
    prepared_solver.prepare_overlap(&overlap).unwrap();
    let mut work = hamiltonian.clone();
    let mut prepared_eigenvalues = Array1::<Real>::zeros(n);
    prepared_solver
        .solve_values_into_prepared_in_place(&mut work, &overlap, &mut prepared_eigenvalues)
        .unwrap();

    let eigen_delta = max_abs_slice_delta(
        direct_eigenvalues.as_slice().unwrap(),
        prepared_eigenvalues.as_slice().unwrap(),
    );
    let (prepared_orth_frob, prepared_orth_max) =
        s_orthonormality_residual(work.view(), overlap.view());
    let (prepared_rh_frob, prepared_rh_max, prepared_rh_imax) = generalized_roothaan_residual(
        hamiltonian.view(),
        overlap.view(),
        work.view(),
        &prepared_eigenvalues,
    );

    let occ = {
        let mut occ = vec![0.0; n];
        for value in occ.iter_mut().take(10) {
            *value = 2.0;
        }
        occ
    };
    let density_direct = density_from_coeff_and_occ(direct_coeff.view(), &occ);
    let density_prepared = density_from_coeff_and_occ(work.view(), &occ);
    let (density_frob, density_max, density_imax) =
        residual_stats(density_prepared.view(), density_direct.view());

    println!(
            "Fe3O4/PBC prepared Sygvd parity: eigen_delta={eigen_delta:.16e} prepared_orth_frob={prepared_orth_frob:.16e} prepared_orth_max={prepared_orth_max:.16e} prepared_rh_frob={prepared_rh_frob:.16e} prepared_rh_max={prepared_rh_max:.16e} prepared_rh_imax={prepared_rh_imax:?} density_frob={density_frob:.16e} density_max={density_max:.16e} density_imax={density_imax:?}"
        );

    assert!(
        eigen_delta < 1.0e-13,
        "prepared in-place Sygvd eigenvalues differ from direct solve: {eigen_delta:e}"
    );
    assert!(
            prepared_orth_frob < 1.0e-12 && prepared_orth_max < 1.0e-13,
            "prepared in-place coefficient matrix is not S-orthonormal: frob={prepared_orth_frob:e} max={prepared_orth_max:e}"
        );
    assert!(
            prepared_rh_frob < 1.0e-12 && prepared_rh_max < 1.0e-13,
            "prepared in-place coefficient matrix does not satisfy Roothaan-Hall: frob={prepared_rh_frob:e} max={prepared_rh_max:e} imax={prepared_rh_imax:?}"
        );
    assert!(
            density_frob < 1.0e-12 && density_max < 1.0e-13,
            "density from prepared in-place vectors differs from direct vectors: frob={density_frob:e} max={density_max:e} imax={density_imax:?}"
        );
}

#[test]
fn roothaan_hall_unrestricted_binary_hmat_scaling_is_eigenvalue_only() {
    let (_structure, _basis, hamiltonian, overlap) = fe3o4_binary_mode_h0_overlap();
    let n = hamiltonian.nrows();

    let mut solver = crate::scf::solver::GeneralizedEigenSolver::with_algorithm(
        n,
        crate::scf::solver::ScfEigensolver::Sygvd,
    )
    .unwrap();
    let (eigenvalues, coeff) = solver.solve(&hamiltonian, &overlap).unwrap();

    let doubled_hamiltonian = hamiltonian.mapv(|value| 2.0 * value);
    let mut doubled_solver = crate::scf::solver::GeneralizedEigenSolver::with_algorithm(
        n,
        crate::scf::solver::ScfEigensolver::Sygvd,
    )
    .unwrap();
    let (doubled_eigenvalues, doubled_coeff) = doubled_solver
        .solve(&doubled_hamiltonian, &overlap)
        .unwrap();

    let scaled_reference: Vec<Real> = eigenvalues.iter().map(|value| 2.0 * value).collect();
    let eigen_delta =
        max_abs_slice_delta(doubled_eigenvalues.as_slice().unwrap(), &scaled_reference);

    let occ = {
        let mut occ = vec![0.0; n];
        for value in occ.iter_mut().take(10) {
            *value = 1.0;
        }
        occ
    };
    let density = density_from_coeff_and_occ(coeff.view(), &occ);
    let doubled_density = density_from_coeff_and_occ(doubled_coeff.view(), &occ);
    let (density_frob, density_max, density_imax) =
        residual_stats(doubled_density.view(), density.view());

    let (doubled_rh_frob, doubled_rh_max, doubled_rh_imax) = generalized_roothaan_residual(
        doubled_hamiltonian.view(),
        overlap.view(),
        doubled_coeff.view(),
        &doubled_eigenvalues,
    );

    println!(
            "Unrestricted Hmat scaling parity: eigen_delta={eigen_delta:.16e} density_frob={density_frob:.16e} density_max={density_max:.16e} density_imax={density_imax:?} doubled_rh_frob={doubled_rh_frob:.16e} doubled_rh_max={doubled_rh_max:.16e} doubled_rh_imax={doubled_rh_imax:?}"
        );

    assert!(
        eigen_delta < 1.0e-12,
        "doubling H must double generalized eigenvalues: delta={eigen_delta:e}"
    );
    assert!(
            doubled_rh_frob < 1.0e-12 && doubled_rh_max < 1.0e-13,
            "doubled Hamiltonian does not satisfy Roothaan-Hall: frob={doubled_rh_frob:e} max={doubled_rh_max:e} imax={doubled_rh_imax:?}"
        );
    assert!(
            density_frob < 1.0e-12 && density_max < 1.0e-13,
            "doubling H changed eigenvector density/projector: frob={density_frob:e} max={density_max:e} imax={density_imax:?}"
        );
}

#[derive(Debug, Clone)]
struct Fe3o4FixedDensityFockFixture {
    structure: Structure,
    basis: BasisSet,
    integrals: HamiltonianIntegrals,
    density_total: Array2<Real>,
    density_alpha: Array2<Real>,
    density_beta: Array2<Real>,
    coordination_numbers: Vec<Real>,
    translations: Array2<Real>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChargeFockComponent {
    Tb1Onsite,
    Tb1Offsite,
    Tb2,
    Tb3,
    Tb4,
    AesBinaryActive,
    AesPaperAll,
}

impl ChargeFockComponent {
    fn label(self) -> &'static str {
        match self {
            Self::Tb1Onsite => "E(1) onsite",
            Self::Tb1Offsite => "E(1) offsite",
            Self::Tb2 => "E(2)",
            Self::Tb3 => "E(3)",
            Self::Tb4 => "E(4)",
            Self::AesBinaryActive => "AES binary-active lower multipoles",
            Self::AesPaperAll => "AES all paper multipoles",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DenseExchangeComponent {
    Mfx,
    Ofx,
    MfxPlusOfx,
}

impl DenseExchangeComponent {
    fn label(self) -> &'static str {
        match self {
            Self::Mfx => "MFX",
            Self::Ofx => "OFX",
            Self::MfxPlusOfx => "MFX+OFX",
        }
    }
}

fn fe3o4_fixed_density_fock_fixture() -> Fe3o4FixedDensityFockFixture {
    let structure = fe3o4_fieldgen_test_structure();
    let model = gxtb::Model::from_gxtb_tables(&structure).unwrap();
    let translations = crate::xtb::gxtb::gxtb_lattice_translations(&structure, 30.0).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_explicit_translations(&structure, 0.0, translations.view())
        .unwrap();
    let coordination_numbers = prepared.state.coordination_numbers().internal().to_vec();

    let h0 = CoreHamiltonian::new_gxtb(&structure, &prepared.h0_basis).unwrap();
    let shell_selfenergy =
        fe3o4_shell_selfenergy_for_state(&h0, &prepared.h0_basis, &structure, &prepared.state);
    let mut hamiltonian = h0
        .build_h0_dense_reference(&structure, &prepared.h0_basis, Some(&shell_selfenergy))
        .unwrap()
        .hamiltonian;
    let dipole = prepared
        .integrals
        .materialize_dipole_dense(hamiltonian.nrows());
    let field = gxtb_h0_anisotropy_field(&structure).unwrap();
    apply_gxtb_h0_anisotropy_field(&mut hamiltonian, &prepared.h0_basis, field.view(), &dipole)
        .unwrap();

    let mut solver = crate::scf::solver::GeneralizedEigenSolver::with_algorithm(
        hamiltonian.nrows(),
        crate::scf::solver::ScfEigensolver::Sygvd,
    )
    .unwrap();
    let (eigenvalues, coeff) = solver
        .solve(&hamiltonian, &prepared.integrals.overlap)
        .unwrap();
    assert_eq!(eigenvalues.len(), hamiltonian.nrows());

    let target_electrons = crate::scf::guess::reference_electron_count(
        &CoreHamiltonian::new_gxtb(&structure, &prepared.h0_basis).unwrap(),
        &prepared.h0_basis,
        &structure,
    );
    let [nalpha, nbeta] = crate::electronic::ElectronicState::alpha_beta_electrons(
        target_electrons as Real,
        structure.num_unpaired as Real,
    );
    let occ_alpha = aufbau_spin_occupation(hamiltonian.nrows(), nalpha);
    let occ_beta = aufbau_spin_occupation(hamiltonian.nrows(), nbeta);
    let occ_total = add_vec(&occ_alpha, &occ_beta);

    let density_alpha = density_from_coeff_and_occ(coeff.view(), &occ_alpha);
    let density_beta = density_from_coeff_and_occ(coeff.view(), &occ_beta);
    let density_total = density_from_coeff_and_occ(coeff.view(), &occ_total);
    let electron_count = trace_of_product(density_total.view(), prepared.integrals.overlap.view());
    assert!(
            (electron_count - target_electrons as Real).abs() < 1.0e-10,
            "fixed-density fixture electron count changed: got={electron_count:e} expected={target_electrons}"
        );

    Fe3o4FixedDensityFockFixture {
        structure,
        basis: prepared.h0_basis,
        integrals: prepared.integrals,
        density_total,
        density_alpha,
        density_beta,
        coordination_numbers,
        translations,
    }
}

fn make_wavefunction_for_density(
    fixture: &Fe3o4FixedDensityFockFixture,
    density_channels: &[Array2<Real>],
) -> crate::electronic::ElectronicState {
    let h0 = CoreHamiltonian::new_gxtb(&fixture.structure, &fixture.basis).unwrap();
    let target_electrons =
        crate::scf::guess::reference_electron_count(&h0, &fixture.basis, &fixture.structure);
    let mut wfn =
        crate::electronic::ElectronicState::new(&fixture.basis, &fixture.structure).unwrap();
    if density_channels.len() == 2 {
        wfn.nuhf = fixture.structure.num_unpaired as Real;
        wfn.initialize_occupation(target_electrons, 2);
    } else {
        wfn.initialize_occupation(target_electrons, 1);
    }
    crate::scf::guess::initialize_reference_occupations(
        &mut wfn,
        &h0,
        &fixture.basis,
        &fixture.structure,
    );
    for (ispin, density) in density_channels.iter().enumerate() {
        wfn.density[ispin].assign(density);
    }
    wfn.refresh_mulliken_channels_from_integrals(&fixture.integrals);
    wfn
}

fn deterministic_density_direction(nao: usize) -> Array2<Real> {
    let mut direction = Array2::<Real>::zeros((nao, nao));
    for i in 0..nao {
        for j in i..nao {
            if (17 * i + 31 * j + 7) % 19 == 0 {
                let raw = ((13 * i + 29 * j + 11) % 23) as Real - 11.0;
                let value = 1.0e-2 * raw / 11.0;
                direction[[i, j]] = value;
                direction[[j, i]] = value;
            }
        }
    }
    direction
}

fn add_density_scaled(
    density: &Array2<Real>,
    direction: &Array2<Real>,
    scale: Real,
) -> Array2<Real> {
    density + &direction.mapv(|value| scale * value)
}

fn trace_direction(matrix: &Array2<Real>, direction: &Array2<Real>) -> Real {
    matrix
        .iter()
        .zip(direction.iter())
        .map(|(lhs, rhs)| lhs * rhs)
        .sum()
}

fn fock_from_prepared_potential(
    fixture: &Fe3o4FixedDensityFockFixture,
    mut potential: ScfPotentialScratch,
    ispin: usize,
) -> Array2<Real> {
    prepare_shell_potential_for_fock(&mut potential, &fixture.basis, &fixture.structure);
    let mut fock = Array2::<Real>::zeros(fixture.integrals.overlap.dim());
    apply_prepared_density_dependent_potential_from_scratch_integrals(
        &mut fock,
        &fixture.integrals.overlap,
        &potential,
        &fixture.basis,
        ispin,
        1.0,
        &fixture.integrals,
    );
    fock
}

fn charge_component_energy_and_fock(
    component: ChargeFockComponent,
    fixture: &Fe3o4FixedDensityFockFixture,
    density: &Array2<Real>,
) -> (Real, Array2<Real>) {
    let wfn = make_wavefunction_for_density(fixture, &[density.clone()]);
    let qsh = &wfn.qsh[0];
    let qat = &wfn.qat[0];

    let mut potential = ScfPotentialScratch::new(&fixture.structure, &fixture.basis, 1);
    let energy = match component {
        ChargeFockComponent::Tb1Onsite => {
            let runtime = gxtb::charge::Expansion::from_gxtb_tables_with_translations(
                &fixture.structure,
                &fixture.basis,
                &fixture.coordination_numbers,
                fixture.translations.view(),
            )
            .unwrap();
            runtime
                .first_order()
                .accumulate_onsite_potential_into(
                    &fixture.basis,
                    qat.view(),
                    qsh.view(),
                    potential.vat.column_mut(0),
                    potential.vsh.column_mut(0),
                )
                .unwrap();
            runtime
                .first_order()
                .onsite_energy(&fixture.basis, qat.view(), qsh.view())
                .unwrap()
        }
        ChargeFockComponent::Tb1Offsite => {
            let runtime = gxtb::charge::Expansion::from_gxtb_tables_with_translations(
                &fixture.structure,
                &fixture.basis,
                &fixture.coordination_numbers,
                fixture.translations.view(),
            )
            .unwrap();
            let central = runtime
                .second_order()
                .central_same_atom_kernel(&fixture.basis)
                .unwrap();
            let offsite = runtime
                .first_order()
                .offsite_potential_from_periodic_kernel(
                    &fixture.basis,
                    runtime.second_order_cache().amat(),
                    &central,
                )
                .unwrap();
            for ish in 0..fixture.basis.nsh {
                potential.vsh[[ish, 0]] += offsite[ish];
            }
            runtime
                .first_order()
                .offsite_energy_from_potential(qsh.view(), offsite.view())
                .unwrap()
        }
        ChargeFockComponent::Tb2 => {
            let mut runtime = gxtb::charge::Expansion::from_gxtb_tables_with_translations(
                &fixture.structure,
                &fixture.basis,
                &fixture.coordination_numbers,
                fixture.translations.view(),
            )
            .unwrap();
            runtime
                .second_order_cache_mut()
                .accumulate_potential_into(qsh, potential.vsh.column_mut(0))
                .unwrap();
            runtime.second_order_cache_mut().energy(qsh).unwrap()
        }
        ChargeFockComponent::Tb3 => {
            let runtime = gxtb::charge::Expansion::from_gxtb_tables_with_translations(
                &fixture.structure,
                &fixture.basis,
                &fixture.coordination_numbers,
                fixture.translations.view(),
            )
            .unwrap();
            runtime
                .third_order()
                .accumulate_potential_into(
                    &fixture.basis,
                    qat.view(),
                    qsh.view(),
                    potential.vat.column_mut(0),
                    potential.vsh.column_mut(0),
                )
                .unwrap();
            runtime
                .third_order()
                .energy(&fixture.basis, qat.view(), qsh.view())
                .unwrap()
        }
        ChargeFockComponent::Tb4 => {
            let runtime = gxtb::charge::Expansion::from_gxtb_tables_with_translations(
                &fixture.structure,
                &fixture.basis,
                &fixture.coordination_numbers,
                fixture.translations.view(),
            )
            .unwrap();
            runtime
                .fourth_order()
                .accumulate_shell_resolved_potential_into(
                    &fixture.basis,
                    qsh.view(),
                    potential.vsh.column_mut(0),
                )
                .unwrap();
            runtime
                .fourth_order()
                .shell_resolved_energy(&fixture.basis, qsh.view())
                .unwrap()
        }
        ChargeFockComponent::AesBinaryActive | ChargeFockComponent::AesPaperAll => {
            let weights = match component {
                ChargeFockComponent::AesBinaryActive => {
                    gxtb::multipole::electrostatics::TermWeights::production_fock_defaults()
                }
                ChargeFockComponent::AesPaperAll => {
                    gxtb::multipole::electrostatics::TermWeights::all_multipole_terms()
                }
                _ => unreachable!(),
            };
            let aes = gxtb::multipole::electrostatics::Electrostatics::from_gxtb_tables(
                &fixture.structure,
            )
            .unwrap()
            // The fixed-density derivative oracle validates the paper
            // variable convention. The closed-binary cycle-1 Fock source
            // applies side-wise dipole-response scaling separately and is
            // tested in `gxtb_aes`.
            .with_dipole_response_scales(vec![1.0; fixture.structure.natoms])
            .unwrap()
            .with_term_weights(weights)
            .unwrap()
            .with_fock_term_weights(weights)
            .unwrap();
            aes.accumulate_potential_into(
                &fixture.structure,
                qat.as_slice().unwrap(),
                &wfn.dpat[0],
                &wfn.qpat[0],
                &mut potential,
                0,
            )
            .unwrap();
            aes.energy(
                &fixture.structure,
                qat.as_slice().unwrap(),
                &wfn.dpat[0],
                &wfn.qpat[0],
            )
            .unwrap()
        }
    };
    let fock = fock_from_prepared_potential(fixture, potential, 0);
    (energy, fock)
}

fn dense_exchange_energy_and_fock(
    component: DenseExchangeComponent,
    fixture: &Fe3o4FixedDensityFockFixture,
    density: &Array2<Real>,
) -> (Real, Array2<Real>) {
    let mut fock = vec![Array2::<Real>::zeros(density.dim())];
    let density_channels = vec![density.clone()];
    let wfn = make_wavefunction_for_density(fixture, &density_channels);
    let input = DenseFockInput {
        structure: &fixture.structure,
        basis: &fixture.basis,
        overlap: &fixture.integrals.overlap,
        density: &density_channels,
        nspin: 1,
        charge_shell_charges: wfn.qsh.first().map(|charges| charges.view()),
    };

    let energy = match component {
        DenseExchangeComponent::Mfx => {
            let mut mfx = gxtb::exchange::mulliken::Fock::from_gxtb_tables_with_gxtb_defaults(
                &fixture.structure,
                &fixture.basis,
            )
            .unwrap();
            mfx.add_fock(input, &mut fock).unwrap();
            mfx.energy(input).unwrap()
        }
        DenseExchangeComponent::Ofx => {
            let mut ofx = gxtb::exchange::onsite::Fock::from_gxtb_tables_with_gxtb_defaults(
                &fixture.structure,
                &fixture.basis,
            )
            .unwrap();
            ofx.add_fock(input, &mut fock).unwrap();
            ofx.energy(input).unwrap()
        }
        DenseExchangeComponent::MfxPlusOfx => {
            let mfx = gxtb::exchange::mulliken::Fock::from_gxtb_tables_with_gxtb_defaults(
                &fixture.structure,
                &fixture.basis,
            )
            .unwrap();
            let ofx = gxtb::exchange::onsite::Fock::from_gxtb_tables_with_gxtb_defaults(
                &fixture.structure,
                &fixture.basis,
            )
            .unwrap();
            let mut exchange = gxtb::exchange::Fock::new(mfx, ofx).unwrap();
            exchange.add_fock(input, &mut fock).unwrap();
            exchange.energy(input).unwrap()
        }
    };
    (energy, fock.remove(0))
}

fn spin_energy_and_magnet_fock(
    fixture: &Fe3o4FixedDensityFockFixture,
    density_alpha: &Array2<Real>,
    density_beta: &Array2<Real>,
) -> (Real, Array2<Real>) {
    let wfn =
        make_wavefunction_for_density(fixture, &[density_alpha.clone(), density_beta.clone()]);
    let spin =
        gxtb::spin::Polarization::from_gxtb_tables(&fixture.structure, &fixture.basis).unwrap();
    let mut potential = ScfPotentialScratch::new(&fixture.structure, &fixture.basis, 2);
    spin.add_potential_into(&wfn, &mut potential).unwrap();
    let energy = spin.energy(&wfn).unwrap();
    let magnet_fock = fock_from_prepared_potential(fixture, potential, 1);
    (energy, magnet_fock)
}

#[test]
fn fe3o4_fixed_density_charge_fock_components_are_energy_derivatives() {
    let fixture = fe3o4_fixed_density_fock_fixture();
    let direction = deterministic_density_direction(fixture.basis.nao);
    let epsilon = 1.0e-5;

    for component in [
        ChargeFockComponent::Tb1Onsite,
        ChargeFockComponent::Tb1Offsite,
        ChargeFockComponent::Tb2,
        ChargeFockComponent::Tb3,
        ChargeFockComponent::Tb4,
        ChargeFockComponent::AesBinaryActive,
        ChargeFockComponent::AesPaperAll,
    ] {
        let (energy, fock) =
            charge_component_energy_and_fock(component, &fixture, &fixture.density_total);
        let density_plus = add_density_scaled(&fixture.density_total, &direction, epsilon);
        let density_minus = add_density_scaled(&fixture.density_total, &direction, -epsilon);
        let (energy_plus, _) = charge_component_energy_and_fock(component, &fixture, &density_plus);
        let (energy_minus, _) =
            charge_component_energy_and_fock(component, &fixture, &density_minus);
        let finite_difference = (energy_plus - energy_minus) / (2.0 * epsilon);
        let fock_direction = trace_direction(&fock, &direction);
        let delta = (finite_difference - fock_direction).abs();
        let fock_sym = max_matrix_antisymmetry(fock.view());

        println!(
                "fixed-density {}: energy={energy:.16e} fd={finite_difference:.16e} fock_dir={fock_direction:.16e} delta={delta:.16e} fock_frob={:.16e} fock_max={:.16e} fock_sym={fock_sym:.16e}",
                component.label(),
                matrix_frobenius(fock.view()),
                matrix_max_abs(fock.view()),
            );

        assert!(
                delta < 2.5e-5,
                "component {} Fock is not the fixed-density energy derivative: fd={finite_difference:e} fock={fock_direction:e} delta={delta:e}",
                component.label()
            );
        assert!(
            fock_sym < 2.0e-11,
            "component {} Fock is not symmetric: {fock_sym:e}",
            component.label()
        );
    }
}

#[test]
fn fe3o4_fixed_density_spin_fock_component_is_magnetization_derivative() {
    let fixture = fe3o4_fixed_density_fock_fixture();
    let direction = deterministic_density_direction(fixture.basis.nao);
    let epsilon = 1.0e-5;

    let (energy, magnet_fock) =
        spin_energy_and_magnet_fock(&fixture, &fixture.density_alpha, &fixture.density_beta);
    let alpha_plus = add_density_scaled(&fixture.density_alpha, &direction, epsilon);
    let beta_plus = add_density_scaled(&fixture.density_beta, &direction, -epsilon);
    let alpha_minus = add_density_scaled(&fixture.density_alpha, &direction, -epsilon);
    let beta_minus = add_density_scaled(&fixture.density_beta, &direction, epsilon);
    let (energy_plus, _) = spin_energy_and_magnet_fock(&fixture, &alpha_plus, &beta_plus);
    let (energy_minus, _) = spin_energy_and_magnet_fock(&fixture, &alpha_minus, &beta_minus);
    let finite_difference = (energy_plus - energy_minus) / (2.0 * epsilon);
    let fock_direction = 2.0 * trace_direction(&magnet_fock, &direction);
    let delta = (finite_difference - fock_direction).abs();
    let fock_sym = max_matrix_antisymmetry(magnet_fock.view());

    println!(
            "fixed-density spin: energy={energy:.16e} fd={finite_difference:.16e} 2magnet_fock_dir={fock_direction:.16e} delta={delta:.16e} fock_frob={:.16e} fock_max={:.16e} fock_sym={fock_sym:.16e}",
            matrix_frobenius(magnet_fock.view()),
            matrix_max_abs(magnet_fock.view()),
        );

    assert!(
            delta < 2.5e-5,
            "spin Fock is not the fixed-density magnetization derivative: fd={finite_difference:e} fock={fock_direction:e} delta={delta:e}"
        );
    assert!(
        fock_sym < 2.0e-11,
        "spin magnet Fock is not symmetric: {fock_sym:e}"
    );
}

#[test]
fn fe3o4_fixed_density_exchange_fock_components_are_energy_derivatives() {
    let fixture = fe3o4_fixed_density_fock_fixture();
    let direction = deterministic_density_direction(fixture.basis.nao);
    let epsilon = 1.0e-5;

    for component in [
        DenseExchangeComponent::Mfx,
        DenseExchangeComponent::Ofx,
        DenseExchangeComponent::MfxPlusOfx,
    ] {
        let (energy, fock) =
            dense_exchange_energy_and_fock(component, &fixture, &fixture.density_total);
        let density_plus = add_density_scaled(&fixture.density_total, &direction, epsilon);
        let density_minus = add_density_scaled(&fixture.density_total, &direction, -epsilon);
        let (energy_plus, _) = dense_exchange_energy_and_fock(component, &fixture, &density_plus);
        let (energy_minus, _) = dense_exchange_energy_and_fock(component, &fixture, &density_minus);
        let finite_difference = (energy_plus - energy_minus) / (2.0 * epsilon);
        let fock_direction = trace_direction(&fock, &direction);
        let delta = (finite_difference - fock_direction).abs();
        let fock_sym = max_matrix_antisymmetry(fock.view());

        println!(
                "fixed-density {}: energy={energy:.16e} fd={finite_difference:.16e} fock_dir={fock_direction:.16e} delta={delta:.16e} fock_frob={:.16e} fock_max={:.16e} fock_sym={fock_sym:.16e}",
                component.label(),
                matrix_frobenius(fock.view()),
                matrix_max_abs(fock.view()),
            );

        assert!(
                delta < 2.5e-5,
                "exchange component {} Fock is not the fixed-density energy derivative: fd={finite_difference:e} fock={fock_direction:e} delta={delta:e}",
                component.label()
            );
        assert!(
            fock_sym < 2.0e-11,
            "exchange component {} Fock is not symmetric: {fock_sym:e}",
            component.label()
        );
    }
}

#[test]
fn fe3o4_fixed_density_component_focks_reassemble_selected_runtime_fock() {
    let _env_lock = crate::scf::test_env::gxtb_env_guard();
    let fixture = fe3o4_fixed_density_fock_fixture();
    let wfn = make_wavefunction_for_density(&fixture, &[fixture.density_total.clone()]);
    let mut runtime = gxtb::charge::Expansion::from_gxtb_tables_with_translations(
        &fixture.structure,
        &fixture.basis,
        &fixture.coordination_numbers,
        fixture.translations.view(),
    )
    .unwrap();

    let mut total_potential = ScfPotentialScratch::new(&fixture.structure, &fixture.basis, 1);
    runtime
        .add_potential_into(
            &fixture.structure,
            &fixture.basis,
            &wfn,
            &mut total_potential,
        )
        .unwrap();
    let aes_weights = gxtb::multipole::electrostatics::TermWeights::production_fock_defaults();
    let aes =
        gxtb::multipole::electrostatics::Electrostatics::from_gxtb_tables(&fixture.structure)
            .unwrap()
            .with_term_weights(aes_weights)
            .unwrap()
            .with_fock_term_weights(aes_weights)
            .unwrap();
    aes.accumulate_potential_into(
        &fixture.structure,
        wfn.qat[0].as_slice().unwrap(),
        &wfn.dpat[0],
        &wfn.qpat[0],
        &mut total_potential,
        0,
    )
    .unwrap();
    let total_fock = fock_from_prepared_potential(&fixture, total_potential, 0);

    let mut component_sum = Array2::<Real>::zeros(total_fock.dim());
    let qsh = &wfn.qsh[0];
    let qat = &wfn.qat[0];

    let mut tb1_onsite_potential = ScfPotentialScratch::new(&fixture.structure, &fixture.basis, 1);
    let mut tb1_atom = Array1::<Real>::zeros(fixture.structure.natoms);
    runtime
        .first_order()
        .accumulate_onsite_potential_into(
            &fixture.basis,
            qat.view(),
            qsh.view(),
            tb1_atom.view_mut(),
            tb1_onsite_potential.vsh.column_mut(0),
        )
        .unwrap();
    for iat in 0..tb1_atom.len() {
        tb1_onsite_potential.vat[[iat, 0]] += tb1_atom[iat];
    }
    component_sum += &fock_from_prepared_potential(&fixture, tb1_onsite_potential, 0);

    let mut tb1_offsite_potential = ScfPotentialScratch::new(&fixture.structure, &fixture.basis, 1);
    let central = runtime.second_order().central_same_atom_kernel(&fixture.basis).unwrap();
    let offsite = runtime
        .first_order()
        .offsite_potential_from_periodic_kernel(
            &fixture.basis, runtime.first_order_offsite_cache().amat(), &central)
        .unwrap();
    for ish in 0..fixture.basis.nsh {
        tb1_offsite_potential.vsh[[ish, 0]] += offsite[ish];
    }
    component_sum += &fock_from_prepared_potential(&fixture, tb1_offsite_potential, 0);

    let mut tb2_potential = ScfPotentialScratch::new(&fixture.structure, &fixture.basis, 1);
    runtime
        .second_order_cache_mut()
        .accumulate_potential_into(qsh, tb2_potential.vsh.column_mut(0))
        .unwrap();
    component_sum += &fock_from_prepared_potential(&fixture, tb2_potential, 0);

    let mut tb3_potential = ScfPotentialScratch::new(&fixture.structure, &fixture.basis, 1);
    let mut tb3_shell = Array1::<Real>::zeros(fixture.basis.nsh);
    runtime
        .third_order()
        .accumulate_potential_into(
            &fixture.basis,
            qat.view(),
            qsh.view(),
            tb3_potential.vat.column_mut(0),
            tb3_shell.view_mut(),
        )
        .unwrap();
    for ish in 0..tb3_shell.len() {
        tb3_potential.vsh[[ish, 0]] += tb3_shell[ish];
    }
    component_sum += &fock_from_prepared_potential(&fixture, tb3_potential, 0);

    let mut tb4_potential = ScfPotentialScratch::new(&fixture.structure, &fixture.basis, 1);
    runtime
        .fourth_order()
        .accumulate_shell_resolved_potential_into(
            &fixture.basis,
            qsh.view(),
            tb4_potential.vsh.column_mut(0),
        )
        .unwrap();
    component_sum += &fock_from_prepared_potential(&fixture, tb4_potential, 0);

    let mut aes_binary_potential = ScfPotentialScratch::new(&fixture.structure, &fixture.basis, 1);
    aes.accumulate_potential_into(
        &fixture.structure,
        wfn.qat[0].as_slice().unwrap(),
        &wfn.dpat[0],
        &wfn.qpat[0],
        &mut aes_binary_potential,
        0,
    )
    .unwrap();
    component_sum += &fock_from_prepared_potential(&fixture, aes_binary_potential, 0);

    let (frob, max_abs, imax) = residual_stats(component_sum.view(), total_fock.view());
    println!(
            "fixed-density selected runtime component reassembly: frob={frob:.16e} max={max_abs:.16e} imax={imax:?} sum_frob={:.16e} total_frob={:.16e}",
            matrix_frobenius(component_sum.view()),
            matrix_frobenius(total_fock.view()),
        );
    assert!(
            frob < 1.0e-11 && max_abs < 1.0e-12,
            "component Fock sum does not reassemble selected runtime Fock: frob={frob:e} max={max_abs:e} imax={imax:?}"
        );
}

fn matrix_frobenius(matrix: ndarray::ArrayView2<'_, Real>) -> Real {
    matrix
        .iter()
        .map(|value| value * value)
        .sum::<Real>()
        .sqrt()
}

fn matrix_max_abs(matrix: ndarray::ArrayView2<'_, Real>) -> Real {
    matrix.iter().map(|value| value.abs()).fold(0.0, Real::max)
}

fn max_matrix_antisymmetry(matrix: ndarray::ArrayView2<'_, Real>) -> Real {
    let (n, m) = matrix.dim();
    let mut max_abs: Real = 0.0;
    for i in 0..n {
        for j in 0..m {
            if j < n && i < m {
                max_abs = max_abs.max((matrix[[i, j]] - matrix[[j, i]]).abs());
            }
        }
    }
    max_abs
}

fn read_direct_binary_matrix(path: &Path, n: usize) -> Array2<Real> {
    let bytes =
        fs::read(path).unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()));
    assert_eq!(
        bytes.len(),
        n * n * 8,
        "unexpected matrix byte count for {}",
        path.display()
    );
    let mut matrix = Array2::<Real>::zeros((n, n));
    for col in 0..n {
        for row in 0..n {
            let start = 8 * (col * n + row);
            let mut raw = [0u8; 8];
            raw.copy_from_slice(&bytes[start..start + 8]);
            matrix[[row, col]] = Real::from_le_bytes(raw);
        }
    }
    matrix
}

fn fe3o4_restricted_fixture_from_density(
    density_total: Array2<Real>,
) -> Fe3o4FixedDensityFockFixture {
    let mut structure = fe3o4_fieldgen_test_structure();
    structure.num_unpaired = 0;
    let model = gxtb::Model::from_gxtb_tables(&structure).unwrap();
    let translations = crate::xtb::gxtb::gxtb_lattice_translations(&structure, 30.0).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_explicit_translations(&structure, 0.0, translations.view())
        .unwrap();
    let coordination_numbers = prepared.state.coordination_numbers().internal().to_vec();
    let density_beta = Array2::<Real>::zeros(density_total.dim());
    Fe3o4FixedDensityFockFixture {
        structure,
        basis: prepared.h0_basis,
        integrals: prepared.integrals,
        density_alpha: density_total.clone(),
        density_beta,
        density_total,
        coordination_numbers,
        translations,
    }
}

#[test]
#[cfg(feature = "binary-audit-tests")]
// Opt-in: requires TB_GXTB_BINARY_COMPONENT_DUMP_DIR from the xtb ptrace dumper
fn fe3o4_direct_binary_component_matrices_reassemble_binary_cycle2_fock() {
    let dump_dir = std::env::var("TB_GXTB_BINARY_COMPONENT_DUMP_DIR")
        .expect("set TB_GXTB_BINARY_COMPONENT_DUMP_DIR to binary_component_dump_cycle2_full");
    let dump_dir = PathBuf::from(dump_dir);
    let n = 43usize;
    let h0 = read_direct_binary_matrix(&dump_dir.join("binary_ints_hamiltonian.bin"), n);
    let h1 = read_direct_binary_matrix(&dump_dir.join("binary_after_addpot_h1.bin"), n);
    let fixture = fe3o4_fixed_density_fock_fixture();
    let overlap =
        read_direct_binary_fortran_array2(&dump_dir.join("binary_ints_overlap.bin"), n, n);
    let dipole =
        read_direct_binary_fortran_array3(&dump_dir.join("binary_ints_dipole.bin"), 3, n, n);
    let quadrupole =
        read_direct_binary_fortran_array3(&dump_dir.join("binary_ints_quadrupole.bin"), 6, n, n);
    let mut component_sum = Array2::<Real>::zeros((n, n));
    for component in [
        "tb1",
        "charge",
        "aes",
        "tb3_twobody",
        "tb4",
        "d4",
        "exchange",
        "repulsion",
        "spin",
    ] {
        let matrix = direct_binary_component_matrix(
            &dump_dir,
            component,
            &fixture.basis,
            &overlap,
            &dipole,
            &quadrupole,
        );
        let sym = max_matrix_antisymmetry(matrix.view());
        println!(
                "direct binary component {component}: frob={:.16e} max={:.16e} trace={:.16e} sym={sym:.16e}",
                matrix_frobenius(matrix.view()),
                matrix_max_abs(matrix.view()),
                (0..n).map(|i| matrix[[i, i]]).sum::<Real>(),
            );
        assert!(
            sym < 1.0e-12,
            "direct binary component {component} is not symmetric: {sym:e}"
        );
        component_sum += &matrix;
    }

    let target = &h1 - &h0;
    let (frob, max_abs, imax) = residual_stats(component_sum.view(), target.view());
    println!(
            "direct binary component matrix reassembly: frob={frob:.16e} max={max_abs:.16e} imax={imax:?} target_frob={:.16e} sum_frob={:.16e}",
            matrix_frobenius(target.view()),
            matrix_frobenius(component_sum.view()),
        );
    assert!(
            frob < 5.0e-12 && max_abs < 2.0e-12,
            "direct binary component matrices do not reassemble binary cycle-2 Fock update: frob={frob:e} max={max_abs:e} imax={imax:?}"
        );
}

#[test]
#[cfg(feature = "binary-audit-tests")]
// Opt-in: requires TB_GXTB_BINARY_COMPONENT_DUMP_DIR from the xtb ptrace dumper
fn fe3o4_direct_binary_component_matrices_compare_current_rust_status() {
    let dump_dir = std::env::var("TB_GXTB_BINARY_COMPONENT_DUMP_DIR")
        .expect("set TB_GXTB_BINARY_COMPONENT_DUMP_DIR to binary_component_dump_cycle2_full");
    let dump_dir = PathBuf::from(dump_dir);
    let n = 43usize;
    let density = read_direct_binary_matrix(&dump_dir.join("binary_wfn_cycle_density.bin"), n);
    let fixture = fe3o4_restricted_fixture_from_density(density.clone());
    let overlap =
        read_direct_binary_fortran_array2(&dump_dir.join("binary_ints_overlap.bin"), n, n);
    let dipole =
        read_direct_binary_fortran_array3(&dump_dir.join("binary_ints_dipole.bin"), 3, n, n);
    let quadrupole =
        read_direct_binary_fortran_array3(&dump_dir.join("binary_ints_quadrupole.bin"), 6, n, n);

    let (_, rust_tb1) =
        charge_component_energy_and_fock(ChargeFockComponent::Tb1Onsite, &fixture, &density);

    let (_, rust_tb1_offsite) =
        charge_component_energy_and_fock(ChargeFockComponent::Tb1Offsite, &fixture, &density);
    let (_, rust_tb2) =
        charge_component_energy_and_fock(ChargeFockComponent::Tb2, &fixture, &density);
    let rust_charge = &rust_tb1_offsite + &rust_tb2;

    let (_, rust_aes) =
        charge_component_energy_and_fock(ChargeFockComponent::AesBinaryActive, &fixture, &density);
    let (_, rust_tb3) =
        charge_component_energy_and_fock(ChargeFockComponent::Tb3, &fixture, &density);
    let (_, rust_tb4) =
        charge_component_energy_and_fock(ChargeFockComponent::Tb4, &fixture, &density);
    let (_, rust_exchange) =
        dense_exchange_energy_and_fock(DenseExchangeComponent::MfxPlusOfx, &fixture, &density);

    let comparisons = [
        ("tb1", rust_tb1),
        ("charge", rust_charge),
        ("aes", rust_aes),
        ("tb3_twobody", rust_tb3),
        ("tb4", rust_tb4),
        ("exchange", rust_exchange),
    ];

    let mut observed = Vec::new();
    for (label, rust_matrix) in comparisons {
        let binary_matrix = direct_binary_component_matrix(
            &dump_dir,
            label,
            &fixture.basis,
            &overlap,
            &dipole,
            &quadrupole,
        );
        let (frob, max_abs, imax) = residual_stats(rust_matrix.view(), binary_matrix.view());
        println!(
                "current Rust vs direct binary component {label}: frob={frob:.16e} max={max_abs:.16e} imax={imax:?} rust_frob={:.16e} binary_frob={:.16e}",
                matrix_frobenius(rust_matrix.view()),
                matrix_frobenius(binary_matrix.view()),
            );
        assert!(frob.is_finite() && max_abs.is_finite());
        observed.push((label, frob, max_abs));
    }

    let tb1 = observed
        .iter()
        .find(|(label, _, _)| *label == "tb1")
        .unwrap();
    let charge = observed
        .iter()
        .find(|(label, _, _)| *label == "charge")
        .unwrap();
    let exchange = observed
        .iter()
        .find(|(label, _, _)| *label == "exchange")
        .unwrap();

    assert!(
        tb1.1 < 5.0 && charge.1 < 30.0 && exchange.1 < 20.0,
        "direct component comparison exploded: tb1={:e} charge={:e} exchange={:e}",
        tb1.1,
        charge.1,
        exchange.1,
    );
}

fn write_matrix_tsv_for_direct_parity(path: &std::path::Path, matrix: &Array2<Real>) {
    let mut file = std::fs::File::create(path).unwrap();
    use std::io::Write;
    let (n, m) = matrix.dim();
    for i in 0..n {
        for j in 0..m {
            if j > 0 {
                write!(file, "\t").unwrap();
            }
            write!(file, "{:.17e}", matrix[[i, j]]).unwrap();
        }
        writeln!(file).unwrap();
    }
}

fn write_matrix_pair_tsv_for_direct_parity(
    path_alpha: &std::path::Path,
    path_beta: &std::path::Path,
    matrices: &[Array2<Real>],
) {
    assert_eq!(matrices.len(), 2);
    write_matrix_tsv_for_direct_parity(path_alpha, &matrices[0]);
    write_matrix_tsv_for_direct_parity(path_beta, &matrices[1]);
}

fn write_vector_tsv_for_direct_parity(path: &std::path::Path, values: &[Real]) {
    let mut file = std::fs::File::create(path).unwrap();
    use std::io::Write;
    for (idx, value) in values.iter().enumerate() {
        if idx > 0 {
            write!(file, "\t").unwrap();
        }
        write!(file, "{:.17e}", value).unwrap();
    }
    writeln!(file).unwrap();
}

fn write_array1_tsv_for_direct_parity(
    path: &std::path::Path,
    values: ndarray::ArrayView1<'_, Real>,
) {
    let mut file = std::fs::File::create(path).unwrap();
    use std::io::Write;
    for (idx, value) in values.iter().enumerate() {
        if idx > 0 {
            write!(file, "\t").unwrap();
        }
        write!(file, "{:.17e}", value).unwrap();
    }
    writeln!(file).unwrap();
}

fn read_fortran_density_pair_bin_for_direct_parity(
    path: &std::path::Path,
    n: usize,
) -> (Array2<Real>, Array2<Real>) {
    let bytes = std::fs::read(path).unwrap_or_else(|err| {
        panic!(
            "failed to read binary density snapshot {}: {err}",
            path.display()
        )
    });
    let expected = 2 * n * n * std::mem::size_of::<Real>();
    assert_eq!(
        bytes.len(),
        expected,
        "unexpected binary density snapshot byte length for {}: got {} expected {}",
        path.display(),
        bytes.len(),
        expected
    );

    let mut values = Vec::<Real>::with_capacity(2 * n * n);
    for chunk in bytes.chunks_exact(8) {
        let mut word = [0_u8; 8];
        word.copy_from_slice(chunk);
        values.push(f64::from_le_bytes(word) as Real);
    }

    let mut alpha = Array2::<Real>::zeros((n, n));
    let mut beta = Array2::<Real>::zeros((n, n));
    for spin in 0..2 {
        for col in 0..n {
            for row in 0..n {
                let idx = spin * n * n + row + col * n;
                if spin == 0 {
                    alpha[[row, col]] = values[idx];
                } else {
                    beta[[row, col]] = values[idx];
                }
            }
        }
    }
    (alpha, beta)
}

fn maybe_override_fixture_density_from_binary_snapshot(
    mut fixture: Fe3o4FixedDensityFockFixture,
) -> Fe3o4FixedDensityFockFixture {
    let Some(path) = std::env::var_os("TB_GXTB_FIXED_DENSITY_BINARY_DENSITY_BIN") else {
        return fixture;
    };
    let path = std::path::PathBuf::from(path);
    let n = fixture.basis.nao;
    let (alpha, beta) = read_fortran_density_pair_bin_for_direct_parity(&path, n);
    fixture.density_alpha = alpha;
    fixture.density_beta = beta;
    fixture.density_total = &fixture.density_alpha + &fixture.density_beta;
    fixture
}

fn dense_exchange_spin_focks_for_direct_parity(
    component: DenseExchangeComponent,
    fixture: &Fe3o4FixedDensityFockFixture,
) -> Vec<Array2<Real>> {
    let mut fock = vec![
        Array2::<Real>::zeros(fixture.density_alpha.dim()),
        Array2::<Real>::zeros(fixture.density_beta.dim()),
    ];
    let density_channels = vec![fixture.density_alpha.clone(), fixture.density_beta.clone()];
    let wfn = make_wavefunction_for_density(fixture, &density_channels);
    let input = DenseFockInput {
        structure: &fixture.structure,
        basis: &fixture.basis,
        overlap: &fixture.integrals.overlap,
        density: &density_channels,
        nspin: 2,
        charge_shell_charges: wfn.qsh.first().map(|charges| charges.view()),
    };

    match component {
        DenseExchangeComponent::Mfx => {
            let mut mfx = gxtb::exchange::mulliken::Fock::from_gxtb_tables_with_gxtb_defaults(
                &fixture.structure,
                &fixture.basis,
            )
            .unwrap();
            mfx.add_fock(input, &mut fock).unwrap();
        }
        DenseExchangeComponent::Ofx => {
            let mut ofx = gxtb::exchange::onsite::Fock::from_gxtb_tables_with_gxtb_defaults(
                &fixture.structure,
                &fixture.basis,
            )
            .unwrap();
            ofx.add_fock(input, &mut fock).unwrap();
        }
        DenseExchangeComponent::MfxPlusOfx => {
            let mfx = gxtb::exchange::mulliken::Fock::from_gxtb_tables_with_gxtb_defaults(
                &fixture.structure,
                &fixture.basis,
            )
            .unwrap();
            let ofx = gxtb::exchange::onsite::Fock::from_gxtb_tables_with_gxtb_defaults(
                &fixture.structure,
                &fixture.basis,
            )
            .unwrap();
            let mut exchange = gxtb::exchange::Fock::new(mfx, ofx).unwrap();
            exchange.add_fock(input, &mut fock).unwrap();
        }
    }
    fock
}

#[test]
fn fe3o4_dump_fixed_density_component_matrices_for_binary_parity() {
    let Some(out_dir) = std::env::var_os("TB_GXTB_DUMP_FIXED_DENSITY_COMPONENT_DIR") else {
        return;
    };
    let out_dir = std::path::PathBuf::from(out_dir);
    std::fs::create_dir_all(&out_dir).unwrap();

    let fixture =
        maybe_override_fixture_density_from_binary_snapshot(fe3o4_fixed_density_fock_fixture());

    let q_wfn = make_wavefunction_for_density(
        &fixture,
        &[fixture.density_alpha.clone(), fixture.density_beta.clone()],
    );
    for ispin in 0..q_wfn.qat.len() {
        write_array1_tsv_for_direct_parity(
            &out_dir.join(format!("rust_qat_spin{ispin}.tsv")),
            q_wfn.qat[ispin].view(),
        );
        write_array1_tsv_for_direct_parity(
            &out_dir.join(format!("rust_qsh_spin{ispin}.tsv")),
            q_wfn.qsh[ispin].view(),
        );
    }
    write_vector_tsv_for_direct_parity(
        &out_dir.join("rust_density_trace_ps.tsv"),
        &[
            trace_of_product(
                fixture.density_alpha.view(),
                fixture.integrals.overlap.view(),
            ),
            trace_of_product(
                fixture.density_beta.view(),
                fixture.integrals.overlap.view(),
            ),
            trace_of_product(
                fixture.density_total.view(),
                fixture.integrals.overlap.view(),
            ),
        ],
    );
    write_matrix_tsv_for_direct_parity(
        &out_dir.join("rust_overlap.tsv"),
        &fixture.integrals.overlap,
    );
    let shell_map: Vec<Real> = (0..fixture.basis.nao)
        .map(|iao| fixture.basis.ao2sh[iao] as Real)
        .collect();
    write_vector_tsv_for_direct_parity(&out_dir.join("rust_ao_to_shell.tsv"), &shell_map);
    let ao_atom_map: Vec<Real> = (0..fixture.basis.nao)
        .map(|iao| fixture.basis.ao2at[iao] as Real)
        .collect();
    write_vector_tsv_for_direct_parity(&out_dir.join("rust_ao_to_atom.tsv"), &ao_atom_map);
    let shell_atom_map: Vec<Real> = (0..fixture.basis.nsh)
        .map(|ish| fixture.basis.sh2at[ish] as Real)
        .collect();
    write_vector_tsv_for_direct_parity(&out_dir.join("rust_shell_to_atom.tsv"), &shell_atom_map);

    let mut scalar_sum = Array2::<Real>::zeros(fixture.density_total.dim());
    for component in [
        ChargeFockComponent::Tb1Onsite,
        ChargeFockComponent::Tb1Offsite,
        ChargeFockComponent::Tb2,
        ChargeFockComponent::Tb3,
        ChargeFockComponent::Tb4,
    ] {
        let (_, fock) =
            charge_component_energy_and_fock(component, &fixture, &fixture.density_total);
        let label = match component {
            ChargeFockComponent::Tb1Onsite => "tb1_onsite",
            ChargeFockComponent::Tb1Offsite => "tb1_offsite",
            ChargeFockComponent::Tb2 => "tb2",
            ChargeFockComponent::Tb3 => "tb3",
            ChargeFockComponent::Tb4 => "tb4",
            _ => unreachable!(),
        };
        write_matrix_tsv_for_direct_parity(&out_dir.join(format!("rust_{label}.tsv")), &fock);
        scalar_sum += &fock;
    }
    write_matrix_tsv_for_direct_parity(
        &out_dir.join("rust_scalar_sum_tb1_tb2_tb3_tb4.tsv"),
        &scalar_sum,
    );

    let (_, aes_fock) = charge_component_energy_and_fock(
        ChargeFockComponent::AesBinaryActive,
        &fixture,
        &fixture.density_total,
    );
    write_matrix_tsv_for_direct_parity(&out_dir.join("rust_aes_binary_active.tsv"), &aes_fock);

    let (_, spin_magnet_fock) =
        spin_energy_and_magnet_fock(&fixture, &fixture.density_alpha, &fixture.density_beta);
    write_matrix_tsv_for_direct_parity(&out_dir.join("rust_spin_magnet.tsv"), &spin_magnet_fock);

    let mfx = dense_exchange_spin_focks_for_direct_parity(DenseExchangeComponent::Mfx, &fixture);
    let ofx = dense_exchange_spin_focks_for_direct_parity(DenseExchangeComponent::Ofx, &fixture);
    let mfx_ofx =
        dense_exchange_spin_focks_for_direct_parity(DenseExchangeComponent::MfxPlusOfx, &fixture);
    write_matrix_pair_tsv_for_direct_parity(
        &out_dir.join("rust_mfx_alpha.tsv"),
        &out_dir.join("rust_mfx_beta.tsv"),
        &mfx,
    );
    write_matrix_pair_tsv_for_direct_parity(
        &out_dir.join("rust_ofx_alpha.tsv"),
        &out_dir.join("rust_ofx_beta.tsv"),
        &ofx,
    );
    write_matrix_pair_tsv_for_direct_parity(
        &out_dir.join("rust_mfx_ofx_alpha.tsv"),
        &out_dir.join("rust_mfx_ofx_beta.tsv"),
        &mfx_ofx,
    );

    let mut component_sum = scalar_sum.clone();
    component_sum += &aes_fock;
    component_sum += &mfx_ofx[0];
    write_matrix_tsv_for_direct_parity(
        &out_dir.join("rust_component_sum_charge_channel_plus_exchange_alpha.tsv"),
        &component_sum,
    );

    println!(
            "direct parity component dump: out={} scalar_frob={:.16e} aes_frob={:.16e} spin_frob={:.16e} mfx_ofx_alpha_frob={:.16e} mfx_ofx_beta_frob={:.16e}",
            out_dir.display(),
            matrix_frobenius(scalar_sum.view()),
            matrix_frobenius(aes_fock.view()),
            matrix_frobenius(spin_magnet_fock.view()),
            matrix_frobenius(mfx_ofx[0].view()),
            matrix_frobenius(mfx_ofx[1].view()),
        );
}

fn read_direct_binary_vector(path: &Path, n: usize) -> Array1<Real> {
    let bytes =
        fs::read(path).unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()));
    assert_eq!(
        bytes.len(),
        n * 8,
        "unexpected vector byte count for {}",
        path.display()
    );
    let mut vector = Array1::<Real>::zeros(n);
    for i in 0..n {
        let start = 8 * i;
        let mut raw = [0u8; 8];
        raw.copy_from_slice(&bytes[start..start + 8]);
        vector[i] = Real::from_le_bytes(raw);
    }
    vector
}

fn vector_residual_stats(
    lhs: ArrayView1<'_, Real>,
    rhs: ArrayView1<'_, Real>,
) -> (Real, Real, usize) {
    assert_eq!(lhs.len(), rhs.len());
    let mut frob2 = 0.0;
    let mut max_abs = 0.0;
    let mut imax = 0usize;
    for i in 0..lhs.len() {
        let diff = lhs[i] - rhs[i];
        frob2 += diff * diff;
        if diff.abs() > max_abs {
            max_abs = diff.abs();
            imax = i;
        }
    }
    (frob2.sqrt(), max_abs, imax)
}

fn shell_scalar_fock_from_shell_potential_and_overlap(
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    shell_potential: ArrayView1<'_, Real>,
) -> Array2<Real> {
    assert_eq!(overlap.dim(), (basis.nao, basis.nao));
    assert_eq!(shell_potential.len(), basis.nsh);
    let mut matrix = Array2::<Real>::zeros((basis.nao, basis.nao));
    for imu in 0..basis.nao {
        let ish = basis.ao2sh[imu];
        for inu in 0..basis.nao {
            let jsh = basis.ao2sh[inu];
            matrix[[imu, inu]] =
                -0.5 * overlap[[imu, inu]] * (shell_potential[ish] + shell_potential[jsh]);
        }
    }
    matrix
}

fn direct_binary_dump_dir() -> PathBuf {
    if let Some(path) = std::env::var_os("TB_GXTB_DIRECT_BINARY_DUMP_DIR") {
        return PathBuf::from(path);
    }
    if let Some(path) = std::env::var_os("TB_GXTB_BINARY_COMPONENT_DUMP_DIR") {
        return PathBuf::from(path);
    }
    panic!("set TB_GXTB_DIRECT_BINARY_DUMP_DIR or TB_GXTB_BINARY_COMPONENT_DUMP_DIR");
}

fn read_direct_binary_values(path: &std::path::Path) -> Vec<Real> {
    let bytes = std::fs::read(path).unwrap_or_else(|err| {
        panic!(
            "failed to read direct-binary dump {}: {err}",
            path.display()
        )
    });
    assert_eq!(
        bytes.len() % std::mem::size_of::<Real>(),
        0,
        "direct-binary dump {} has non-f64 byte count {}",
        path.display(),
        bytes.len()
    );
    let mut values = Vec::<Real>::with_capacity(bytes.len() / 8);
    for chunk in bytes.chunks_exact(8) {
        let mut word = [0_u8; 8];
        word.copy_from_slice(chunk);
        values.push(f64::from_le_bytes(word) as Real);
    }
    values
}

fn read_direct_binary_fortran_array2(
    path: &std::path::Path,
    nrow: usize,
    ncol: usize,
) -> Array2<Real> {
    let values = read_direct_binary_values(path);
    assert_eq!(
        values.len(),
        nrow * ncol,
        "unexpected element count for {}",
        path.display()
    );
    let mut matrix = Array2::<Real>::zeros((nrow, ncol));
    for col in 0..ncol {
        for row in 0..nrow {
            matrix[[row, col]] = values[row + col * nrow];
        }
    }
    matrix
}

fn read_direct_binary_fortran_array3(
    path: &std::path::Path,
    n0: usize,
    n1: usize,
    n2: usize,
) -> ndarray::Array3<Real> {
    let values = read_direct_binary_values(path);
    assert_eq!(
        values.len(),
        n0 * n1 * n2,
        "unexpected element count for {}",
        path.display()
    );
    let mut array = ndarray::Array3::<Real>::zeros((n0, n1, n2));
    for k in 0..n2 {
        for j in 0..n1 {
            for i in 0..n0 {
                array[[i, j, k]] = values[i + j * n0 + k * n0 * n1];
            }
        }
    }
    array
}

fn direct_binary_component_scalar_potential(
    dir: &std::path::Path,
    component: &str,
    basis: &BasisSet,
) -> Vec<Real> {
    let nat = basis.nsh_at.len();
    let nsh = basis.nsh;
    let nao = basis.nao;
    let vat =
        read_direct_binary_fortran_array2(&dir.join(format!("{component}_vat_delta.bin")), nat, 1);
    let vsh =
        read_direct_binary_fortran_array2(&dir.join(format!("{component}_vsh_delta.bin")), nsh, 1);
    let vao =
        read_direct_binary_fortran_array2(&dir.join(format!("{component}_vao_delta.bin")), nao, 1);

    (0..nao)
        .map(|iao| vat[[basis.ao2at[iao], 0]] + vsh[[basis.ao2sh[iao], 0]] + vao[[iao, 0]])
        .collect()
}

fn direct_binary_scalar_component_matrix(
    overlap: &Array2<Real>,
    potential: &[Real],
) -> Array2<Real> {
    let n = overlap.nrows();
    assert_eq!(overlap.ncols(), n);
    assert_eq!(potential.len(), n);
    let mut matrix = Array2::<Real>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            matrix[[i, j]] = -0.5 * overlap[[i, j]] * (potential[i] + potential[j]);
        }
    }
    matrix
}

fn direct_binary_multipole_component_matrix(
    dir: &std::path::Path,
    component: &str,
    basis: &BasisSet,
    dipole: &ndarray::Array3<Real>,
    quadrupole: &ndarray::Array3<Real>,
) -> Array2<Real> {
    let nat = basis.nsh_at.len();
    let nao = basis.nao;
    let vdp = read_direct_binary_fortran_array3(
        &dir.join(format!("{component}_vdp_delta.bin")),
        3,
        nat,
        1,
    );
    let vqp = read_direct_binary_fortran_array3(
        &dir.join(format!("{component}_vqp_delta.bin")),
        6,
        nat,
        1,
    );
    let mut matrix = Array2::<Real>::zeros((nao, nao));
    for i in 0..nao {
        let ai = basis.ao2at[i];
        for j in 0..nao {
            let aj = basis.ao2at[j];
            let mut value = 0.0;
            for xyz in 0..3 {
                value -= 0.5
                    * (dipole[[xyz, i, j]] * vdp[[xyz, aj, 0]]
                        + dipole[[xyz, j, i]] * vdp[[xyz, ai, 0]]);
            }
            for q in 0..6 {
                value -= 0.5
                    * (quadrupole[[q, i, j]] * vqp[[q, aj, 0]]
                        + quadrupole[[q, j, i]] * vqp[[q, ai, 0]]);
            }
            matrix[[i, j]] = value;
        }
    }
    matrix
}

fn direct_binary_kao_component_matrix(
    dir: &std::path::Path,
    component: &str,
    nao: usize,
) -> Array2<Real> {
    let kao = read_direct_binary_fortran_array3(
        &dir.join(format!("{component}_kao_delta.bin")),
        nao,
        nao,
        1,
    );
    let mut matrix = Array2::<Real>::zeros((nao, nao));
    for j in 0..nao {
        for i in 0..nao {
            matrix[[i, j]] = kao[[i, j, 0]];
        }
    }
    matrix
}

fn direct_binary_component_matrix(
    dir: &std::path::Path,
    component: &str,
    basis: &BasisSet,
    overlap: &Array2<Real>,
    dipole: &ndarray::Array3<Real>,
    quadrupole: &ndarray::Array3<Real>,
) -> Array2<Real> {
    let potential = direct_binary_component_scalar_potential(dir, component, basis);
    let mut matrix = direct_binary_scalar_component_matrix(overlap, &potential);
    matrix += &direct_binary_multipole_component_matrix(dir, component, basis, dipole, quadrupole);
    matrix += &direct_binary_kao_component_matrix(dir, component, basis.nao);
    matrix
}

fn assert_component_stats(
    label: &str,
    matrix: &Array2<Real>,
    expected_frob: Real,
    expected_max: Real,
    expected_trace: Real,
    tol: Real,
) {
    let frob = matrix_frobenius(matrix.view());
    let max_abs = matrix_max_abs(matrix.view());
    let trace = (0..matrix.nrows()).map(|i| matrix[[i, i]]).sum::<Real>();
    let asym = max_matrix_antisymmetry(matrix.view());
    println!(
            "direct binary {label}: frob={frob:.16e} max={max_abs:.16e} trace={trace:.16e} asym={asym:.16e}"
        );
    assert!(
        (frob - expected_frob).abs() < tol,
        "{label} Frobenius mismatch: got {frob:e}, expected {expected_frob:e}"
    );
    assert!(
        (max_abs - expected_max).abs() < tol,
        "{label} max mismatch: got {max_abs:e}, expected {expected_max:e}"
    );
    assert!(
        (trace - expected_trace).abs() < tol,
        "{label} trace mismatch: got {trace:e}, expected {expected_trace:e}"
    );
    assert!(asym < 5.0e-13, "{label} matrix is not symmetric: {asym:e}");
}

fn direct_binary_fe3o4_maps_and_integrals() -> (
    BasisSet,
    Array2<Real>,
    ndarray::Array3<Real>,
    ndarray::Array3<Real>,
    std::path::PathBuf,
) {
    let dir = direct_binary_dump_dir();
    let fixture = fe3o4_fixed_density_fock_fixture();
    let nao = fixture.basis.nao;
    let overlap = read_direct_binary_fortran_array2(&dir.join("binary_ints_overlap.bin"), nao, nao);
    let dipole =
        read_direct_binary_fortran_array3(&dir.join("binary_ints_dipole.bin"), 3, nao, nao);
    let quadrupole =
        read_direct_binary_fortran_array3(&dir.join("binary_ints_quadrupole.bin"), 6, nao, nao);
    (fixture.basis, overlap, dipole, quadrupole, dir)
}

#[test]
#[cfg(feature = "binary-audit-tests")]
// Opt-in: requires TB_GXTB_BINARY_COMPONENT_DUMP_DIR from the xtb ptrace dumper
fn fe3o4_direct_binary_charge_component_matches_released_binary_semantics() {
    let dump_dir = direct_binary_dump_dir();
    let n = 43usize;
    let density = read_direct_binary_matrix(&dump_dir.join("binary_wfn_cycle_density.bin"), n);
    let fixture = fe3o4_restricted_fixture_from_density(density);

    let bin_qsh = read_direct_binary_vector(
        &dump_dir.join("binary_wfn_cycle_qsh.bin"),
        fixture.basis.nsh,
    );
    let bin_vsh =
        read_direct_binary_vector(&dump_dir.join("charge_vsh_delta.bin"), fixture.basis.nsh);

    let first_order = gxtb::charge::FirstOrder::from_gxtb_tables(
        &fixture.structure,
        &fixture.basis,
        &fixture.coordination_numbers,
    )
    .unwrap();
    let second_order = gxtb::charge::SecondOrder::from_gxtb_tables(
        &fixture.structure,
        &fixture.basis,
        &fixture.coordination_numbers,
    )
    .unwrap();
    let mut released_component_coulomb = second_order.effective_coulomb().clone();
    released_component_coulomb.charge.hubbard_screening = None;
    let mut released_component_cache = crate::coulomb::shell::shell_coulomb_cache(
        &released_component_coulomb,
        &fixture.structure,
        &fixture.basis,
    )
    .unwrap();
    let mut recovered_vsh = Array1::zeros(fixture.basis.nsh);
    released_component_cache
        .accumulate_potential_into(&bin_qsh, recovered_vsh.view_mut())
        .unwrap();
    recovered_vsh += &first_order
        .offsite_potential_from_kernel(&fixture.basis, released_component_cache.amat())
        .unwrap();
    let (v_frob, v_max, v_imax) = vector_residual_stats(recovered_vsh.view(), bin_vsh.view());
    println!(
            "direct binary charge potential recovered: frob={v_frob:.16e} max={v_max:.16e} imax={v_imax}"
        );
    assert!(
            v_frob < 5.0e-12 && v_max < 2.0e-12,
            "recovered binary charge shell potential mismatch: frob={v_frob:e} max={v_max:e} imax={v_imax}"
        );

    let overlap = read_direct_binary_matrix(&dump_dir.join("binary_ints_overlap.bin"), n);
    let recovered_fock = shell_scalar_fock_from_shell_potential_and_overlap(
        &fixture.basis,
        overlap.view(),
        recovered_vsh.view(),
    );
    let binary_fock = shell_scalar_fock_from_shell_potential_and_overlap(
        &fixture.basis,
        overlap.view(),
        bin_vsh.view(),
    );
    let (f_frob, f_max, f_imax) = residual_stats(recovered_fock.view(), binary_fock.view());
    println!(
            "direct binary charge Fock recovered: frob={f_frob:.16e} max={f_max:.16e} imax={f_imax:?} recovered_frob={:.16e} binary_frob={:.16e}",
            matrix_frobenius(recovered_fock.view()),
            matrix_frobenius(binary_fock.view()),
        );
    assert!(
            f_frob < 5.0e-12 && f_max < 2.0e-12,
            "recovered binary charge component matrix mismatch: frob={f_frob:e} max={f_max:e} imax={f_imax:?}"
        );
}

#[test]
#[cfg(feature = "binary-audit-tests")]
// Opt-in: requires TB_GXTB_BINARY_COMPONENT_DUMP_DIR from the xtb ptrace dumper
fn fe3o4_direct_binary_fourthorder_component_matches_released_shell_semantics() {
    let dump_dir = direct_binary_dump_dir();
    let n = 43usize;
    let density = read_direct_binary_matrix(&dump_dir.join("binary_wfn_cycle_density.bin"), n);
    let fixture = fe3o4_restricted_fixture_from_density(density);
    let bin_qsh = read_direct_binary_vector(
        &dump_dir.join("binary_wfn_cycle_qsh.bin"),
        fixture.basis.nsh,
    );
    let bin_vsh = read_direct_binary_vector(&dump_dir.join("tb4_vsh_delta.bin"), fixture.basis.nsh);

    let fourth =
        gxtb::charge::FourthOrder::from_gxtb_tables(&fixture.structure, &fixture.basis).unwrap();
    let recovered_vsh = fourth
        .shell_resolved_potential(&fixture.basis, bin_qsh.view())
        .unwrap();

    let (v_frob, v_max, v_imax) = vector_residual_stats(recovered_vsh.view(), bin_vsh.view());
    println!(
            "direct binary TB4 shell potential recovered: frob={v_frob:.16e} max={v_max:.16e} imax={v_imax} recovered_norm={:.16e} binary_norm={:.16e}",
            recovered_vsh.dot(&recovered_vsh).sqrt(),
            bin_vsh.dot(&bin_vsh).sqrt(),
        );
    assert!(
            v_frob < 5.0e-12 && v_max < 2.0e-12,
            "recovered binary TB4 shell potential mismatch: frob={v_frob:e} max={v_max:e} imax={v_imax}"
        );

    let overlap = read_direct_binary_matrix(&dump_dir.join("binary_ints_overlap.bin"), n);
    let recovered_fock = shell_scalar_fock_from_shell_potential_and_overlap(
        &fixture.basis,
        overlap.view(),
        recovered_vsh.view(),
    );
    let binary_fock = shell_scalar_fock_from_shell_potential_and_overlap(
        &fixture.basis,
        overlap.view(),
        bin_vsh.view(),
    );
    let (f_frob, f_max, f_imax) = residual_stats(recovered_fock.view(), binary_fock.view());
    assert!(
            f_frob < 5.0e-12 && f_max < 2.0e-12,
            "recovered binary TB4 component matrix mismatch: frob={f_frob:e} max={f_max:e} imax={f_imax:?}"
        );
}

#[test]
#[cfg(feature = "binary-audit-tests")]
// Opt-in: requires TB_GXTB_BINARY_COMPONENT_DUMP_DIR from the xtb ptrace dumper
fn fe3o4_direct_binary_thirdorder_pbc_gate_matches_zero_component() {
    let dump_dir = direct_binary_dump_dir();
    let n = 43usize;
    let density = read_direct_binary_matrix(&dump_dir.join("binary_wfn_cycle_density.bin"), n);
    let fixture = fe3o4_restricted_fixture_from_density(density);

    for field in ["vat", "vsh", "vao", "vdp", "vqp", "kao"] {
        let path = dump_dir.join(format!("tb3_twobody_{field}_delta.bin"));
        let values = fs::read(&path)
            .unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()));
        let mut norm2 = 0.0;
        let mut max_abs = 0.0;
        for chunk in values.chunks_exact(8) {
            let mut raw = [0u8; 8];
            raw.copy_from_slice(chunk);
            let value = Real::from_le_bytes(raw);
            norm2 += value * value;
            if value.abs() > max_abs {
                max_abs = value.abs();
            }
        }
        assert!(
            norm2.sqrt() < 1.0e-15 && max_abs < 1.0e-15,
            "binary TB3 field {field} was not zero: frob={:e} max={max_abs:e}",
            norm2.sqrt()
        );
    }
}

#[test]
#[cfg(feature = "binary-audit-tests")]
// Opt-in: requires TB_GXTB_DIRECT_BINARY_DUMP_DIR with the Fe3O4/PBC cycle-2 binary dump
fn fe3o4_direct_binary_aes_component_matches_released_vmp_semantics() {
    let (basis, overlap, dipole, quadrupole, dir) = direct_binary_fe3o4_maps_and_integrals();
    let aes = direct_binary_component_matrix(&dir, "aes", &basis, &overlap, &dipole, &quadrupole);
    assert_component_stats(
        "AES",
        &aes,
        4.4715568026127156e-1,
        1.2065836221206580e-1,
        1.5413175772787782e-1,
        2.0e-14,
    );

    let scalar_only = direct_binary_scalar_component_matrix(
        &overlap,
        &direct_binary_component_scalar_potential(&dir, "aes", &basis),
    );
    let vmp_only = &aes - &scalar_only;
    assert!(
        matrix_frobenius(vmp_only.view()) > 4.0e-1,
        "AES parity must include the dipole/quadrupole vmp part"
    );
}

#[test]
#[cfg(feature = "binary-audit-tests")]
// Opt-in: requires TB_GXTB_DIRECT_BINARY_DUMP_DIR with the Fe3O4/PBC cycle-2 binary dump
fn fe3o4_direct_binary_exchange_component_matches_released_kao_semantics() {
    let (basis, overlap, dipole, quadrupole, dir) = direct_binary_fe3o4_maps_and_integrals();
    let exchange =
        direct_binary_component_matrix(&dir, "exchange", &basis, &overlap, &dipole, &quadrupole);
    assert_component_stats(
        "exchange",
        &exchange,
        2.4381539554736253e-1,
        6.2393053682636990e-2,
        -1.2073132829318410e0,
        2.0e-14,
    );

    let scalar_only = direct_binary_scalar_component_matrix(
        &overlap,
        &direct_binary_component_scalar_potential(&dir, "exchange", &basis),
    );
    let kao_only = direct_binary_kao_component_matrix(&dir, "exchange", basis.nao);
    let without_kao_residual = matrix_frobenius((&exchange - &scalar_only).view());
    assert!(
        (without_kao_residual - matrix_frobenius(kao_only.view())).abs() < 1.0e-14,
        "exchange dense kao addend is not isolated correctly"
    );
    assert!(
        matrix_frobenius(kao_only.view()) > 1.5e-1,
        "exchange parity requires the dense kao addend"
    );
}

#[test]
#[cfg(feature = "binary-audit-tests")]
// Opt-in: requires TB_GXTB_DIRECT_BINARY_DUMP_DIR with the Fe3O4/PBC cycle-2 binary dump
fn fe3o4_direct_binary_exchange_generator_fields_reassemble_exchange_component() {
    let (basis, overlap, dipole, quadrupole, dir) = direct_binary_fe3o4_maps_and_integrals();
    let exchange_from_component =
        direct_binary_component_matrix(&dir, "exchange", &basis, &overlap, &dipole, &quadrupole);

    let exchange_vsh = read_direct_binary_vector(&dir.join("exchange_vsh_delta.bin"), basis.nsh);
    let recovered_scalar = shell_scalar_fock_from_shell_potential_and_overlap(
        &basis,
        overlap.view(),
        exchange_vsh.view(),
    );
    let recovered_kao = direct_binary_kao_component_matrix(&dir, "exchange", basis.nao);
    let recovered_generator_matrix = &recovered_scalar + &recovered_kao;

    let (frob, max_abs, imax) = residual_stats(
        recovered_generator_matrix.view(),
        exchange_from_component.view(),
    );
    println!(
            "direct binary exchange generator fields: frob={frob:.16e} max={max_abs:.16e} imax={imax:?} scalar_frob={:.16e} kao_frob={:.16e}",
            matrix_frobenius(recovered_scalar.view()),
            matrix_frobenius(recovered_kao.view())
        );
    assert!(
        frob < 5.0e-14 && max_abs < 5.0e-15,
        "exchange generator field reassembly mismatch: frob={frob:e} max={max_abs:e} imax={imax:?}"
    );

    let density = read_direct_binary_matrix(&dir.join("binary_wfn_cycle_density.bin"), basis.nao);
    let fixture = fe3o4_restricted_fixture_from_density(density);
    let (_, paper_exchange) = dense_exchange_energy_and_fock(
        DenseExchangeComponent::MfxPlusOfx,
        &fixture,
        &fixture.density_total,
    );
    let paper_residual = matrix_frobenius((&paper_exchange - &exchange_from_component).view());
    println!("paper MFX+OFX vs recovered binary exchange generator residual={paper_residual:.16e}");
    assert!(
        paper_residual > 1.0e-1,
        "paper MFX+OFX unexpectedly already equals the binary exchange generator"
    );
}

#[test]
#[cfg(feature = "binary-audit-tests")]
// Opt-in: requires TB_GXTB_DIRECT_BINARY_DUMP_DIR with the Fe3O4/PBC cycle-2 binary dump
fn fe3o4_direct_binary_d4_and_repulsion_components_match_scalar_vat_semantics() {
    let (basis, overlap, dipole, quadrupole, dir) = direct_binary_fe3o4_maps_and_integrals();
    let d4 = direct_binary_component_matrix(&dir, "d4", &basis, &overlap, &dipole, &quadrupole);
    assert_component_stats(
        "D4",
        &d4,
        4.6176966030493100e-3,
        1.2513761371701932e-3,
        -2.3976864936790030e-2,
        2.0e-15,
    );

    let repulsion =
        direct_binary_component_matrix(&dir, "repulsion", &basis, &overlap, &dipole, &quadrupole);
    assert_component_stats(
        "repulsion",
        &repulsion,
        3.8735312709627674e-3,
        1.2984113887903304e-3,
        -1.3002416612251008e-2,
        2.0e-15,
    );
}

#[test]
#[cfg(feature = "binary-audit-tests")]
// Opt-in: requires TB_GXTB_DIRECT_BINARY_DUMP_DIR with the Fe3O4/PBC cycle-2 binary dump
fn fe3o4_direct_binary_high_value_components_reassemble_binary_fock_update() {
    let (basis, overlap, dipole, quadrupole, dir) = direct_binary_fe3o4_maps_and_integrals();
    let nao = basis.nao;
    let h0 = read_direct_binary_fortran_array2(&dir.join("binary_ints_hamiltonian.bin"), nao, nao);
    let h1_after =
        read_direct_binary_fortran_array2(&dir.join("binary_after_addpot_h1.bin"), nao, nao);

    let mut component_sum = Array2::<Real>::zeros((nao, nao));
    for component in [
        "tb1",
        "charge",
        "aes",
        "tb3_twobody",
        "tb4",
        "d4",
        "exchange",
        "repulsion",
    ] {
        component_sum += &direct_binary_component_matrix(
            &dir,
            component,
            &basis,
            &overlap,
            &dipole,
            &quadrupole,
        );
    }

    let target = &h1_after - &h0;
    let (frob, max_abs, imax) = residual_stats(component_sum.view(), target.view());
    println!(
            "direct binary high-value component reassembly: frob={frob:.16e} max={max_abs:.16e} imax={imax:?} sum_frob={:.16e} target_frob={:.16e}",
            matrix_frobenius(component_sum.view()),
            matrix_frobenius(target.view())
        );
    assert!(
            frob < 2.0e-14 && max_abs < 2.0e-15,
            "direct binary component sum does not reassemble H1-H0: frob={frob:e} max={max_abs:e} imax={imax:?}"
        );
}
#[test]
fn gxtb_addanisotropich1_matrix_replays_released_binary_three_loop_contract() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Helium],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::from_atom_cgtos(
        &structure,
        vec![
            vec![Cgto {
                angular: 0,
                nprim: 1,
                exponents: vec![1.0],
                coefficients: vec![1.0],
                gamma: 0.0,
            }],
            vec![Cgto {
                angular: 0,
                nprim: 1,
                exponents: vec![1.2],
                coefficients: vec![1.0],
                gamma: 0.0,
            }],
        ],
    )
    .unwrap();

    let scalar_potential = array![0.4, -0.25];
    let scalar_integral = array![[1.0, 0.11], [0.11, 1.0]];
    let vector_potential = array![[0.3, -0.4, 0.5], [-0.2, 0.7, -0.6]];
    let vector_integrals = [
        array![[0.0, 0.21], [0.21, 0.0]],
        array![[0.0, -0.13], [-0.13, 0.0]],
        array![[0.0, 0.08], [0.08, 0.0]],
    ];
    let quadrupole_potential = array![
        [0.10, -0.20, 0.30, -0.40, 0.50, -0.60],
        [-0.05, 0.15, -0.25, 0.35, -0.45, 0.55]
    ];
    let quadrupole_integrals = [
        array![[0.0, 0.031], [0.031, 0.0]],
        array![[0.0, -0.027], [-0.027, 0.0]],
        array![[0.0, 0.019], [0.019, 0.0]],
        array![[0.0, -0.011], [-0.011, 0.0]],
        array![[0.0, 0.007], [0.007, 0.0]],
        array![[0.0, -0.005], [-0.005, 0.0]],
    ];

    let mut actual = Array2::zeros((basis.nao(), basis.nao()));
    apply_gxtb_addanisotropich1_matrix(
        &mut actual,
        &basis,
        GxtbAddAnisotropicH1MatrixSources {
            scalar_potential: Some(scalar_potential.view()),
            scalar_integral: Some(scalar_integral.view()),
            vector_potential: Some(vector_potential.view()),
            vector_integrals: Some(&vector_integrals),
            quadrupole_potential: Some(quadrupole_potential.view()),
            quadrupole_integrals: Some(&quadrupole_integrals),
        },
    )
    .unwrap();

    // The decompiled addanisotropich1_ loops are atom-pair half-sum
    // contractions.  This expected matrix deliberately replays the three
    // loops independently rather than relying on any H0-specific shortcut.
    let ao_atom = [0usize, 1usize];
    let mut expected = Array2::zeros((basis.nao(), basis.nao()));
    for row in 0..basis.nao() {
        for col in 0..basis.nao() {
            let row_atom = ao_atom[row];
            let col_atom = ao_atom[col];
            let mut value = 0.5
                * (scalar_potential[row_atom] + scalar_potential[col_atom])
                * scalar_integral[[row, col]];
            for component in 0..3 {
                value += 0.5
                    * (vector_potential[[row_atom, component]]
                        + vector_potential[[col_atom, component]])
                    * vector_integrals[component][[row, col]];
            }
            for component in 0..6 {
                value += 0.5
                    * (quadrupole_potential[[row_atom, component]]
                        + quadrupole_potential[[col_atom, component]])
                    * quadrupole_integrals[component][[row, col]];
            }
            expected[[row, col]] = value;
        }
    }
    expected = (&expected + &expected.t()) * 0.5;

    for ((row, col), value) in actual.indexed_iter() {
        assert!(
                (value - expected[[row, col]]).abs() <= 1.0e-15,
                "addanisotropich1 loop replay mismatch at ({row}, {col}): got {value:.16e}, expected {:.16e}",
                expected[[row, col]]
            );
    }
}

#[test]
fn gxtb_add_vmp_to_h1_callsites_are_dipole_then_quadrupole_not_spin_blocks() {
    let calls = gxtb_add_vmp_to_h1_released_rank_call_sites();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].call_address, GXTB_ADD_VMP_TO_H1_CALL_DIPOLE);
    assert_eq!(calls[0].add_pot_to_h1_symbol_offset, 0x410);
    assert_eq!(calls[0].rank, GxtbAddVmpToH1Rank::Dipole);
    assert_eq!(calls[0].components, 3);
    assert_eq!(calls[0].integral_descriptor_offset, 0xb0);
    assert_eq!(calls[0].potential_descriptor_offset, 0x110);

    assert_eq!(calls[1].call_address, GXTB_ADD_VMP_TO_H1_CALL_QUADRUPOLE);
    assert_eq!(calls[1].add_pot_to_h1_symbol_offset, 0x438);
    assert_eq!(calls[1].rank, GxtbAddVmpToH1Rank::Quadrupole);
    assert_eq!(calls[1].components, 6);
    assert_eq!(calls[1].integral_descriptor_offset, 0x120);
    assert_eq!(calls[1].potential_descriptor_offset, 0x180);
    assert_eq!(calls[0].packed_target, calls[1].packed_target);
}

#[test]
fn gxtb_h0_binary_anisotropy_wrapper_is_the_vector_addanisotropich1_loop() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Helium],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
    )
    .unwrap();
    let basis = BasisSet::from_atom_cgtos(
        &structure,
        vec![
            vec![Cgto {
                angular: 0,
                nprim: 1,
                exponents: vec![1.0],
                coefficients: vec![1.0],
                gamma: 0.0,
            }],
            vec![Cgto {
                angular: 0,
                nprim: 1,
                exponents: vec![1.2],
                coefficients: vec![1.0],
                gamma: 0.0,
            }],
        ],
    )
    .unwrap();

    let field = array![[0.3, -0.4, 0.5], [-0.2, 0.7, -0.6]];
    let dipole = [
        array![[0.0, 0.21], [0.21, 0.0]],
        array![[0.0, -0.13], [-0.13, 0.0]],
        array![[0.0, 0.08], [0.08, 0.0]],
    ];

    let mut wrapper = Array2::zeros((basis.nao(), basis.nao()));
    apply_gxtb_h0_anisotropy_field(&mut wrapper, &basis, field.view(), &dipole).unwrap();

    let mut generic = Array2::zeros((basis.nao(), basis.nao()));
    apply_gxtb_addanisotropich1_matrix(
        &mut generic,
        &basis,
        GxtbAddAnisotropicH1MatrixSources {
            vector_potential: Some(field.view()),
            vector_integrals: Some(&dipole),
            ..Default::default()
        },
    )
    .unwrap();

    for ((row, col), value) in wrapper.indexed_iter() {
        assert!(
            (value - generic[[row, col]]).abs() <= 1.0e-15,
            "H0 H1 wrapper should be the vector addanisotropich1 loop at ({row}, {col})"
        );
    }
}

#[test]
fn gxtb_h0_diatomic_scale_uses_binary_harmonic_sigma_pi_delta_average() {
    let carbon = 6usize;
    let sulfur = 16usize;
    for bond_type in [BondType::Sigma, BondType::Pi, BondType::Delta] {
        let channel = gxtb_diatomic_channel(bond_type);
        let lhs = gxtb_xtb_param_data::H0_DIAT_SCALE[carbon - 1][channel];
        let rhs = gxtb_xtb_param_data::H0_DIAT_SCALE[sulfur - 1][channel];
        let expected = if lhs == 0.0 || rhs == 0.0 {
            0.0
        } else {
            2.0 / (1.0 / lhs + 1.0 / rhs)
        };
        let actual = gxtb_h0_diatomic_scale(carbon, sulfur, bond_type).unwrap();
        assert!(
            (actual - expected).abs() <= 1.0e-15,
            "H0 diatomic-frame {bond_type:?} scale should use the recovered harmonic mean"
        );
    }
}
