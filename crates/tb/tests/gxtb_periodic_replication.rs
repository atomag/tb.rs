//! Cell-representation invariants at fixed shell charges, without an SCF solve.
//! A replicated physical charge pattern has the same energy per original cell.
//! This separates image bookkeeping from electronic Brillouin-zone sampling.
use mctc::io::{read_poscar, CoordinateUnit, Lattice, Structure};
use serde_json::{json, Value};
use std::{fs::File, path::PathBuf};
use tb::{electronic::ElectronicState, xtb::gxtb::Model};

fn fixture(name: &str) -> Structure {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives")
        .join(format!("{name}.poscar"));
    read_poscar(File::open(path).unwrap(), CoordinateUnit::Angstrom).unwrap()
}

fn repeated(s: &Structure, axis: usize, count: usize) -> Structure {
    assert!(axis < 3 && count > 0);
    let lattice = s.lattice.as_ref().unwrap();
    let mut result = s.clone();
    result.elements.clear();
    result.positions.clear();
    for image in 0..count {
        let translation = lattice.vectors.column(axis) * image as f64;
        result.elements.extend_from_slice(&s.elements);
        result
            .positions
            .extend(s.positions.iter().map(|r| r + translation));
    }
    result.natoms = result.elements.len();
    let mut vectors = lattice.vectors;
    vectors.set_column(axis, &(vectors.column(axis) * count as f64));
    result.lattice = Some(Lattice::new(vectors));
    result.total_charge *= count as f64;
    result.num_unpaired *= count;
    result
}

fn fixed_charge_ledger(s: &Structure) -> Value {
    let model = Model::from_gxtb_tables(s).unwrap();
    let components = model
        .prepare_pre_scf_components_with_gxtb_defaults(s, s.total_charge)
        .unwrap();
    let basis = &components.acp_basis;
    let mut owner = model
        .shell_tb_runtime_from_pre_scf_state(s, basis, &components.state)
        .unwrap();
    let mut state = ElectronicState::new(basis, s).unwrap();
    // Nonzero, atom-neutral shell polarization. No orbitals or SCF occupations
    // enter this exact interaction-level extensivity test.
    for atom in 0..s.natoms {
        assert!(basis.nsh_at[atom] >= 2);
        state.qsh[0][basis.ish_at[atom]] = 0.2;
        state.qsh[0][basis.ish_at[atom] + 1] = -0.2;
        state.qat[0][atom] = 0.0;
    }
    let energy = owner.energy(basis, &state).unwrap();
    let central = owner
        .second_order()
        .central_same_atom_kernel(basis)
        .unwrap();
    let explicit_image_potential = owner
        .first_order()
        .offsite_potential_from_periodic_kernel(basis, owner.second_order_cache().amat(), &central)
        .unwrap();
    let explicit_image_energy = owner
        .first_order()
        .offsite_energy_from_potential(state.qsh[0].view(), explicit_image_potential.view())
        .unwrap();
    json!({"natoms":s.natoms,"tb1_onsite":energy.first_order_onsite,
        "tb1_offsite":energy.first_order_offsite,"tb2":energy.second_order,
        "tb3":energy.third_order,"tb4":energy.fourth_order,
        "explicit_image_tb1_offsite":explicit_image_energy,
        "reference_shell_charges":owner.first_order().reference_shell_charge().to_vec()})
}

#[test]
fn frozen_charge_periodic_replication_is_extensive() {
    let mut worst = 0.0_f64;
    for name in ["liBcc", "graphite", "lic6"] {
        let original = fixture(name);
        let base = fixed_charge_ledger(&original);
        for axis in 0..3 {
            let expanded = fixed_charge_ledger(&repeated(&original, axis, 2));
            let mut deltas = serde_json::Map::new();
            for field in [
                "tb1_onsite",
                "tb1_offsite",
                "tb2",
                "tb3",
                "tb4",
                "explicit_image_tb1_offsite",
            ] {
                let delta = expanded[field].as_f64().unwrap() / 2.0 - base[field].as_f64().unwrap();
                deltas.insert(field.to_string(), json!(delta));
                if field != "explicit_image_tb1_offsite" {
                    worst = worst.max(delta.abs());
                }
            }
            println!(
                "REPLICATION {}",
                json!({"phase":name,"axis":axis,
                "base":base,"expanded":expanded,"deltas_hartree_per_original_cell":deltas})
            );
        }
    }
    assert!(
        worst < 1e-8,
        "fixed-charge periodic energy depends on cell representation: {worst:e} Ha"
    );
}

#[test]
fn image_complete_tb1_self_images_have_strain_and_cn_response() {
    use mctc::io::{Element, PeriodicBoundary};
    use nalgebra::{Matrix3, Point3};
    use ndarray::{Array1, Array2, Array3};
    use tb::basis::BasisSet;
    use tb::xtb::gxtb::charge::Expansion;
    // One carbon has zero Cartesian force and a nonzero self-image virial.
    let s = Structure::new(vec![Element::Carbon], vec![Point3::origin()])
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::new(6.0, 0.4, 0.0, 0.0, 6.4, 0.2, 0.0, 0.0, 7.0)),
            PeriodicBoundary::Bulk,
        );
    let basis = BasisSet::new_gfn2(&s).unwrap();
    let q = Array1::from_shape_fn(basis.nsh, |i| {
        if i == 0 {
            0.2
        } else if i == 1 {
            -0.2
        } else {
            0.0
        }
    });
    let qat = Array1::zeros(1);
    let translations = Array2::zeros((1, 3)); // TB3 is outside this TB1 test.
    let mut owner =
        Expansion::from_gxtb_tables_with_translations(&s, &basis, &[2.7], translations.view())
            .unwrap();
    let dcn = Array3::zeros((3, 1, 1));
    let dlattice = Array3::zeros((3, 3, 1));
    let response = owner
        .fixed_charge_explicit_gradient_with_cn_lattice_derivatives(
            &s,
            &basis,
            &[2.7],
            dcn.view(),
            dlattice.view(),
            qat.view(),
            q.view(),
        )
        .unwrap();
    let sigma = (0..3)
        .map(|a| response.first_order_offsite_sigma[[a, a]])
        .sum::<f64>();
    let cn = response.first_order_offsite_dedcn[0];
    assert!(
        sigma.abs() > 1e-6 && cn.abs() > 1e-7,
        "self-image test must be nonvacuous"
    );
    assert!(response.first_order_offsite.iter().all(|v| v.abs() < 1e-12));
}

#[test]
fn gamma_sector_folding_preserves_overlap_and_one_electron_hamiltonian() {
    let mut worst = 0.0_f64;
    for name in ["liBcc", "graphite", "lic6"] {
        let s = fixture(name);
        let model = Model::from_gxtb_tables(&s).unwrap();
        let base = model
            .prepare_pre_scf_components_with_gxtb_defaults(&s, s.total_charge)
            .unwrap();
        for (axis, count) in [(0, 2), (1, 2), (2, 2), (0, 3)] {
            let supercell = repeated(&s, axis, count);
            let model = Model::from_gxtb_tables(&supercell).unwrap();
            let large = model
                .prepare_pre_scf_components_with_gxtb_defaults(&supercell, supercell.total_charge)
                .unwrap();
            for (label, a, b) in [
                (
                    "eeqbc",
                    base.state.eeqbc_charges(),
                    large.state.eeqbc_charges(),
                ),
                (
                    "qeff",
                    base.state.qvszp_effective_charges(),
                    large.state.qvszp_effective_charges(),
                ),
                (
                    "h0_qeff",
                    base.state.h0_qvszp_effective_charges(),
                    large.state.h0_qvszp_effective_charges(),
                ),
                (
                    "cn_eeqbc",
                    base.state.coordination_numbers().eeqbc(),
                    large.state.coordination_numbers().eeqbc(),
                ),
                (
                    "cn_basis",
                    base.state.coordination_numbers().qvszp(),
                    large.state.coordination_numbers().qvszp(),
                ),
                (
                    "cn_internal",
                    base.state.coordination_numbers().internal(),
                    large.state.coordination_numbers().internal(),
                ),
            ] {
                let error = b
                    .iter()
                    .enumerate()
                    .map(|(i, v)| (v - a[i % a.len()]).abs())
                    .fold(0.0_f64, f64::max);
                println!("DESCRIPTOR phase={name} axis={axis} repeat={count} channel={label} max_error={error:e}");
                assert!(
                    error < 1e-8,
                    "replication changed {label} for {name}: {error:e}"
                );
            }
            for (label, a, b) in [
                (
                    "overlap",
                    &base.scf_integrals.overlap,
                    &large.scf_integrals.overlap,
                ),
                (
                    "h0",
                    &base.one_electron.hamiltonian,
                    &large.one_electron.hamiltonian,
                ),
            ] {
                let n = a.nrows();
                assert_eq!(b.dim(), (count * n, count * n));
                let mut error = 0.0_f64;
                for i in 0..n {
                    for j in 0..n {
                        let mut sum = 0.0;
                        for r in 0..count {
                            for t in 0..count {
                                sum += b[[r * n + i, t * n + j]];
                            }
                        }
                        error = error.max((sum / (count as f64) - a[[i, j]]).abs());
                    }
                }
                println!("FOLDING phase={name} axis={axis} repeat={count} matrix={label} max_error={error:e}");
                worst = worst.max(error);
            }
        }
    }
    assert!(
        worst < 1e-8,
        "Gamma-sector folding changed the operator: {worst:e}"
    );
}
#[test]
fn periodic_electronic_fock_matches_runtime_fock() {
    use ndarray::Array2;
    use tb::xtb::{Gxtb, ScfOptions};
    let mut worst_runtime = 0.0_f64;
    for name in ["liBcc", "graphite"] {
        for count in [1, 2] {
            let structure = repeated(&fixture(name), 0, count);
            let mut model = Model::from_gxtb_tables(&structure).unwrap();
            model.set_gamma_exchange_truncation(Some(tb::xtb::gxtb::GammaExchangeTruncation::new(1.5, 2.0).unwrap()));
            let prepared = model
                .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
                .unwrap();
            let b = &prepared.acp_basis;
            let n = b.nao;
            let p = Array2::from_shape_fn((n, n), |(i, j)| {
                if i == j {
                    0.35 + 0.01 * (i % 3) as f64
                } else {
                    0.001 * ((i + j + 1) as f64).sin()
                }
            });
            let evaluate = |density: &Array2<f64>| {
                model
                    .fixed_density_electronic_component_set_from_pre_scf_state(
                        &structure,
                        b,
                        &prepared.scf_integrals,
                        &prepared.state,
                        &prepared.one_electron,
                        density.view(),
                    )
                    .unwrap()
            };
            let center = evaluate(&p);
            let state = model
                .fixed_density_wavefunction_from_density_channels(
                    &structure,
                    b,
                    &prepared.scf_integrals,
                    &[p.clone()],
                )
                .unwrap();
            let calc = Gxtb::default().with_gamma_exchange_truncation(1.5, 2.0).unwrap().prepare(structure.clone()).unwrap();
            let runtime = calc
                .fixed_density_electronic_ledger(&state, &ScfOptions::default())
                .unwrap();
            let runtime_fock = &runtime.matrices.hamiltonian.as_ref().unwrap()[0];
            let mismatch = (&center.total_fock[0] - runtime_fock)
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f64, f64::max);
            worst_runtime = worst_runtime.max(mismatch);
        }
    }
    assert!(worst_runtime < 1e-10);
}

#[test]
fn physical_periodic_acp_forward_retains_the_molecular_limit() {
    use mctc::io::{Element, PeriodicBoundary};
    use nalgebra::{Matrix3, Point3};
    let finite = Structure::new(
        vec![Element::Hydrogen; 2],
        vec![Point3::new(5.0, 5.0, 5.0), Point3::new(9.0, 5.0, 5.0)],
    )
    .unwrap();
    let periodic = finite.clone().with_lattice(
        Lattice::new(Matrix3::identity() * 80.0),
        PeriodicBoundary::Bulk,
    );
    let matrices = [&finite, &periodic].map(|s| {
        Model::from_gxtb_tables(s)
            .unwrap()
            .prepare_pre_scf_components_with_gxtb_defaults(s, s.total_charge)
            .unwrap()
            .one_electron
            .h_acp
    });
    assert!(matrices[0].iter().any(|v| v.abs() > 0.01));
    let error = (&matrices[0] - &matrices[1])
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    println!("ACP_MOLECULAR_LIMIT matrix_error={error:e}");
    assert!(error < 1e-10);
}
