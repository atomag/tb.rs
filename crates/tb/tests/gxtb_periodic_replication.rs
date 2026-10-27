//! Cell-representation invariants at fixed shell charges, without an SCF solve.
//! A replicated physical charge pattern has the same energy per original cell.
//! This separates image bookkeeping from electronic Brillouin-zone sampling.
use mctc::io::{read_poscar, CoordinateUnit, Lattice, Structure};
use serde_json::{json, Value};
use std::{fs::File, path::PathBuf};
use tb::{electronic::ElectronicState, xtb::gxtb::Model};

#[test]
#[ignore = "explicit table-derived asymptotic exchange diagnosis"]
fn exchange_kernel_asymptotic_probe() {
    use tb::xtb::gxtb::exchange::mulliken::{
        gxtb_mfx_reference_distances_from_tables, mfx_screened_gamma_from_effective_hardness,
        Kernel,
    };
    let kernel = Kernel::gxtb_2025_defaults();
    for name in ["liBcc", "graphite", "lic6"] {
        let s = fixture(name);
        let reference = gxtb_mfx_reference_distances_from_tables(&s).unwrap();
        for i in 0..s.natoms {
            for j in 0..=i {
                let r0 = reference[[i, j]];
                let beta =
                    kernel.screening_intercept + kernel.screening_reference_distance_slope * r0;
                let values = [10.0, 50.0, 100.0, 200.0].map(|r| {
                    mfx_screened_gamma_from_effective_hardness(r, r0, 1.0, kernel).unwrap()
                });
                println!("MFX_TAIL phase={name} i={i} j={j} r0={r0:.12e} beta={beta:.12e} values={values:?}");
            }
        }
    }
}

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
fn image_complete_tb1_self_strain_and_cn_match_energy_derivatives() {
    use mctc::io::{Element, PeriodicBoundary};
    use nalgebra::{Matrix3, Point3};
    use ndarray::{Array1, Array2, Array3};
    use tb::basis::BasisSet;
    use tb::xtb::gxtb::charge::Expansion;
    // One carbon has zero Cartesian force and a nonzero self-image virial.
    // A declared linear CN perturbation separately tests the hardness chain.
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
    let scalar = |strain: f64, cn_shift: f64| {
        let mut t = s.clone();
        t.lattice = Some(Lattice::new(
            s.lattice.as_ref().unwrap().vectors * (1.0 + strain),
        ));
        let mut owner = Expansion::from_gxtb_tables_with_translations(
            &t,
            &basis,
            &[2.7 + cn_shift],
            translations.view(),
        )
        .unwrap();
        let mut state = ElectronicState::new(&basis, &t).unwrap();
        state.qsh[0].assign(&q);
        owner.energy(&basis, &state).unwrap().first_order_offsite
    };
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
    for h in [1e-4, 5e-5] {
        let strain_fd = (scalar(h, 0.0) - scalar(-h, 0.0)) / (2.0 * h);
        let cn_fd = (scalar(0.0, h) - scalar(0.0, -h)) / (2.0 * h);
        println!(
            "SELF_DERIVATIVE h={h:e} strain_error={:e} cn_error={:e}",
            (strain_fd - sigma).abs(),
            (cn_fd - cn).abs()
        );
        assert!((strain_fd - sigma).abs() < 1e-8);
        assert!((cn_fd - cn).abs() < 1e-9);
    }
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
fn periodic_electronic_fock_is_the_derivative_of_the_same_energy() {
    use ndarray::Array2;
    use tb::xtb::{Gxtb, ScfOptions};
    let mut worst_fd = 0.0_f64;
    let mut worst_runtime = 0.0_f64;
    for name in ["liBcc", "graphite"] {
        for count in [1, 2] {
            let structure = repeated(&fixture(name), 0, count);
            let model = Model::from_gxtb_tables(&structure).unwrap();
            let prepared = model
                .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
                .unwrap();
            let b = &prepared.acp_basis;
            let s = &prepared.scf_integrals.overlap;
            let n = b.nao;
            // Deliberately nonstationary symmetric density. Perturbations preserve
            // Tr(P S), and all density-derived charges/multipoles are rebuilt.
            let p = Array2::from_shape_fn((n, n), |(i, j)| {
                if i == j {
                    0.35 + 0.01 * (i % 3) as f64
                } else {
                    0.001 * ((i + j + 1) as f64).sin()
                }
            });
            let mut direction =
                Array2::from_shape_fn((n, n), |(i, j)| ((i + j + 1) as f64).cos() / n as f64);
            let trace = (&direction * s).sum();
            let norm = s.diag().sum();
            for i in 0..n {
                direction[[i, i]] -= trace / norm;
            }
            assert!((&direction * s).sum().abs() < 1e-12);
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
            let calc = Gxtb::default().prepare(structure.clone()).unwrap();
            let runtime = calc
                .fixed_density_electronic_ledger(&state, &ScfOptions::default())
                .unwrap();
            let runtime_fock = &runtime.matrices.hamiltonian.as_ref().unwrap()[0];
            let mismatch = (&center.total_fock[0] - runtime_fock)
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f64, f64::max);
            worst_runtime = worst_runtime.max(mismatch);
            for h in [1e-4, 5e-5] {
                let plus = evaluate(&(&p + &(&direction * h)));
                let minus = evaluate(&(&p - &(&direction * h)));
                for (label, energy_plus, energy_minus, fock) in [
                    (
                        "eht",
                        plus.eeht.energy,
                        minus.eeht.energy,
                        &center.eeht.fock[0],
                    ),
                    (
                        "acp",
                        plus.eacp.energy,
                        minus.eacp.energy,
                        &center.eacp.fock[0],
                    ),
                    ("tb1", plus.e1.energy, minus.e1.energy, &center.e1.fock[0]),
                    ("tb2", plus.e2.energy, minus.e2.energy, &center.e2.fock[0]),
                    ("tb3", plus.e3.energy, minus.e3.energy, &center.e3.fock[0]),
                    ("tb4", plus.e4.energy, minus.e4.energy, &center.e4.fock[0]),
                    (
                        "aes",
                        plus.eaes.energy,
                        minus.eaes.energy,
                        &center.eaes.fock[0],
                    ),
                    (
                        "exchange",
                        plus.ekfock.energy,
                        minus.ekfock.energy,
                        &center.ekfock.fock[0],
                    ),
                    (
                        "total",
                        plus.total_energy,
                        minus.total_energy,
                        &center.total_fock[0],
                    ),
                ] {
                    let fd = (energy_plus - energy_minus) / (2.0 * h);
                    let analytic = (fock * &direction).sum();
                    let error = (fd - analytic).abs();
                    worst_fd = worst_fd.max(error);
                    println!("PERIODIC_DENSITY_DUALITY phase={name} count={count} h={h:e} component={label} fd={fd:e} analytic={analytic:e} error={error:e}");
                }
            }
        }
    }
    println!(
        "PERIODIC_DENSITY_DUALITY_SUMMARY finite_difference={worst_fd:e} runtime={worst_runtime:e}"
    );
    assert!(worst_fd < 2e-6);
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

#[test]
fn periodic_water_total_forces_and_stress_differentiate_the_acp_complete_energy() {
    use mctc::io::{Element, PeriodicBoundary};
    use nalgebra::{Matrix3, Point3};
    use tb::xtb::gxtb::GxtbCpuRootSearch;
    use tb::xtb::{Gxtb, ScfOptions};
    let s = Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(2.0, 2.0, 2.0),
            Point3::new(3.43, 3.11, 2.03),
            Point3::new(0.54, 3.08, 1.97),
        ],
    )
    .unwrap()
    .with_lattice(
        Lattice::new(Matrix3::new(14.0, 0.7, 0.2, 0.1, 14.5, 0.4, 0.2, 0.3, 15.0)),
        PeriodicBoundary::Bulk,
    );
    let controls = ScfOptions {
        energy_threshold: 1e-11,
        density_threshold: 1e-12,
        max_iterations: 250,
        ..ScfOptions::default()
    };
    // A derivative test requires a differentiable truncation. Retain the
    // preceding hard-cutoff failure in the evidence; use the declared smooth
    // policy at every center, displacement and strain, without changing SCF.
    let method = Gxtb::default()
        .with_dispersion_cutoff(
            tb::disp::d4::RealspaceCutoff {
                cn: 30.0,
                disp2: 50.0,
                disp3: 25.0,
            },
            [5.0, 5.0],
        )
        .unwrap();
    let energy = |v: Structure| {
        let mut search =
            GxtbCpuRootSearch::new_coherent(method.clone(), v, controls.clone()).unwrap();
        search.qualify_with_polish(250).unwrap();
        search.result().unwrap().total
    };
    let mut root =
        GxtbCpuRootSearch::new_coherent(method.clone(), s.clone(), controls.clone()).unwrap();
    root.qualify_with_polish(250).unwrap();
    let result = root.qualified_gradient_with_polish(250).unwrap();
    let raw = result.deformation_derivative.as_ref().unwrap();
    assert!(result.gradient.iter().any(|v| v.abs() > 1e-3));
    let h = 1e-4;
    let mut force_error = 0.0_f64;
    let mut strain_error = 0.0_f64;
    for atom in 0..s.natoms {
        for d in 0..3 {
            let mut plus = s.clone();
            let mut minus = s.clone();
            plus.positions[atom][d] += h;
            minus.positions[atom][d] -= h;
            force_error = force_error.max(
                ((energy(plus) - energy(minus)) / (2.0 * h) - result.gradient[[atom, d]]).abs(),
            );
        }
    }
    for h in [1e-4, 5e-5] {
        for a in 0..3 {
            for b in 0..3 {
                let values = [-1.0, 1.0].map(|sign| {
                    let mut v = s.clone();
                    let mut deformation = Matrix3::identity();
                    deformation[(a, b)] += sign * h;
                    v.lattice.as_mut().unwrap().vectors =
                        deformation * s.lattice.as_ref().unwrap().vectors;
                    for p in &mut v.positions {
                        p.coords = deformation * p.coords;
                    }
                    energy(v)
                });
                let fd = (values[1] - values[0]) / (2.0 * h);
                println!(
                    "ACP_STRAIN h={h:e} row={a} col={b} analytic={:.16e} fd={fd:.16e} error={:.8e}",
                    raw[[a, b]],
                    fd - raw[[a, b]]
                );
                strain_error = strain_error.max((fd - raw[[a, b]]).abs());
            }
        }
    }
    println!(
        "ACP_COMPLETE_PUBLIC_DERIVATIVES force_error={force_error:e} strain_error={strain_error:e}"
    );
    assert!(force_error < 2e-6);
    assert!(strain_error < 2e-5);
}

#[test]
#[ignore = "explicit molecular-limit comparison of finite and periodic Hamiltonians"]
fn periodic_dilute_molecular_limit_probe() {
    use mctc::io::{Element, PeriodicBoundary};
    use nalgebra::{Matrix3, Point3};
    use tb::xtb::gxtb::GxtbCpuRootSearch;
    use tb::xtb::{Gxtb, ScfOptions};
    let finite = Structure::new(
        vec![Element::Hydrogen; 2],
        vec![Point3::new(5.0, 5.0, 5.0), Point3::new(9.0, 5.0, 5.0)],
    )
    .unwrap();
    let controls = ScfOptions {
        energy_threshold: 1e-11,
        density_threshold: 1e-12,
        max_iterations: 250,
        ..ScfOptions::default()
    };
    let mut records = Vec::new();
    for length in [0.0, 30.0, 60.0, 120.0] {
        let structure = if length == 0.0 {
            finite.clone()
        } else {
            finite.clone().with_lattice(
                Lattice::new(Matrix3::identity() * length),
                PeriodicBoundary::Bulk,
            )
        };
        let mut search =
            GxtbCpuRootSearch::new_coherent(Gxtb::default(), structure, controls.clone()).unwrap();
        let outcome = (|| -> tb::error::Result<Value> {
            search.qualify_with_polish(250)?;
            let gradient = search.qualified_gradient_with_polish(250)?;
            let calc = search.calculation();
            let state = calc.state()?.unwrap();
            let ledger = calc.fixed_density_full_ledger(state, &controls)?;
            let geometry = calc.structure();
            let model = Model::from_gxtb_tables(geometry)?;
            let prepared = model
                .prepare_pre_scf_components_with_gxtb_defaults(geometry, geometry.total_charge)?;
            let parts = model.fixed_density_electronic_component_set_from_pre_scf_state(
                geometry,
                &prepared.acp_basis,
                &prepared.scf_integrals,
                &prepared.state,
                &prepared.one_electron,
                state.density[0].view(),
            )?;
            let component_energies = json!({"eht":parts.eeht.energy,"h1":parts.eh1_static.energy,
                "acp":parts.eacp.energy,"tb1":parts.e1.energy,"tb2":parts.e2.energy,
                "tb3":parts.e3.energy,"tb4":parts.e4.energy,"aes":parts.eaes.energy,
                "exchange":parts.ekfock.energy,"total":parts.total_energy});
            Ok(json!({"component_energies":component_energies,
                "one_electron":ledger.one_electron_hamiltonian.iter().copied().collect::<Vec<_>>(),
                "energy":gradient.energy.total,"electronic":gradient.energy.electronic,
                "classical":gradient.energy.pre_scf,"gradient":gradient.gradient.iter().copied().collect::<Vec<_>>(),
                "qat":state.qat.iter().map(|v|v.to_vec()).collect::<Vec<_>>(),
                "overlap":ledger.matrices.overlap.iter().copied().collect::<Vec<_>>(),
                "fock":ledger.matrices.hamiltonian.as_ref().unwrap().iter().map(|a|a.iter().copied().collect::<Vec<_>>()).collect::<Vec<_>>() }))
        })();
        records.push(json!({"cell_length_bohr":length,"qualified":outcome.is_ok(),"result":outcome.as_ref().ok(),
            "error":outcome.as_ref().err().map(|e|e.to_string())}));
    }
    println!("DILUTE_LIMIT {}", json!(records));
}

#[test]
#[ignore = "explicit protected thermal recovery and sampling diagnostic"]
fn sampled_thermal_recovery_probe() {
    use tb::xtb::gxtb::GxtbPeriodicSampling;
    use tb::xtb::{Gxtb, ScfOptions};
    let phase = std::env::var("GXTB_PROBE_PHASE").unwrap();
    let mesh: [usize; 3] = std::env::var("GXTB_PROBE_MESH")
        .unwrap()
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let spin = std::env::var("GXTB_PROBE_UNPAIRED")
        .unwrap()
        .parse()
        .unwrap();
    let kt: f64 = std::env::var("GXTB_PROBE_TEMPERATURE_HA")
        .unwrap()
        .parse()
        .unwrap();
    let grid = GxtbPeriodicSampling::new(&fixture(&phase), mesh, spin, 256).unwrap();
    let options = ScfOptions {
        energy_threshold: 1e-11,
        density_threshold: 1e-12,
        max_iterations: 250,
        ..ScfOptions::default()
    };
    let method = Gxtb::default()
        .with_dispersion_cutoff(
            tb::disp::d4::RealspaceCutoff {
                cn: 30.0,
                disp2: 50.0,
                disp3: 25.0,
            },
            [5.0, 5.0],
        )
        .unwrap();
    let mut search = grid.prepare(method, options).unwrap();
    let primary = search.solve_primary().map(|v| v.clone());
    if primary.as_ref().is_ok_and(|v| v.convergence.converged) {
        let _ = search.qualify_current();
    }
    let report = search.try_thermal_candidate(kt, 128, 250);
    let result = if search.certificate().is_some() {
        grid.finish(&mut search,250,1e-8).map(|v|json!({
            "energy_per_input_cell":v.energy_per_input_cell,"force_max":v.gradient_per_input_cell.iter().map(|v|v.abs()).fold(0.0_f64,f64::max),
            "density_translation_error":v.density_translation_error,
            "strain":v.deformation_derivative_per_input_cell.map(|v|v.iter().copied().collect::<Vec<_>>())}))
    } else {
        Err(tb::error::Error::Numerical(
            "no qualified target-temperature root".into(),
        ))
    };
    println!(
        "SAMPLED_THERMAL {}",
        json!({"phase":phase,"mesh":mesh,"kt_hartree":kt,
        "primary":format!("{primary:?}"),"report":format!("{report:?}"),"qualified":result.is_ok(),
        "result":result.as_ref().ok(),"error":result.as_ref().err().map(|e|e.to_string())})
    );
}

#[test]
#[ignore = "explicit finite-temperature occupation and sampling diagnostic"]
fn periodic_ensemble_probe() {
    use tb::xtb::gxtb::GxtbPeriodicSampling;
    use tb::xtb::{ElectronicTemperature, Gxtb, ScfOptions};
    let phase = std::env::var("GXTB_PROBE_PHASE").unwrap();
    let mesh: [usize; 3] = std::env::var("GXTB_PROBE_MESH")
        .unwrap()
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let spin = std::env::var("GXTB_PROBE_UNPAIRED")
        .unwrap()
        .parse()
        .unwrap();
    let kt: f64 = std::env::var("GXTB_PROBE_TEMPERATURE_HA")
        .unwrap()
        .parse()
        .unwrap();
    assert!(kt.is_finite() && kt > 0.0 && kt <= 0.01);
    let grid = GxtbPeriodicSampling::new(&fixture(&phase), mesh, spin, 256).unwrap();
    let mut options = ScfOptions {
        energy_threshold: 1e-11,
        density_threshold: 1e-12,
        max_iterations: 250,
        ..ScfOptions::default()
    };
    options.execution.range_i_enabled = false;
    let method = Gxtb::default()
        .with_dispersion_cutoff(
            tb::disp::d4::RealspaceCutoff {
                cn: 30.0,
                disp2: 50.0,
                disp3: 25.0,
            },
            [5.0, 5.0],
        )
        .unwrap();
    let mut primary = grid.prepare(method.clone(), options.clone()).unwrap();
    let mut calc = method
        .prepare(primary.calculation().structure().clone())
        .unwrap();
    options.electronic_temperature = ElectronicTemperature::explicit(kt).unwrap();
    let result = calc.energy(&options);
    let saved_warm_state = calc.state().unwrap().cloned();
    let state = saved_warm_state.as_ref();
    let occupations = state.map(|s| s.focc.iter().map(|v| v.to_vec()).collect::<Vec<_>>());
    let entropy_correction = occupations.as_ref().map(|spins| {
        kt * spins
            .iter()
            .flatten()
            .map(|&f| {
                assert!((0.0..=1.0).contains(&f));
                if f == 0.0 || f == 1.0 {
                    0.0
                } else {
                    f * f.ln() + (1.0 - f) * (1.0 - f).ln()
                }
            })
            .sum::<f64>()
    });
    let mut cooling_result = None;
    let zero_temperature_requalification = if result.as_ref().is_ok_and(|r| r.convergence.converged)
    {
        options.electronic_temperature = ElectronicTemperature::explicit(0.0).unwrap();
        let cooled = calc.energy(&options);
        cooling_result = Some(format!("{cooled:?}"));
        if cooled.as_ref().is_ok_and(|r| r.convergence.converged) {
            Some(format!(
                "{:?}",
                primary.try_candidate(
                    tb::xtb::gxtb::CpuRootSeed::Restart(calc.take_state().unwrap()),
                    None,
                    250
                )
            ))
        } else {
            None
        }
    } else {
        None
    };
    println!(
        "ENSEMBLE {}",
        json!({"phase":phase,"mesh":mesh,"kt_hartree":kt,
        "actual_warm_kt_hartree":state.map(|s|s.kt),
        "warm_orbital_energies":state.map(|s|s.emo.iter().map(|a|a.to_vec()).collect::<Vec<_>>()),
        "cooling_result":cooling_result,
        "zero_temperature_requalification":zero_temperature_requalification,
        "zero_temperature_selected_energy":primary.certificate().and_then(|_|primary.result().map(|r|r.total)),
        "zero_temperature_work":format!("{:?}",primary.work()),
        "result":format!("{result:?}"),"converged":result.as_ref().is_ok_and(|r|r.convergence.converged),
        "free_energy_hartree":result.as_ref().ok().map(|r|r.total),"negative_ts_hartree":entropy_correction,
        "energy_hartree":result.as_ref().ok().and_then(|r|entropy_correction.map(|ts|r.total-ts)),
        "populations":state.map(|s|s.nel.to_vec()),"occupations":occupations})
    );
}

#[test]
#[ignore = "explicit orbital-rotation recovery diagnostic with ordinary-SCF requalification"]
fn periodic_kdiis_recovery_probe() {
    use tb::xtb::gxtb::{CpuRootSeed, GxtbCpuRootSearch, GxtbPeriodicSampling};
    use tb::xtb::{Gxtb, ScfOptions};
    let phase = std::env::var("GXTB_PROBE_PHASE").unwrap();
    let mesh: [usize; 3] = std::env::var("GXTB_PROBE_MESH")
        .unwrap()
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let spin = std::env::var("GXTB_PROBE_UNPAIRED")
        .unwrap()
        .parse()
        .unwrap();
    let grid = GxtbPeriodicSampling::new(&fixture(&phase), mesh, spin, 256).unwrap();
    let options = ScfOptions {
        energy_threshold: 1e-11,
        density_threshold: 1e-12,
        max_iterations: 250,
        ..ScfOptions::default()
    };
    let method = Gxtb::default()
        .with_dispersion_cutoff(
            tb::disp::d4::RealspaceCutoff {
                cn: 30.0,
                disp2: 50.0,
                disp3: 25.0,
            },
            [5.0, 5.0],
        )
        .unwrap();
    let primary = grid.prepare(method.clone(), options.clone()).unwrap();
    let structure = primary.calculation().structure().clone();
    let mut calc = method.clone().prepare(structure.clone()).unwrap();
    let mut trial_options = options.clone();
    trial_options.kdiis.enabled = true;
    trial_options.execution.range_i_enabled = false;
    let trial = calc.energy(&trial_options);
    let mut ordinary = GxtbCpuRootSearch::new_coherent(method, structure, options).unwrap();
    let requalified = if trial.as_ref().is_ok_and(|r| r.convergence.converged) {
        Some(format!(
            "{:?}",
            ordinary.try_candidate(CpuRootSeed::Restart(calc.take_state().unwrap()), None, 250)
        ))
    } else {
        None
    };
    println!(
        "KDIIS_RECOVERY {}",
        json!({"phase":phase,"mesh":mesh,"trial":format!("{trial:?}"),"requalified":requalified})
    );
}

#[test]
#[ignore = "explicit source-pinned periodic sampling and electronic-state diagnostic"]
fn periodic_state_sampling_probe() {
    use tb::scf::ScfGxtbPeriodicPulay;
    use tb::xtb::gxtb::{CpuRootSeed, GxtbPeriodicSampling};
    use tb::xtb::{Gxtb, ScfOptions};
    let name = std::env::var("GXTB_PROBE_PHASE").expect("explicit phase");
    let mesh: [usize; 3] = std::env::var("GXTB_PROBE_MESH")
        .expect("explicit mesh")
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    assert!(mesh.iter().all(|n| *n > 0 && *n <= 8));
    let mut s = fixture(&name);
    let scale: f64 = std::env::var("GXTB_PROBE_SCALE")
        .unwrap_or_else(|_| "1".into())
        .parse()
        .unwrap();
    assert!(scale.is_finite() && scale > 0.5 && scale < 2.0);
    let deformation = nalgebra::Matrix3::from_diagonal(&nalgebra::Vector3::new(scale, scale, 1.0));
    s.lattice = Some(Lattice::new(
        deformation * s.lattice.as_ref().unwrap().vectors,
    ));
    for p in &mut s.positions {
        p.coords = deformation * p.coords;
    }
    let total_unpaired: usize = std::env::var("GXTB_PROBE_UNPAIRED")
        .expect("explicit supercell spin")
        .parse()
        .unwrap();
    let grid = GxtbPeriodicSampling::new(&s, mesh, total_unpaired, 256).unwrap();
    let moments = std::env::var("GXTB_PROBE_MOMENTS").ok().map(|value| {
        let local: Vec<f64> = value.split(',').map(|v| v.parse().unwrap()).collect();
        grid.repeat_initial_moments(&local).unwrap()
    });
    let options = ScfOptions {
        energy_threshold: 1e-11,
        density_threshold: 1e-12,
        max_iterations: 250,
        ..ScfOptions::default()
    };
    let method = Gxtb::default()
        .with_dispersion_cutoff(
            tb::disp::d4::RealspaceCutoff {
                cn: 30.0,
                disp2: 50.0,
                disp3: 25.0,
            },
            [5.0, 5.0],
        )
        .unwrap();
    let mut search = grid.prepare(method, options).unwrap();
    let mut trials = Vec::new();
    let primary = search.qualify_with_polish(250).err().map(|e| e.to_string());
    let policy = std::env::var("GXTB_PROBE_CANDIDATES").unwrap_or_else(|_| "none".into());
    assert!(matches!(policy.as_str(), "none" | "recovery" | "panel"));
    if policy != "none" {
        let attempt = search.recover_if_needed(250);
        trials.push(format!("configured_periodic_pulay: {attempt:?}"));
    }
    if policy == "panel" {
        for mixer in [None, Some(ScfGxtbPeriodicPulay::default())] {
            trials.push(format!(
                "zero_charge: {:?}",
                search.try_candidate(CpuRootSeed::ZeroCharge, mixer, 250)
            ));
        }
        if let Some(moments) = moments {
            for mixer in [None, Some(ScfGxtbPeriodicPulay::default())] {
                trials.push(format!(
                    "declared_moments: {:?}",
                    search.try_candidate(CpuRootSeed::MagneticMoments(moments.clone()), mixer, 250)
                ));
            }
        }
    }
    let selected = search.result().map(|r| r.total);
    let outcome=grid.finish(&mut search,250,1e-8).map(|r| json!({
        "energy_hartree":r.supercell.energy.total,"energy_per_original_cell":r.energy_per_input_cell,
        "nel_per_input_cell":r.electrons_per_input_cell,
        "density_translation_error":r.density_translation_error,"overlap_translation_error":r.overlap_translation_error,
        "gradient_max_hartree_per_bohr":r.gradient_per_input_cell.iter().map(|v|v.abs()).fold(0.0_f64,f64::max),
        "strain_derivative_per_input_cell":r.deformation_derivative_per_input_cell.map(|a|a.iter().copied().collect::<Vec<_>>())
    }));
    println!(
        "SAMPLING {}",
        json!({"phase":name,"mesh":mesh,"scale":scale,"atoms_per_cell":s.natoms,
        "declared_total_unpaired":total_unpaired,"candidate_policy":policy,"primary_error":primary,
        "selected_supercell_energy":selected,"qualified":outcome.is_ok(),"result":outcome.as_ref().ok(),
        "error":outcome.as_ref().err().map(|e|e.to_string()),"trials":trials,"work":format!("{:?}",search.work())})
    );
}
