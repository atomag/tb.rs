//! Diagnostic decomposition of g-xTB Li/graphite insertion energies.
//! Ignored: process success is never a voltage acceptance certificate.
use mctc::io::{read_poscar, CoordinateUnit, Structure};
use serde_json::json;
use std::{fs::File, path::PathBuf};
use tb::xtb::gxtb::{GxtbPeriodicSampling, Model};
use tb::xtb::{Gxtb, ScfOptions};

#[path = "support/gxtb_voltage_stability.rs"]
mod orbital_stability;

fn phase_structure(name: &str) -> Structure {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives")
        .join(format!("{name}.poscar"));
    read_poscar(File::open(path).unwrap(), CoordinateUnit::Angstrom).unwrap()
}

fn summarize(values: &[f64]) -> serde_json::Value {
    if values.is_empty() {
        return serde_json::Value::Null;
    }
    json!({
        "count":values.len(),
        "finite":values.iter().all(|v| v.is_finite()),
        "mean":values.iter().sum::<f64>() / values.len() as f64,
        "range":[
            values.iter().copied().fold(f64::INFINITY, f64::min),
            values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        ]
    })
}

// Counts every Li/C atom by element, including interleaved supercell copies.
// qsh[0] = n0 - population; qsh[1] = -(population_alpha-population_beta).
fn population_diagnostics(
    structure: &Structure,
    state: &tb::electronic::ElectronicState,
    overlap: &ndarray::Array2<f64>,
) -> serde_json::Value {
    let mut elements = serde_json::Map::new();
    for &element in &structure.elements {
        if elements.contains_key(element.symbol()) {
            continue;
        }
        let atoms = structure
            .elements
            .iter()
            .enumerate()
            .filter_map(|(atom, &e)| (e == element).then_some(atom))
            .collect::<Vec<_>>();
        let shell_lists = atoms
            .iter()
            .map(|&atom| {
                state
                    .shell_to_atom
                    .iter()
                    .enumerate()
                    .filter_map(|(shell, &owner)| (owner == atom).then_some(shell))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut shells = Vec::new();
        for local in 0..shell_lists.first().map_or(0, Vec::len) {
            let indices = shell_lists
                .iter()
                .map(|list| list[local])
                .collect::<Vec<_>>();
            let reference = indices
                .iter()
                .map(|&shell| state.n0sh[shell])
                .collect::<Vec<_>>();
            let charge = indices
                .iter()
                .map(|&shell| state.qsh[0][shell])
                .collect::<Vec<_>>();
            let population = reference
                .iter()
                .zip(&charge)
                .map(|(n0, q)| n0 - q)
                .collect::<Vec<_>>();
            let spin_population = (state.nspin == 2).then(|| {
                let values = indices
                    .iter()
                    .map(|&shell| -state.qsh[1][shell])
                    .collect::<Vec<_>>();
                summarize(&values)
            });
            shells.push(json!({
                "local_shell":local, "reference_occupation":summarize(&reference),
                "charge":summarize(&charge), "population":summarize(&population),
                "spin_population_alpha_minus_beta":spin_population
            }));
        }
        let charges = atoms
            .iter()
            .map(|&atom| state.qat[0][atom])
            .collect::<Vec<_>>();
        let spin_charges = state
            .qat
            .iter()
            .map(|channel| summarize(&atoms.iter().map(|&atom| channel[atom]).collect::<Vec<_>>()))
            .collect::<Vec<_>>();
        elements.insert(
            element.symbol().to_owned(),
            json!({
                "atom_count":atoms.len(), "atom_indices":atoms, "charge":summarize(&charges),
                "charge_channels":spin_charges, "shells":shells
            }),
        );
    }

    // Independent dense contraction catches stale charges and repeated image spans.
    let mut raw = vec![vec![0.0; state.n0sh.len()]; state.density.len()];
    for (spin, density) in state.density.iter().enumerate() {
        for mu in 0..overlap.nrows() {
            for nu in 0..overlap.ncols() {
                raw[spin][state.ao_to_shell[mu]] += density[[mu, nu]] * overlap[[nu, mu]];
            }
        }
    }
    let electron_counts = raw
        .iter()
        .map(|channel| channel.iter().sum::<f64>())
        .collect::<Vec<_>>();
    let mut shell_error = vec![0.0_f64; state.nspin];
    let mut atom_error = vec![0.0_f64; state.nspin];
    for spin in 0..state.nspin {
        let mut atom_charges = vec![0.0; structure.natoms];
        for shell in 0..state.n0sh.len() {
            let expected = if spin == 0 {
                state.n0sh[shell] - raw.iter().map(|channel| channel[shell]).sum::<f64>()
            } else {
                raw[1][shell] - raw[0][shell]
            };
            shell_error[spin] = shell_error[spin].max((expected - state.qsh[spin][shell]).abs());
            atom_charges[state.shell_to_atom[shell]] += expected;
        }
        for (atom, expected) in atom_charges.iter().enumerate() {
            atom_error[spin] = atom_error[spin].max((expected - state.qat[spin][atom]).abs());
        }
    }
    let finite = state
        .density
        .iter()
        .all(|p| p.iter().all(|v| v.is_finite()))
        && overlap.iter().all(|v| v.is_finite())
        && state.qat.iter().all(|q| q.iter().all(|v| v.is_finite()))
        && state.qsh.iter().all(|q| q.iter().all(|v| v.is_finite()));
    json!({
        "finite":finite, "elements":elements,
        "electron_count_trace_ps_by_density_channel":electron_counts,
        "reference_electrons":state.n0sh.iter().sum::<f64>(),
        "target_electrons":state.nocc,
        "total_charge_channels":state.qat.iter().map(|q| q.sum()).collect::<Vec<_>>(),
        "max_scalar_shell_charge_error":finite.then_some(shell_error),
        "max_scalar_atomic_charge_error":finite.then_some(atom_error)
    })
}

#[test]
fn supercell_population_report_filters_each_element() {
    use mctc::io::Element;
    use nalgebra::Point3;
    use ndarray::{arr1, Array2};
    let structure = Structure::new(
        vec![Element::Lithium, Element::C, Element::Lithium, Element::C],
        (0..4).map(|i| Point3::new(i as f64, 0.0, 0.0)).collect(),
    )
    .unwrap();
    // Synthetic reporting input makes accidental inclusion of the second Li visible.
    let mut state = tb::electronic::ElectronicState::default();
    state.n0at = vec![1.0, 4.0, 1.0, 4.0];
    state.n0sh = state.n0at.clone();
    state.nocc = 9.6;
    state.ao_to_shell = vec![0, 1, 2, 3];
    state.shell_to_atom = vec![0, 1, 2, 3];
    state.qat = vec![arr1(&[0.4, -0.2, 0.6, -0.4])];
    state.qsh = state.qat.clone();
    state.density = vec![Array2::from_diag(&arr1(&[0.6, 4.2, 0.4, 4.4]))];
    let overlap = Array2::eye(4);
    let report = population_diagnostics(&structure, &state, &overlap);
    assert_eq!(report["elements"]["Li"]["atom_count"], 2);
    assert_eq!(report["elements"]["C"]["atom_count"], 2);
    assert!((report["elements"]["Li"]["charge"]["mean"].as_f64().unwrap() - 0.5).abs() < 1e-14);
    assert!((report["elements"]["C"]["charge"]["mean"].as_f64().unwrap() + 0.3).abs() < 1e-14);
    assert!(
        (report["elements"]["C"]["shells"][0]["population"]["mean"]
            .as_f64()
            .unwrap()
            - 4.3)
            .abs()
            < 1e-14
    );
    assert!(
        report["max_scalar_atomic_charge_error"][0]
            .as_f64()
            .unwrap()
            < 1e-14
    );
    state.density[0][[0, 0]] = f64::NAN;
    let invalid = population_diagnostics(&structure, &state, &overlap);
    assert_eq!(invalid["finite"], false);
    assert!(invalid["max_scalar_shell_charge_error"].is_null());
}

#[test]
#[ignore = "phase energy components; additional physical and sampling qualification required"]
fn phase_energy_components_diagnostic() {
    let name = std::env::var("GXTB_VOLT_PHASE").unwrap_or_else(|_| "graphite".into());
    let mesh: [usize; 3] = std::env::var("GXTB_VOLT_MESH")
        .unwrap_or_else(|_| "1,1,1".into())
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    assert!(mesh.iter().all(|&x| x > 0 && x <= 4));
    let copies: usize = mesh.iter().product();
    let unpaired = if matches!(name.as_str(), "lic6" | "lic12") && copies % 2 == 1 {
        1
    } else {
        0
    };
    let grid = GxtbPeriodicSampling::new(&phase_structure(&name), mesh, unpaired, 256).unwrap();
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
    let mut qualified = search
        .qualify_with_polish(250)
        .map(|_| ())
        .map_err(|e| e.to_string());
    let initial_qualification_error = qualified.as_ref().err().cloned();
    let mut recovery = None;
    if qualified.is_err() && matches!(name.as_str(), "lic6" | "lic12") {
        let report = search.try_thermal_candidate(0.001, 128, 250);
        recovery = Some(format!("{report:?}"));
        if search.certificate().is_some() {
            qualified = Ok(());
        }
    }
    if qualified.is_err() {
        let calc = search.calculation();
        let last_available_state = match (calc.state(), calc.overlap()) {
            (Ok(Some(state)), Ok(overlap)) => json!({
                "available":true, "certified":false,
                "populations":population_diagnostics(calc.structure(), state, overlap),
                "nspin":state.nspin, "nel":state.nel, "temperature":state.kt,
                "occupations":state.focc.iter().map(|f| f.sum()).collect::<Vec<_>>()
            }),
            (Ok(None), _) => json!({"available":false}),
            (Err(error), _) | (_, Err(error)) => {
                json!({"available":false,"error":error.to_string()})
            }
        };
        println!(
            "VOLT_COMPONENT {}",
            json!({"phase":name,"mesh":mesh,"qualified":false,"error":qualified.err(),
                "initial_qualification_error":initial_qualification_error,
                "recovery":recovery,"last_available_state":last_available_state})
        );
        return;
    }
    let calc = search.calculation();
    let state = calc.state().unwrap().unwrap();
    let structure = calc.structure();
    let model = Model::from_gxtb_tables(structure).unwrap();
    let p = model
        .prepare_pre_scf_components_with_gxtb_defaults(structure, structure.total_charge)
        .unwrap();
    let c = model
        .fixed_density_electronic_component_set_from_wavefunction_pre_scf_state(
            structure,
            &p.acp_basis,
            &p.scf_integrals,
            &p.state,
            &p.one_electron,
            state,
        )
        .unwrap();
    let e = search.result().unwrap();
    let range = |values: &ndarray::Array1<f64>| -> [f64; 2] {
        [
            values.iter().copied().fold(f64::INFINITY, f64::min),
            values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        ]
    };
    let block = |values: &ndarray::Array1<f64>| -> f64 { values.sum() };
    let populations = population_diagnostics(structure, state, calc.overlap().unwrap());
    let li_charge = populations["elements"]["Li"]["charge"]["mean"].as_f64();
    let carbon_mean_charge = populations["elements"]["C"]["charge"]["mean"].as_f64();
    println!(
        "VOLT_COMPONENT {}",
        json!({
            "phase":name, "mesh":mesh, "qualified":true, "natom":structure.natoms,
            "derivative_and_translation_check_requested":std::env::var("GXTB_VOLT_FINISH").as_deref() == Ok("1"),
            "occupied_virtual_stability_probe_requested":std::env::var("GXTB_VOLT_STABILITY").as_deref() == Ok("1"),
            "electronic_root_certificate":search.certificate().map(|certificate| format!("{certificate:?}")),
            "initial_qualification_error":initial_qualification_error,
            "recovery": recovery,
            "populations":populations,
            "lithium_mulliken_charge":li_charge,"mean_carbon_mulliken_charge":carbon_mean_charge,
            "spin":state.nspin,"nel":state.nel,
            "electronic_temperature":state.kt,
            "occupations":state.focc.iter().map(block).collect::<Vec<_>>(),
            "charge_range":state.qat.iter().map(range).collect::<Vec<_>>(),
            "shell_charge_range":state.qsh.iter().map(range).collect::<Vec<_>>(),
            "orbital_range_hartree":state.emo.iter().map(range).collect::<Vec<_>>(),
            "energies_hartree_per_supercell":{
                "total":e.total,"pre_scf":e.pre_scf,"electronic":e.electronic,
                "component_sum":c.total_energy,
                "eht":c.eeht.energy,
                "h1_static":c.eh1_static.energy,
                "acp":c.eacp.energy,
                "tb1":c.e1.energy,"tb2":c.e2.energy,
                "tb3":c.e3.energy,"tb4":c.e4.energy,
                "aes":c.eaes.energy,
                "spin":c.espin.energy,
                "mfx":c.emfx.energy,
                "ofx":c.eofx.energy,
                "combined_exchange":c.ekfock.energy,
            }
        })
    );


    if std::env::var("GXTB_VOLT_EXCHANGE_ABLATE").as_deref() == Ok("1") {
        use tb::audit::exchange::{
            gxtb_kfock_default_parameter_table, mfx_energy_from_fock,
            GxtbKfockDenseFock, GxtbKfockLocalCorrectionScales,
        };

        // Hold geometry, S, P, and live shell charges fixed. Independently
        // ablate gamma, BO, onsite-FX, and onsite-RI inputs in the KFOCK owner.
        let basis = &p.acp_basis;
        let overlap = calc.overlap().unwrap();
        let table = gxtb_kfock_default_parameter_table(structure, basis).unwrap();
        let reference_scales =
            GxtbKfockLocalCorrectionScales::from_gxtb_tables(structure, basis).unwrap();
        let run = |gamma_scale: f64, scales: &GxtbKfockLocalCorrectionScales| -> f64 {
            let mut scaled = table.clone();
            scaled.density.mapv_inplace(|x| gamma_scale * x);
            let kernel = GxtbKfockDenseFock::from_gxtb_tables_and_shell_charges(
                structure,
                basis,
                state.qsh[0].view(),
            )
            .unwrap()
            .with_parameter_table(scaled)
            .with_local_correction_scales_for_audit(scales.clone());
            state
                .density
                .iter()
                .map(|density| {
                    let fock = kernel
                        .fock_matrix_for_density_with_nspin(
                            structure,
                            basis,
                            overlap.view(),
                            density.view(),
                            state.nspin,
                        )
                        .unwrap();
                    mfx_energy_from_fock(fock.view(), density.view()).unwrap()
                })
                .sum()
        };
        let gamma_zero = run(0.0, &reference_scales);
        let gamma_half = run(0.5, &reference_scales);
        let gamma_full = run(1.0, &reference_scales);
        let linearity_error = gamma_half - 0.5 * (gamma_zero + gamma_full);

        let mut without_bo = reference_scales.clone();
        without_bo.atom_bond_order_damping_matrix.fill(0.0);
        let no_bo = run(0.0, &without_bo);

        let mut without_bo_diag = reference_scales.clone();
        for i in 0..structure.natoms {
            without_bo_diag.atom_bond_order_damping_matrix[[i, i]] = 0.0;
        }
        let no_bo_diag = run(0.0, &without_bo_diag);
        let mut without_bo_offsite = reference_scales.clone();
        for i in 0..structure.natoms {
            for j in 0..structure.natoms {
                if i != j {
                    without_bo_offsite.atom_bond_order_damping_matrix[[i, j]] = 0.0;
                }
            }
        }
        let no_bo_offsite = run(0.0, &without_bo_offsite);

        // Experimental finite-pair WS BO candidate; this uses an independent
        // bounded exhaustive closest-image search for these graphite fixtures.
        // It is an audit hypothesis, separate from production and from the
        // full image-resolved BO density contraction.
        let refs = tb::audit::exchange::gxtb_mfx_reference_distances_from_tables(structure)
            .unwrap();
        let parameters = tb::audit::exchange::gxtb_mfx_atom_parameters_from_tables(structure)
            .unwrap();
        let strengths =
            tb::audit::exchange::gxtb_bocorr_pair_strength_from_atom_parameters(&parameters)
                .unwrap();
        let radii =
            tb::audit::exchange::gxtb_bocorr_pair_radius_from_atom_parameters(&parameters)
                .unwrap();
        let lattice = structure.lattice.as_ref().unwrap().vectors;
        let inverse = lattice.try_inverse().unwrap();
        let mut ws_bo = reference_scales.clone();
        ws_bo.atom_bond_order_damping_matrix.fill(0.0);
        for i in 0..structure.natoms {
            for j in 0..i {
                let delta = structure.positions[i] - structure.positions[j];
                let mut fractional = inverse * delta;
                fractional.apply(|x| *x -= x.round());
                let mut best2 = f64::INFINITY;
                for x in -3..=3 {
                    for y in -3..=3 {
                        for z in -3..=3 {
                            let v = lattice * (fractional
                                - nalgebra::Vector3::new(x as f64, y as f64, z as f64));
                            best2 = best2.min(v.norm_squared());
                        }
                    }
                }
                let r = best2.sqrt();
                let x = 1.889_726_124_620_440_4 / refs[[i, j]] * (r - radii[[i, j]]);
                let value = 0.5 * strengths[[i, j]] * libm::erfc(x);
                ws_bo.atom_bond_order_damping_matrix[[i, j]] = value;
                ws_bo.atom_bond_order_damping_matrix[[j, i]] = value;
            }
        }
        let ws_bo_candidate_zero_gamma = run(0.0, &ws_bo);
        let ws_bo_candidate_contribution = ws_bo_candidate_zero_gamma - no_bo;

        let mut without_fx = reference_scales.clone();
        without_fx.onsite_fock_exchange_tensor.fill(0.0);
        let no_fx = run(0.0, &without_fx);

        let mut without_ri = reference_scales.clone();
        without_ri.onsite_rotational_invariance_tensor.fill(0.0);
        let no_ri = run(0.0, &without_ri);

        let mut without_local = reference_scales.clone();
        without_local.atom_bond_order_damping_matrix.fill(0.0);
        without_local.onsite_fock_exchange_tensor.fill(0.0);
        without_local.onsite_rotational_invariance_tensor.fill(0.0);
        let no_local = run(0.0, &without_local);

        let bo_contribution = gamma_zero - no_bo;
        let bo_self_image_contribution = gamma_zero - no_bo_diag;
        let bo_offsite_contribution = gamma_zero - no_bo_offsite;
        let bo_partition_error = bo_contribution - bo_self_image_contribution - bo_offsite_contribution;
        let fx_contribution = gamma_zero - no_fx;
        let ri_contribution = gamma_zero - no_ri;
        let local_linearity_error = (gamma_zero - no_local)
            - (bo_contribution + fx_contribution + ri_contribution);
        let bo = &reference_scales.atom_bond_order_damping_matrix;
        let bo_diagonal_mean = (0..structure.natoms)
            .map(|i| bo[[i, i]])
            .sum::<f64>() / structure.natoms as f64;
        let bo_max = bo.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        println!(
            "VOLT_EXCHANGE_ABLATION {}",
            json!({
                "phase": name,
                "mesh": mesh,
                "natom": structure.natoms,
                "gamma_zero_KFOCK_Ha": gamma_zero,
                "gamma_half_KFOCK_Ha": gamma_half,
                "gamma_full_KFOCK_Ha": gamma_full,
                "WS_gamma_contribution_Ha": gamma_full - gamma_zero,
                "other_KFOCK_Ha": gamma_zero,
                "BO_contribution_Ha": bo_contribution,
                "BO_self_image_contribution_Ha": bo_self_image_contribution,
                "BO_offsite_contribution_Ha": bo_offsite_contribution,
                "BO_partition_error_Ha": bo_partition_error,
                "WS_BO_candidate_contribution_Ha": ws_bo_candidate_contribution,
                "WS_BO_candidate_zero_gamma_KFOCK_Ha": ws_bo_candidate_zero_gamma,
                "WS_BO_candidate_full_gamma_KFOCK_Ha": ws_bo_candidate_zero_gamma + gamma_full - gamma_zero,
                "onsite_FX_tensor_contribution_Ha": fx_contribution,
                "onsite_RI_tensor_contribution_Ha": ri_contribution,
                "all_three_local_zero_energy_Ha": no_local,
                "local_components_linearity_error_Ha": local_linearity_error,
                "BO_pair_absmax": bo_max,
                "BO_self_image_diagonal_mean": bo_diagonal_mean,
                "gamma_linearity_error_Ha": linearity_error,
                "gamma_full_minus_production_KFOCK_Ha": gamma_full - c.ekfock.energy,
                "scope": "fixed geometry / S / density / shell charges, gamma & BO/FX/RI scale ablations"
            })
        );
        assert!(linearity_error.abs() < 2e-8, "nonlinear gamma ablation");
        assert!(local_linearity_error.abs() < 2e-8, "nonlinear local-scale ablation");
        assert!(bo_partition_error.abs() < 2e-8, "nonlinear BO-image ablation");
    }

    if std::env::var("GXTB_VOLT_STABILITY").as_deref() == Ok("1") {
        let mut report =
            orbital_stability::probe(state, calc.overlap().unwrap(), e.total, |density| {
                let trial_state = model
                    .fixed_density_wavefunction_from_density_channels(
                        structure,
                        &p.acp_basis,
                        &p.scf_integrals,
                        density,
                    )
                    .map_err(|error| error.to_string())?;
                let electronic = model
                    .fixed_density_electronic_component_set_from_wavefunction_pre_scf_state(
                        structure,
                        &p.acp_basis,
                        &p.scf_integrals,
                        &p.state,
                        &p.one_electron,
                        &trial_state,
                    )
                    .map_err(|error| error.to_string())?;
                let repulsion = model
                    .repulsion_energy_from_pre_scf_state_with_charges(
                        &p.state,
                        trial_state.qat[0].as_slice().unwrap(),
                        &mut model.new_cache(),
                    )
                    .map_err(|error| error.to_string())?;
                // Use this calculation's dispersion owner and its exact cutoff setup.
                let d4 = calc
                    .d4_summary_source(&trial_state)
                    .map_err(|error| error.to_string())?;
                Ok(orbital_stability::EnergySample {
                    total_energy: electronic.total_energy
                        + repulsion
                        + d4.total_energy
                        + p.atomic_increment_energy,
                    combined_exchange_energy: electronic.ekfock.energy,
                    shell_charge_absmax: trial_state.qsh[0]
                        .iter()
                        .map(|q| q.abs())
                        .fold(0.0_f64, f64::max),
                })
            });
        report["accepted_total_energy_hartree"] = json!(e.total);
        report["recomputed_total_minus_accepted_hartree"] = json!(report
            ["baseline_total_energy_hartree"]
            .as_f64()
            .map(|value| value - e.total));
        println!(
            "VOLT_STABILITY {}",
            json!({"phase":name,"mesh":mesh,"result":report})
        );
    }

    // Separate record retains the initial electronic root even if derivative
    // requalification or primitive-translation validation fails.
    if std::env::var("GXTB_VOLT_FINISH").as_deref() == Ok("1") {
        let translation_tolerance = 1e-7;
        let report = match grid.finish(&mut search, 250, translation_tolerance) {
            Ok(sampled) => {
                let max_force = sampled
                    .supercell
                    .gradient
                    .outer_iter()
                    .map(|row| row.iter().map(|v| v * v).sum::<f64>().sqrt())
                    .fold(0.0_f64, f64::max);
                json!({
                    "qualified":true,
                    "energy_hartree_per_input_cell":sampled.energy_per_input_cell,
                    "max_force_hartree_per_bohr":max_force,
                    "stress_hartree_per_bohr3_row_major":sampled.supercell.stress.as_ref()
                        .map(|s| s.iter().copied().collect::<Vec<_>>()),
                    "deformation_hartree_per_input_cell_row_major":sampled.deformation_derivative_per_input_cell
                        .as_ref().map(|s| s.iter().copied().collect::<Vec<_>>()),
                    "density_translation_error":sampled.density_translation_error,
                    "overlap_translation_error":sampled.overlap_translation_error,
                    "electrons_per_input_cell":sampled.electrons_per_input_cell
                })
            }
            Err(error) => json!({"qualified":false,"error":error.to_string()}),
        };
        println!(
            "VOLT_DERIVATIVE {}",
            json!({
                "phase":name,"mesh":mesh,"translation_tolerance":translation_tolerance,"result":report
            })
        );
    }
}
