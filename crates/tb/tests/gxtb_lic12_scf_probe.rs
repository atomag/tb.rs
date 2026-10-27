//! Explicit, opt-in diagnosis of the doubled LiC12 zero-temperature SCF surface.
//! This probe never changes production defaults, the physical temperature, or acceptance tolerances.
use mctc::io::{read_poscar, CoordinateUnit, Lattice, PeriodicBoundary, Structure};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Instant,
};
use tb::electronic::ElectronicState;
use tb::scf::types::{InitialGuess, MixerSettings, ScfProgressCallback, ScfTranslationBlockPolicy};
use tb::xtb::{Gxtb, ScfOptions};

fn checksum(path: &std::path::Path) -> String {
    format!("{:x}", Sha256::digest(fs::read(path).unwrap()))
}

fn fixture() -> Structure {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives/lic12.poscar");
    let primitive = read_poscar(fs::File::open(path).unwrap(), CoordinateUnit::Angstrom).unwrap();
    let mut cell = primitive.lattice.as_ref().unwrap().vectors;
    let shift = cell.column(0).into_owned();
    let mut positions = primitive.positions.clone();
    positions.extend(primitive.positions.iter().map(|p| p + shift));
    let mut elements = primitive.elements.clone();
    elements.extend_from_slice(&primitive.elements);
    cell.column_mut(0).scale_mut(2.0);
    Structure::new(elements, positions)
        .unwrap()
        .with_lattice(Lattice::new(cell), PeriodicBoundary::Bulk)
}

fn state_report(state: &ElectronicState) -> Value {
    let frontier = state
        .emo
        .iter()
        .zip(&state.focc)
        .map(|(energies, occupations)| {
            let occupied = occupations.iter().rposition(|&x| x > 1e-8).unwrap();
            json!({"last_occupied_index":occupied,"homo":energies[occupied],
            "lumo":energies.get(occupied+1).copied(),
            "gap":energies.get(occupied+1).map(|x|x-energies[occupied])})
        })
        .collect::<Vec<_>>();
    json!({"kt":state.kt,"nocc":state.nocc,"nuhf":state.nuhf,"nspin":state.nspin,
        "nel":state.nel,"frontier":frontier,
        "emo":state.emo.iter().map(|x|x.to_vec()).collect::<Vec<_>>(),
        "focc":state.focc.iter().map(|x|x.to_vec()).collect::<Vec<_>>(),
        "qat":state.qat.iter().map(|x|x.to_vec()).collect::<Vec<_>>()})
}

fn evaluate(
    s: &Structure,
    initial: Option<&ElectronicState>,
    mut opts: ScfOptions,
) -> (Value, ElectronicState) {
    let trace = Arc::new(Mutex::new(Vec::new()));
    let history = trace.clone();
    opts.scf_progress = Some(ScfProgressCallback::new(move |p| {
        history.lock().unwrap().push(
            json!({"iteration":p.iteration,"temperature":p.electronic_temperature,
            "energy":p.energy,"delta_e":p.delta_e,"residual":p.density_rmsd,
            "orbital_gradient":p.orbital_gradient,"status":format!("{:?}",p.status)}),
        );
    }));
    let start = Instant::now();
    let mut calc = Gxtb::default().prepare(s.clone()).unwrap();
    if let Some(initial) = initial {
        calc.replace_state(initial.clone()).unwrap();
    }
    let overlap = calc.overlap().unwrap();
    let n = overlap.nrows();
    let dense = nalgebra::DMatrix::from_fn(n, n, |i, j| overlap[[i, j]]);
    let eig = nalgebra::linalg::SymmetricEigen::new(dense);
    let min = eig
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let max = eig
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let result = calc.energy(&opts).unwrap();
    let state = calc.state().unwrap().unwrap().clone();
    let terminal = trace.lock().unwrap().last().cloned().unwrap();
    let simultaneous_terminal_pass = terminal["delta_e"].as_f64().unwrap().abs()
        < opts.energy_threshold
        && terminal["residual"].as_f64().unwrap() < opts.density_threshold;
    let mut report = json!({"energy_hartree":result.total,"electronic_hartree":result.electronic,
        "converged":result.convergence.converged,"iterations":result.convergence.iterations,
        "elapsed_seconds":start.elapsed().as_secs_f64(),"trace":*trace.lock().unwrap(),
        "simultaneous_terminal_pass":simultaneous_terminal_pass,"state":state_report(&state),
        "overlap":{"nao":n,"lambda_min":min,"lambda_max":max,"condition_number":max/min}});
    if state.nspin == 1 {
        // The electronic-only ledger excludes classical charge-dependent
        // repulsion and D4 potential hooks and is not the SCF stationarity operator.
        let matrices = calc
            .fixed_density_full_ledger(&state, &opts)
            .unwrap()
            .matrices;
        let fock = &matrices.hamiltonian.as_ref().unwrap()[0];
        let f = nalgebra::DMatrix::from_fn(n, n, |i, j| fock[[i, j]]);
        let mut x = eig.eigenvectors.clone();
        for i in 0..n {
            x.column_mut(i).scale_mut(1.0 / eig.eigenvalues[i].sqrt());
        }
        let raw = nalgebra::linalg::SymmetricEigen::new(x.transpose() * &f * &x);
        let mut order = (0..n).collect::<Vec<_>>();
        order.sort_by(|&i, &j| raw.eigenvalues[i].total_cmp(&raw.eigenvalues[j]));
        let nocc = state.focc[0].iter().rposition(|&x| x > 1e-8).unwrap() + 1;
        assert_eq!(nocc, 49, "doubled neutral LiC12 occupied support");
        let c = &x * &raw.eigenvectors;
        let occupied = nalgebra::DMatrix::from_fn(n, nocc, |i, j| c[(i, order[j])]);
        let p = nalgebra::DMatrix::from_fn(n, n, |i, j| state.density[0][[i, j]]);
        let next_p = 2.0 * &occupied * occupied.transpose();
        let s = nalgebra::DMatrix::from_fn(n, n, |i, j| matrices.overlap[[i, j]]);
        let commutator = &f * &p * &s - &s * &p * &f;
        let projector_delta = x.transpose() * &s * (&next_p - &p) * &s * &x;
        report["physical_fock"] = json!({"commutator_max":commutator.iter().copied().map(f64::abs).fold(0.0,f64::max),
            "metric_aufbau_projector_delta_frobenius":projector_delta.norm(),
            "homo":raw.eigenvalues[order[nocc-1]],"lumo":raw.eigenvalues[order[nocc]],
            "gap":raw.eigenvalues[order[nocc]]-raw.eigenvalues[order[nocc-1]]});
    }
    if result.convergence.converged {
        let mut derivative_opts = opts;
        derivative_opts.scf_progress = None;
        let gradient = calc.gradient(&derivative_opts).unwrap();
        report["gradient"] = json!({"converged":gradient.energy.convergence.converged,
            "energy_hartree":gradient.energy.total,
            "values":gradient.gradient.iter().copied().collect::<Vec<_>>(),
            "deformation_derivative":gradient.deformation_derivative.as_ref().map(|x|x.iter().copied().collect::<Vec<_>>())});
    }
    (report, state)
}

#[test]
#[ignore = "explicit bounded CPU SCF diagnosis with GXTBTB_LIC12_MODE and GXTBTB_OUTPUT"]
fn doubled_lic12_scf_diagnostic() {
    let mode = std::env::var("GXTBTB_LIC12_MODE").unwrap_or_else(|_| "baseline".into());
    let output = PathBuf::from(std::env::var("GXTBTB_OUTPUT").unwrap());
    let mut s = fixture();
    let strain: f64 = std::env::var("GXTBTB_LIC12_STRAIN")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .unwrap();
    for position in &mut s.positions {
        position.coords *= 1.0 + strain;
    }
    s.lattice.as_mut().unwrap().vectors *= 1.0 + strain;
    let mut opts = ScfOptions {
        energy_threshold: 1e-10,
        density_threshold: 1e-8,
        max_iterations: 250,
        ..ScfOptions::default()
    };
    for option in mode.split(',') {
        match option {
            "baseline" => {}
            "zero" => opts.initial_guess = Some(InitialGuess::Zero),
            "sad" => opts.initial_guess = Some(InitialGuess::Sad),
            "eeq" => opts.initial_guess = Some(InitialGuess::Eeq),
            "ceh" => opts.initial_guess = Some(InitialGuess::Ceh),
            _ if option.starts_with("seed:") => {
                let fields = option.split(':').collect::<Vec<_>>();
                let amplitude: f64 = fields[2].parse().unwrap();
                let mut moments = (0..s.natoms)
                    .map(|i| {
                        amplitude
                            * match fields[1] {
                                "alternating" => {
                                    if i % 2 == 0 {
                                        1.0
                                    } else {
                                        -1.0
                                    }
                                }
                                "copies" => {
                                    if i < s.natoms / 2 {
                                        1.0
                                    } else {
                                        -1.0
                                    }
                                }
                                "lithium" => {
                                    if i == 0 {
                                        1.0
                                    } else if i == s.natoms / 2 {
                                        -1.0
                                    } else {
                                        0.0
                                    }
                                }
                                "wave" => ((i as f64 + 1.0) * 2.399963229728653).sin(),
                                _ => panic!("unknown magnetic seed pattern"),
                            }
                    })
                    .collect::<Vec<_>>();
                let mean = moments.iter().sum::<f64>() / moments.len() as f64;
                moments.iter_mut().for_each(|x| *x -= mean);
                opts.initial_magnetic_moments = Some(moments);
            }
            "full" => opts.execution.range_i_enabled = false,
            "kdiis" => opts.kdiis.enabled = true,
            "no_translation" => {
                opts.execution.translation_blocks = ScfTranslationBlockPolicy::Disabled
            }
            "seed_afm" => {
                opts.initial_magnetic_moments = Some(
                    (0..s.natoms)
                        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
                        .collect(),
                )
            }
            _ if option.starts_with("damping:") => {
                opts.mixer_damping = Some(option[8..].parse().unwrap())
            }
            _ if option.starts_with("linear:") => {
                opts.mixer = Some(MixerSettings::Linear {
                    alpha: option[7..].parse().unwrap(),
                })
            }
            _ if option.starts_with("broyden:") => {
                opts.mixer = Some(MixerSettings::Broyden {
                    memory: option[8..].parse().unwrap(),
                    damping: 0.4,
                })
            }
            _ if option.starts_with("pulay:") => {
                opts.mixer = Some(MixerSettings::Pulay {
                    max_vectors: option[6..].parse().unwrap(),
                    damping: 0.4,
                })
            }
            _ => panic!("unknown diagnostic option {option}"),
        }
    }
    let binary = std::env::current_exe().unwrap();
    let (result, state) = evaluate(&s, None, opts.clone());
    let mut report = json!({"mode":mode,"isotropic_strain":strain,"natoms":s.natoms,
        "binary_path":binary,"binary_sha256":checksum(&binary),
        "runner_source_sha256":format!("{:x}",Sha256::digest(include_bytes!("gxtb_lic12_scf_probe.rs"))),
        "options":format!("{opts:?}"),"result":result});
    if std::env::var("GXTBTB_LIC12_RESTART").is_ok() || result["converged"] == true {
        let (restart, _) = evaluate(&s, Some(&state), opts);
        report["restart"] = restart;
    }
    fs::write(
        &output,
        serde_json::to_string_pretty(&report).unwrap() + "\n",
    )
    .unwrap();
    println!(
        "{}",
        json!({"report":output,"mode":mode,"result":report["result"]["converged"],
        "iterations":report["result"]["iterations"],"energy":report["result"]["energy_hartree"],
        "terminal":report["result"]["trace"].as_array().unwrap().last().unwrap(),
        "overlap":report["result"]["overlap"],"state":report["result"]["state"]["frontier"]})
    );
}
