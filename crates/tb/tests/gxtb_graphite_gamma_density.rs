//! Full CPU-f64 density/energy/Fock consistency for graphite Gamma sampling.
//!
//! Let U_Gamma be N vertical identity blocks divided by sqrt(N). The controlled
//! lift used here is P_sc = N U_Gamma P U_Gamma^T: every translation block is P.
//! It preserves the density per input cell and multiplies Tr(P S) by N.
//! Its nonzero metric occupations are N times the primitive occupations, which
//! are explicitly required to remain in [0, 2]. Carbon has four AOs, so a
//! four-fold lift of neutral graphite would require occupations above two.
//! The main neutral test uses P = S_Gamma^-1 and two input cells: its metric
//! occupations are one in the primitive cell and two in the lifted Gamma
//! sector. The directional derivative check evaluates the differentiable
//! matrix functional around that Pauli boundary; those formal perturbations
//! are distinct from physical root candidates. An ignored four-fold probe
//! retains the off-sector charged diagnostic. Neutral SCF roots are separate.
//!
//! Cell-independent terms retain E_sc/N=E_primitive and folded-Fock covariance.
//! The WS exchange support grows with the cell. Its measured size dependence
//! must equal the independent SI153 prediction, at the unchanged tolerances.
//! Independent supercell SCF roots contain additional momentum sectors and have
//! no such energy-equality requirement. The ignored root test reports them
//! separately, including failed attempts.
//!
//! Transformation reference: PySCF pbc.tools.k2gamma::get_phase and
//! ::to_supercell_ao_integrals, https://pyscf.org/_modules/pyscf/pbc/tools/k2gamma.html
//! Density derivative sources: the normal g-xTB fixed-density runtime ledger,
//! Model's electronic/current-charge repulsion owners, and native revD4.
#![cfg(feature = "gxtb-audit")]

use mctc::io::{read_poscar, CoordinateUnit, Element, Structure};
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2};
use serde_json::json;
use std::{
    fs::File,
    path::PathBuf,
    sync::{Arc, Mutex},
};
use tb::container::ContainerCache;
use tb::disp::d4::{D4Dispersion, RealspaceCutoff};
use tb::scf::{ScfGxtbPeriodicPulay, ScfProgress, ScfProgressCallback};
use tb::xtb::gxtb::{
    CpuRootSeed, GxtbCalculation, GxtbCpuRootSearch, GxtbPeriodicSampling, Model, PreparedSystem,
    CPU_ROOT_CONTINUATION_DISTANCE_LIMIT,
};
use tb::xtb::{ElectronicTemperature, Gxtb, ScfOptions};

#[path = "support/gxtb_ws_replication.rs"]
mod ws_replication;

const MATRIX_TOLERANCE: f64 = 1e-8;
const ENERGY_TOLERANCE: f64 = 1e-8;
const DENSITY_FD_TOLERANCE: f64 = 2e-6;

fn graphite() -> Structure {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gxtb/battery_derivatives/graphite.poscar");
    let structure = read_poscar(File::open(path).unwrap(), CoordinateUnit::Angstrom).unwrap();
    assert_eq!(structure.natoms, 4);
    assert!(structure.elements.iter().all(|&e| e == Element::Carbon));
    structure
}

fn cutoff() -> RealspaceCutoff {
    RealspaceCutoff {
        cn: 30.0,
        disp2: 50.0,
        disp3: 25.0,
    }
}

fn method() -> Gxtb {
    Gxtb::default()
        .with_dispersion_cutoff(cutoff(), [5.0, 5.0])
        .unwrap()
}

fn options() -> ScfOptions {
    ScfOptions {
        energy_threshold: 1e-11,
        density_threshold: 1e-12,
        max_iterations: 250,
        electronic_temperature: ElectronicTemperature::Explicit(0.0),
        ..ScfOptions::default()
    }
}

type RootProgress = Arc<Mutex<Vec<ScfProgress>>>;

fn root_options_with_progress() -> (ScfOptions, RootProgress) {
    let progress: RootProgress = Arc::new(Mutex::new(Vec::new()));
    let capture = Arc::clone(&progress);
    let mut controls = options();
    controls.scf_progress = Some(ScfProgressCallback::new(move |row| {
        capture.lock().unwrap().push(row);
    }));
    (controls, progress)
}

// Keep terminal residual histories for every distinct SCF operation, including
// failed primary attempts, candidate restarts, and independent qualification.
fn take_progress_tails(progress: &RootProgress) -> Vec<serde_json::Value> {
    let rows = std::mem::take(&mut *progress.lock().unwrap());
    let mut runs: Vec<Vec<ScfProgress>> = Vec::new();
    for row in rows {
        if runs
            .last()
            .and_then(|run| run.last())
            .is_none_or(|previous| row.iteration <= previous.iteration)
        {
            runs.push(Vec::new());
        }
        runs.last_mut().unwrap().push(row);
    }
    runs.iter()
        .map(|run| {
            let start = run.len().saturating_sub(8);
            json!({
                "reported_cycles":run.len(),
                "tail":run[start..].iter().map(|row| json!({
                    "iteration":row.iteration, "max_iterations":row.max_iterations,
                    "energy":row.energy, "delta_e":row.delta_e,
                    "density_rmsd":row.density_rmsd,
                    "orbital_gradient":row.orbital_gradient,
                    "status":format!("{:?}",row.status)
                })).collect::<Vec<_>>()
            })
        })
        .collect()
}

// Explicit source-existing recovery: each added candidate receives a separate
// 250-cycle budget, of which eight cycles are reserved for the independent
// restart certificate. The original 250-cycle primary cap and strict energy /
// density thresholds stay fixed. Qualified centers incur no recovery work.
fn periodic_pulay_recovery(
    search: &mut GxtbCpuRootSearch,
    progress: &RootProgress,
) -> Vec<serde_json::Value> {
    let mut attempts = Vec::new();
    if search.certificate().is_none() {
        let report = search.recover_if_needed(250);
        attempts.push(json!({
            "route":"configured_periodic_pulay", "interval":3, "mixing":0.2,
            "report":format!("{report:?}"), "progress":take_progress_tails(progress)
        }));
    }
    if search.certificate().is_none() {
        let seed = search.calculation().state().and_then(|state| {
            state.cloned().ok_or_else(|| {
                tb::error::Error::InvalidInput("failed root has no restart state".into())
            })
        });
        let report = seed.and_then(|state| {
            search.try_candidate(
                CpuRootSeed::Restart(state),
                Some(ScfGxtbPeriodicPulay::default()),
                250,
            )
        });
        attempts.push(json!({
            "route":"same_density_periodic_pulay", "interval":3, "mixing":0.2,
            "report":format!("{report:?}"), "progress":take_progress_tails(progress)
        }));
    }
    attempts
}

// Preserve an actual intermediate trajectory while keeping the incumbent
// protected. The PP stage is a bounded preconditioner at the target geometry,
// spin sector and zero temperature; only ordinary candidate admission can
// select its subsequent root. Both stages share the recorded experiment cap.
fn owned_periodic_pulay_handoff(
    search: &mut GxtbCpuRootSearch,
    progress: &RootProgress,
    warm_cycle_cap: usize,
    total_cycles: usize,
) -> serde_json::Value {
    assert!(warm_cycle_cap > 0 && total_cycles >= warm_cycle_cap + 8);
    let before = search.work().completed_cycles();
    let mut warm_cycles = 0_usize;
    let mut report = json!({
        "route":"owned_periodic_pulay_then_ordinary_diis",
        "total_cycle_budget":total_cycles, "warm_cycle_cap":warm_cycle_cap,
        "periodic_pulay_interval":3, "periodic_pulay_mixing":0.2,
        "temperature_hartree":0.0, "range_i_enabled":false,
        "warm_stage_selects_root":false
    });
    let outcome = (|| -> tb::error::Result<()> {
        let seed = search
            .calculation()
            .state()?
            .ok_or_else(|| {
                tb::error::Error::InvalidInput(
                    "no retained state for owned PP preconditioning".into(),
                )
            })?
            .clone();
        let mut warm = method().prepare(search.calculation().structure().clone())?;
        warm.replace_state(seed)?;
        let (mut controls, warm_progress) = root_options_with_progress();
        controls.max_iterations = warm_cycle_cap;
        controls.execution.range_i_enabled = false;
        controls.gxtb_periodic_pulay = Some(ScfGxtbPeriodicPulay::default());
        let warm_result = warm.energy(&controls);
        warm_cycles = warm_result.as_ref().map_or_else(
            |_| {
                warm_progress
                    .lock()
                    .unwrap()
                    .last()
                    .map_or(0, |row| row.iteration)
            },
            |result| result.convergence.iterations,
        );
        report["warm_result"] = json!(format!("{warm_result:?}"));
        report["warm_progress"] = json!(take_progress_tails(&warm_progress));
        if warm_cycles > warm_cycle_cap {
            return Err(tb::error::Error::Numerical(
                "owned PP stage exceeded its declared cycle cap".into(),
            ));
        }
        let warm_result = warm_result?;
        if ![
            warm_result.total,
            warm_result.pre_scf,
            warm_result.electronic,
        ]
        .iter()
        .all(|value| value.is_finite())
        {
            return Err(tb::error::Error::Numerical(
                "owned PP stage returned nonfinite energy".into(),
            ));
        }
        // Move the actual produced state, even if that preconditioner has not
        // converged. No density, occupation, coefficient or temperature is
        // reconstructed or relabeled between this owner and candidate admission.
        let actual_state = warm.take_state()?;
        report["handoff_state"] = json!({
            "nspin":actual_state.nspin, "temperature_hartree":actual_state.kt,
            "target_electrons":actual_state.nocc, "nel":actual_state.nel,
            "density_frobenius_norms":actual_state.density.iter()
                .map(|matrix| matrix.iter().fold(0.0_f64, |norm, value| norm.hypot(*value)))
                .collect::<Vec<_>>(),
            "seed_qualified":false
        });
        let remaining = total_cycles.checked_sub(warm_cycles).ok_or_else(|| {
            tb::error::Error::Numerical("owned PP exhausted the shared budget".into())
        })?;
        report["ordinary_and_restart_cycle_budget"] = json!(remaining);
        let selection = search.try_candidate(CpuRootSeed::Restart(actual_state), None, remaining);
        report["selection"] = json!(format!("{selection:?}"));
        report["selection_progress"] = json!(take_progress_tails(progress));
        selection?;
        Ok(())
    })();
    if let Err(error) = outcome {
        report["error"] = json!(error.to_string());
    }
    let charged = warm_cycles + search.work().completed_cycles() - before;
    report["external_warm_cycles"] = json!(warm_cycles);
    report["completed_cycles"] = json!(charged);
    report["budget_satisfied"] = json!(charged <= total_cycles);
    report["target_root_qualified"] = json!(search.certificate().is_some());
    report
}

struct Context {
    structure: Structure,
    model: Model,
    prepared: PreparedSystem,
    calculation: GxtbCalculation,
    dispersion: D4Dispersion,
    dispersion_cache: ContainerCache,
}

struct Term {
    label: &'static str,
    energy: f64,
    fock: Array2<f64>,
}

struct Snapshot {
    terms: Vec<Term>,
    atom_charges: Array1<f64>,
    shell_charges: Array1<f64>,
    runtime_error: Option<f64>,
}

impl Context {
    fn new(structure: Structure) -> Self {
        let model = Model::from_gxtb_tables(&structure).unwrap();
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
            .unwrap();
        let calculation = method().prepare(structure.clone()).unwrap();
        let dispersion = D4Dispersion::from_gxtb(&structure)
            .with_cutoff(cutoff())
            .unwrap()
            .with_cutoff_widths([5.0, 5.0])
            .unwrap();
        Self {
            structure,
            model,
            prepared,
            calculation,
            dispersion,
            dispersion_cache: ContainerCache::new(),
        }
    }

    fn evaluate(&mut self, density: &Array2<f64>, runtime: bool) -> Snapshot {
        let p = &self.prepared;
        // Rebuild all Mulliken source channels at EVERY displaced density.
        let state = self
            .model
            .fixed_density_wavefunction_from_density_channels(
                &self.structure,
                &p.acp_basis,
                &p.scf_integrals,
                &[density.clone()],
            )
            .unwrap();
        let electronic = self
            .model
            .fixed_density_electronic_component_set_from_wavefunction_pre_scf_state(
                &self.structure,
                &p.acp_basis,
                &p.scf_integrals,
                &p.state,
                &p.one_electron,
                &state,
            )
            .unwrap();
        let q = state.qat[0].as_slice().unwrap();
        let repulsion = self
            .model
            .repulsion_energy_from_pre_scf_state_with_charges(
                &p.state,
                q,
                &mut self.model.new_cache(),
            )
            .unwrap();
        let mut repulsion_potential = vec![0.0; self.structure.natoms];
        self.model
            .repulsion_charge_potential_from_pre_scf_state_with_charges(
                &p.state,
                q,
                &mut self.model.new_cache(),
                &mut repulsion_potential,
            )
            .unwrap();
        let d4 = self
            .dispersion
            .d4srev_source_state_from_charge(
                &self.structure,
                &mut self.dispersion_cache,
                &state.qat[0],
            )
            .unwrap();
        // q_A = n_A^0 - sum_{mu in A,nu} P_mu,nu S_mu,nu.
        // The symmetric density derivative is -S_mu,nu (v_A + v_B) / 2.
        let atom_fock = |potential: &[f64]| {
            Array2::from_shape_fn(density.dim(), |(i, j)| {
                -0.5 * p.scf_integrals.overlap[[i, j]]
                    * (potential[p.acp_basis.ao2at[i]] + potential[p.acp_basis.ao2at[j]])
            })
        };
        let repulsion_fock = atom_fock(&repulsion_potential);
        let d4_fock = atom_fock(d4.atom_potential.as_slice().unwrap());
        let full_fock = &electronic.total_fock[0] + &repulsion_fock + &d4_fock;
        let full_energy = electronic.total_energy
            + repulsion
            + d4.two_body_energy
            + d4.atm_energy
            + p.atomic_increment_energy;
        let runtime_error = runtime.then(|| {
            let ledger = self
                .calculation
                .fixed_density_full_ledger(&state, &options())
                .unwrap();
            let full = &ledger.matrices.hamiltonian.as_ref().unwrap()[0];
            max_difference(full, &full_fock)
        });
        let mut terms: Vec<_> = [
            ("eht", electronic.eeht),
            ("h1_static", electronic.eh1_static),
            ("acp", electronic.eacp),
            ("tb1", electronic.e1),
            ("tb2", electronic.e2),
            ("tb3", electronic.e3),
            ("tb4", electronic.e4),
            ("aes", electronic.eaes),
            ("spin", electronic.espin),
            ("mfx_diagnostic_zero", electronic.emfx),
            ("ofx_diagnostic_zero", electronic.eofx),
            ("combined_exchange", electronic.ekfock),
        ]
        .into_iter()
        .map(|(label, component)| Term {
            label,
            energy: component.energy,
            fock: component.fock.into_iter().next().unwrap(),
        })
        .collect();
        terms.extend([
            Term {
                label: "current_charge_repulsion",
                energy: repulsion,
                fock: repulsion_fock,
            },
            Term {
                label: "d4_pair",
                energy: d4.two_body_energy,
                fock: d4_fock,
            },
            Term {
                label: "d4_atm",
                energy: d4.atm_energy,
                fock: Array2::zeros(density.dim()),
            },
            Term {
                label: "atomic_increment",
                energy: p.atomic_increment_energy,
                fock: Array2::zeros(density.dim()),
            },
            Term {
                label: "complete",
                energy: full_energy,
                fock: full_fock,
            },
        ]);
        assert!(terms
            .iter()
            .all(|term| term.energy.is_finite() && term.fock.iter().all(|x| x.is_finite())));
        Snapshot {
            terms,
            atom_charges: state.qat[0].clone(),
            shell_charges: state.qsh[0].clone(),
            runtime_error,
        }
    }
}

fn max_difference(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    assert_eq!(a.dim(), b.dim());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

fn dot(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    assert_eq!(a.dim(), b.dim());
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn to_matrix(a: &Array2<f64>) -> DMatrix<f64> {
    DMatrix::from_fn(a.nrows(), a.ncols(), |i, j| a[[i, j]])
}

fn to_array(a: &DMatrix<f64>) -> Array2<f64> {
    Array2::from_shape_fn((a.nrows(), a.ncols()), |(i, j)| a[(i, j)])
}

fn controlled_density(
    overlap: &Array2<f64>,
    electrons: f64,
    amplitude: f64,
) -> (Array2<f64>, [Array2<f64>; 2]) {
    let n = overlap.nrows();
    let s = to_matrix(overlap);
    let l = s.clone().cholesky().expect("positive graphite overlap").l();
    let x = l
        .transpose()
        .try_inverse()
        .expect("nonsingular overlap factor");
    let whitening_error = (x.transpose() * &s * &x - DMatrix::identity(n, n)).norm();
    let inverse_error = (&s * &x * x.transpose() - DMatrix::identity(n, n)).norm();
    assert!(
        whitening_error < 1e-10,
        "overlap whitening residual={whitening_error:e}"
    );
    assert!(
        inverse_error < 1e-8,
        "overlap inverse residual={inverse_error:e}"
    );
    let directions = [0, 1].map(|which| {
        let mut b = DMatrix::from_fn(n, n, |i, j| {
            if which == 0 {
                ((i + j + 1) as f64).sin() / n as f64
            } else if i == j {
                if i % 2 == 0 {
                    1.0
                } else {
                    -1.0
                }
            } else {
                0.0
            }
        });
        let trace = b.trace() / n as f64;
        for i in 0..n {
            b[(i, i)] -= trace;
        }
        b /= b.norm();
        to_array(&(&x * b * x.transpose()))
    });
    let mut p = to_array(&(&x * x.transpose() * (electrons / n as f64)));
    p += &(&directions[0] * amplitude);
    assert!((dot(&p, overlap) - electrons).abs() < 1e-9);
    for d in &directions {
        assert!(dot(d, overlap).abs() < 1e-10);
    }
    (p, directions)
}

fn occupation_bounds(density: &Array2<f64>, overlap: &Array2<f64>) -> [f64; 2] {
    let l = to_matrix(overlap).cholesky().expect("positive overlap").l();
    let metric = l.transpose() * to_matrix(density) * l;
    let n = metric.nrows();
    let scale = metric.norm().max(f64::MIN_POSITIVE);
    assert!((&metric - metric.transpose()).norm() / scale < 1e-12);
    let symmetric = to_array(&((&metric + metric.transpose()) * 0.5));
    let (values, vectors) = tb::lapack::eigenvalues_eigenvectors(&symmetric).unwrap();
    let values = DVector::from_iterator(n, values.iter().copied());
    let vectors = to_matrix(&vectors);
    let residual = (&metric * &vectors - &vectors * DMatrix::from_diagonal(&values)).norm() / scale;
    let orthogonality = (vectors.transpose() * &vectors - DMatrix::identity(n, n)).norm();
    assert!(
        residual < 1e-12,
        "occupation eigenpair relative residual={residual:e}"
    );
    assert!(
        orthogonality < 1e-10,
        "occupation eigenvector orthogonality={orthogonality:e}"
    );
    let range = [values.min(), values.max()];
    assert!(
        range[0] >= -1e-8 && range[1] <= 2.0 + 1e-8,
        "controlled restricted ensemble must obey Pauli occupations: {range:?}"
    );
    range
}

fn lift(a: &Array2<f64>, copies: usize) -> Array2<f64> {
    let n = a.nrows();
    Array2::from_shape_fn((n * copies, n * copies), |(i, j)| a[[i % n, j % n]])
}

fn fold(a: &Array2<f64>, copies: usize) -> Array2<f64> {
    let n = a.nrows() / copies;
    assert_eq!(a.dim(), (n * copies, n * copies));
    Array2::from_shape_fn((n, n), |(i, j)| {
        let mut sum = 0.0;
        for r in 0..copies {
            for s in 0..copies {
                sum += a[[r * n + i, s * n + j]];
            }
        }
        sum / copies as f64
    })
}

fn translation_error(a: &Array2<f64>, mesh: [usize; 3]) -> f64 {
    let copies: usize = mesh.iter().product();
    let n = a.nrows() / copies;
    let mut error = 0.0_f64;
    for axis in 0..3 {
        if mesh[axis] == 1 {
            continue;
        }
        let permutation: Vec<_> = (0..a.nrows())
            .map(|i| {
                let cell = i / n;
                let mut r = [
                    cell / (mesh[1] * mesh[2]),
                    (cell / mesh[2]) % mesh[1],
                    cell % mesh[2],
                ];
                r[axis] = (r[axis] + 1) % mesh[axis];
                ((r[0] * mesh[1] + r[1]) * mesh[2] + r[2]) * n + i % n
            })
            .collect();
        for (i, &pi) in permutation.iter().enumerate() {
            for (j, &pj) in permutation.iter().enumerate() {
                error = error.max((a[[i, j]] - a[[pi, pj]]).abs());
            }
        }
    }
    error
}

fn record(errors: &mut Vec<String>, label: impl Into<String>, error: f64, tolerance: f64) {
    if !error.is_finite() || error > tolerance {
        errors.push(format!(
            "{}: error={error:.12e}, tolerance={tolerance:.1e}",
            label.into()
        ));
    }
}

fn density_derivatives(
    context: &mut Context,
    center: &Snapshot,
    density: &Array2<f64>,
    directions: &[Array2<f64>; 2],
    copies: usize,
    errors: &mut Vec<String>,
) {
    let ncell = copies as f64;
    let mut exchange_response = 0.0_f64;
    let mut shell_response = 0.0_f64;
    for (axis, direction) in directions.iter().enumerate() {
        record(
            errors,
            format!("copies={copies} direction={axis} particle conservation"),
            dot(direction, &context.prepared.scf_integrals.overlap).abs(),
            1e-8,
        );
        for h in [1e-4, 5e-5] {
            let plus = context.evaluate(&(density + &(direction * h)), false);
            let minus = context.evaluate(&(density - &(direction * h)), false);
            shell_response = shell_response.max(
                plus.shell_charges
                    .iter()
                    .zip(&minus.shell_charges)
                    .map(|(p, m)| ((p - m) / (2.0 * h)).abs())
                    .fold(0.0, f64::max),
            );
            for ((base, plus), minus) in center.terms.iter().zip(&plus.terms).zip(&minus.terms) {
                let numerical = (plus.energy - minus.energy) / (2.0 * h * ncell);
                let analytic = dot(&base.fock, direction) / ncell;
                let error = (numerical - analytic).abs();
                if base.label == "combined_exchange" {
                    exchange_response = exchange_response.max(analytic.abs());
                }
                println!(
                    "GAMMA_DENSITY_FD {}",
                    json!({
                        "copies":copies, "direction":axis, "h":h, "component":base.label,
                        "finite_difference_per_cell":numerical, "analytic_per_cell":analytic, "error":error
                    })
                );
                record(
                    errors,
                    format!("copies={copies} direction={axis} h={h} {}", base.label),
                    error,
                    DENSITY_FD_TOLERANCE,
                );
            }
        }
    }
    assert!(
        exchange_response > 1e-5,
        "exchange derivative must be nonzero"
    );
    assert!(
        shell_response > 1e-3,
        "density perturbation must change shell charges"
    );
}

fn run_density_consistency(
    mesh: [usize; 3],
    electrons: f64,
    amplitude: f64,
    compare_energies: bool,
) {
    let input = graphite();
    let mut primitive = Context::new(input.clone());
    let s = primitive.prepared.scf_integrals.overlap.clone();
    let (density, directions) = controlled_density(&s, electrons, amplitude);
    let base = primitive.evaluate(&density, true);
    let mut errors = Vec::new();
    record(
        &mut errors,
        "primitive complete physical Fock",
        base.runtime_error.unwrap(),
        1e-10,
    );
    density_derivatives(&mut primitive, &base, &density, &directions, 1, &mut errors);
    println!(
        "GAMMA_CONTROLLED_DENSITY {}",
        json!({
            "nao":density.nrows(), "electrons":dot(&density, &s),
            "neutral_sector_electrons":16.0, "prepared_structure_charge":input.total_charge,
            "actual_net_mulliken_charge":base.atom_charges.sum(),
            "probe_sector":if electrons == 16.0 { "neutral twofold Gamma ensemble" }
                else { "off-sector numerical density; neutral Hamiltonian preparation" },
            "replication_energy_acceptance":compare_energies,
            "derivative_domain":"formal symmetric matrices at fixed particle number",
            "primitive_occupation_bounds":occupation_bounds(&density, &s),
            "shell_charge_range": [
                base.shell_charges.iter().copied().fold(f64::INFINITY, f64::min),
                base.shell_charges.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            ],
            "density_mapping":"P_sc[R,S] = P_primitive; occupations scale with cell count",
            "scf_state":false
        })
    );
    let grid = GxtbPeriodicSampling::new(&input, mesh, 0, 16).unwrap();
    let copies = grid.cell_count();
    let mut expanded = Context::new(grid.supercell().clone());
    let large_s = expanded.prepared.scf_integrals.overlap.clone();
    let large_p = lift(&density, copies);
    let large_d = directions.each_ref().map(|d| lift(d, copies));
    let large = expanded.evaluate(&large_p, true);
    let bounds = occupation_bounds(&large_p, &large_s);
    record(
        &mut errors,
        "replicated particle count",
        (dot(&large_p, &large_s) - electrons * copies as f64).abs(),
        1e-8,
    );
    record(
        &mut errors,
        "Gamma overlap folding",
        max_difference(&fold(&large_s, copies), &s),
        MATRIX_TOLERANCE,
    );
    for (label, small, big) in [
        ("SP", s.dot(&density), large_s.dot(&large_p)),
        (
            "SPS",
            s.dot(&density).dot(&s),
            large_s.dot(&large_p).dot(&large_s),
        ),
    ] {
        record(
            &mut errors,
            format!("repeated {label} blocks"),
            max_difference(&lift(&small, copies), &big),
            MATRIX_TOLERANCE,
        );
    }
    for (label, a, b) in [
        ("atom", &base.atom_charges, &large.atom_charges),
        ("shell", &base.shell_charges, &large.shell_charges),
    ] {
        let error = b
            .iter()
            .enumerate()
            .map(|(i, b)| (b - a[i % a.len()]).abs())
            .fold(0.0, f64::max);
        record(
            &mut errors,
            format!("replicated {label} charges"),
            error,
            MATRIX_TOLERANCE,
        );
    }
    record(
        &mut errors,
        "supercell complete physical Fock",
        large.runtime_error.unwrap(),
        1e-10,
    );
    for (label, matrix) in [("overlap", &large_s), ("density", &large_p)] {
        record(
            &mut errors,
            format!("{label} translation symmetry"),
            translation_error(matrix, mesh),
            MATRIX_TOLERANCE,
        );
    }
    let (mfx_small, mf_small) = ws_replication::surface(&primitive.structure, &primitive.prepared.acp_basis, &s, std::slice::from_ref(&density));
    let (mfx_large, mf_large) = ws_replication::surface(&expanded.structure, &expanded.prepared.acp_basis, &large_s, std::slice::from_ref(&large_p));
    let predicted_energy = mfx_large/copies as f64-mfx_small;
    let predicted_fock = fold(&mf_large[0],copies)-&mf_small[0];
    for (a, b) in base.terms.iter().zip(&large.terms) {
        let size_dependent = matches!(a.label,"combined_exchange"|"complete");
        let measured_energy = b.energy/copies as f64-a.energy;
        let energy_error = (measured_energy-if size_dependent {predicted_energy} else {0.0}).abs();
        let measured_fock = fold(&b.fock,copies)-&a.fock;
        let fock_error = if size_dependent {max_difference(&measured_fock,&predicted_fock)} else {max_difference(&fold(&b.fock,copies),&a.fock)};
        println!(
            "GAMMA_REPLICATION {}",
            json!({
                "mesh":mesh, "component":a.label,
                "primitive_energy":a.energy, "supercell_energy_per_cell":b.energy/copies as f64,
                "energy_error":energy_error, "folded_fock_error":fock_error,
                "measured_size_delta_Ha":measured_energy,
                "predicted_ws_size_delta_Ha":if size_dependent {predicted_energy} else {0.0},
                "supercell_occupation_bounds":bounds
            })
        );
        if compare_energies {
            record(
                &mut errors,
                format!("{} replication energy", a.label),
                energy_error,
                ENERGY_TOLERANCE,
            );
            record(
                &mut errors,
                format!("{} folded Fock", a.label),
                fock_error,
                MATRIX_TOLERANCE,
            );
        }
        record(
            &mut errors,
            format!("{} Fock translation", a.label),
            translation_error(&b.fock, mesh),
            MATRIX_TOLERANCE,
        );
    }
    density_derivatives(
        &mut expanded,
        &large,
        &large_p,
        &large_d,
        copies,
        &mut errors,
    );
    // Shift one atomic representative by an entire lattice vector. The same
    // physical lattice and AO density must produce the same full result.
    for (label, original, p, reference, normalization) in [
        ("primitive", &input, &density, &base, 1.0),
        (
            "supercell",
            grid.supercell(),
            &large_p,
            &large,
            copies as f64,
        ),
    ] {
        let mut shifted = original.clone();
        shifted.positions[1] += original.lattice.as_ref().unwrap().vectors.column(0);
        let mut context = Context::new(shifted);
        let translated = context.evaluate(p, true);
        record(
            &mut errors,
            format!("{label} translated physical Fock"),
            translated.runtime_error.unwrap(),
            1e-10,
        );
        for (a, b) in reference.terms.iter().zip(&translated.terms) {
            record(
                &mut errors,
                format!("{label} translated {} energy", a.label),
                (a.energy - b.energy).abs() / normalization,
                ENERGY_TOLERANCE,
            );
            record(
                &mut errors,
                format!("{label} translated {} Fock", a.label),
                max_difference(&a.fock, &b.fock),
                MATRIX_TOLERANCE,
            );
        }
    }
    assert!(
        errors.is_empty(),
        "Graphite Gamma density consistency failures:\n{}",
        errors.join("\n")
    );
}

#[test]
fn gxtb_graphite_gamma_exchange_density_consistency() {
    run_density_consistency([2, 1, 1], 16.0, 0.0, true);
}

#[test]
#[ignore = "off-sector charged density; reports representation changes without neutral-state claims"]
fn gxtb_graphite_gamma_offsector_replication_diagnostic() {
    // The original N_e=4 / Q_Mulliken=+12 probe disclosed charged-cell TB2
    // and current-charge repulsion shifts while KFOCK agreed to 1e-12.
    // Keep all component deltas visible. Their interpretation needs the
    // charged periodic-background convention and matching preparation sector.
    run_density_consistency([2, 2, 1], 4.0, 0.02, false);
}

#[test]
#[ignore = "independent graphite Gamma roots; explicit CPU release acceptance"]
fn gxtb_graphite_gamma_independent_roots() {
    let mut errors = Vec::new();
    for mesh in [[1, 1, 1], [2, 2, 1]] {
        let grid = GxtbPeriodicSampling::new(&graphite(), mesh, 0, 16).unwrap();
        let (controls, progress) = root_options_with_progress();
        let mut search = grid.prepare(method(), controls).unwrap();
        let primary_error = search.qualify_with_polish(250).err().map(|e| e.to_string());
        let mut attempts = Vec::new();
        attempts.push(format!(
            "zero_charge: {:?}",
            search.try_candidate(CpuRootSeed::ZeroCharge, None, 250)
        ));
        let moments = grid
            .repeat_initial_moments(&[0.1, -0.1, 0.1, -0.1])
            .unwrap();
        attempts.push(format!(
            "antiferromagnetic: {:?}",
            search.try_candidate(CpuRootSeed::MagneticMoments(moments), None, 250)
        ));
        let initial_progress = take_progress_tails(&progress);
        let recovery = periodic_pulay_recovery(&mut search, &progress);
        let result = grid.finish(&mut search, 250, MATRIX_TOLERANCE);
        println!(
            "GAMMA_INDEPENDENT_ROOT {}",
            json!({
                "mesh":mesh, "primary_error":primary_error, "attempts":attempts,
                "initial_progress":initial_progress, "periodic_pulay_recovery":recovery,
                "derivative_progress":take_progress_tails(&progress),
                "qualified":result.is_ok(),
                "error":result.as_ref().err().map(|e| e.to_string()),
                "energy_per_cell":result.as_ref().ok().map(|r| r.energy_per_input_cell),
                "certificate":search.certificate().map(|c| format!("{c:?}")),
                "work":format!("{:?}", search.work()),
                "global_minimum_claim":false
            })
        );
        if let Err(error) = result {
            errors.push(format!("{mesh:?}: {error}"));
        }
    }
    assert!(
        errors.is_empty(),
        "Independent graphite root failures:\n{}",
        errors.join("\n")
    );
}

#[test]
#[ignore = "distorted graphite complete SCF force/strain release acceptance with continued roots"]
fn gxtb_graphite_gamma_force_stress_density_consistency() {
    let mut input = graphite();
    // Retain the graphite cell and coordination while producing nonzero force.
    input.positions[1].y += 0.03;
    input.positions[3].x += 0.02;
    let mut errors = Vec::new();
    for mesh in [[1, 1, 1], [2, 1, 1]] {
        let grid = GxtbPeriodicSampling::new(&input, mesh, 0, 8).unwrap();
        let copies = grid.cell_count();
        let (controls, progress) = root_options_with_progress();
        let mut search = grid.prepare(method(), controls).unwrap();
        let primary_error = search.qualify_with_polish(250).err().map(|e| e.to_string());
        let candidate = format!(
            "{:?}",
            search.try_candidate(CpuRootSeed::ZeroCharge, None, 250)
        );
        let initial_progress = take_progress_tails(&progress);
        let recovery = periodic_pulay_recovery(&mut search, &progress);
        let mut center_seed_attempts = Vec::new();
        if search.certificate().is_none() {
            // Explicit warm preconditioning shares 250 cycles across warming,
            // actual zero-temperature cooling, and independent qualification.
            // The warm free energy never enters the derivative stencil.
            let report = search.try_thermal_candidate(0.001, 128, 250);
            center_seed_attempts.push(json!({
                "route":"thermal_then_zero_temperature", "temperature_hartree":0.001,
                "warm_cycle_cap":128, "total_cycle_budget":250,
                "report":format!("{report:?}"), "progress":take_progress_tails(&progress)
            }));
        }
        if search.certificate().is_none() {
            // An explicitly declared zero-net-spin UHF seed preserves particle
            // count and repeats the same moment pattern in every input cell.
            let moments = grid
                .repeat_initial_moments(&[0.1, -0.1, 0.1, -0.1])
                .unwrap();
            let report =
                search.try_candidate(CpuRootSeed::MagneticMoments(moments.clone()), None, 250);
            center_seed_attempts.push(json!({
                "route":"antiferromagnetic_zero_temperature", "initial_moments":moments,
                "total_cycle_budget":250, "report":format!("{report:?}"),
                "progress":take_progress_tails(&progress)
            }));
        }
        let owned_pp_handoff = search
            .certificate()
            .is_none()
            .then(|| owned_periodic_pulay_handoff(&mut search, &progress, 128, 250));
        // A separate, explicitly larger trajectory is justified by the retained
        // 242-cycle PP tail (1.43e-11): ordinary DIIS after 128 PP cycles stalls
        // at 4.29e-10. Preserve those failed attempts and strict thresholds.
        // This opt-in experiment has one fixed 384+128 cap; production controls
        // and the preceding 250-cycle candidates remain unchanged.
        let extended_pp_handoff = search
            .certificate()
            .is_none()
            .then(|| owned_periodic_pulay_handoff(&mut search, &progress, 384, 512));
        let external_warm_cycles: u64 = [owned_pp_handoff.as_ref(), extended_pp_handoff.as_ref()]
            .into_iter()
            .flatten()
            .map(|report| report["external_warm_cycles"].as_u64().unwrap_or(0))
            .sum();
        if [owned_pp_handoff.as_ref(), extended_pp_handoff.as_ref()]
            .into_iter()
            .flatten()
            .any(|report| report["budget_satisfied"] != true)
        {
            errors.push(format!(
                "{mesh:?} owned PP handoff exceeded its shared budget"
            ));
        }
        let center_result = grid.finish(&mut search, 250, MATRIX_TOLERANCE);
        println!(
            "GAMMA_DERIVATIVE_CENTER {}",
            json!({
                "mesh":mesh, "geometry":"graphite with declared 0.03/0.02 Bohr distortions",
                "primary_error":primary_error, "zero_charge_candidate":candidate,
                "initial_progress":initial_progress, "periodic_pulay_recovery":recovery,
                "center_seed_attempts":center_seed_attempts,
                "owned_pp_to_ordinary_handoff":owned_pp_handoff,
                "extended_owned_pp_to_ordinary_handoff":extended_pp_handoff,
                "external_preconditioning_cycles":external_warm_cycles,
                "total_recorded_cycles":search.work().completed_cycles() as u64 + external_warm_cycles,
                "qualification_scope":"stationarity, occupied projector, independent restart and translation",
                "occupied_virtual_stability_tested":false,
                "derivative_progress":take_progress_tails(&progress),
                "qualified":center_result.is_ok(),
                "error":center_result.as_ref().err().map(|e| e.to_string()),
                "energy_per_cell":center_result.as_ref().ok().map(|r| r.energy_per_input_cell),
                "certificate":search.certificate().map(|c| format!("{c:?}")),
                "work":format!("{:?}", search.work())
            })
        );
        let center = match center_result {
            Ok(value) => value,
            Err(error) => {
                errors.push(format!("{mesh:?} derivative center: {error}"));
                continue;
            }
        };
        let reference = search.reference().unwrap();
        let strain = center
            .deformation_derivative_per_input_cell
            .as_ref()
            .unwrap();
        let analytic_force = center.gradient_per_input_cell[[1, 1]];
        if analytic_force.abs() < 1e-4 {
            errors.push(format!(
                "{mesh:?} displaced carbon derivative is vacuous: {analytic_force:e}"
            ));
        }
        let continued_energy = |structure: Structure, label: &str, sign: f64, h: f64| {
            let first =
                reference.continue_at(structure.clone(), CPU_ROOT_CONTINUATION_DISTANCE_LIMIT);
            let mut attempts = vec![json!({
                "route":"ordinary_same_branch", "qualified":first.is_ok(),
                "error":first.as_ref().err().map(|error|error.to_string()),
                "progress":take_progress_tails(&progress)
            })];
            let outcome = match first {
                Ok(next) => Ok(next),
                Err(_) => {
                    // Retry from the immutable center with the same controls.
                    // This route only polishes the continued density; it
                    // never searches a competing cold electronic root.
                    let polished = reference.continue_at_with_polish(
                        structure,
                        CPU_ROOT_CONTINUATION_DISTANCE_LIMIT,
                        250,
                    );
                    attempts.push(json!({
                        "route":"same_branch_with_bounded_polish",
                        "additional_cycle_budget":250, "qualified":polished.is_ok(),
                        "error":polished.as_ref().err().map(|error|error.to_string()),
                        "progress":take_progress_tails(&progress)
                    }));
                    polished
                }
            };
            match outcome {
                Ok(next) => {
                    let certificate = next.certificate().expect("continued root certificate");
                    let energy =
                        next.result().expect("continued root energy").total / copies as f64;
                    println!(
                        "GAMMA_DERIVATIVE_ROOT {}",
                        json!({
                            "mesh":mesh, "coordinate":label, "sign":sign, "h":h,
                            "qualified":true, "energy_per_cell":energy,
                            "attempts":attempts,
                            "certificate":format!("{certificate:?}"),
                            "continuation":format!("{:?}",next.continuation()),
                            "work":format!("{:?}",next.work())
                        })
                    );
                    Some(energy)
                }
                Err(error) => {
                    println!(
                        "GAMMA_DERIVATIVE_ROOT {}",
                        json!({
                            "mesh":mesh, "coordinate":label, "sign":sign, "h":h,
                            "qualified":false, "error":error.to_string(),
                            "attempts":attempts
                        })
                    );
                    None
                }
            }
        };
        let mut derivative_errors = Vec::new();
        for h in [1e-4, 5e-5] {
            let energies = [-1.0, 1.0].map(|sign| {
                let mut structure = grid.supercell().clone();
                for cell in 0..copies {
                    structure.positions[cell * input.natoms + 1].y += sign * h;
                }
                continued_energy(structure, "carbon_1_y", sign, h)
            });
            match energies {
                [Some(minus), Some(plus)] => {
                    let numerical = (plus - minus) / (2.0 * h);
                    let error = (numerical - analytic_force).abs();
                    println!(
                        "GAMMA_FORCE_FD {}",
                        json!({
                            "mesh":mesh, "h_bohr":h, "analytic_hartree_per_bohr":analytic_force,
                            "finite_difference_hartree_per_bohr":numerical, "error":error
                        })
                    );
                    record(
                        &mut derivative_errors,
                        format!("{mesh:?} carbon force h={h}"),
                        error,
                        1e-6,
                    );
                }
                _ => derivative_errors.push(format!(
                    "{mesh:?} carbon force h={h} has an unqualified side"
                )),
            }
        }
        for (label, component) in [("isotropic", None), ("xy_shear", Some((0, 1)))] {
            let analytic = component.map_or_else(|| strain.diag().sum(), |(a, b)| strain[[a, b]]);
            for h in [2e-5, 1e-5] {
                let energies = [-1.0, 1.0].map(|sign| {
                    let mut deformation = nalgebra::Matrix3::identity();
                    if let Some((a, b)) = component {
                        deformation[(a, b)] += sign * h;
                    } else {
                        deformation *= 1.0 + sign * h;
                    }
                    let mut structure = grid.supercell().clone();
                    let vectors = deformation * structure.lattice.as_ref().unwrap().vectors;
                    structure.lattice = Some(mctc::io::Lattice::new(vectors));
                    for position in &mut structure.positions {
                        position.coords = deformation * position.coords;
                    }
                    continued_energy(structure, label, sign, h)
                });
                match energies {
                    [Some(minus), Some(plus)] => {
                        let numerical = (plus - minus) / (2.0 * h);
                        let error = (numerical - analytic).abs();
                        println!(
                            "GAMMA_STRAIN_FD {}",
                            json!({
                                "mesh":mesh, "component":label, "h":h, "analytic_hartree":analytic,
                                "finite_difference_hartree":numerical, "error":error
                            })
                        );
                        record(
                            &mut derivative_errors,
                            format!("{mesh:?} {label} strain h={h}"),
                            error,
                            2e-6,
                        );
                    }
                    _ => derivative_errors
                        .push(format!("{mesh:?} {label} h={h} has an unqualified side")),
                }
            }
        }
        errors.extend(derivative_errors);
    }
    assert!(
        errors.is_empty(),
        "Graphite complete force/strain failures:\n{}",
        errors.join("\n")
    );
}
