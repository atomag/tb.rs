//! Opt-in CPU Gamma geometry localization at independently qualified graphite roots.
//!
#![cfg(feature = "gxtb-audit")]

use mctc::io::{read_poscar, CoordinateUnit, Element, Structure};
use ndarray::{Array1, Array2};
use serde_json::{json, Value};
use std::{
    fs::File,
    path::PathBuf,
    sync::{Arc, Mutex},
};
use tb::container::ContainerCache;
use tb::disp::d4::{D4Dispersion, RealspaceCutoff};
use tb::electronic::ElectronicState;
use tb::scf::potential::materialize_ao_overlap_potential;
use tb::scf::{ScfGxtbPeriodicPulay, ScfProgress, ScfProgressCallback};
use tb::xtb::gxtb::{
    CpuRootSeed, GxtbCalculation, GxtbCpuRootSearch, GxtbPeriodicSampling, Model, PreparedSystem,
};
use tb::xtb::h0::gxtb_h0_anisotropy_field;
use tb::xtb::singlepoint::{
    gxtb_h0_anisotropy_fixed_density_field_adjoint,
    gxtb_h0_anisotropy_fixed_density_field_response,
    gxtb_h0_anisotropy_fixed_field_integral_response, GxtbPeriodicDerivativeInput,
};
use tb::xtb::{ElectronicTemperature, Gxtb, ScfOptions};

const MATRIX_TOLERANCE: f64 = 1e-8;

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
        energy_tolerance: 1e-11,
        density_tolerance: 1e-12,
        max_iter: 250,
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
        controls.max_iter = warm_cycle_cap;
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

fn maxabs(a: &Array2<f64>) -> f64 {
    assert!(
        a.iter().all(|v| v.is_finite()),
        "nonfinite diagnostic matrix"
    );
    a.iter().map(|v| v.abs()).fold(0.0, f64::max)
}
fn difference(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    assert_eq!(a.dim(), b.dim());
    maxabs(&(a - b))
}
fn dot(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    assert_eq!(a.dim(), b.dim());
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
fn rows(a: &Array2<f64>) -> Vec<Vec<f64>> {
    a.rows().into_iter().map(|r| r.to_vec()).collect()
}
fn record(errors: &mut Vec<String>, label: impl Into<String>, error: f64, tolerance: f64) {
    if !error.is_finite() || error > tolerance {
        errors.push(format!(
            "{}: error={error:.12e}, tolerance={tolerance:.1e}",
            label.into()
        ));
    }
}
fn eigen(a: &Array2<f64>) -> (Array1<f64>, Array2<f64>) {
    let scale = maxabs(a).max(1.0);
    assert!(difference(a, &a.t().to_owned()) / scale < 1e-12);
    let (v, u) = tb::lapack::eigenvalues_eigenvectors(a).unwrap();
    assert!(v.iter().chain(u.iter()).all(|x| x.is_finite()));
    assert!(maxabs(&(a.dot(&u) - u.dot(&Array2::from_diag(&v)))) / scale < 1e-11);
    assert!(maxabs(&(u.t().dot(&u) - Array2::<f64>::eye(a.nrows()))) < 1e-10);
    (v, u)
}
struct Metric {
    root: Array2<f64>,
    inverse: Array2<f64>,
    range: [f64; 2],
}
impl Metric {
    fn new(s: &Array2<f64>) -> Self {
        let (v, u) = eigen(s);
        let low = v.iter().copied().fold(f64::INFINITY, f64::min);
        let high = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            low > 1e-10 * high.max(1.0),
            "unresolved overlap metric; no truncation"
        );
        let root = u.dot(&Array2::from_diag(&v.mapv(f64::sqrt))).dot(&u.t());
        let inverse_root = u
            .dot(&Array2::from_diag(&v.mapv(|x| 1.0 / x.sqrt())))
            .dot(&u.t());
        let inverse = inverse_root.dot(&inverse_root);
        assert!(difference(&root.dot(&root), s) / high.max(1.0) < 1e-10);
        assert!(
            difference(
                &inverse_root.dot(s).dot(&inverse_root),
                &Array2::eye(s.nrows())
            ) < 1e-10
        );
        Self {
            root,
            inverse,
            range: [low, high],
        }
    }
    fn orthogonal(&self, p: &Array2<f64>) -> Array2<f64> {
        self.root.dot(p).dot(&self.root)
    }
}

struct Geometry {
    structure: Structure,
    model: Model,
    prepared: PreparedSystem,
    calculation: GxtbCalculation,
    dispersion: D4Dispersion,
}
struct Scalar {
    terms: Vec<(&'static str, f64)>,
    total: f64,
    state: ElectronicState,
}
impl Geometry {
    fn new(structure: Structure) -> tb::error::Result<Self> {
        let model = Model::from_gxtb_tables(&structure)?;
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)?;
        let calculation = method().prepare(structure.clone())?;
        let dispersion = D4Dispersion::from_gxtb(&structure)
            .with_cutoff(cutoff())?
            .with_cutoff_widths([5.0, 5.0])?;
        Ok(Self {
            structure,
            model,
            prepared,
            calculation,
            dispersion,
        })
    }
    fn scalar(&self, density: &[Array2<f64>]) -> tb::error::Result<Scalar> {
        let p = &self.prepared;
        let state = self
            .model
            .fixed_density_wavefunction_from_density_channels(
                &self.structure,
                &p.acp_basis,
                &p.scf_integrals,
                density,
            )?;
        let e = self
            .model
            .fixed_density_electronic_component_set_from_wavefunction_pre_scf_state(
                &self.structure,
                &p.acp_basis,
                &p.scf_integrals,
                &p.state,
                &p.one_electron,
                &state,
            )?;
        let rep = self
            .model
            .repulsion_energy_from_pre_scf_state_with_charges(
                &p.state,
                state.qat[0].as_slice().unwrap(),
                &mut self.model.new_cache(),
            )?;
        let d4 = self.dispersion.d4srev_source_state_from_charge(
            &self.structure,
            &mut ContainerCache::new(),
            &state.qat[0],
        )?;
        let total =
            e.total_energy + rep + d4.two_body_energy + d4.atm_energy + p.atomic_increment_energy;
        let mut terms = vec![
            ("eht", e.eeht.energy),
            ("h1_static", e.eh1_static.energy),
            ("acp", e.eacp.energy),
            ("tb1", e.e1.energy),
            ("tb2", e.e2.energy),
            ("tb3", e.e3.energy),
            ("tb4", e.e4.energy),
            ("aes", e.eaes.energy),
            ("spin", e.espin.energy),
            ("mfx_diagnostic_zero", e.emfx.energy),
            ("ofx_diagnostic_zero", e.eofx.energy),
            ("combined_exchange", e.ekfock.energy),
            ("current_charge_repulsion", rep),
            ("d4_pair", d4.two_body_energy),
            ("d4_atm", d4.atm_energy),
            ("atomic_increment", p.atomic_increment_energy),
        ];
        assert!(terms.iter().all(|(_, e)| e.is_finite()) && total.is_finite());
        assert!((terms.iter().map(|(_, e)| e).sum::<f64>() - total).abs() < 1e-10);
        terms.push(("complete", total));
        Ok(Scalar {
            terms,
            total,
            state,
        })
    }
}
fn scalar_json(s: &Scalar) -> Value {
    json!({"terms_hartree":s.terms,"total_hartree":s.total,
        "atom_charge_channels":s.state.qat.iter().map(|q|q.to_vec()).collect::<Vec<_>>(),
        "shell_charge_channels":s.state.qsh.iter().map(|q|q.to_vec()).collect::<Vec<_>>(),
        "dipoles":s.state.dpat.iter().map(rows).collect::<Vec<_>>(),
        "quadrupoles":s.state.qpat.iter().map(rows).collect::<Vec<_>>()})
}

fn weighted_orbitals(state: &ElectronicState) -> (Vec<Array2<f64>>, Vec<Array2<f64>>) {
    let mut p = Vec::new();
    let mut w = Vec::new();
    for spin in 0..state.nspin {
        let c = &state.coeff[spin];
        let occ = if state.nspin == 1 {
            &state.focc[0] + &state.focc[1]
        } else {
            state.focc[spin].clone()
        };
        assert_eq!(occ.len(), c.ncols());
        let energies = &state.emo[spin];
        assert_eq!(energies.len(), c.ncols());
        assert!(occ
            .iter()
            .chain(energies.iter())
            .chain(c.iter())
            .all(|v| v.is_finite()));
        p.push(c.dot(&Array2::from_diag(&occ)).dot(&c.t()));
        w.push(c.dot(&Array2::from_diag(&(&occ * energies))).dot(&c.t()));
    }
    (p, w)
}
fn run_mesh(mesh: [usize; 3], errors: &mut Vec<String>) -> tb::error::Result<()> {
    let mut input = graphite();
    input.positions[1].y += 0.03;
    input.positions[3].x += 0.02;
    let grid = GxtbPeriodicSampling::new(&input, mesh, 0, 8)?;
    let copies = grid.cell_count();
    let (controls, progress) = root_options_with_progress();
    let mut search = grid.prepare(method(), controls)?;
    let primary = format!("{:?}", search.qualify_with_polish(250));
    let zero = search.try_candidate(CpuRootSeed::ZeroCharge, None, 250);
    let initial_progress = take_progress_tails(&progress);
    let recovery = periodic_pulay_recovery(&mut search, &progress);
    let mut seeds = Vec::new();
    if search.certificate().is_none() {
        let report = search.try_thermal_candidate(0.001, 128, 250);
        seeds.push(
            json!({"route":"thermal_then_zero_temperature","temperature_hartree":0.001,
            "warm_cycle_cap":128,"total_cycle_budget":250,"report":format!("{report:?}"),
            "progress":take_progress_tails(&progress)}),
        );
    }
    if search.certificate().is_none() {
        let moments = grid.repeat_initial_moments(&[0.1, -0.1, 0.1, -0.1])?;
        let report = search.try_candidate(CpuRootSeed::MagneticMoments(moments.clone()), None, 250);
        seeds.push(json!({"route":"antiferromagnetic_zero_temperature","moments":moments,
            "total_cycle_budget":250,"report":format!("{report:?}"),"progress":take_progress_tails(&progress)}));
    }
    let owned = search
        .certificate()
        .is_none()
        .then(|| owned_periodic_pulay_handoff(&mut search, &progress, 128, 250));
    let extended = search
        .certificate()
        .is_none()
        .then(|| owned_periodic_pulay_handoff(&mut search, &progress, 384, 512));
    let external: u64 = [owned.as_ref(), extended.as_ref()]
        .into_iter()
        .flatten()
        .map(|v| v["external_warm_cycles"].as_u64().unwrap_or(0))
        .sum();
    let budget_ok = [owned.as_ref(), extended.as_ref()]
        .into_iter()
        .flatten()
        .all(|v| v["budget_satisfied"] == true);
    let center_result = grid.finish(&mut search, 250, MATRIX_TOLERANCE);
    println!(
        "GAMMA_GEOMETRY_CENTER {}",
        json!({"mesh":mesh,
        "primary":primary,"zero_charge":format!("{zero:?}"),
        "initial_progress":initial_progress,"periodic_pulay_recovery":recovery,"seeds":seeds,
        "owned_handoff":owned,"extended_owned_handoff":extended,"budget_satisfied":budget_ok,
        "total_recorded_cycles":search.work().completed_cycles() as u64+external,
        "work":format!("{:?}",search.work()),"derivative_progress":take_progress_tails(&progress),
        "qualified":center_result.is_ok(),"error":center_result.as_ref().err().map(|e|e.to_string()),
        "certificate":search.certificate().map(|c|format!("{c:?}")),
        "energy_per_cell":center_result.as_ref().ok().map(|r|r.energy_per_input_cell),
        "physical_stability_certified":false})
    );
    if !budget_ok {
        return Err(tb::error::Error::Numerical(
            "center recovery exceeded a declared budget".into(),
        ));
    }
    let center_result = center_result?;
    let native = search.calculation().state()?.unwrap().clone();
    let center = Geometry::new(grid.supercell().clone())?;
    let s0 = &center.prepared.scf_integrals.overlap;
    let metric0 = Metric::new(s0);
    let scalar0 = center.scalar(&native.density)?;
    let ledger = center
        .calculation
        .fixed_density_full_ledger(&scalar0.state, &options())?;
    let fresh_fock = ledger.matrices.hamiltonian.as_ref().unwrap();
    let (rebuilt_p, orbital_w) = weighted_orbitals(&native);
    let mut center_errors = Vec::new();
    record(
        &mut center_errors,
        "scalar/accepted SCF energy",
        (scalar0.total / copies as f64 - center_result.energy_per_input_cell).abs(),
        1e-9,
    );
    record(
        &mut center_errors,
        "fresh/accepted overlap",
        difference(s0, search.calculation().overlap()?),
        1e-10,
    );
    let d0 = native
        .density
        .iter()
        .map(|p| metric0.orthogonal(p))
        .collect::<Vec<_>>();
    let mut certificates = Vec::new();
    for spin in 0..native.nspin {
        let p = &native.density[spin];
        let f = &fresh_fock[spin];
        let w_right = p.dot(f).dot(&metric0.inverse);
        let w_physical = (&w_right + &w_right.t()) * 0.5;
        let representation = difference(p, &rebuilt_p[spin]);
        let native_x = difference(&orbital_w[spin], &native.xmat[spin]);
        let fresh_w = difference(&orbital_w[spin], &w_physical);
        let c = &native.coeff[spin];
        let orbital_residual =
            maxabs(&(f.dot(c) - s0.dot(c).dot(&Array2::from_diag(&native.emo[spin]))));
        let ortho = difference(&c.t().dot(s0).dot(c), &Array2::eye(c.ncols()));
        let (occupation, _) = eigen(&d0[spin]);
        let cap = if native.nspin == 1 { 2.0 } else { 1.0 };
        let bounds = [
            occupation.iter().copied().fold(f64::INFINITY, f64::min),
            occupation.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        ];
        record(
            &mut center_errors,
            format!("spin {spin} P from C/f"),
            representation,
            1e-9,
        );
        record(
            &mut center_errors,
            format!("spin {spin} orbital W/native X"),
            native_x,
            1e-9,
        );
        record(
            &mut center_errors,
            format!("spin {spin} orbital W/fresh physical F"),
            fresh_w,
            1e-8,
        );
        record(
            &mut center_errors,
            format!("spin {spin} fresh orbital eigenproblem"),
            orbital_residual,
            1e-8,
        );
        record(
            &mut center_errors,
            format!("spin {spin} orthonormality"),
            ortho,
            1e-10,
        );
        record(
            &mut center_errors,
            format!("spin {spin} occupation lower violation"),
            (-bounds[0]).max(0.0),
            1e-9,
        );
        record(
            &mut center_errors,
            format!("spin {spin} occupation upper violation"),
            (bounds[1] - cap).max(0.0),
            1e-9,
        );
        certificates.push(json!({"spin":spin,"P_from_C_f_error":representation,
            "orbital_W_native_X_error":native_x,"orbital_W_fresh_F_error":fresh_w,
            "fresh_F_eigenproblem_error":orbital_residual,"C_S_C_orthogonality_error":ortho,
            "metric_occupation_range":bounds,"occupation_cap":cap,"electrons":dot(p,s0)}));
    }
    let mut exchange = center
        .model
        .mfx_ofx_dense_fock_from_pre_scf_state_with_gxtb_defaults(
            &center.structure,
            &center.prepared.acp_basis,
            &center.prepared.state,
        )?;
    let source = exchange.source_generator_for_density_with_shell_charges(
        &center.structure,
        &center.prepared.acp_basis,
        s0,
        &native.density,
        native.nspin,
        Some(scalar0.state.qsh[0].view()),
    )?;
    let ex_response = exchange.kfock_runtime_derivative_for_density_with_shell_charges(
        &center.structure,
        &center.prepared.acp_basis,
        s0,
        &native.density,
        native.nspin,
        Some(scalar0.state.qsh[0].view()),
    )?;
    let potential = materialize_ao_overlap_potential(
        &ledger.scc_potential,
        &center.structure,
        &center.prepared.acp_basis,
    );
    let mut replay_state = native.clone();
    // Refresh charge/multipole sources but preserve the native C, occupations, epsilon and orbital W.
    replay_state.qat = scalar0.state.qat.clone();
    replay_state.qsh = scalar0.state.qsh.clone();
    replay_state.dpat = scalar0.state.dpat.clone();
    replay_state.qpat = scalar0.state.qpat.clone();
    let capsule = GxtbPeriodicDerivativeInput {
        wavefunction: replay_state,
        final_potential: potential,
        exchange_shell_potential_handoff: source.vsh_exchange.column(0).to_owned(),
    };
    let trace = center
        .calculation
        .evaluate_periodic_derivatives(&capsule, &options())?;
    let native_sigma = center_result
        .supercell
        .deformation_derivative
        .as_ref()
        .unwrap();
    record(
        &mut center_errors,
        "replay/native gradient",
        difference(&trace.gradient, &center_result.supercell.gradient) / copies as f64,
        1e-8,
    );
    record(
        &mut center_errors,
        "replay/native deformation derivative",
        difference(&trace.sigma, native_sigma) / copies as f64,
        1e-8,
    );
    assert_eq!(trace.boundaries.len(), 10);
    // The primary tblite H0 writer stores sym(dG outer vec), see checked-in
    // ref/tblite/src/tblite/xtb/h0.f90:450-452, SHA ac2201bd...31ed6.
    // The newer field-coordinate owner returns the full affine derivative.
    // Retain both tensors and test their individual scalar contractions;
    // never repair a total residual by silently symmetrizing that total.
    let field0 = gxtb_h0_anisotropy_field(&center.structure)?;
    let field_adjoint0 = gxtb_h0_anisotropy_fixed_density_field_adjoint(
        &center.structure,
        &center.prepared,
        &native.density,
    )?;
    let field_response = gxtb_h0_anisotropy_fixed_density_field_response(
        &center.structure,
        &center.prepared,
        &native.density,
    )?;
    let integral_response = gxtb_h0_anisotropy_fixed_field_integral_response(
        &center.structure,
        &center.prepared,
        &native.density,
    )?;
    let h1_center = scalar0
        .terms
        .iter()
        .find(|(name, _)| *name == "h1_static")
        .unwrap()
        .1;
    let h1_field_contraction = dot(&field_adjoint0, &field0);
    record(
        &mut center_errors,
        "static H1/image-aware field-adjoint scalar",
        (h1_center - h1_field_contraction).abs() / copies as f64,
        1e-10,
    );
    println!(
        "GAMMA_GEOMETRY_ANISOTROPY_ANCHOR {}",
        json!({"mesh":mesh,"static_h1_hartree":h1_center,
        "image_aware_field_contraction_hartree":h1_field_contraction,
        "field":rows(&field0),"field_adjoint":rows(&field_adjoint0),
        "field_full_affine_sigma":rows(&field_response.sigma),
        "integral_symmetric_strain_sigma":rows(&integral_response.sigma),
        "field_gradient":rows(&field_response.gradient),
        "integral_gradient":rows(&integral_response.gradient),
        "source_h0_sha256":"ac2201bde51a4444f5aa274653e75b26a3f8a4d459eb8e641ae1fed6f8b31ed6",
        "diagnostic_mutates_model":false})
    );
    println!(
        "GAMMA_GEOMETRY_ANCHOR {}",
        json!({"mesh":mesh,"scalar":scalar_json(&scalar0),
        "native_energy_hartree":center_result.supercell.energy.total,"checks":certificates,
        "overlap_eigenvalue_range":metric0.range,"overlap_condition":metric0.range[1]/metric0.range[0],
        "native_sigma":rows(native_sigma),"replay_sigma":rows(&trace.sigma),
        "native_gradient":rows(&center_result.supercell.gradient),"replay_gradient":rows(&trace.gradient),
        "orbital_W":orbital_w.iter().map(rows).collect::<Vec<_>>(),
        "exchange_overlap_adjoint":rows(&ex_response.overlap_handoff_adjoint),
        "native_C":native.coeff.iter().map(rows).collect::<Vec<_>>(),
        "native_epsilon":native.emo.iter().map(|a|a.to_vec()).collect::<Vec<_>>(),
        "native_raw_focc":native.focc.iter().map(|a|a.to_vec()).collect::<Vec<_>>(),
        "native_P":native.density.iter().map(rows).collect::<Vec<_>>(),
        "S":rows(s0),"fresh_physical_F":fresh_fock.iter().map(rows).collect::<Vec<_>>(),
        "failure_count":center_errors.len(),"failures":center_errors})
    );
    if !center_errors.is_empty() {
        errors.extend(center_errors);
        return Err(tb::error::Error::Numerical(
            "native center replay failed its hard gate".into(),
        ));
    }
    let mut previous_g = Array2::zeros(trace.gradient.dim());
    let mut previous_s = Array2::zeros((3, 3));
    for boundary in &trace.boundaries {
        println!(
            "GAMMA_GEOMETRY_WRITER {}",
            json!({"mesh":mesh,"writer":format!("{:?}",boundary.writer),
            "gradient_delta":rows(&(&boundary.gradient-&previous_g)),
            "sigma_delta":rows(&(&boundary.sigma-&previous_s)),
            "cumulative_sigma":rows(&boundary.sigma),"h0_dedcn":boundary.h0_dedcn.to_vec()})
        );
        previous_g = boundary.gradient.clone();
        previous_s = boundary.sigma.clone();
    }
    Ok(())
}

#[test]
#[ignore = "Qualify and replay distorted graphite centers"]
fn gxtb_graphite_gamma_center_replay() {
    let mut errors = Vec::new();
    for mesh in [[1, 1, 1], [2, 1, 1]] {
        if let Err(error) = run_mesh(mesh, &mut errors) {
            println!(
                "GAMMA_GEOMETRY_ERROR {}",
                json!({"mesh":mesh,"error":error.to_string()})
            );
            errors.push(format!("{mesh:?}: {error}"));
        }
    }
    println!(
        "GAMMA_GEOMETRY_RESULT {}",
        json!({"failure_count":errors.len(),"failures":errors,
        "displaced_scf_performed":false,"diagnostic_mutates_model":false})
    );
    assert!(
        errors.is_empty(),
        "frozen-density graphite geometry failures:\n{}",
        errors.join("\n")
    );
}
