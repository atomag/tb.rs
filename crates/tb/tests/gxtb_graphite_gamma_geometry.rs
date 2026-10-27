//! Opt-in CPU Gamma geometry localization at independently qualified graphite roots.
//!
//! For a stationary constrained orbital density P0, the geometry derivative is
//! d[E(R,P0)-sum_sigma Tr(W0_sigma S(R))]/dR,
//! W0_sigma=C_sigma diag(f_sigma epsilon_sigma) C_sigma^T.
//! This is the orbital Lagrange multiplier only. The production H0 writer adds
//! the exchange overlap adjoint separately; adding it to W here would count
//! that exchange dependence twice. Independent metric transport uses
//! D0=S0^(1/2) P0 S0^(1/2), P(R)=S(R)^(-1/2) D0 S(R)^(-1/2).
//! At a stationary center both derivatives agree without displaced SCF.
//! Primary convention: https://pyscf.org/_modules/pyscf/grad/rhf.html
//! (grad_elec and make_rdm1e, accessed 2026-10-09).
//!
//! Center recipe copied from gxtb_graphite_gamma_density.rs SHA
//! d3c0482577ed9977a4c0351cdd370998f4864ac9420ce6d60044bd09fa836dd6.
//! Scalar/Fock owners match the passing LiC6 density target SHA
//! 34646feb7b07e9807e13fdb624f59e3bef1cd130224fcc15011c05e8a6a6fa38.
//! Native analytic owner is GxtbCalculation::evaluate_periodic_derivatives.
//! The finite O11 panel and released zero-filled 3D exchange audit are not
//! the production periodic response and must not substitute for this owner.
#![cfg(feature = "gxtb-audit")]

use mctc::io::{read_poscar, CoordinateUnit, Element, Structure};
use nalgebra::Matrix3;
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
const GEOMETRY_TOLERANCE: f64 = 2e-6;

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
    inverse_root: Array2<f64>,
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
            inverse_root,
            inverse,
            range: [low, high],
        }
    }
    fn orthogonal(&self, p: &Array2<f64>) -> Array2<f64> {
        self.root.dot(p).dot(&self.root)
    }
    fn transport(&self, d: &Array2<f64>) -> Array2<f64> {
        self.inverse_root.dot(d).dot(&self.inverse_root)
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
fn coordinate_value(
    label: &str,
    gradient: &Array2<f64>,
    sigma: &Array2<f64>,
    copies: usize,
) -> f64 {
    match label {
        "carbon_1_y" => {
            (0..copies)
                .map(|cell| gradient[[4 * cell + 1, 1]])
                .sum::<f64>()
                / copies as f64
        }
        "isotropic" => sigma.diag().sum() / copies as f64,
        "xy_shear" => sigma[[0, 1]] / copies as f64,
        "yx_shear" => sigma[[1, 0]] / copies as f64,
        "symmetric_xy" => 0.5 * (sigma[[0, 1]] + sigma[[1, 0]]) / copies as f64,
        "rotation_xy" => (sigma[[0, 1]] - sigma[[1, 0]]) / copies as f64,
        _ => panic!("unknown coordinate"),
    }
}
fn displaced(original: &Structure, label: &str, t: f64, copies: usize) -> Structure {
    let mut out = original.clone();
    if label == "carbon_1_y" {
        for cell in 0..copies {
            out.positions[4 * cell + 1].y += t;
        }
    } else {
        let mut a = Matrix3::identity();
        match label {
            "isotropic" => a *= 1.0 + t,
            "xy_shear" => a[(0, 1)] += t,
            "yx_shear" => a[(1, 0)] += t,
            "symmetric_xy" => {
                a[(0, 1)] += 0.5 * t;
                a[(1, 0)] += 0.5 * t;
            }
            "rotation_xy" => {
                a[(0, 0)] = t.cos();
                a[(1, 1)] = t.cos();
                a[(0, 1)] = t.sin();
                a[(1, 0)] = -t.sin();
            }
            _ => panic!("unknown coordinate"),
        }
        out.lattice = Some(mctc::io::Lattice::new(
            a * out.lattice.as_ref().unwrap().vectors,
        ));
        for position in &mut out.positions {
            position.coords = a * position.coords;
        }
    }
    out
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
    let d4_response = center
        .dispersion
        .d4srev_fixed_charge_derivative_components(&center.structure, &scalar0.state.qat[0])?;
    let mut rep_g = Array2::zeros(trace.gradient.dim());
    let mut rep_s = Array2::zeros((3, 3));
    let cn = center
        .prepared
        .internal_coordination_derivatives
        .as_ref()
        .unwrap();
    center
        .model
        .repulsion_gradient_sigma_from_pre_scf_state_fixed_charges(
            &center.prepared.state,
            cn.cartesian_derivatives(),
            cn.lattice_derivatives(),
            scalar0.state.qat[0].as_slice().unwrap(),
            &mut center.model.new_cache(),
            &mut rep_g,
            &mut rep_s,
        )?;
    let mut rep_q = vec![0.0; center.structure.natoms];
    center
        .model
        .repulsion_charge_potential_from_pre_scf_state_with_charges(
            &center.prepared.state,
            scalar0.state.qat[0].as_slice().unwrap(),
            &mut center.model.new_cache(),
            &mut rep_q,
        )?;

    for (label, steps) in [
        ("carbon_1_y", [1e-4, 5e-5]),
        ("isotropic", [2e-5, 1e-5]),
        ("xy_shear", [2e-5, 1e-5]),
        ("yx_shear", [2e-5, 1e-5]),
        ("symmetric_xy", [2e-5, 1e-5]),
        ("rotation_xy", [2e-5, 1e-5]),
    ] {
        let analytic = coordinate_value(label, &trace.gradient, &trace.sigma, copies);
        for h in steps {
            let mut fixed_sides = Vec::new();
            let mut moved_sides = Vec::new();
            let mut s_sides = Vec::new();
            let mut lagrangian_sides = Vec::new();
            let mut anisotropy_sides = Vec::new();
            for sign in [-1.0, 1.0] {
                let g = Geometry::new(displaced(&center.structure, label, sign * h, copies))?;
                let s = &g.prepared.scf_integrals.overlap;
                let metric = Metric::new(s);
                let fixed = g.scalar(&native.density)?;
                let transported = d0.iter().map(|d| metric.transport(d)).collect::<Vec<_>>();
                let moved = g.scalar(&transported)?;
                let pulay = -orbital_w.iter().map(|w| dot(w, &(s - s0))).sum::<f64>();
                let lagrangian = fixed.total + pulay;
                let side_field = gxtb_h0_anisotropy_field(&g.structure)?;
                // This public adjoint traverses individual periodic images.
                // Only geometry moves: the center basis and P remain frozen.
                // The older dense integral Lagrangian loses local image shifts.
                let side_adjoint = gxtb_h0_anisotropy_fixed_density_field_adjoint(
                    &g.structure,
                    &center.prepared,
                    &native.density,
                )?;
                let field_only = dot(&field_adjoint0, &side_field);
                let integral_only = dot(&side_adjoint, &field0);
                anisotropy_sides.push([field_only, integral_only]);
                let mut transport_checks = Vec::new();
                for spin in 0..native.nspin {
                    let metric_error =
                        difference(&metric.orthogonal(&transported[spin]), &d0[spin]);
                    let trace_error =
                        (dot(&transported[spin], s) - dot(&native.density[spin], s0)).abs();
                    record(
                        errors,
                        format!("{mesh:?} {label} {sign} {h} transported metric"),
                        metric_error,
                        1e-9,
                    );
                    record(
                        errors,
                        format!("{mesh:?} {label} {sign} {h} transported electrons"),
                        trace_error,
                        1e-9,
                    );
                    transport_checks.push(json!({"spin":spin,"metric_density_error":metric_error,
                        "electron_error":trace_error,"fixed_P_electrons":dot(&native.density[spin],s),
                        "transported_electrons":dot(&transported[spin],s)}));
                }
                println!(
                    "GAMMA_GEOMETRY_SIDE {}",
                    json!({"mesh":mesh,"coordinate":label,"h":h,"sign":sign,
                    "fixed_P":scalar_json(&fixed),"metric_transport":scalar_json(&moved),
                    "orbital_pulay_hartree":pulay,"fixed_P_lagrangian_hartree":lagrangian,
                    "transport_checks":transport_checks,"overlap_eigenvalue_range":metric.range,
                    "qvszp_effective_charges":g.prepared.state.qvszp_effective_charges(),
                    "h0_qvszp_effective_charges":g.prepared.state.h0_qvszp_effective_charges(),
                    "S":rows(s),"anisotropy_field_only_hartree":field_only,
                    "anisotropy_frozen_field_integral_hartree":integral_only,
                    "displaced_scf_performed":false})
                );
                s_sides.push(s.clone());
                lagrangian_sides.push(lagrangian);
                fixed_sides.push(fixed);
                moved_sides.push(moved);
            }
            let norm = 2.0 * h * copies as f64;
            let fixed_fd = (lagrangian_sides[1] - lagrangian_sides[0]) / norm;
            let transported_fd = (moved_sides[1].total - moved_sides[0].total) / norm;
            let field_fd = (anisotropy_sides[1][0] - anisotropy_sides[0][0]) / norm;
            let integral_fd = (anisotropy_sides[1][1] - anisotropy_sides[0][1]) / norm;
            let field_analytic = coordinate_value(
                label,
                &field_response.gradient,
                &field_response.sigma,
                copies,
            );
            let integral_analytic = coordinate_value(
                label,
                &integral_response.gradient,
                &integral_response.sigma,
                copies,
            );
            let integral_same_contract =
                matches!(label, "carbon_1_y" | "isotropic" | "symmetric_xy");
            println!(
                "GAMMA_GEOMETRY_ANISOTROPY_FD {}",
                json!({
                    "mesh":mesh,"coordinate":label,"h":h,
                    "field_scalar_fd":field_fd,"field_full_affine_analytic":field_analytic,
                    "field_absolute_error":(field_fd-field_analytic).abs(),
                    "frozen_field_integral_scalar_fd":integral_fd,
                    "integral_symmetric_strain_analytic_contracted":integral_analytic,
                    "integral_same_semantic_contract":integral_same_contract,
                    "integral_signed_residual":integral_fd-integral_analytic,
                    "field_plus_integral_fd":field_fd+integral_fd,
                    "full_native_sigma_xy_minus_yx_per_cell":
                        (trace.sigma[[0,1]]-trace.sigma[[1,0]])/copies as f64,
                    "displaced_scf_performed":false,"diagnostic_mutates_model":false
                })
            );
            record(
                errors,
                format!("{mesh:?} {label} h={h} field-only affine scalar"),
                (field_fd - field_analytic).abs(),
                1e-8,
            );
            if integral_same_contract {
                record(
                    errors,
                    format!("{mesh:?} {label} h={h} frozen-field integral scalar"),
                    (integral_fd - integral_analytic).abs(),
                    GEOMETRY_TOLERANCE,
                );
            }
            if label == "rotation_xy" {
                record(
                    errors,
                    format!("{mesh:?} h={h} stationary rotational scalar"),
                    transported_fd.abs(),
                    GEOMETRY_TOLERANCE,
                );
            }
            let mut components = Vec::new();
            for ((name, minus), (name_plus, plus)) in
                fixed_sides[0].terms.iter().zip(&fixed_sides[1].terms)
            {
                assert_eq!(name, name_plus);
                let transport_minus = moved_sides[0]
                    .terms
                    .iter()
                    .find(|(n, _)| n == name)
                    .unwrap()
                    .1;
                let transport_plus = moved_sides[1]
                    .terms
                    .iter()
                    .find(|(n, _)| n == name)
                    .unwrap()
                    .1;
                components.push(json!({"component":name,"fixed_P_fd":(plus-minus)/norm,
                    "metric_transport_fd":(transport_plus-transport_minus)/norm}));
            }
            let ds = (&s_sides[1] - &s_sides[0]) / (2.0 * h);
            let dq = (&fixed_sides[1].state.qat[0] - &fixed_sides[0].state.qat[0]) / (2.0 * h);
            let dqsh = (&fixed_sides[1].state.qsh[0] - &fixed_sides[0].state.qsh[0]) / (2.0 * h);
            // These hybrid splits keep the native explicit analytic writer and
            // use independent finite differences only for its S/q chain sources.
            let exchange_hybrid = coordinate_value(
                label,
                &ex_response.explicit_mulliken_bocorr_gradient,
                &ex_response.explicit_mulliken_bocorr_sigma,
                copies,
            ) + (-dot(&ex_response.overlap_handoff_adjoint, &ds)
                + source
                    .vsh_exchange
                    .column(0)
                    .iter()
                    .zip(&dqsh)
                    .map(|(v, q)| v * q)
                    .sum::<f64>())
                / copies as f64;
            let rep_hybrid = coordinate_value(label, &rep_g, &rep_s, copies)
                + rep_q.iter().zip(&dq).map(|(v, q)| v * q).sum::<f64>() / copies as f64;
            let d4_g = &d4_response.two_body_pair_gradient + &d4_response.two_body_cn_gradient;
            let d4_s = &d4_response.two_body_pair_sigma + &d4_response.two_body_cn_sigma;
            let d4_hybrid = coordinate_value(label, &d4_g, &d4_s, copies)
                + d4_response
                    .two_body_charge_potential
                    .iter()
                    .zip(&dq)
                    .map(|(v, q)| v * q)
                    .sum::<f64>()
                    / copies as f64;
            let atm_analytic = coordinate_value(
                label,
                &d4_response.atm_gradient,
                &d4_response.atm_sigma,
                copies,
            );
            let mut hybrid_checks = Vec::new();
            for (name, hybrid) in [
                ("combined_exchange", exchange_hybrid),
                ("current_charge_repulsion", rep_hybrid),
                ("d4_pair", d4_hybrid),
                ("d4_atm", atm_analytic),
            ] {
                let plus = fixed_sides[1]
                    .terms
                    .iter()
                    .find(|(n, _)| *n == name)
                    .unwrap()
                    .1;
                let minus = fixed_sides[0]
                    .terms
                    .iter()
                    .find(|(n, _)| *n == name)
                    .unwrap()
                    .1;
                let fd = (plus - minus) / norm;
                hybrid_checks.push(
                    json!({"component":name,"hybrid_analytic_and_source_fd":hybrid,
                    "complete_fixed_P_component_fd":fd,"absolute_error":(hybrid-fd).abs()}),
                );
            }
            println!(
                "GAMMA_GEOMETRY_FD {}",
                json!({"mesh":mesh,"coordinate":label,"h":h,
                "analytic":analytic,"fixed_P_minus_orbital_Pulay_fd":fixed_fd,
                "metric_transport_fd":transported_fd,"fixed_P_absolute_error":(fixed_fd-analytic).abs(),
                "transport_absolute_error":(transported_fd-analytic).abs(),
                "two_independent_fd_absolute_difference":(fixed_fd-transported_fd).abs(),
                "orbital_Pulay_fd":-orbital_w.iter().map(|w|dot(w,&ds)).sum::<f64>()/copies as f64,
                "component_fds":components,"hybrid_component_checks":hybrid_checks,
                "displaced_scf_performed":false,"physical_stability_certified":false})
            );
            record(
                errors,
                format!("{mesh:?} {label} h={h} fixed P/Pulay"),
                (fixed_fd - analytic).abs(),
                GEOMETRY_TOLERANCE,
            );
            record(
                errors,
                format!("{mesh:?} {label} h={h} metric transport"),
                (transported_fd - analytic).abs(),
                GEOMETRY_TOLERANCE,
            );
            record(
                errors,
                format!("{mesh:?} {label} h={h} independent FD consistency"),
                (fixed_fd - transported_fd).abs(),
                GEOMETRY_TOLERANCE,
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "qualify distorted graphite centers, then localize complete geometry derivatives with no displaced SCF"]
fn gxtb_graphite_gamma_frozen_density_geometry_consistency() {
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
