use crate::basis::r#type::Cgto;
use crate::basis::BasisSet;
use crate::container::{ContainerCache, InteractionList};
use crate::context::Context;
use crate::coulomb::multipole::MultipoleInputScratch;
use crate::coulomb::{
    shell_coulomb_energy as model_shell_coulomb_energy,
    shell_coulomb_potential_into as model_shell_coulomb_potential_into, EffectiveCoulomb,
    Multipole, ShellCoulombCache, ThirdOrderInteraction,
};
use crate::disp::r#type::DispersionType;
use crate::error::{Error, Result};
use crate::integral::dipole::compute_dipole;
use crate::integral::overlap::compute_overlap;
use crate::integral::quadrupole::compute_quadrupole;
use crate::scf::convergence::{ConvergenceCriteria, ConvergenceStatus};
use crate::scf::info::{PotentialInfo, Resolution, ScfInfo};
use crate::scf::mixer::{BroydenMixer, LinearMixer, Mixer, PulayMixer};
use crate::scf::potential::{materialize_ao_overlap_potential, Potential, ScfPotentialScratch};
use crate::scf::shell_coulomb::{
    shell_coulomb_energy as legacy_shell_coulomb_energy,
    shell_coulomb_potential as legacy_shell_coulomb_potential,
};
use crate::scf::solver::{solve_generalized_eigenvalue, GeneralizedEigenSolver};
use crate::spin::SpinPolarization;
use crate::wavefunction::{
    apply_fermi_occupation, eeq_guess_shell_charges, load_restart_data, sad_guess_atomic_charges,
    shell_partition, RestartData, Wavefunction,
};
use crate::xtb::gfn2_coulomb_data::{GFN2_HUBBARD_DERIVS, GFN2_SHELL_HUBBARD_DERIVS};
use crate::xtb::h0::{CoreHamiltonian, HamiltonianIntegrals};
use mctc::io::Structure;
use nalgebra::Vector3;
use ndarray::{Array1, Array2};
use std::ops::{Deref, DerefMut};
use std::time::{Duration, Instant};

/// Local adapter to expose `BasisSet` through the integral traits.
struct IntegralBasisAdapter<'a> {
    basis: &'a BasisSet,
    ntypes: usize,
}

impl<'a> IntegralBasisAdapter<'a> {
    fn validate_for_structure(basis: &BasisSet, structure: &Structure) -> Result<()> {
        if basis.nsh_id.is_empty() {
            return Err(Error::Basis(
                "basis.nsh_id is empty; cannot map shell types to species".to_string(),
            ));
        }

        for iat in 0..structure.natoms {
            let nsh_at = *basis.nsh_at.get(iat).ok_or_else(|| {
                Error::Basis(format!(
                    "missing nsh_at mapping for atom {} (natoms={})",
                    iat, structure.natoms
                ))
            })?;
            let ish_at = *basis.ish_at.get(iat).ok_or_else(|| {
                Error::Basis(format!(
                    "missing ish_at mapping for atom {} (natoms={})",
                    iat, structure.natoms
                ))
            })?;

            for local_ish in 0..nsh_at {
                let ish = ish_at + local_ish;
                let ityp = *basis.sh2type.get(ish).ok_or_else(|| {
                    Error::Basis(format!("missing sh2type mapping for global shell {}", ish))
                })?;
                if ityp >= basis.nsh_id.len() {
                    return Err(Error::Basis(format!(
                        "invalid shell type index {} for shell {} (nsh_id len {})",
                        ityp,
                        ish,
                        basis.nsh_id.len()
                    )));
                }

                let nsh_for_type = basis.nsh_id[ityp];
                if local_ish >= nsh_for_type {
                    return Err(Error::Basis(format!(
                        "local shell {} out of range for type {} (nsh_id={})",
                        local_ish, ityp, nsh_for_type
                    )));
                }

                let idx = local_ish
                    .checked_mul(basis.nsh_id.len())
                    .and_then(|v| v.checked_add(ityp))
                    .ok_or_else(|| {
                        Error::Basis(format!(
                            "cgto index overflow for local shell {} type {}",
                            local_ish, ityp
                        ))
                    })?;
                let shells = basis.cgtos.get(idx).ok_or_else(|| {
                    Error::Basis(format!(
                        "missing cgtos entry for local shell {} type {} (flat index {})",
                        local_ish, ityp, idx
                    ))
                })?;
                if shells.is_empty() {
                    return Err(Error::Basis(format!(
                        "missing CGTO mapping for local shell {} type {}",
                        local_ish, ityp
                    )));
                }
            }
        }

        Ok(())
    }
}

impl<'a> crate::integral::overlap::Basis for IntegralBasisAdapter<'a> {
    fn nao(&self) -> usize {
        self.basis.nao()
    }

    fn nsh_id(&self, izp: usize) -> usize {
        *self
            .basis
            .nsh_id
            .get(izp)
            .expect("validated basis: missing nsh_id mapping")
    }

    fn nsh_at(&self, iat: usize) -> usize {
        *self
            .basis
            .nsh_at
            .get(iat)
            .expect("validated basis: missing nsh_at mapping")
    }

    fn ish_at(&self, iat: usize) -> usize {
        *self
            .basis
            .ish_at
            .get(iat)
            .expect("validated basis: missing ish_at mapping")
    }

    fn sh2type(&self, ish: usize) -> usize {
        *self
            .basis
            .sh2type
            .get(ish)
            .expect("validated basis: missing sh2type mapping")
    }

    fn iao_sh(&self, ish: usize) -> usize {
        *self
            .basis
            .iao_sh
            .get(ish)
            .expect("validated basis: missing iao_sh mapping")
    }

    fn cgto(&self, ish: usize, izp: usize) -> &Cgto {
        let idx = ish
            .checked_mul(self.ntypes)
            .and_then(|v| v.checked_add(izp))
            .expect("validated basis: cgto index overflow");
        self.basis
            .cgtos
            .get(idx)
            .and_then(|shells| shells.first())
            .expect("validated basis: missing CGTO mapping")
    }

    fn intcut(&self) -> mctc::env::Real {
        self.basis.intcut
    }

    fn cutoff(&self) -> mctc::env::Real {
        self.basis.realspace_cutoff(None)
    }
}

impl<'a> crate::integral::kinetic::Basis for IntegralBasisAdapter<'a> {
    fn nao(&self) -> usize {
        self.basis.nao()
    }

    fn nsh_id(&self, izp: usize) -> usize {
        *self
            .basis
            .nsh_id
            .get(izp)
            .expect("validated basis: missing nsh_id mapping")
    }

    fn nsh_at(&self, iat: usize) -> usize {
        *self
            .basis
            .nsh_at
            .get(iat)
            .expect("validated basis: missing nsh_at mapping")
    }

    fn ish_at(&self, iat: usize) -> usize {
        *self
            .basis
            .ish_at
            .get(iat)
            .expect("validated basis: missing ish_at mapping")
    }

    fn sh2type(&self, ish: usize) -> usize {
        *self
            .basis
            .sh2type
            .get(ish)
            .expect("validated basis: missing sh2type mapping")
    }

    fn iao_sh(&self, ish: usize) -> usize {
        *self
            .basis
            .iao_sh
            .get(ish)
            .expect("validated basis: missing iao_sh mapping")
    }

    fn cgto(&self, ish: usize, izp: usize) -> &Cgto {
        let idx = ish
            .checked_mul(self.ntypes)
            .and_then(|v| v.checked_add(izp))
            .expect("validated basis: cgto index overflow");
        self.basis
            .cgtos
            .get(idx)
            .and_then(|shells| shells.first())
            .expect("validated basis: missing CGTO mapping")
    }

    fn intcut(&self) -> mctc::env::Real {
        self.basis.intcut
    }

    fn cutoff(&self) -> mctc::env::Real {
        self.basis.realspace_cutoff(None)
    }
}

impl<'a> crate::integral::dipole::Basis for IntegralBasisAdapter<'a> {
    fn nao(&self) -> usize {
        self.basis.nao()
    }

    fn nsh_id(&self, izp: usize) -> usize {
        *self
            .basis
            .nsh_id
            .get(izp)
            .expect("validated basis: missing nsh_id mapping")
    }

    fn nsh_at(&self, iat: usize) -> usize {
        *self
            .basis
            .nsh_at
            .get(iat)
            .expect("validated basis: missing nsh_at mapping")
    }

    fn ish_at(&self, iat: usize) -> usize {
        *self
            .basis
            .ish_at
            .get(iat)
            .expect("validated basis: missing ish_at mapping")
    }

    fn sh2type(&self, ish: usize) -> usize {
        *self
            .basis
            .sh2type
            .get(ish)
            .expect("validated basis: missing sh2type mapping")
    }

    fn iao_sh(&self, ish: usize) -> usize {
        *self
            .basis
            .iao_sh
            .get(ish)
            .expect("validated basis: missing iao_sh mapping")
    }

    fn cgto(&self, ish: usize, izp: usize) -> &Cgto {
        let idx = ish
            .checked_mul(self.ntypes)
            .and_then(|v| v.checked_add(izp))
            .expect("validated basis: cgto index overflow");
        self.basis
            .cgtos
            .get(idx)
            .and_then(|shells| shells.first())
            .expect("validated basis: missing CGTO mapping")
    }

    fn intcut(&self) -> mctc::env::Real {
        self.basis.intcut
    }

    fn cutoff(&self) -> mctc::env::Real {
        self.basis.realspace_cutoff(None)
    }
}

/// SCF iteration settings
#[derive(Debug, Clone)]
pub struct ScfSettings {
    /// Convergence criteria
    pub convergence: ConvergenceCriteria,
    /// Mixer type and settings
    pub mixer: MixerSettings,
    /// Initial guess type
    pub initial_guess: InitialGuess,
    /// Level shifting parameter
    pub level_shift: Option<f64>,
    /// Electronic temperature for smearing
    pub temperature: f64,
    /// Whether to build the energy-weighted density matrix on SCF exit.
    pub build_xmat: bool,
    /// Whether to collect SCF diagnostic information such as dipole history.
    pub collect_info: bool,
    /// Optional in-memory restart wavefunction for SCF warm-starts.
    pub restart_wfn: Option<Wavefunction>,
}

#[derive(Debug, Clone)]
pub enum MixerSettings {
    /// No mixing (for testing)
    None,
    /// Linear mixing with fixed coefficient
    Linear { alpha: f64 },
    /// tblite-style modified Broyden mixer
    Broyden { memory: usize, damping: f64 },
    /// Pulay/DIIS mixer
    Pulay { max_vectors: usize, damping: f64 },
}

#[derive(Debug, Clone)]
pub enum InitialGuess {
    /// Fortran-style SAD population guess
    Sad,
    /// Core Hamiltonian guess (H0 eigenvectors)
    Core,
    /// Atomic density superposition
    Atomic,
    /// EEQ charge-initialized SCC guess
    Eeq,
    /// Read from previous calculation
    Restart { path: String },
}

impl Default for ScfSettings {
    fn default() -> Self {
        Self {
            convergence: ConvergenceCriteria::default(),
            mixer: MixerSettings::Broyden {
                memory: ConvergenceCriteria::default().max_iter,
                damping: 0.4,
            },
            initial_guess: InitialGuess::Sad,
            level_shift: None,
            temperature: 0.0,
            build_xmat: false,
            collect_info: true,
            restart_wfn: None,
        }
    }
}

/// SCF iteration result
#[derive(Debug, Clone)]
pub struct ScfResult {
    /// Convergence status
    pub status: ConvergenceStatus,
    /// Number of iterations performed
    pub iterations: usize,
    /// Final energy
    pub energy: f64,
    /// Final wavefunction
    pub wavefunction: Wavefunction,
    /// Finalized density-dependent SCC channels used to build the final-cycle Fock matrix
    pub final_potential: ScfPotentialScratch,
    /// Energy change in final iteration
    pub delta_e: f64,
    /// Density RMS in final iteration
    pub delta_p: f64,
    /// SCF diagnostic information
    pub info: ScfInfo,
}

#[derive(Debug, Clone)]
pub(crate) struct ScfGeometryCache {
    pub integrals: HamiltonianIntegrals,
    pub h0_matrix: Array2<f64>,
}

#[derive(Clone, Copy)]
pub(crate) struct ScfRuntime<'a> {
    pub cn: Option<&'a [f64]>,
    pub shell_selfenergy: Option<&'a [f64]>,
    pub multipole: Option<&'a Multipole>,
    pub third_order: Option<&'a ThirdOrderInteraction>,
    pub geometry: Option<&'a ScfGeometryCache>,
    pub interactions: Option<&'a InteractionList>,
}

struct PreparedGfn2ScfRuntime {
    geometry: ScfGeometryCache,
    multipole: Multipole,
    third_order: ThirdOrderInteraction,
}

impl PreparedGfn2ScfRuntime {
    fn as_runtime<'a>(&'a self, cn: Option<&'a [f64]>) -> ScfRuntime<'a> {
        ScfRuntime {
            cn,
            shell_selfenergy: None,
            multipole: Some(&self.multipole),
            third_order: Some(&self.third_order),
            geometry: Some(&self.geometry),
            interactions: None,
        }
    }
}

struct ScfScratch {
    scc_potential: ScfPotentialScratch,
    multipole_input: MultipoleInputScratch,
    disp_vat: Array1<f64>,
    /// Owned cache for GFN2 multipole matrices.
    /// Used to avoid rebuilding matrices twice per SCC iteration.
    multipole: Option<Multipole>,
}

impl ScfScratch {
    fn new(structure: &Structure, basis: &BasisSet, _nao: usize, nspin: usize) -> Self {
        Self {
            scc_potential: ScfPotentialScratch::new(structure, basis, nspin.max(1)),
            multipole_input: MultipoleInputScratch::default(),
            disp_vat: Array1::zeros(structure.natoms),
            multipole: None,
        }
    }

    fn ensure_scc_potential(&mut self, structure: &Structure, basis: &BasisSet, nspin: usize) {
        let target_nspin = nspin.max(1);
        if self.scc_potential.nat != structure.natoms
            || self.scc_potential.nsh != basis.nsh
            || self.scc_potential.nao != basis.nao
            || self.scc_potential.nspin != target_nspin
        {
            self.scc_potential = ScfPotentialScratch::new(structure, basis, target_nspin);
        }
    }
}

fn prepare_disp_vat_buffer(disp_vat: &mut Array1<f64>, natoms: usize) {
    if disp_vat.len() != natoms {
        *disp_vat = Array1::zeros(natoms);
    } else {
        disp_vat.fill(0.0);
    }
}

#[derive(Debug, Default, Clone)]
struct ScfTimingSummary {
    scf_loop_time: Duration,
    fock_build_time: Duration,
    scc_potential_time: Duration,
    eigensolver_prepare_time: Duration,
    eigensolver_time: Duration,
    fock_calls: usize,
    solver_calls: usize,
}

impl ScfTimingSummary {
    fn from_env() -> Option<Self> {
        std::env::var_os("CTB_DEBUG_SCF_TIMING").map(|_| Self::default())
    }

    fn pct(part: Duration, whole: Duration) -> f64 {
        let denom = whole.as_secs_f64();
        if denom > 0.0 {
            100.0 * part.as_secs_f64() / denom
        } else {
            0.0
        }
    }

    fn other_fock_time(&self) -> Duration {
        self.fock_build_time
            .checked_sub(self.scc_potential_time)
            .unwrap_or_default()
    }

    fn emit(&self, iterations: usize, nspin: usize) {
        let fock_avg_ms = if self.fock_calls > 0 {
            1_000.0 * self.fock_build_time.as_secs_f64() / self.fock_calls as f64
        } else {
            0.0
        };
        let scc_avg_ms = if self.fock_calls > 0 {
            1_000.0 * self.scc_potential_time.as_secs_f64() / self.fock_calls as f64
        } else {
            0.0
        };
        let other_fock_time = self.other_fock_time();
        let other_fock_avg_ms = if self.fock_calls > 0 {
            1_000.0 * other_fock_time.as_secs_f64() / self.fock_calls as f64
        } else {
            0.0
        };
        let solver_avg_ms = if self.solver_calls > 0 {
            1_000.0 * self.eigensolver_time.as_secs_f64() / self.solver_calls as f64
        } else {
            0.0
        };
        let solver_prepare_ms = 1_000.0 * self.eigensolver_prepare_time.as_secs_f64();

        eprintln!(
            "DBG_SCF_TIMING iterations={} nspin={} fock_calls={} solver_calls={} total_loop_ms={:.3}",
            iterations,
            nspin,
            self.fock_calls,
            self.solver_calls,
            1_000.0 * self.scf_loop_time.as_secs_f64()
        );
        eprintln!(
            "DBG_SCF_TIMING_BUCKET name=build_fock_from_h0 total_ms={:.3} avg_ms={:.3} pct={:.2}",
            1_000.0 * self.fock_build_time.as_secs_f64(),
            fock_avg_ms,
            Self::pct(self.fock_build_time, self.scf_loop_time)
        );
        eprintln!(
            "DBG_SCF_TIMING_BUCKET name=build_scc_potential_with_coulomb total_ms={:.3} avg_ms={:.3} pct={:.2}",
            1_000.0 * self.scc_potential_time.as_secs_f64(),
            scc_avg_ms,
            Self::pct(self.scc_potential_time, self.scf_loop_time)
        );
        eprintln!(
            "DBG_SCF_TIMING_BUCKET name=fock_assembly_other total_ms={:.3} avg_ms={:.3} pct={:.2}",
            1_000.0 * other_fock_time.as_secs_f64(),
            other_fock_avg_ms,
            Self::pct(other_fock_time, self.scf_loop_time)
        );
        eprintln!(
            "DBG_SCF_TIMING_BUCKET name=eigensolver.prepare_overlap total_ms={:.3} avg_ms={:.3} pct={:.2}",
            solver_prepare_ms,
            solver_prepare_ms,
            Self::pct(self.eigensolver_prepare_time, self.scf_loop_time)
        );
        eprintln!(
            "DBG_SCF_TIMING_BUCKET name=eigensolver.solve total_ms={:.3} avg_ms={:.3} pct={:.2}",
            1_000.0 * self.eigensolver_time.as_secs_f64(),
            solver_avg_ms,
            Self::pct(self.eigensolver_time, self.scf_loop_time)
        );
    }
}

struct RestartWavefunctionGuard {
    settings: *mut ScfSettings,
    wavefunction: Option<Wavefunction>,
    committed: bool,
}

impl RestartWavefunctionGuard {
    fn new(settings: *mut ScfSettings, wavefunction: Wavefunction) -> Self {
        Self {
            settings,
            wavefunction: Some(wavefunction),
            committed: false,
        }
    }

    fn into_inner(mut self) -> Wavefunction {
        self.committed = true;
        self.wavefunction
            .take()
            .expect("restart wavefunction guard missing wavefunction")
    }
}

impl Deref for RestartWavefunctionGuard {
    type Target = Wavefunction;

    fn deref(&self) -> &Self::Target {
        self.wavefunction
            .as_ref()
            .expect("restart wavefunction guard missing wavefunction")
    }
}

impl DerefMut for RestartWavefunctionGuard {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.wavefunction
            .as_mut()
            .expect("restart wavefunction guard missing wavefunction")
    }
}

impl Drop for RestartWavefunctionGuard {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        if let Some(wfn) = self.wavefunction.take() {
            // SAFETY: pointer comes from a live `&mut ScfSettings` passed into
            // `scf_iterate_with_coulomb_model`, and this guard never outlives
            // that call frame.
            unsafe {
                (*self.settings).restart_wfn = Some(wfn);
            }
        }
    }
}

/// Run SCF iterations
pub fn scf_iterate(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CoreHamiltonian,
    settings: &ScfSettings,
) -> Result<ScfResult> {
    scf_iterate_with_cn(structure, basis, hamiltonian, settings, None)
}

/// Run SCF iterations with optional precomputed coordination numbers.
///
/// The optional `cn` is used for the Fortran-style one-time shell selfenergy
/// construction in H0 (CN-dependent shift in `get_selfenergy`).
pub fn scf_iterate_with_cn(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CoreHamiltonian,
    settings: &ScfSettings,
    cn: Option<&[f64]>,
) -> Result<ScfResult> {
    scf_iterate_with_cn_dispersion(structure, basis, hamiltonian, settings, cn, None, None)
}

/// Run SCF iterations with optional precomputed coordination numbers and
/// an optional dispersion container (Fortran `next_scf` parity path).
pub fn scf_iterate_with_cn_dispersion(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CoreHamiltonian,
    settings: &ScfSettings,
    cn: Option<&[f64]>,
    dispersion: Option<&dyn DispersionType>,
    dcache: Option<&mut ContainerCache>,
) -> Result<ScfResult> {
    let mut settings_owned = settings.clone();
    if hamiltonian.is_gfn2() {
        let prepared = prepare_gfn2_scf_runtime(structure, basis, hamiltonian, cn)?;
        return scf_iterate_prepared_gfn2(
            structure,
            basis,
            hamiltonian,
            &mut settings_owned,
            cn,
            prepared.as_runtime(cn),
            dispersion,
            dcache,
        );
    }
    scf_iterate_with_coulomb_model(
        structure,
        basis,
        hamiltonian,
        None,
        None,
        &mut settings_owned,
        None,
        cn,
        None,
        dispersion,
        dcache,
        None,
    )
}

fn scf_iterate_prepared_gfn2(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CoreHamiltonian,
    settings: &mut ScfSettings,
    cn: Option<&[f64]>,
    runtime: ScfRuntime<'_>,
    dispersion: Option<&dyn DispersionType>,
    dcache: Option<&mut ContainerCache>,
) -> Result<ScfResult> {
    debug_assert!(hamiltonian.is_gfn2());
    scf_iterate_with_coulomb_model(
        structure,
        basis,
        hamiltonian,
        None,
        None,
        settings,
        None,
        cn,
        Some(runtime),
        dispersion,
        dcache,
        None,
    )
}

pub(crate) fn scf_iterate_with_coulomb_model<'a>(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CoreHamiltonian,
    coulomb: Option<&EffectiveCoulomb>,
    spin_polarization: Option<&SpinPolarization>,
    settings: &mut ScfSettings,
    mut shell_cache: Option<&mut ShellCoulombCache>,
    cn: Option<&[f64]>,
    runtime: Option<ScfRuntime<'a>>,
    dispersion: Option<&dyn DispersionType>,
    mut dcache: Option<&mut ContainerCache>,
    mut icache: Option<&mut ContainerCache>,
) -> Result<ScfResult> {
    // Extract all runtime fields at once to avoid consuming the option multiple times.
    // ScfRuntime uses references, so we can destructure without moving.
    let (cn_slice, runtime_multipole, third_order, interactions, geometry_cache, shell_selfenergy) =
        match runtime {
            Some(shared) => (
                shared.cn.or(cn),
                shared.multipole,
                shared.third_order,
                shared.interactions,
                shared.geometry,
                shared.shell_selfenergy,
            ),
            None => (cn, None, None, None, None, None),
        };
    let cn_slice = cn_slice.or(cn);
    if hamiltonian.is_gfn2() && third_order.is_none() {
        return Err(Error::InvalidInput(
            "missing prepared GFN2 third-order interaction".to_string(),
        ));
    }

    if std::env::var("CTB_DEBUG_CNSE").is_ok() {
        if let Some(cn_vals) = cn_slice {
            let norm = cn_vals.iter().map(|v| v * v).sum::<f64>().sqrt();
            let c1 = cn_vals.first().copied().unwrap_or(0.0);
            let c2 = cn_vals.get(1).copied().unwrap_or(0.0);
            eprintln!("DBG_CN_NORM {:.12}", norm);
            eprintln!("DBG_CN_12 {:.12} {:.12}", c1, c2);
        } else {
            eprintln!("DBG_CN_NORM 0.000000000000");
            eprintln!("DBG_CN_12 0.000000000000 0.000000000000");
        }
    }
    let target_electrons = reference_electron_count(hamiltonian, basis, structure);
    let spin =
        validate_spin_occupation_model(structure, target_electrons, spin_polarization.is_some())?;
    let nat = structure.natoms;
    let mixer_info = active_mixer_info(
        coulomb,
        third_order,
        spin_polarization,
        dispersion,
        interactions,
    );
    let mixer_block_dim = mixer_dimension(basis, nat, mixer_info).max(1);
    let mixer_dim = (spin.nspin.max(1) * mixer_block_dim).max(1);
    let owned_geometry_cache;
    let geometry = if let Some(cache) = geometry_cache {
        cache
    } else {
        owned_geometry_cache =
            build_scf_geometry_cache(hamiltonian, basis, structure, cn_slice, shell_selfenergy)?;
        &owned_geometry_cache
    };

    // Initialize SCF info tracking
    let mut scf_info = ScfInfo::new(settings.convergence.max_iter);
    let mut timing = ScfTimingSummary::from_env();
    let mut scratch = ScfScratch::new(structure, basis, basis.nao(), spin.nspin.max(1));

    // Keep a local owned multipole cache only when the caller did not already prebuild one.
    if hamiltonian.is_gfn2() && runtime_multipole.is_none() {
        scratch.multipole = Multipole::from_gfn2(structure, cn).ok();
    }

    // Initialize mixer
    let mut mixer: Box<dyn Mixer> = match &settings.mixer {
        MixerSettings::None => Box::new(LinearMixer::new(mixer_dim, 1.0)),
        MixerSettings::Linear { alpha } => Box::new(LinearMixer::new(mixer_dim, *alpha)),
        MixerSettings::Broyden { memory, damping } => {
            Box::new(BroydenMixer::new(mixer_dim, *memory, *damping))
        }
        MixerSettings::Pulay {
            max_vectors,
            damping,
        } => Box::new(PulayMixer::new(mixer_dim, *max_vectors, *damping)),
    };

    // Initial guess
    let initial_wfn = if let Some(restart_wfn) = settings.restart_wfn.take() {
        restart_wfn
    } else {
        match &settings.initial_guess {
            InitialGuess::Sad => {
                initial_guess_sad(hamiltonian, basis, structure, spin, target_electrons)?
            }
            InitialGuess::Core => initial_guess_core(
                hamiltonian,
                basis,
                structure,
                geometry,
                spin,
                target_electrons,
            )?,
            InitialGuess::Atomic => initial_guess_atomic(
                hamiltonian,
                basis,
                structure,
                geometry,
                spin,
                target_electrons,
            )?,
            InitialGuess::Eeq => initial_guess_eeq(
                hamiltonian,
                basis,
                structure,
                geometry,
                spin,
                target_electrons,
            )?,
            InitialGuess::Restart { path } => {
                initial_guess_restart(path, hamiltonian, basis, structure, spin, target_electrons)?
            }
        }
    };
    let mut wfn = RestartWavefunctionGuard::new(settings as *mut ScfSettings, initial_wfn);

    #[cfg(test)]
    if std::env::var_os("CTB_TEST_FAIL_SCF_AFTER_RESTART_MOVE").is_some() {
        return Err(Error::InvalidInput(
            "forced SCF failure after restart move".to_string(),
        ));
    }

    // Compute and cache one-electron multipole integrals for this SCF cycle.
    let integral_bundle = &geometry.integrals;
    let overlap = &integral_bundle.overlap;
    let h0_matrix = &geometry.h0_matrix;
    let eigensolver_prepare_started = timing.as_ref().map(|_| Instant::now());
    let mut eigensolver = GeneralizedEigenSolver::new(overlap.nrows())?;
    eigensolver.prepare_overlap(overlap)?;
    if let (Some(stats), Some(started)) = (timing.as_mut(), eigensolver_prepare_started) {
        stats.eigensolver_prepare_time += started.elapsed();
    }
    if std::env::var("CTB_DEBUG_H0INTS").is_ok() {
        let ov_norm = integral_bundle
            .overlap
            .iter()
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt();
        let dp_norm = integral_bundle
            .multipole_blocks
            .iter()
            .flat_map(|block| block.values()[..(3 * block.span.nrows * block.span.ncols)].iter())
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt();
        let qp_norm = integral_bundle
            .multipole_blocks
            .iter()
            .flat_map(|block| block.values()[(3 * block.span.nrows * block.span.ncols)..].iter())
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt();
        let h0_norm = h0_matrix.iter().map(|v| v * v).sum::<f64>().sqrt();
        eprintln!(
            "DBG_H0INTS_NORMS {:.12} {:.12} {:.12} {:.12}",
            ov_norm, dp_norm, qp_norm, h0_norm
        );
        if h0_matrix.nrows() > 0 && h0_matrix.ncols() > 0 {
            let dipole_dense = integral_bundle.materialize_dipole_dense(overlap.nrows());
            let quadrupole_dense = integral_bundle.materialize_quadrupole_dense(overlap.nrows());
            eprintln!(
                "DBG_H0INTS_11 {:.12} {:.12} {:.12} {:.12}",
                integral_bundle.overlap[[0, 0]],
                dipole_dense[0][[0, 0]],
                quadrupole_dense[0][[0, 0]],
                h0_matrix[[0, 0]]
            );
            if h0_matrix.nrows() > 1 && h0_matrix.ncols() > 0 {
                eprintln!(
                    "DBG_H0INTS_21 {:.12} {:.12} {:.12} {:.12}",
                    integral_bundle.overlap[[1, 0]],
                    dipole_dense[0][[1, 0]],
                    quadrupole_dense[0][[1, 0]],
                    h0_matrix[[1, 0]]
                );
            }
        }
    }

    if std::env::var("CTB_DEBUG_ENERGY").is_ok() {
        eprintln!(
            "  [scf] overlap diagonal: {:?}",
            (0..overlap.nrows())
                .map(|i| overlap[[i, i]])
                .collect::<Vec<_>>()
        );
        eprintln!(
            "  [scf] h0 diagonal: {:?}",
            (0..h0_matrix.nrows())
                .map(|i| h0_matrix[[i, i]])
                .collect::<Vec<_>>()
        );
    }

    debug_print_atomic_multipoles_if_requested(
        &wfn,
        structure,
        "iter-0-initial",
        Some(0),
        "initial",
    );
    // SCF loop
    let mut energy_prev = 0.0;
    for iter in 0..settings.convergence.max_iter {
        let iter_started = timing.as_ref().map(|_| Instant::now());
        if iter > 0 {
            mixer.next()?;
            mixer_get_into_wfn(&*mixer, &mut wfn, basis, nat, mixer_info);
        }

        // Only refresh the locally-owned fallback cache. Prebuilt runtime caches for
        // fixed-geometry singlepoints are already CN-synchronized.
        if let Some(ref mut multipole) = scratch.multipole {
            let _ = multipole.update(structure, cn);
        }

        // Build SCC potential once, then assemble Fock directly into coefficient buffers.
        let build_started = timing.as_ref().map(|_| Instant::now());
        let potential_started = timing.as_ref().map(|_| Instant::now());
        {
            let dcache_mut = dcache.as_deref_mut();
            let icache_mut = icache.as_deref_mut();
            update_scc_potential_for_fock(
                hamiltonian,
                &wfn,
                structure,
                basis,
                coulomb,
                shell_cache.as_deref_mut(),
                spin_polarization,
                cn_slice,
                runtime,
                dispersion,
                dcache_mut,
                icache_mut,
                &mut scratch,
            )?;
        }
        let potential_elapsed = potential_started.map(|started| started.elapsed());
        debug_print_potential_if_requested(iter + 1, &scratch.scc_potential);
        if wfn.nspin == 2 {
            if wfn.coeff.len() < 2 {
                return Err(Error::InvalidInput(
                    "missing spin-channel coefficient buffers".to_string(),
                ));
            }
            let potential = &scratch.scc_potential;
            let (up_slice, down_slice) = wfn.coeff.split_at_mut(1);
            let fock_up = &mut up_slice[0];
            let fock_down = &mut down_slice[0];
            fock_up.assign(h0_matrix);
            fock_down.assign(h0_matrix);
            apply_prepared_density_dependent_potential_pair_from_scratch_integrals(
                fock_up,
                1.0,
                fock_down,
                1.0,
                overlap,
                potential,
                basis,
                0,
                integral_bundle,
            );
            apply_prepared_density_dependent_potential_pair_from_scratch_integrals(
                fock_up,
                1.0,
                fock_down,
                -1.0,
                overlap,
                potential,
                basis,
                1,
                integral_bundle,
            );
        } else {
            if wfn.coeff.is_empty() {
                return Err(Error::InvalidInput(
                    "missing coefficient buffer for closed-shell SCF".to_string(),
                ));
            }
            let potential = &scratch.scc_potential;
            wfn.coeff[0].assign(h0_matrix);
            apply_prepared_density_dependent_potential_from_scratch_integrals(
                &mut wfn.coeff[0],
                overlap,
                potential,
                basis,
                0,
                1.0,
                integral_bundle,
            );
        }
        if let Some(stats) = timing.as_mut() {
            if let Some(started) = build_started {
                stats.fock_build_time += started.elapsed();
            }
            if let Some(elapsed) = potential_elapsed {
                stats.scc_potential_time += elapsed;
            }
            stats.fock_calls += 1;
        }
        if let Some(fock) = wfn.coeff.first() {
            debug_print_fock_if_requested(iter + 1, fock);
        }

        mixer_set_from_wfn(&mut *mixer, &wfn, basis, nat, mixer_info);

        let debug_projectors_requested = std::env::var("CTB_DEBUG_PROJECTOR").is_ok();
        let mut reduced_debug_solutions = Vec::with_capacity(wfn.nspin.max(1));

        // Solve eigenvalue problem
        for ispin in 0..wfn.nspin {
            let solver_started = timing.as_ref().map(|_| Instant::now());
            let wfn_ref: &mut Wavefunction = &mut wfn;
            let (coeff_channels, emo_channels) = (&mut wfn_ref.coeff, &mut wfn_ref.emo);
            let fock = coeff_channels
                .get_mut(ispin)
                .ok_or_else(|| Error::InvalidInput("missing Fock matrix".to_string()))?;
            let emo = emo_channels
                .get_mut(ispin)
                .ok_or_else(|| Error::InvalidInput("missing MO energy buffer".to_string()))?;
            eigensolver.solve_values_into_prepared_in_place(fock, overlap, emo)?;
            if let (Some(stats), Some(started)) = (timing.as_mut(), solver_started) {
                stats.eigensolver_time += started.elapsed();
                stats.solver_calls += 1;
            }
            if debug_projectors_requested {
                reduced_debug_solutions.push(crate::lapack::take_last_sygvr_reduced_solution());
            }
        }

        // Update occupation numbers (if using Fermi-Dirac)
        if settings.temperature > 0.0 {
            apply_fermi_occupation(&mut wfn, settings.temperature);
        }

        // Compute new density
        wfn.update_density();
        debug_print_projectors_if_requested(iter + 1, &wfn, &reduced_debug_solutions);
        wfn.refresh_mulliken_channels_from_integrals(integral_bundle);

        // Compute energy: E = tr(H0*D) + E_coulomb(charges) + E_3rd_order(charges)
        // This matches Fortran: get_electronic_energy(h0, density) + coulomb%get_energy(q)
        let energy = {
            let dcache_mut = dcache.as_deref_mut();
            let icache_mut = icache.as_deref_mut();
            // Prefer scratch multipole cache (GFN2), fallback to runtime multipole
            let multipole = scratch
                .multipole
                .as_ref()
                .or_else(|| runtime.and_then(|shared| shared.multipole));
            compute_scf_energy_fortran(
                iter + 1,
                h0_matrix,
                &wfn,
                hamiltonian,
                structure,
                basis,
                coulomb,
                shell_cache.as_deref_mut(),
                spin_polarization,
                cn_slice,
                runtime,
                settings.temperature,
                dispersion,
                dcache_mut,
                icache_mut,
                &mut scratch.multipole_input,
                multipole,
            )?
        };

        let delta_e = (energy - energy_prev).abs();

        let label = format!("iter-{}-pre-mix", iter + 1);
        debug_print_atomic_multipoles_if_requested(
            &wfn,
            structure,
            &label,
            Some(iter + 1),
            "pre_mix",
        );

        // Mixed-variable SCC update (tblite-style): shell charges and, for GFN2,
        // atom-resolved dipole/quadrupole channels are mixed in one vector.
        mixer_diff_from_wfn(&mut *mixer, &wfn, basis, nat, mixer_info);
        let delta_p = mixer.get_error();
        let label = format!("iter-{}-post-mix", iter + 1);
        debug_print_atomic_multipoles_if_requested(
            &wfn,
            structure,
            &label,
            Some(iter + 1),
            "post_mix",
        );

        let energy_converged = delta_e < settings.convergence.energy;
        let density_converged = delta_p < settings.convergence.density;
        let status = match (energy_converged, density_converged) {
            (true, true) => ConvergenceStatus::FullyConverged,
            (true, false) => ConvergenceStatus::EnergyConverged,
            (false, true) => ConvergenceStatus::DensityConverged,
            (false, false) => ConvergenceStatus::NotConverged,
        };

        // Compute orbital gradient for diagnostics
        let orbital_gradient = delta_p;

        if settings.collect_info {
            let dipole = compute_wavefunction_dipole(&wfn, integral_bundle);

            // Record iteration info including molecular dipole (Fortran SCF info parity)
            scf_info.record_iteration(
                iter + 1,
                energy,
                delta_e,
                delta_p,
                orbital_gradient,
                &wfn,
                Some(dipole),
            );
        }

        if let (Some(stats), Some(started)) = (timing.as_mut(), iter_started) {
            stats.scf_loop_time += started.elapsed();
        }

        // Update for next iteration
        energy_prev = energy;

        // Check if converged
        match status {
            ConvergenceStatus::FullyConverged => {
                debug_print_atomic_multipoles_if_requested(
                    &wfn,
                    structure,
                    "converged",
                    None,
                    "final",
                );
                // Finalize SCF info
                if settings.collect_info {
                    let final_dipole = compute_wavefunction_dipole(&wfn, integral_bundle);
                    scf_info.finalize(energy, &wfn, Some(final_dipole));
                }

                // Compute energy-weighted density for gradient/stress calculations
                let mut wfn_final = wfn.into_inner();
                if settings.build_xmat {
                    wfn_final.update_energy_weighted_density();
                } else {
                    wfn_final.clear_energy_weighted_density();
                }
                if let Some(stats) = timing.as_ref() {
                    stats.emit(iter + 1, wfn_final.nspin.max(1));
                }

                let ScfScratch { scc_potential: final_potential, .. } = scratch;
                return Ok(ScfResult {
                    status,
                    iterations: iter + 1,
                    energy,
                    wavefunction: wfn_final,
                    final_potential,
                    delta_e,
                    delta_p,
                    info: scf_info,
                });
            }
            ConvergenceStatus::MaxIterationsReached => {
                debug_print_atomic_multipoles_if_requested(
                    &wfn, structure, "max-iter", None, "final",
                );
                if settings.collect_info {
                    let final_dipole = compute_wavefunction_dipole(&wfn, integral_bundle);
                    scf_info.finalize(energy, &wfn, Some(final_dipole));
                }

                // Compute energy-weighted density for gradient/stress calculations
                let mut wfn_final = wfn.into_inner();
                if settings.build_xmat {
                    wfn_final.update_energy_weighted_density();
                } else {
                    wfn_final.clear_energy_weighted_density();
                }
                if let Some(stats) = timing.as_ref() {
                    stats.emit(iter + 1, wfn_final.nspin.max(1));
                }

                let ScfScratch { scc_potential: final_potential, .. } = scratch;
                return Ok(ScfResult {
                    status,
                    iterations: iter + 1,
                    energy,
                    wavefunction: wfn_final,
                    final_potential,
                    delta_e,
                    delta_p,
                    info: scf_info,
                });
            }
            _ => continue,
        }
    }

    // Max iterations reached
    debug_print_atomic_multipoles_if_requested(&wfn, structure, "max-iter", None, "final");
    if settings.collect_info {
        let final_dipole = compute_wavefunction_dipole(&wfn, integral_bundle);
        scf_info.finalize(energy_prev, &wfn, Some(final_dipole));
    }

    // Compute energy-weighted density for gradient/stress calculations
    let mut wfn_final = wfn.into_inner();
    if settings.build_xmat {
        wfn_final.update_energy_weighted_density();
    } else {
        wfn_final.clear_energy_weighted_density();
    }
    if let Some(stats) = timing.as_ref() {
        stats.emit(settings.convergence.max_iter, wfn_final.nspin.max(1));
    }

    let ScfScratch { scc_potential: final_potential, .. } = scratch;
    Ok(ScfResult {
        status: ConvergenceStatus::MaxIterationsReached,
        iterations: settings.convergence.max_iter,
        energy: energy_prev,
        wavefunction: wfn_final,
        final_potential,
        delta_e: 0.0,
        delta_p: 0.0,
        info: scf_info,
    })
}

type ReducedDebugSolution = (Array2<f64>, Array1<f64>, Array2<f64>);

fn debug_print_projectors_if_requested(
    iter: usize,
    wfn: &Wavefunction,
    reduced_debug_solutions: &[Option<ReducedDebugSolution>],
) {
    if std::env::var("CTB_DEBUG_PROJECTOR").is_err() {
        return;
    }

    let nspin = wfn.nspin.max(1);
    for ispin in 0..nspin {
        let Some((reduced_matrix, reduced_eigenvalues, reduced_vectors)) = reduced_debug_solutions
            .get(ispin)
            .and_then(|entry| entry.as_ref())
        else {
            continue;
        };
        let Some(focc) = wfn.logical_occupation(ispin) else {
            continue;
        };
        let ao_density = wfn.density.get(ispin).unwrap_or_else(|| &wfn.density[0]);

        let mut reduced_vectors_dbg = reduced_vectors.clone();
        canonicalize_vector_signs_debug(&mut reduced_vectors_dbg);

        let (e1, e2, e3, e4, homo_idx, lumo_idx, ehomo, elumo) =
            reduced_eigenvalue_snapshot(reduced_eigenvalues, &focc);
        let (y11, y21, y31, y12, y22, y32, y1h, y2h, y3h, y1l, y2l, y3l) =
            reduced_vector_snapshot(&reduced_vectors_dbg, &focc);
        let (hm_fro, hm_trace, hm11, hm12, hm22, hmhh, hmhl, hmll) =
            reduced_matrix_snapshot(reduced_matrix, &focc);
        let reduced_projector = build_projector_matrix(&reduced_vectors_dbg, &focc);
        let (reduced_norm, reduced_trace, reduced_p11, reduced_p12, reduced_p22) =
            matrix_snapshot(&reduced_projector);
        let (ao_norm, ao_trace, ao_p11, ao_p12, ao_p22) = matrix_snapshot(ao_density);

        if nspin == 1 {
            eprintln!(
                "DBG_SCF_REDUCED_MATRIX iter={} fro={:.16e} trace={:.16e} h11={:.16e} h12={:.16e} h22={:.16e} hhh={:.16e} hhl={:.16e} hll={:.16e}",
                iter, hm_fro, hm_trace, hm11, hm12, hm22, hmhh, hmhl, hmll
            );
            eprintln!(
                "DBG_SCF_REDUCED_EVAL iter={} e1={:.16e} e2={:.16e} e3={:.16e} e4={:.16e} homo_idx={:.1} lumo_idx={:.1} ehomo={:.16e} elumo={:.16e}",
                iter, e1, e2, e3, e4, homo_idx, lumo_idx, ehomo, elumo
            );
            eprintln!(
                "DBG_SCF_REDUCED_Y iter={} y11={:.16e} y21={:.16e} y31={:.16e} y12={:.16e} y22={:.16e} y32={:.16e} y1h={:.16e} y2h={:.16e} y3h={:.16e} y1l={:.16e} y2l={:.16e} y3l={:.16e}",
                iter, y11, y21, y31, y12, y22, y32, y1h, y2h, y3h, y1l, y2l, y3l
            );
            eprintln!(
                "DBG_SCF_REDUCED_PROJECTOR iter={} fro={:.16e} trace={:.16e} p11={:.16e} p12={:.16e} p22={:.16e}",
                iter, reduced_norm, reduced_trace, reduced_p11, reduced_p12, reduced_p22
            );
            eprintln!(
                "DBG_SCF_AO_PROJECTOR iter={} fro={:.16e} trace={:.16e} p11={:.16e} p12={:.16e} p22={:.16e}",
                iter, ao_norm, ao_trace, ao_p11, ao_p12, ao_p22
            );
        } else {
            eprintln!(
                "DBG_SCF_REDUCED_MATRIX iter={} spin={} fro={:.16e} trace={:.16e} h11={:.16e} h12={:.16e} h22={:.16e} hhh={:.16e} hhl={:.16e} hll={:.16e}",
                iter, ispin, hm_fro, hm_trace, hm11, hm12, hm22, hmhh, hmhl, hmll
            );
            eprintln!(
                "DBG_SCF_REDUCED_EVAL iter={} spin={} e1={:.16e} e2={:.16e} e3={:.16e} e4={:.16e} homo_idx={:.1} lumo_idx={:.1} ehomo={:.16e} elumo={:.16e}",
                iter, ispin, e1, e2, e3, e4, homo_idx, lumo_idx, ehomo, elumo
            );
            eprintln!(
                "DBG_SCF_REDUCED_Y iter={} spin={} y11={:.16e} y21={:.16e} y31={:.16e} y12={:.16e} y22={:.16e} y32={:.16e} y1h={:.16e} y2h={:.16e} y3h={:.16e} y1l={:.16e} y2l={:.16e} y3l={:.16e}",
                iter, ispin, y11, y21, y31, y12, y22, y32, y1h, y2h, y3h, y1l, y2l, y3l
            );
            eprintln!(
                "DBG_SCF_REDUCED_PROJECTOR iter={} spin={} fro={:.16e} trace={:.16e} p11={:.16e} p12={:.16e} p22={:.16e}",
                iter, ispin, reduced_norm, reduced_trace, reduced_p11, reduced_p12, reduced_p22
            );
            eprintln!(
                "DBG_SCF_AO_PROJECTOR iter={} spin={} fro={:.16e} trace={:.16e} p11={:.16e} p12={:.16e} p22={:.16e}",
                iter, ispin, ao_norm, ao_trace, ao_p11, ao_p12, ao_p22
            );
        }
    }
}

fn debug_print_fock_if_requested(iter: usize, fock: &Array2<f64>) {
    if std::env::var("CTB_DEBUG_FOCK").is_err() {
        return;
    }

    let (fro, trace, h11, h12, h22) = matrix_snapshot(fock);
    eprintln!(
        "DBG_SCF_FOCK iter={} fro={:.16e} trace={:.16e} h11={:.16e} h12={:.16e} h22={:.16e}",
        iter, fro, trace, h11, h12, h22
    );
}

fn build_projector_matrix(coeffs: &Array2<f64>, focc: &Array1<f64>) -> Array2<f64> {
    let nocc = coeffs.ncols().min(focc.len());
    if coeffs.nrows() == 0 || nocc == 0 {
        return Array2::zeros((coeffs.nrows(), coeffs.nrows()));
    }

    let occ = focc.slice(ndarray::s![..nocc]).to_owned();
    let coeffs = coeffs.slice(ndarray::s![.., ..nocc]).to_owned();
    coeffs.dot(&Array2::from_diag(&occ)).dot(&coeffs.t())
}

fn reduced_eigenvalue_snapshot(
    eigenvalues: &Array1<f64>,
    focc: &Array1<f64>,
) -> (f64, f64, f64, f64, f64, f64, f64, f64) {
    let e1 = eigenvalues.get(0).copied().unwrap_or(0.0);
    let e2 = eigenvalues.get(1).copied().unwrap_or(0.0);
    let e3 = eigenvalues.get(2).copied().unwrap_or(0.0);
    let e4 = eigenvalues.get(3).copied().unwrap_or(0.0);
    let homo = last_occupied_index(focc, eigenvalues.len());
    let lumo = homo.and_then(|idx| (idx + 1 < eigenvalues.len()).then_some(idx + 1));
    let homo_idx = homo.map_or(0.0, |idx| (idx + 1) as f64);
    let lumo_idx = lumo.map_or(0.0, |idx| (idx + 1) as f64);
    let ehomo = homo
        .and_then(|idx| eigenvalues.get(idx))
        .copied()
        .unwrap_or(0.0);
    let elumo = lumo
        .and_then(|idx| eigenvalues.get(idx))
        .copied()
        .unwrap_or(0.0);
    (e1, e2, e3, e4, homo_idx, lumo_idx, ehomo, elumo)
}

fn reduced_vector_snapshot(
    vectors: &Array2<f64>,
    focc: &Array1<f64>,
) -> (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) {
    let homo = last_occupied_index(focc, vectors.ncols());
    let lumo = homo.and_then(|idx| (idx + 1 < vectors.ncols()).then_some(idx + 1));
    (
        vector_entry(vectors, 0, 0),
        vector_entry(vectors, 1, 0),
        vector_entry(vectors, 2, 0),
        vector_entry(vectors, 0, 1),
        vector_entry(vectors, 1, 1),
        vector_entry(vectors, 2, 1),
        homo.map_or(0.0, |col| vector_entry(vectors, 0, col)),
        homo.map_or(0.0, |col| vector_entry(vectors, 1, col)),
        homo.map_or(0.0, |col| vector_entry(vectors, 2, col)),
        lumo.map_or(0.0, |col| vector_entry(vectors, 0, col)),
        lumo.map_or(0.0, |col| vector_entry(vectors, 1, col)),
        lumo.map_or(0.0, |col| vector_entry(vectors, 2, col)),
    )
}

fn reduced_matrix_snapshot(
    matrix: &Array2<f64>,
    focc: &Array1<f64>,
) -> (f64, f64, f64, f64, f64, f64, f64, f64) {
    let homo = last_occupied_index(focc, matrix.ncols());
    let lumo = homo.and_then(|idx| (idx + 1 < matrix.ncols()).then_some(idx + 1));
    let trace = (0..matrix.nrows().min(matrix.ncols()))
        .map(|idx| matrix[[idx, idx]])
        .sum::<f64>();
    let fro = matrix.iter().map(|value| value * value).sum::<f64>().sqrt();
    (
        fro,
        trace,
        matrix.get((0, 0)).copied().unwrap_or(0.0),
        matrix.get((0, 1)).copied().unwrap_or(0.0),
        matrix.get((1, 1)).copied().unwrap_or(0.0),
        homo.and_then(|idx| matrix.get((idx, idx)).copied())
            .unwrap_or(0.0),
        homo.and_then(|h| lumo.and_then(|l| matrix.get((h, l)).copied()))
            .unwrap_or(0.0),
        lumo.and_then(|idx| matrix.get((idx, idx)).copied())
            .unwrap_or(0.0),
    )
}

fn canonicalize_vector_signs_debug(vectors: &mut Array2<f64>) {
    for col in 0..vectors.ncols() {
        let mut pivot_row = 0usize;
        let mut pivot_abs = 0.0_f64;
        for row in 0..vectors.nrows() {
            let value_abs = vectors[[row, col]].abs();
            if value_abs > pivot_abs {
                pivot_abs = value_abs;
                pivot_row = row;
            }
        }

        if pivot_abs > 0.0 && vectors[[pivot_row, col]] < 0.0 {
            for row in 0..vectors.nrows() {
                vectors[[row, col]] = -vectors[[row, col]];
            }
        }
    }
}

fn last_occupied_index(focc: &Array1<f64>, ncols: usize) -> Option<usize> {
    let n = focc.len().min(ncols);
    (0..n).rfind(|&idx| focc[idx].abs() > 1.0e-12)
}

fn vector_entry(vectors: &Array2<f64>, row: usize, col: usize) -> f64 {
    vectors.get((row, col)).copied().unwrap_or(0.0)
}

fn matrix_snapshot(matrix: &Array2<f64>) -> (f64, f64, f64, f64, f64) {
    let fro = matrix.iter().map(|value| value * value).sum::<f64>().sqrt();
    let trace = matrix.diag().sum();
    let p11 = matrix.get((0, 0)).copied().unwrap_or(0.0);
    let p12 = matrix.get((0, 1)).copied().unwrap_or(0.0);
    let p22 = matrix.get((1, 1)).copied().unwrap_or(0.0);
    (fro, trace, p11, p12, p22)
}

fn debug_print_potential_if_requested(iter: usize, potential: &ScfPotentialScratch) {
    if std::env::var("CTB_DEBUG_POT").is_err() {
        return;
    }

    let vat_norm = potential
        .vat
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    let vat1 = potential.vat.get((0, 0)).copied().unwrap_or(0.0);
    let vat2 = potential.vat.get((1, 0)).copied().unwrap_or(0.0);
    let vsh_norm = potential
        .vsh
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    let vsh1 = potential.vsh.get((0, 0)).copied().unwrap_or(0.0);
    let vsh2 = potential.vsh.get((1, 0)).copied().unwrap_or(0.0);
    let vdp_norm = potential
        .vdp
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    let vdp_x = potential.vdp.get((0, 0, 0)).copied().unwrap_or(0.0);
    let vdp_y = potential.vdp.get((1, 0, 0)).copied().unwrap_or(0.0);
    let vdp_z = potential.vdp.get((2, 0, 0)).copied().unwrap_or(0.0);
    let vqp_norm = potential
        .vqp
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    let vqp_xx = potential.vqp.get((0, 0, 0)).copied().unwrap_or(0.0);
    let vqp_xy = potential.vqp.get((1, 0, 0)).copied().unwrap_or(0.0);

    eprintln!(
        "DBG_SCF_POT iter={} vat_norm={:.16e} vat1={:.16e} vat2={:.16e} vsh_norm={:.16e} vsh1={:.16e} vsh2={:.16e} vdp_norm={:.16e} vdp_x={:.16e} vdp_y={:.16e} vdp_z={:.16e} vqp_norm={:.16e} vqp_xx={:.16e} vqp_xy={:.16e}",
        iter,
        vat_norm,
        vat1,
        vat2,
        vsh_norm,
        vsh1,
        vsh2,
        vdp_norm,
        vdp_x,
        vdp_y,
        vdp_z,
        vqp_norm,
        vqp_xx,
        vqp_xy
    );
}

fn debug_print_atomic_multipoles_if_requested(
    wfn: &Wavefunction,
    structure: &Structure,
    label: &str,
    iter: Option<usize>,
    phase: &str,
) {
    let debug_full = std::env::var("CTB_DEBUG_MULTIPOLE").is_ok();
    let debug_iter = std::env::var("CTB_DEBUG_MULTIPOLE_ITER").is_ok();
    let debug_state_full = std::env::var("CTB_DEBUG_SCF_STATE_FULL").is_ok();
    if !debug_full && !debug_iter {
        return;
    }

    let nat = structure
        .natoms
        .min(wfn.dpat.first().map(|d| d.ncols()).unwrap_or(0))
        .min(wfn.qpat.first().map(|q| q.ncols()).unwrap_or(0))
        .min(wfn.qat.first().map(|q| q.len()).unwrap_or(0));
    if nat == 0 {
        return;
    }

    // Match Fortran TBLITE_DEBUG_MPSTATE diagnostics for direct term parity checks.
    let mut qnorm2 = 0.0_f64;
    let mut dnorm2 = 0.0_f64;
    let mut qpnorm2 = 0.0_f64;
    for iat in 0..nat {
        let q = wfn
            .qat
            .get(0)
            .and_then(|v| v.get(iat))
            .copied()
            .unwrap_or(0.0);
        qnorm2 += q * q;

        let dx = wfn
            .dpat
            .get(0)
            .and_then(|d| d.get((0, iat)))
            .copied()
            .unwrap_or(0.0);
        let dy = wfn
            .dpat
            .get(0)
            .and_then(|d| d.get((1, iat)))
            .copied()
            .unwrap_or(0.0);
        let dz = wfn
            .dpat
            .get(0)
            .and_then(|d| d.get((2, iat)))
            .copied()
            .unwrap_or(0.0);
        dnorm2 += dx * dx + dy * dy + dz * dz;

        // Quadrupole components are stored in Fortran/tblite order:
        // (xx, xy, yy, xz, yz, zz).
        let q_xx = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((0, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_xy = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((1, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_yy = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((2, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_xz = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((3, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_yz = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((4, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_zz = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((5, iat)))
            .copied()
            .unwrap_or(0.0);
        qpnorm2 +=
            q_xx * q_xx + q_xy * q_xy + q_xz * q_xz + q_yy * q_yy + q_yz * q_yz + q_zz * q_zz;
    }
    eprintln!(
        "DBG_MPSTATE_NORMS {:.12} {:.12} {:.12}",
        qnorm2.sqrt(),
        dnorm2.sqrt(),
        qpnorm2.sqrt()
    );
    if nat > 0 {
        let q = wfn
            .qat
            .get(0)
            .and_then(|v| v.get(0))
            .copied()
            .unwrap_or(0.0);
        let dx = wfn
            .dpat
            .get(0)
            .and_then(|d| d.get((0, 0)))
            .copied()
            .unwrap_or(0.0);
        let dy = wfn
            .dpat
            .get(0)
            .and_then(|d| d.get((1, 0)))
            .copied()
            .unwrap_or(0.0);
        let dz = wfn
            .dpat
            .get(0)
            .and_then(|d| d.get((2, 0)))
            .copied()
            .unwrap_or(0.0);
        let q_xx = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((0, 0)))
            .copied()
            .unwrap_or(0.0);
        let q_xy = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((1, 0)))
            .copied()
            .unwrap_or(0.0);
        eprintln!(
            "DBG_MPSTATE_A1 {:.12} {:.12} {:.12} {:.12} {:.12} {:.12}",
            q, dx, dy, dz, q_xx, q_xy
        );
    }

    if let Some(iter) = iter {
        let (qsh_norm, qsh1, qsh2) = shell_charge_debug_summary(wfn, 0);
        let (qsh_mag_norm, qsh_mag1, qsh_mag2) = shell_charge_debug_summary(wfn, 1);
        let qat_norm = qnorm2.sqrt();
        let qat_mag_norm = wfn
            .qat
            .get(1)
            .map(|q| q.iter().map(|v| v * v).sum::<f64>().sqrt())
            .unwrap_or(0.0);
        let qat1 = wfn
            .qat
            .get(0)
            .and_then(|v| v.get(0))
            .copied()
            .unwrap_or(0.0);
        let qat2 = wfn
            .qat
            .get(0)
            .and_then(|v| v.get(1))
            .copied()
            .unwrap_or(0.0);
        let qat_mag1 = wfn
            .qat
            .get(1)
            .and_then(|v| v.get(0))
            .copied()
            .unwrap_or(0.0);
        let qat_mag2 = wfn
            .qat
            .get(1)
            .and_then(|v| v.get(1))
            .copied()
            .unwrap_or(0.0);
        let dpat_x = wfn
            .dpat
            .get(0)
            .and_then(|d| d.get((0, 0)))
            .copied()
            .unwrap_or(0.0);
        let dpat_y = wfn
            .dpat
            .get(0)
            .and_then(|d| d.get((1, 0)))
            .copied()
            .unwrap_or(0.0);
        let dpat_z = wfn
            .dpat
            .get(0)
            .and_then(|d| d.get((2, 0)))
            .copied()
            .unwrap_or(0.0);
        let qpat_xx = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((0, 0)))
            .copied()
            .unwrap_or(0.0);
        let qpat_xy = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((1, 0)))
            .copied()
            .unwrap_or(0.0);
        eprintln!(
            "DBG_SCF_STATE iter={} phase={} qsh_norm={:.16e} qsh1={:.16e} qsh2={:.16e} qsh_mag_norm={:.16e} qsh_mag1={:.16e} qsh_mag2={:.16e} qat_norm={:.16e} qat1={:.16e} qat2={:.16e} qat_mag_norm={:.16e} qat_mag1={:.16e} qat_mag2={:.16e} dpat_norm={:.16e} dpat_x={:.16e} dpat_y={:.16e} dpat_z={:.16e} qpat_norm={:.16e} qpat_xx={:.16e} qpat_xy={:.16e}",
            iter,
            phase,
            qsh_norm,
            qsh1,
            qsh2,
            qsh_mag_norm,
            qsh_mag1,
            qsh_mag2,
            qat_norm,
            qat1,
            qat2,
            qat_mag_norm,
            qat_mag1,
            qat_mag2,
            dnorm2.sqrt(),
            dpat_x,
            dpat_y,
            dpat_z,
            qpnorm2.sqrt(),
            qpat_xx,
            qpat_xy
        );

        if debug_state_full {
            for (ispin, qsh) in wfn.qsh.iter().enumerate() {
                for (idx, value) in qsh.iter().enumerate() {
                    eprintln!(
                        "DBG_SCF_QSH iter={} phase={} spin={} idx={} val={:.16e}",
                        iter, phase, ispin, idx, value
                    );
                }
            }

            for (ispin, qat) in wfn.qat.iter().enumerate() {
                for (idx, value) in qat.iter().enumerate() {
                    eprintln!(
                        "DBG_SCF_QAT iter={} phase={} spin={} idx={} val={:.16e}",
                        iter, phase, ispin, idx, value
                    );
                }
            }

            for (ispin, dpat) in wfn.dpat.iter().enumerate() {
                for iat in 0..dpat.ncols() {
                    for comp in 0..dpat.nrows().min(3) {
                        eprintln!(
                            "DBG_SCF_DPAT iter={} phase={} spin={} comp={} atom={} val={:.16e}",
                            iter,
                            phase,
                            ispin,
                            comp,
                            iat,
                            dpat[[comp, iat]]
                        );
                    }
                }
            }

            for (ispin, qpat) in wfn.qpat.iter().enumerate() {
                for iat in 0..qpat.ncols() {
                    for comp in 0..qpat.nrows().min(6) {
                        eprintln!(
                            "DBG_SCF_QPAT iter={} phase={} spin={} comp={} atom={} val={:.16e}",
                            iter,
                            phase,
                            ispin,
                            comp,
                            iat,
                            qpat[[comp, iat]]
                        );
                    }
                }
            }
        }
    }

    if !debug_full {
        return;
    }

    eprintln!("  [multipole:{label}] atomic channels (q-order xx,xy,yy,xz,yz,zz)");
    for iat in 0..nat {
        let z = structure.elements[iat].atomic_number();
        let q = wfn
            .qat
            .get(0)
            .and_then(|v| v.get(iat))
            .copied()
            .unwrap_or(0.0);
        let dx = wfn
            .dpat
            .get(0)
            .and_then(|d| d.get((0, iat)))
            .copied()
            .unwrap_or(0.0);
        let dy = wfn
            .dpat
            .get(0)
            .and_then(|d| d.get((1, iat)))
            .copied()
            .unwrap_or(0.0);
        let dz = wfn
            .dpat
            .get(0)
            .and_then(|d| d.get((2, iat)))
            .copied()
            .unwrap_or(0.0);

        // Quadrupole components are stored as (xx,xy,xz,yy,yz,zz).
        let q_xx = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((0, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_xy = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((1, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_xz = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((2, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_yy = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((3, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_yz = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((4, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_zz = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((5, iat)))
            .copied()
            .unwrap_or(0.0);

        eprintln!(
            "    atom {:>3} Z={:>2} q={:+.8} d=({:+.8},{:+.8},{:+.8}) q=({:+.8},{:+.8},{:+.8},{:+.8},{:+.8},{:+.8})",
            iat + 1,
            z,
            q,
            dx,
            dy,
            dz,
            q_xx, q_xy, q_xz, q_yy, q_yz, q_zz
        );
    }
}

fn shell_charge_debug_summary(wfn: &Wavefunction, channel: usize) -> (f64, f64, f64) {
    let Some(qsh) = wfn.qsh.get(channel) else {
        return (0.0, 0.0, 0.0);
    };
    let norm = qsh.iter().map(|q| q * q).sum::<f64>().sqrt();
    let q1 = qsh.get(0).copied().unwrap_or(0.0);
    let q2 = qsh.get(1).copied().unwrap_or(0.0);
    (norm, q1, q2)
}

#[derive(Debug, Clone, Copy)]
struct SpinOccupation {
    nspin: usize,
    nuhf: usize,
    nalpha: usize,
    nbeta: usize,
}

fn validate_spin_occupation_model(
    structure: &Structure,
    total_electrons: usize,
    spin_polarized: bool,
) -> Result<SpinOccupation> {
    let requested_unpaired = structure.num_unpaired;

    if requested_unpaired > total_electrons {
        return Err(Error::InvalidInput(format!(
            "num_unpaired ({}) cannot exceed electron count ({})",
            requested_unpaired, total_electrons
        )));
    }

    let nuhf = if requested_unpaired % 2 == total_electrons % 2 {
        requested_unpaired
    } else if requested_unpaired != 0 {
        return Err(Error::InvalidInput(format!(
            "invalid spin request: nelectrons={} num_unpaired={} has incompatible parity for alpha/beta occupations",
            total_electrons, requested_unpaired
        )));
    } else {
        total_electrons % 2
    };

    let nalpha = (total_electrons + nuhf) / 2;
    let nbeta = (total_electrons - nuhf) / 2;
    let nspin = if spin_polarized || nuhf > 0 { 2 } else { 1 };

    Ok(SpinOccupation {
        nspin,
        nuhf,
        nalpha,
        nbeta,
    })
}

fn apply_spin_occupation_to_wavefunction(
    wfn: &mut Wavefunction,
    spin: SpinOccupation,
    nocc: usize,
) {
    wfn.nuhf = spin.nuhf as f64;
    wfn.initialize_occupation(nocc, spin.nspin);

    for occ in &mut wfn.focc {
        occ.fill(0.0);
    }

    if spin.nspin == 1 {
        for i in 0..spin.nalpha.min(wfn.focc[0].len()) {
            wfn.focc[0][i] = 1.0;
        }
        for i in 0..spin.nbeta.min(wfn.focc[1].len()) {
            wfn.focc[1][i] = 1.0;
        }
    } else {
        for i in 0..spin.nalpha.min(wfn.focc[0].len()) {
            wfn.focc[0][i] = 1.0;
        }
        for i in 0..spin.nbeta.min(wfn.focc[1].len()) {
            wfn.focc[1][i] = 1.0;
        }
    }
}

fn active_mixer_info(
    coulomb: Option<&EffectiveCoulomb>,
    third_order: Option<&ThirdOrderInteraction>,
    spin_polarization: Option<&SpinPolarization>,
    dispersion: Option<&dyn DispersionType>,
    interactions: Option<&InteractionList>,
) -> PotentialInfo {
    let mut info = PotentialInfo::default();
    if let Some(model) = coulomb {
        info = info.max(model.variable_info());
    }
    if let Some(model) = third_order {
        info = info.max(model.variable_info());
    }
    if let Some(model) = spin_polarization {
        info = info.max(model.variable_info());
    }
    if let Some(model) = dispersion {
        info = info.max(model.variable_info());
    }
    if let Some(models) = interactions {
        info = info.max(models.variable_info());
    }
    info
}

fn mixer_dimension(basis: &BasisSet, nat: usize, info: PotentialInfo) -> usize {
    let mut ndim = 0usize;
    match info.charge {
        Resolution::AtomResolved => ndim += nat,
        Resolution::ShellResolved => ndim += basis.nsh(),
        Resolution::NotUsed | Resolution::OrbitalResolved => {}
    }
    if info.dipole == Resolution::AtomResolved {
        ndim += 3 * nat;
    }
    if info.quadrupole == Resolution::AtomResolved {
        ndim += 6 * nat;
    }
    ndim
}

#[cfg(test)]
fn mixed_state_len(wfn: &Wavefunction, basis: &BasisSet, nat: usize, info: PotentialInfo) -> usize {
    let charge_dim = match info.charge {
        Resolution::AtomResolved => nat,
        Resolution::ShellResolved => basis.nsh(),
        Resolution::NotUsed | Resolution::OrbitalResolved => 0,
    };
    let dipole_dim = if info.dipole == Resolution::AtomResolved {
        3 * nat
    } else {
        0
    };
    let quadrupole_dim = if info.quadrupole == Resolution::AtomResolved {
        6 * nat
    } else {
        0
    };
    let per_spin = (charge_dim + dipole_dim + quadrupole_dim).max(1);
    let nspin = wfn.nspin.max(1);
    nspin * per_spin
}

fn mixer_set_from_wfn(
    mixer: &mut dyn Mixer,
    wfn: &Wavefunction,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
) {
    for_each_mixed_state_segment(wfn, basis, nat, info, |offset, values| {
        mixer.set_segment(offset, values);
    });
}

fn mixer_diff_from_wfn(
    mixer: &mut dyn Mixer,
    wfn: &Wavefunction,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
) {
    for_each_mixed_state_segment(wfn, basis, nat, info, |offset, values| {
        mixer.diff_segment(offset, values);
    });
    mixer.finalize_diff();
}

fn mixer_get_into_wfn(
    mixer: &dyn Mixer,
    wfn: &mut Wavefunction,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
) {
    write_mixed_state_segments(wfn, basis, nat, info, |offset, values| {
        mixer.write_segment(offset, values);
    });
}

fn for_each_mixed_state_segment<F>(
    wfn: &Wavefunction,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
    mut visit: F,
) where
    F: FnMut(usize, &[f64]),
{
    let charge_dim = match info.charge {
        Resolution::AtomResolved => nat,
        Resolution::ShellResolved => basis.nsh(),
        Resolution::NotUsed | Resolution::OrbitalResolved => 0,
    };
    let dipole_dim = if info.dipole == Resolution::AtomResolved {
        3 * nat
    } else {
        0
    };
    let quadrupole_dim = if info.quadrupole == Resolution::AtomResolved {
        6 * nat
    } else {
        0
    };
    let per_spin = (charge_dim + dipole_dim + quadrupole_dim).max(1);
    let nspin = wfn.nspin.max(1);

    for ispin in 0..nspin {
        let base = ispin * per_spin;
        let mut off = base;
        match info.charge {
            Resolution::AtomResolved => {
                if let Some(qat) = wfn.qat.get(ispin).and_then(|q| q.as_slice()) {
                    visit(off, qat);
                }
                off += charge_dim;
            }
            Resolution::ShellResolved => {
                if let Some(qsh) = wfn.qsh.get(ispin).and_then(|q| q.as_slice()) {
                    visit(off, qsh);
                }
                off += charge_dim;
            }
            Resolution::NotUsed | Resolution::OrbitalResolved => {}
        }

        if dipole_dim > 0 {
            if let Some(dpat) = wfn.dpat.get(ispin).and_then(|d| d.as_slice()) {
                visit(off, dpat);
            }
            off += dipole_dim;
        }

        if quadrupole_dim > 0 {
            if let Some(qpat) = wfn.qpat.get(ispin).and_then(|q| q.as_slice()) {
                visit(off, qpat);
            }
        }
    }
}

fn write_mixed_state_segments<F>(
    wfn: &mut Wavefunction,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
    mut write: F,
) where
    F: FnMut(usize, &mut [f64]),
{
    let charge_dim = match info.charge {
        Resolution::AtomResolved => nat,
        Resolution::ShellResolved => basis.nsh(),
        Resolution::NotUsed | Resolution::OrbitalResolved => 0,
    };
    let dipole_dim = if info.dipole == Resolution::AtomResolved {
        3 * nat
    } else {
        0
    };
    let quadrupole_dim = if info.quadrupole == Resolution::AtomResolved {
        6 * nat
    } else {
        0
    };
    let per_spin = (charge_dim + dipole_dim + quadrupole_dim).max(1);
    let nspin = wfn.nspin.max(1);
    let shell_resolved = info.charge == Resolution::ShellResolved;

    for ispin in 0..nspin {
        let base = ispin * per_spin;
        let mut off = base;
        match info.charge {
            Resolution::AtomResolved => {
                if let Some(qat) = wfn.qat.get_mut(ispin).and_then(|q| q.as_slice_mut()) {
                    write(off, qat);
                }
                off += charge_dim;
            }
            Resolution::ShellResolved => {
                if let Some(qsh) = wfn.qsh.get_mut(ispin).and_then(|q| q.as_slice_mut()) {
                    write(off, qsh);
                }
                off += charge_dim;
            }
            Resolution::NotUsed | Resolution::OrbitalResolved => {}
        }

        if dipole_dim > 0 {
            if let Some(dpat) = wfn.dpat.get_mut(ispin).and_then(|d| d.as_slice_mut()) {
                write(off, dpat);
            }
            off += dipole_dim;
        }

        if quadrupole_dim > 0 {
            if let Some(qpat) = wfn.qpat.get_mut(ispin).and_then(|q| q.as_slice_mut()) {
                write(off, qpat);
            }
        }
    }

    if shell_resolved {
        recompute_atomic_charges_from_shell(wfn, basis);
    }
}

#[cfg(test)]
fn pack_mixed_state_into(
    mixed: &mut Array1<f64>,
    wfn: &Wavefunction,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
) {
    let charge_dim = match info.charge {
        Resolution::AtomResolved => nat,
        Resolution::ShellResolved => basis.nsh(),
        Resolution::NotUsed | Resolution::OrbitalResolved => 0,
    };
    let dipole_dim = if info.dipole == Resolution::AtomResolved {
        3 * nat
    } else {
        0
    };
    let quadrupole_dim = if info.quadrupole == Resolution::AtomResolved {
        6 * nat
    } else {
        0
    };
    let per_spin = (charge_dim + dipole_dim + quadrupole_dim).max(1);
    let nspin = wfn.nspin.max(1);
    debug_assert_eq!(mixed.len(), nspin * per_spin);
    mixed.fill(0.0);

    for ispin in 0..nspin {
        let base = ispin * per_spin;
        let mut off = base;
        match info.charge {
            Resolution::AtomResolved => {
                if let Some(qat) = wfn.qat.get(ispin) {
                    let ncopy = charge_dim.min(qat.len());
                    for iat in 0..ncopy {
                        mixed[off + iat] = qat[iat];
                    }
                }
                off += charge_dim;
            }
            Resolution::ShellResolved => {
                if let Some(qsh) = wfn.qsh.get(ispin) {
                    let ncopy = charge_dim.min(qsh.len());
                    for ish in 0..ncopy {
                        mixed[off + ish] = qsh[ish];
                    }
                }
                off += charge_dim;
            }
            Resolution::NotUsed | Resolution::OrbitalResolved => {}
        }

        if dipole_dim > 0 {
            if let Some(dpat) = wfn.dpat.get(ispin) {
                let ncomp = 3.min(dpat.nrows());
                let nat_eff = nat.min(dpat.ncols());
                for ic in 0..ncomp {
                    for iat in 0..nat_eff {
                        mixed[off + ic * nat + iat] = dpat[[ic, iat]];
                    }
                }
            }
            off += dipole_dim;
        }

        if quadrupole_dim > 0 {
            if let Some(qpat) = wfn.qpat.get(ispin) {
                let ncomp = 6.min(qpat.nrows());
                let nat_eff = nat.min(qpat.ncols());
                for ic in 0..ncomp {
                    for iat in 0..nat_eff {
                        mixed[off + ic * nat + iat] = qpat[[ic, iat]];
                    }
                }
            }
        }
    }
}

#[cfg(test)]
fn pack_mixed_state(
    wfn: &Wavefunction,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
) -> Array1<f64> {
    let mut mixed = Array1::zeros(mixed_state_len(wfn, basis, nat, info));
    pack_mixed_state_into(&mut mixed, wfn, basis, nat, info);
    mixed
}

#[cfg(test)]
fn unpack_mixed_state(
    wfn: &mut Wavefunction,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
    mixed: &Array1<f64>,
) {
    let charge_dim = match info.charge {
        Resolution::AtomResolved => nat,
        Resolution::ShellResolved => basis.nsh(),
        Resolution::NotUsed | Resolution::OrbitalResolved => 0,
    };
    let dipole_dim = if info.dipole == Resolution::AtomResolved {
        3 * nat
    } else {
        0
    };
    let quadrupole_dim = if info.quadrupole == Resolution::AtomResolved {
        6 * nat
    } else {
        0
    };
    let per_spin = (charge_dim + dipole_dim + quadrupole_dim).max(1);

    match info.charge {
        Resolution::AtomResolved => {
            for ispin in 0..wfn.qat.len() {
                if let Some(qat) = wfn.qat.get_mut(ispin) {
                    qat.fill(0.0);
                    let base = ispin * per_spin;
                    if base >= mixed.len() {
                        continue;
                    }
                    let ncopy = charge_dim.min(qat.len()).min(mixed.len() - base);
                    for iat in 0..ncopy {
                        qat[iat] = mixed[base + iat];
                    }
                }
            }
        }
        Resolution::ShellResolved => {
            for ispin in 0..wfn.qsh.len() {
                if let Some(qsh) = wfn.qsh.get_mut(ispin) {
                    qsh.fill(0.0);
                    let base = ispin * per_spin;
                    if base >= mixed.len() {
                        continue;
                    }
                    let ncopy = charge_dim.min(qsh.len()).min(mixed.len() - base);
                    for ish in 0..ncopy {
                        qsh[ish] = mixed[base + ish];
                    }
                }
            }
            recompute_atomic_charges_from_shell(wfn, basis);
        }
        Resolution::NotUsed | Resolution::OrbitalResolved => {}
    }

    for ispin in 0..wfn.dpat.len() {
        let base = ispin * per_spin;
        let mut off = base + charge_dim;
        if let Some(d) = wfn.dpat.get_mut(ispin) {
            d.fill(0.0);
            if dipole_dim > 0 {
                let ncomp = 3.min(d.nrows());
                let nat_eff = nat.min(d.ncols());
                let ncopy = mixed.len().saturating_sub(off);
                for ic in 0..ncomp {
                    for iat in 0..nat_eff {
                        let idx = ic * nat + iat;
                        if idx < ncopy {
                            d[[ic, iat]] = mixed[off + idx];
                        }
                    }
                }
            }
        }
        off += dipole_dim;

        if let Some(q) = wfn.qpat.get_mut(ispin) {
            q.fill(0.0);
            if quadrupole_dim > 0 {
                let ncomp = 6.min(q.nrows());
                let nat_eff = nat.min(q.ncols());
                let ncopy = mixed.len().saturating_sub(off);
                for ic in 0..ncomp {
                    for iat in 0..nat_eff {
                        let idx = ic * nat + iat;
                        if idx < ncopy {
                            q[[ic, iat]] = mixed[off + idx];
                        }
                    }
                }
            }
        }
    }
}

fn recompute_atomic_charges_from_shell(wfn: &mut Wavefunction, basis: &BasisSet) {
    if wfn.qsh.is_empty() || wfn.qat.is_empty() {
        return;
    }

    let nspin = wfn.nspin.min(wfn.qat.len()).min(wfn.qsh.len());
    for ispin in 0..wfn.qat.len() {
        if let Some(qat) = wfn.qat.get_mut(ispin) {
            qat.fill(0.0);
            if ispin >= nspin {
                continue;
            }
            let Some(qsh) = wfn.qsh.get(ispin) else {
                continue;
            };
            let nsh = basis.sh2at.len().min(qsh.len());
            for ish in 0..nsh {
                let iat = basis.sh2at[ish];
                if iat < qat.len() {
                    qat[iat] += qsh[ish];
                }
            }
        }
    }
}

fn compute_wavefunction_dipole(
    wfn: &Wavefunction,
    integrals: &HamiltonianIntegrals,
) -> Vector3<f64> {
    let mut total = [0.0; 3];
    for density in &wfn.density {
        for block in &integrals.multipole_blocks {
            for row_offset in 0..block.span.nrows {
                let row = block.span.row_start + row_offset;
                for col_offset in 0..block.span.ncols {
                    let col = block.span.col_start + col_offset;
                    let density_value = density[[row, col]];
                    for (ic, total_component) in total.iter_mut().enumerate() {
                        *total_component +=
                            density_value * block.dipole_value(ic, row_offset, col_offset);
                    }
                }
            }
        }
    }
    Vector3::new(total[0], total[1], total[2])
}

/// Build integral bundle for structure (overlap, dipole, quadrupole)
///
/// Reference: tblite/src/tblite/scf/iterator.f90
pub fn build_integral_bundle_for_structure(
    basis: &BasisSet,
    structure: &Structure,
) -> Result<HamiltonianIntegrals> {
    // BasisSet already implements overlap::Basis, dipole::Basis, etc.
    Ok(HamiltonianIntegrals::from_dense(
        basis,
        compute_overlap(basis, structure, structure.lattice.as_ref())?,
        compute_dipole(basis, structure, structure.lattice.as_ref())?,
        compute_quadrupole(basis, structure, structure.lattice.as_ref())?,
    ))
}

pub(crate) fn build_scf_geometry_cache(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    cn: Option<&[f64]>,
    shell_selfenergy: Option<&[f64]>,
) -> Result<ScfGeometryCache> {
    IntegralBasisAdapter::validate_for_structure(basis, structure)?;
    let owned_shell_selfenergy;
    let shell_selfenergy = if let Some(precomputed) = shell_selfenergy {
        Some(precomputed)
    } else if let Some(cn_vals) = cn {
        owned_shell_selfenergy =
            compute_shell_selfenergy_from_cn(hamiltonian, basis, structure, cn_vals)?;
        Some(owned_shell_selfenergy.as_slice())
    } else {
        None
    };
    let (integrals, h0_matrix) =
        hamiltonian.build_integrals_and_hamiltonian_fused(structure, basis, shell_selfenergy)?;
    integrals.debug_sparse_summary_if_requested("prepared");
    Ok(ScfGeometryCache {
        integrals,
        h0_matrix,
    })
}

/// Initial guess from Fortran-style SAD populations.
fn initial_guess_sad(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    spin: SpinOccupation,
    target_electrons: usize,
) -> Result<Wavefunction> {
    let mut wfn = Wavefunction::new(basis, structure)?;
    initialize_reference_occupations(&mut wfn, hamiltonian, basis, structure);
    apply_spin_occupation_to_wavefunction(&mut wfn, spin, target_electrons);

    let qat = sad_guess_atomic_charges(structure.natoms, structure.total_charge);
    let qsh = shell_partition(&wfn.n0at, &wfn.n0sh, &basis.ish_at, &basis.nsh_at, &qat);
    wfn.qat[0] = qat;
    wfn.qsh[0] = qsh;

    Ok(wfn)
}

/// Initial guess from core Hamiltonian
fn initial_guess_core(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    geometry: &ScfGeometryCache,
    spin: SpinOccupation,
    target_electrons: usize,
) -> Result<Wavefunction> {
    let overlap = &geometry.integrals.overlap;
    let h0 = &geometry.h0_matrix;

    // Solve H0 * C = S * C * E
    let (energies, coeffs) = solve_generalized_eigenvalue(&h0, overlap)?;

    // Create wavefunction with these coefficients
    let mut wfn = Wavefunction::new(basis, structure)?;
    initialize_reference_occupations(&mut wfn, hamiltonian, basis, structure);
    apply_spin_occupation_to_wavefunction(&mut wfn, spin, target_electrons);
    for ispin in 0..wfn.nspin {
        wfn.coeff[ispin] = coeffs.clone();
        wfn.emo[ispin] = energies.clone();
    }

    // Compute initial density
    wfn.update_density();

    Ok(wfn)
}

/// Initial guess from an atomic density superposition.
///
/// Constructs an initial density matrix by superposing pre-computed atomic densities.
/// This provides a better initial guess than the core Hamiltonian for many systems.
fn initial_guess_atomic(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    geometry: &ScfGeometryCache,
    spin: SpinOccupation,
    target_electrons: usize,
) -> Result<Wavefunction> {
    // Start with a wavefunction initialized to zero density
    let mut wfn = Wavefunction::new(basis, structure)?;
    initialize_reference_occupations(&mut wfn, hamiltonian, basis, structure);
    apply_spin_occupation_to_wavefunction(&mut wfn, spin, target_electrons);

    let nao = basis.nao();
    let mut total_density = ndarray::Array2::zeros((nao, nao));

    // Collect unique elements in the system for atomic SCF cache
    let mut unique_elements: Vec<mctc::io::Element> = Vec::new();
    for element in structure.elements.iter() {
        if !unique_elements.contains(element) {
            unique_elements.push(*element);
        }
    }

    // Cache for atomic densities (computed on-demand)
    let mut atomic_densities: std::collections::HashMap<mctc::io::Element, ndarray::Array2<f64>> =
        std::collections::HashMap::new();

    // Build total density from superposition of atomic densities
    for (iat, element) in structure.elements.iter().enumerate() {
        // Get or compute atomic density for this element
        let atomic_density = if let Some(density) = atomic_densities.get(element) {
            density.clone()
        } else {
            let density = compute_atomic_density(*element, basis, structure)?;
            atomic_densities.insert(*element, density.clone());
            density
        };

        // Map atomic basis functions to molecular basis functions
        // Get basis function range for this atom
        let ishell_start = basis.ish_at[iat];
        let nshells = basis.nsh_at[iat];

        // Map from atomic basis function index to molecular basis function index
        let mut local_to_global: Vec<usize> = Vec::new();
        for ish in ishell_start..(ishell_start + nshells) {
            let iao = basis.iao_sh[ish];
            let nao = basis.nao_sh[ish];
            for local_idx in 0..nao {
                local_to_global.push(iao + local_idx);
            }
        }

        // Add atomic density contribution to total density
        let atomic_nao = local_to_global.len();
        for i in 0..atomic_nao {
            let gi = local_to_global[i];
            for j in 0..atomic_nao {
                let gj = local_to_global[j];
                total_density[[gi, gj]] += atomic_density[[i, j]];
            }
        }
    }

    // Set the wavefunction density
    wfn.density[0] = total_density;

    // Now diagonalize the density matrix to get MO coefficients and energies
    // This requires computing the Fock matrix from the initial density
    let overlap = &geometry.integrals.overlap;
    wfn.compute_charges(overlap);
    let mut fock = std::mem::take(&mut wfn.coeff[0]);
    build_fock_matrix_into(
        &mut fock,
        hamiltonian,
        &geometry.h0_matrix,
        &wfn,
        overlap,
        structure,
        basis,
        &geometry.integrals,
    )?;

    // Solve H * C = S * C * E to get orbital energies and coefficients
    let mut solver = GeneralizedEigenSolver::new(overlap.nrows())?;
    solver.prepare_overlap(overlap)?;
    solver.solve_values_into_prepared_in_place(&mut fock, overlap, &mut wfn.emo[0])?;
    wfn.coeff[0] = fock;

    // Update wavefunction with computed MOs
    if wfn.nspin > 1 {
        let (coeff0, coeff_rest) = wfn.coeff.split_at_mut(1);
        let (emo0, emo_rest) = wfn.emo.split_at_mut(1);
        for coeff in coeff_rest.iter_mut() {
            coeff.assign(&coeff0[0]);
        }
        for emo in emo_rest.iter_mut() {
            emo.assign(&emo0[0]);
        }
    }

    // Recompute density from MO coefficients and occupations
    wfn.update_density();

    Ok(wfn)
}

/// Initial guess from EEQ charges and shell partitioning.
///
/// This path initializes atomic/shell SCC channels from EEQ and performs one
/// diagonalization of the EEQ-shifted Fock matrix to build a consistent density.
fn initial_guess_eeq(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    geometry: &ScfGeometryCache,
    spin: SpinOccupation,
    target_electrons: usize,
) -> Result<Wavefunction> {
    let mut wfn = Wavefunction::new(basis, structure)?;
    initialize_reference_occupations(&mut wfn, hamiltonian, basis, structure);
    apply_spin_occupation_to_wavefunction(&mut wfn, spin, target_electrons);

    let (qat, qsh) = eeq_guess_shell_charges(
        structure,
        &wfn.n0at,
        &wfn.n0sh,
        &basis.ish_at,
        &basis.nsh_at,
    )?;
    wfn.qat[0] = qat;
    wfn.qsh[0] = qsh;

    let overlap = &geometry.integrals.overlap;
    let mut fock = std::mem::take(&mut wfn.coeff[0]);
    build_fock_matrix_into(
        &mut fock,
        hamiltonian,
        &geometry.h0_matrix,
        &wfn,
        overlap,
        structure,
        basis,
        &geometry.integrals,
    )?;
    let mut solver = GeneralizedEigenSolver::new(overlap.nrows())?;
    solver.prepare_overlap(overlap)?;
    solver.solve_values_into_prepared_in_place(&mut fock, overlap, &mut wfn.emo[0])?;
    wfn.coeff[0] = fock;
    if wfn.nspin > 1 {
        let (coeff0, coeff_rest) = wfn.coeff.split_at_mut(1);
        let (emo0, emo_rest) = wfn.emo.split_at_mut(1);
        for coeff in coeff_rest.iter_mut() {
            coeff.assign(&coeff0[0]);
        }
        for emo in emo_rest.iter_mut() {
            emo.assign(&emo0[0]);
        }
    }
    wfn.update_density();
    Ok(wfn)
}

/// Compute atomic density for a single element
///
/// This function solves the atomic SCF problem for a single atom
/// to obtain its electron density in the molecular basis.
fn compute_atomic_density(
    element: mctc::io::Element,
    basis: &BasisSet,
    _structure: &Structure,
) -> Result<ndarray::Array2<f64>> {
    use ndarray::Array2;

    // Get atomic number and electron count
    let atomic_number = element.atomic_number() as usize;
    let n_electrons = atomic_number;

    // Create a minimal structure with just this atom
    let atomic_structure =
        Structure::new(vec![element], vec![nalgebra::Point3::new(0.0, 0.0, 0.0)])?;

    // Build atomic Hamiltonian
    let atomic_hamiltonian = CoreHamiltonian::new_gfn2(&atomic_structure, basis)?;

    // Get atomic overlap
    let atomic_integrals = build_integral_bundle_for_structure(basis, &atomic_structure)?;
    let atomic_overlap = &atomic_integrals.overlap;

    // Get atomic core Hamiltonian
    let atomic_h0 = build_core_hamiltonian(
        &atomic_hamiltonian,
        basis,
        &atomic_structure,
        &atomic_integrals,
        None,
        None,
    )?;

    // Solve atomic SCF
    let (atomic_energies, atomic_coeffs) =
        solve_generalized_eigenvalue(&atomic_h0, atomic_overlap)?;

    // Determine occupied orbitals (neutral atom)
    // For RHF: 2 electrons per MO
    let n_occ = (n_electrons + 1) / 2; // Ceiling division for odd electrons

    // Build atomic density matrix
    let nao = atomic_coeffs.nrows();
    let mut density = Array2::zeros((nao, nao));

    // P = sum_i C_i * C_i^T * occupation
    for i in 0..n_occ.min(atomic_energies.len()) {
        let occ = if i * 2 < n_electrons { 2.0 } else { 1.0 };
        let c_i = atomic_coeffs.column(i);
        for mu in 0..nao {
            for nu in 0..nao {
                density[[mu, nu]] += occ * c_i[mu] * c_i[nu];
            }
        }
    }

    Ok(density)
}

fn initialize_reference_occupations(
    wfn: &mut Wavefunction,
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
) {
    for value in &mut wfn.n0at {
        *value = 0.0;
    }
    for value in &mut wfn.n0sh {
        *value = 0.0;
    }

    for iat in 0..structure.natoms {
        let element = structure.elements[iat];
        let type_i = hamiltonian
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or(0);

        let is = basis.ish_at[iat];
        let nsh_local = basis
            .nsh_at
            .get(iat)
            .copied()
            .unwrap_or(0)
            .min(hamiltonian.mshell);

        let mut atom_ref = 0.0;
        for local_ish in 0..nsh_local {
            let ref_occ =
                if local_ish < hamiltonian.refocc.nrows() && type_i < hamiltonian.refocc.ncols() {
                    hamiltonian.refocc[[local_ish, type_i]]
                } else {
                    0.0
                };
            if is + local_ish < wfn.n0sh.len() {
                wfn.n0sh[is + local_ish] = ref_occ;
            }
            atom_ref += ref_occ;
        }
        if iat < wfn.n0at.len() {
            wfn.n0at[iat] = atom_ref;
        }
    }
}

fn reference_electron_count(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
) -> usize {
    let mut nocc = -structure.total_charge;

    for iat in 0..structure.natoms {
        let element = structure.elements[iat];
        let type_i = hamiltonian
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or(0);
        let nsh_local = basis
            .nsh_at
            .get(iat)
            .copied()
            .unwrap_or(0)
            .min(hamiltonian.mshell);

        for local_ish in 0..nsh_local {
            if local_ish < hamiltonian.refocc.nrows() && type_i < hamiltonian.refocc.ncols() {
                nocc += hamiltonian.refocc[[local_ish, type_i]];
            }
        }
    }

    nocc.round().max(0.0) as usize
}

/// Initial guess from restart file
///
/// Reads the wavefunction (MO coefficients, energies, and density)
/// from a previous calculation saved to disk.
fn initial_guess_restart(
    path: &str,
    _hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    spin: SpinOccupation,
    target_electrons: usize,
) -> Result<Wavefunction> {
    let restart_data = load_restart_data(path)?;
    validate_restart_compatibility(&restart_data, basis, structure, spin, target_electrons)?;
    restart_data.to_wavefunction(basis, structure)
}

/// Validate that restart data is compatible with current system
fn validate_restart_compatibility(
    restart_data: &RestartData,
    basis: &BasisSet,
    structure: &Structure,
    spin: SpinOccupation,
    target_electrons: usize,
) -> Result<()> {
    let nat = structure.natoms;
    let nsh = basis.nsh();
    let nao = basis.nao();
    let logical_nspin = restart_data.density.len();
    let raw_spin_channels = logical_nspin.max(2);

    if logical_nspin == 0 {
        return Err(Error::InvalidInput(format!(
            "Restart file is missing logical spin channels: density={}",
            restart_data.density.len()
        )));
    }

    if logical_nspin != spin.nspin {
        return Err(Error::InvalidInput(format!(
            "Restart spin mismatch: restart has {} logical channels, requested spin setup has {}",
            logical_nspin, spin.nspin
        )));
    }

    if restart_data.nel.len() != 2 {
        return Err(Error::InvalidInput(format!(
            "Restart electron payload must contain raw alpha/beta counts, found {} channels",
            restart_data.nel.len()
        )));
    }

    let restart_electrons = restart_data.nel.iter().sum::<f64>();
    if (restart_electrons - target_electrons as f64).abs() > 1.0e-8 {
        return Err(Error::InvalidInput(format!(
            "Restart electron count mismatch: restart has {:.8}, system requires {}",
            restart_electrons, target_electrons
        )));
    }

    let restart_nuhf = restart_data.nel[0] - restart_data.nel[1];
    if (restart_nuhf - spin.nuhf as f64).abs() > 1.0e-8 {
        return Err(Error::InvalidInput(format!(
            "Restart spin polarization mismatch: restart has {:.8}, requested setup has {}",
            restart_nuhf, spin.nuhf
        )));
    }

    if restart_data.n0at.len() != nat {
        return Err(Error::InvalidInput(format!(
            "Restart atom payload mismatch: n0at={} natoms={}",
            restart_data.n0at.len(),
            nat
        )));
    }

    if restart_data.n0sh.len() != nsh {
        return Err(Error::InvalidInput(format!(
            "Restart shell payload mismatch: n0sh={} nsh={}",
            restart_data.n0sh.len(),
            nsh
        )));
    }

    if restart_data.coeff.len() != logical_nspin
        || restart_data.emo.len() != logical_nspin
        || restart_data.qat.len() != logical_nspin
        || restart_data.qsh.len() != logical_nspin
        || restart_data.dpat.len() != logical_nspin
        || restart_data.qpat.len() != logical_nspin
    {
        return Err(Error::InvalidInput(
            "Restart logical channel payloads are inconsistent".to_string(),
        ));
    }

    if restart_data.focc.len() != raw_spin_channels {
        return Err(Error::InvalidInput(format!(
            "Restart raw occupation channel mismatch: focc={} expected {}",
            restart_data.focc.len(),
            raw_spin_channels
        )));
    }

    for (spin, density) in restart_data.density.iter().enumerate() {
        if density.len() != nao || density.iter().any(|row| row.len() != nao) {
            return Err(Error::InvalidInput(format!(
                "Restart density channel {} has shape {}x{}, expected {}x{}",
                spin,
                density.len(),
                density.first().map(|row| row.len()).unwrap_or(0),
                nao,
                nao
            )));
        }
    }

    for (spin, coeff) in restart_data.coeff.iter().enumerate() {
        if coeff.len() != nao || coeff.iter().any(|row| row.len() != nao) {
            return Err(Error::InvalidInput(format!(
                "Restart coefficient channel {} has shape {}x{}, expected {}x{}",
                spin,
                coeff.len(),
                coeff.first().map(|row| row.len()).unwrap_or(0),
                nao,
                nao
            )));
        }
    }

    for (spin, emo) in restart_data.emo.iter().enumerate() {
        if emo.len() != nao {
            return Err(Error::InvalidInput(format!(
                "Restart MO energy channel {} has length {}, expected {}",
                spin,
                emo.len(),
                nao
            )));
        }
    }

    for (spin, focc) in restart_data.focc.iter().enumerate() {
        if focc.len() != nao {
            return Err(Error::InvalidInput(format!(
                "Restart occupation channel {} has length {}, expected {}",
                spin,
                focc.len(),
                nao
            )));
        }
    }

    for (spin, qat) in restart_data.qat.iter().enumerate() {
        if qat.len() != nat {
            return Err(Error::InvalidInput(format!(
                "Restart atomic charge channel {} has length {}, expected {}",
                spin,
                qat.len(),
                nat
            )));
        }
    }

    for (spin, qsh) in restart_data.qsh.iter().enumerate() {
        if qsh.len() != nsh {
            return Err(Error::InvalidInput(format!(
                "Restart shell charge channel {} has length {}, expected {}",
                spin,
                qsh.len(),
                nsh
            )));
        }
    }

    for (spin, dpat) in restart_data.dpat.iter().enumerate() {
        let ncols = dpat.first().map(|row| row.len()).unwrap_or(0);
        if dpat.len() != 3 || dpat.iter().any(|row| row.len() != nat) {
            return Err(Error::InvalidInput(format!(
                "Restart dipole channel {} has shape {}x{}, expected 3x{}",
                spin,
                dpat.len(),
                ncols,
                nat
            )));
        }
    }

    for (spin, qpat) in restart_data.qpat.iter().enumerate() {
        let ncols = qpat.first().map(|row| row.len()).unwrap_or(0);
        if qpat.len() != 6 || qpat.iter().any(|row| row.len() != nat) {
            return Err(Error::InvalidInput(format!(
                "Restart quadrupole channel {} has shape {}x{}, expected 6x{}",
                spin,
                qpat.len(),
                ncols,
                nat
            )));
        }
    }

    Ok(())
}

// Helper functions
fn compute_shell_selfenergy_from_cn(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    cn: &[f64],
) -> Result<Vec<f64>> {
    if cn.len() < structure.natoms {
        return Err(Error::InvalidInput(format!(
            "coordination-number vector too short: cn={} natoms={}",
            cn.len(),
            structure.natoms
        )));
    }

    let mut elements = Vec::with_capacity(basis.nsh);
    let mut shells = Vec::with_capacity(basis.nsh);
    let mut cn_shell = Vec::with_capacity(basis.nsh);
    let mut shell_indices = Vec::with_capacity(basis.nsh);

    for iat in 0..structure.natoms {
        let element = structure.elements[iat];
        let is = basis.ish_at[iat];
        let nsh = basis.nsh_at[iat];
        let cn_i = cn[iat];
        for local_shell in 0..nsh {
            let ish = is + local_shell;
            elements.push(element);
            shells.push(local_shell);
            cn_shell.push(cn_i);
            shell_indices.push(ish);
        }
    }

    let values = hamiltonian.get_selfenergy_batch(
        &elements,
        &shells,
        Some(&cn_shell),
        None,
        None,
        None,
        None,
    );
    let mut per_shell = vec![0.0; basis.nsh];
    for (idx, &ish) in shell_indices.iter().enumerate() {
        if ish < per_shell.len() && idx < values.len() {
            per_shell[ish] = values[idx];
        }
    }

    Ok(per_shell)
}

fn build_core_hamiltonian(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    integrals: &HamiltonianIntegrals,
    cn: Option<&[f64]>,
    shell_selfenergy: Option<&[f64]>,
) -> Result<Array2<f64>> {
    // xTB Hamiltonian is built purely from overlap integrals scaled by self-energies
    // and shell coupling factors. No explicit kinetic or nuclear integrals.
    // Reference: tblite/src/tblite/xtb/h0.f90::get_hamiltonian
    let owned_shell_selfenergy;
    let shell_selfenergy = if let Some(precomputed) = shell_selfenergy {
        Some(precomputed)
    } else if let Some(cn_vals) = cn {
        owned_shell_selfenergy =
            compute_shell_selfenergy_from_cn(hamiltonian, basis, structure, cn_vals)?;
        Some(owned_shell_selfenergy.as_slice())
    } else {
        None
    };
    if std::env::var("CTB_DEBUG_CNSE").is_ok() {
        if let Some(se) = shell_selfenergy.as_ref() {
            let norm = se.iter().map(|v| v * v).sum::<f64>().sqrt();
            let s1 = se.first().copied().unwrap_or(0.0);
            let s2 = se.get(1).copied().unwrap_or(0.0);
            eprintln!("DBG_SHELL_SE_NORM {:.12}", norm);
            eprintln!("DBG_SHELL_SE_12 {:.12} {:.12}", s1, s2);
        } else {
            eprintln!("DBG_SHELL_SE_NORM 0.000000000000");
            eprintln!("DBG_SHELL_SE_12 0.000000000000 0.000000000000");
        }
    }
    let assembled = hamiltonian.assemble_hamiltonian_with_shell_selfenergy_ref(
        None,
        integrals,
        structure,
        basis,
        shell_selfenergy,
    )?;
    Ok(assembled.hamiltonian)
}

#[cfg(test)]
fn build_fock_matrix(
    hamiltonian: &CoreHamiltonian,
    h0: &Array2<f64>,
    wfn: &Wavefunction,
    overlap: &Array2<f64>,
    structure: &Structure,
    basis: &BasisSet,
    integrals: &HamiltonianIntegrals,
) -> Result<Array2<f64>> {
    let mut fock = Array2::zeros(h0.dim());
    build_fock_matrix_into(
        &mut fock,
        hamiltonian,
        h0,
        wfn,
        overlap,
        structure,
        basis,
        integrals,
    )?;
    Ok(fock)
}

fn build_fock_matrix_into(
    fock: &mut Array2<f64>,
    hamiltonian: &CoreHamiltonian,
    h0: &Array2<f64>,
    wfn: &Wavefunction,
    overlap: &Array2<f64>,
    structure: &Structure,
    basis: &BasisSet,
    integrals: &HamiltonianIntegrals,
) -> Result<()> {
    if fock.dim() != h0.dim() {
        return Err(Error::InvalidInput(format!(
            "Fock buffer shape mismatch: got {:?}, expected {:?}",
            fock.dim(),
            h0.dim()
        )));
    }

    // 1. Start with preassembled core Hamiltonian.
    fock.assign(h0);

    // 2. Add density-dependent potential shifts in Fortran add_pot_to_h1 form.
    let potential = build_scc_potential(hamiltonian, wfn, structure, basis, None);
    apply_prepared_density_dependent_potential_from_integrals(
        fock,
        overlap,
        &potential,
        basis,
        0,
        1.0,
        integrals,
    );

    Ok(())
}

/// Build SCC potential for electronic gradient/stress calculations
///
/// Reference: tblite/src/tblite/scf/iterator.f90
pub fn build_scc_potential(
    hamiltonian: &CoreHamiltonian,
    wfn: &Wavefunction,
    structure: &Structure,
    basis: &BasisSet,
    cn: Option<&[f64]>,
) -> Potential {
    let mut multipole_input = MultipoleInputScratch::default();
    build_scc_potential_with_scratch(hamiltonian, wfn, structure, basis, cn, &mut multipole_input)
}

/// Build SCC potential while reusing caller-owned multipole input scratch.
pub fn build_scc_potential_with_scratch(
    hamiltonian: &CoreHamiltonian,
    wfn: &Wavefunction,
    structure: &Structure,
    basis: &BasisSet,
    cn: Option<&[f64]>,
    multipole_input: &mut MultipoleInputScratch,
) -> Potential {
    let mut potential = ScfPotentialScratch::new(structure, basis, wfn.nspin.max(1));
    let prepared_gfn2 = if hamiltonian.is_gfn2() {
        Some(
            prepare_gfn2_scf_runtime(structure, basis, hamiltonian, cn)
                .expect("GFN2 SCC potential preparation should not fail"),
        )
    } else {
        None
    };
    let (third_order, multipole) = match prepared_gfn2.as_ref() {
        Some(prepared) => (Some(&prepared.third_order), Some(&prepared.multipole)),
        None => (None, None),
    };
    build_scc_potential_with_coulomb(
        hamiltonian,
        wfn,
        structure,
        basis,
        None,
        None,
        None,
        cn,
        third_order,
        multipole,
        &mut potential,
        multipole_input,
    )
    .expect("legacy shell Coulomb path should not fail");
    prepare_shell_potential_for_fock(&mut potential, basis, structure);
    materialize_ao_overlap_potential(&potential, structure, basis)
}

pub fn build_scc_potential_with_coulomb(
    hamiltonian: &CoreHamiltonian,
    wfn: &Wavefunction,
    structure: &Structure,
    basis: &BasisSet,
    coulomb: Option<&EffectiveCoulomb>,
    shell_cache: Option<&mut ShellCoulombCache>,
    spin_polarization: Option<&SpinPolarization>,
    cn: Option<&[f64]>,
    third_order: Option<&ThirdOrderInteraction>,
    multipole: Option<&Multipole>,
    potential: &mut ScfPotentialScratch,
    multipole_input: &mut MultipoleInputScratch,
) -> Result<()> {
    potential.reset();

    // Fortran parity path: shell-resolved effective Coulomb v = A*qsh.
    match (coulomb, shell_cache) {
        (Some(_), Some(cache)) if hamiltonian.is_gfn2() => {
            model_shell_coulomb_potential_into(cache, wfn, potential.vsh.column_mut(0))?;
        }
        _ => {
            let vsh = legacy_shell_coulomb_potential(structure, basis, wfn);
            let ncopy = basis.nsh.min(vsh.len());
            for ish in 0..ncopy {
                potential.vsh[[ish, 0]] += vsh[ish];
            }
        }
    }

    // Build species/shell-resolved third-order term.
    if hamiltonian.is_gfn2() {
        let third_order = third_order.ok_or_else(|| {
            Error::InvalidInput("missing prepared GFN2 third-order interaction".to_string())
        })?;
        third_order.potential(wfn, structure, potential);
    } else {
        // Legacy path for non-GFN2 models.
        let max_z = structure
            .elements
            .iter()
            .map(|e| e.atomic_number() as usize)
            .max()
            .unwrap_or(0);
        if max_z > 0 {
            let mut hubbard_derivs = vec![vec![0.0_f64; hamiltonian.mshell]; max_z];
            let mut nshell_by_z = vec![0usize; max_z];

            for (iat, element) in structure.elements.iter().enumerate() {
                let z = element.atomic_number() as usize;
                if z == 0 || z > max_z {
                    continue;
                }
                let type_i = hamiltonian
                    .element_map
                    .iter()
                    .position(|&e| e == *element)
                    .unwrap_or(0);
                if type_i >= hamiltonian.kq2.ncols() {
                    continue;
                }

                let nsh_local = basis
                    .nsh_at
                    .get(iat)
                    .copied()
                    .unwrap_or(0)
                    .min(hamiltonian.mshell);
                if nsh_local > 0 {
                    nshell_by_z[z - 1] = nshell_by_z[z - 1].max(nsh_local);
                }
                for ish in 0..hamiltonian.mshell {
                    hubbard_derivs[z - 1][ish] = hamiltonian.kq2[[ish, type_i]];
                }
            }

            let nshell_opt = if nshell_by_z.iter().any(|&n| n > 0) {
                Some(nshell_by_z.as_slice())
            } else {
                None
            };
            let third_order = crate::coulomb::thirdorder::ThirdOrderInteraction::new(
                structure,
                hubbard_derivs,
                nshell_opt,
            );
            third_order.potential(wfn, structure, potential);
        }
    }

    // GFN2 anisotropic multipole (AES/AXC) potential terms.
    if hamiltonian.is_gfn2() {
        let multipole = multipole.ok_or_else(|| {
            Error::InvalidInput("missing prepared GFN2 multipole model".to_string())
        })?;
        add_gfn2_multipole_potential_terms(
            wfn,
            structure,
            cn,
            Some(multipole),
            potential,
            multipole_input,
        );
    }
    if let Some(interaction) = spin_polarization {
        interaction.add_potential(structure, wfn, potential);
    }

    Ok(())
}

pub(crate) fn gfn2_shell_hubbard_derivs(
    structure: &Structure,
    basis: &BasisSet,
    mshell: usize,
) -> Option<(Vec<Vec<f64>>, Vec<usize>)> {
    let max_z = structure
        .elements
        .iter()
        .map(|e| e.atomic_number() as usize)
        .max()
        .unwrap_or(0);
    if max_z == 0 || mshell == 0 {
        return None;
    }

    let mut hubbard_derivs = vec![vec![0.0_f64; mshell]; max_z];
    let mut nshell_by_z = vec![0usize; max_z];
    let ntypes = basis.nsh_id.len();

    for iat in 0..structure.natoms {
        let z = structure.elements[iat].atomic_number() as usize;
        if z == 0 || z > max_z {
            continue;
        }

        let base = GFN2_HUBBARD_DERIVS.get(z).copied().unwrap_or(0.0);
        let is = basis.ish_at.get(iat).copied().unwrap_or(0);
        let nsh_local = basis.nsh_at.get(iat).copied().unwrap_or(0).min(mshell);
        if nsh_local > 0 {
            nshell_by_z[z - 1] = nshell_by_z[z - 1].max(nsh_local);
        }

        for local_ish in 0..nsh_local {
            let ish = is + local_ish;
            let shell_type = basis.sh2type.get(ish).copied().unwrap_or(0);
            let idx = match local_ish
                .checked_mul(ntypes)
                .and_then(|v| v.checked_add(shell_type))
            {
                Some(v) => v,
                None => continue,
            };
            let l = basis
                .cgtos
                .get(idx)
                .and_then(|shells| shells.first())
                .map(|cgto| cgto.angular)
                .unwrap_or(0);
            let l_idx = l.min(GFN2_SHELL_HUBBARD_DERIVS.len().saturating_sub(1));
            let shell_factor = GFN2_SHELL_HUBBARD_DERIVS[l_idx];
            hubbard_derivs[z - 1][local_ish] = base * shell_factor;
        }
    }

    Some((hubbard_derivs, nshell_by_z))
}

pub(crate) fn build_gfn2_third_order_interaction(
    structure: &Structure,
    basis: &BasisSet,
    mshell: usize,
) -> Result<ThirdOrderInteraction> {
    let (hubbard_derivs, nshell_by_z) = gfn2_shell_hubbard_derivs(structure, basis, mshell)
        .ok_or_else(|| Error::InvalidInput("missing GFN2 shell Hubbard derivatives".to_string()))?;
    let nshell_opt = if nshell_by_z.iter().any(|&n| n > 0) {
        Some(nshell_by_z.as_slice())
    } else {
        None
    };
    Ok(ThirdOrderInteraction::new(
        structure,
        hubbard_derivs,
        nshell_opt,
    ))
}

fn prepare_gfn2_scf_runtime(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CoreHamiltonian,
    cn: Option<&[f64]>,
) -> Result<PreparedGfn2ScfRuntime> {
    debug_assert!(hamiltonian.is_gfn2());
    Ok(PreparedGfn2ScfRuntime {
        geometry: build_scf_geometry_cache(hamiltonian, basis, structure, cn, None)?,
        multipole: Multipole::from_gfn2(structure, cn)?,
        third_order: build_gfn2_third_order_interaction(structure, basis, hamiltonian.mshell)?,
    })
}

/// Apply shell-dependent scaling to off-diagonal elements.
///
/// Kept for isolated tests/backward-compatibility; runtime Fock assembly uses
/// `CoreHamiltonian::assemble_hamiltonian` instead.
#[allow(dead_code)]
fn apply_shell_scaling(
    fock: &mut Array2<f64>,
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
) {
    let nat = structure.natoms;

    for i in 0..nat {
        let element_i = structure.elements[i];
        let type_i = hamiltonian
            .element_map
            .iter()
            .position(|&e| e == element_i)
            .unwrap_or(0);
        let is = basis.ish_at[i];
        let nsh_i = basis.nsh_at[i];

        for j in (i + 1)..nat {
            let element_j = structure.elements[j];
            let type_j = hamiltonian
                .element_map
                .iter()
                .position(|&e| e == element_j)
                .unwrap_or(0);
            let js = basis.ish_at[j];
            let nsh_j = basis.nsh_at[j];

            for ish in 0..nsh_i {
                let shell_i = is + ish;
                let iao_i = basis.iao_sh[shell_i];
                let nao_i = basis.nao_sh[shell_i];

                for jsh in 0..nsh_j {
                    let shell_j = js + jsh;
                    let iao_j = basis.iao_sh[shell_j];
                    let nao_j = basis.nao_sh[shell_j];
                    let hscale = hamiltonian.get_hscale(type_i, type_j, ish, jsh);

                    for bf_i in 0..nao_i {
                        for bf_j in 0..nao_j {
                            let idx_i = iao_i + bf_i;
                            let idx_j = iao_j + bf_j;
                            fock[[idx_i, idx_j]] *= hscale;
                            fock[[idx_j, idx_i]] *= hscale;
                        }
                    }
                }
            }
        }
    }
}

/// Apply Coulomb potential from atomic charges
#[allow(dead_code)]
fn apply_density_dependent_potential(
    fock: &mut Array2<f64>,
    overlap: &Array2<f64>,
    potential: &mut Potential,
    basis: &BasisSet,
    structure: &Structure,
    dipole_integrals: Option<&[Array2<f64>; 3]>,
    quadrupole_integrals: Option<&[Array2<f64>; 6]>,
) {
    prepare_potential_for_fock(potential, basis, structure);
    apply_prepared_density_dependent_potential(
        fock,
        overlap,
        potential,
        basis,
        0,
        1.0,
        dipole_integrals,
        quadrupole_integrals,
    );
}

fn prepare_shell_potential_for_fock(
    potential: &mut ScfPotentialScratch,
    basis: &BasisSet,
    structure: &Structure,
) {
    if potential.nspin == 0 {
        return;
    }
    let nspin_vsh = potential.nspin.min(potential.vat.ncols()).min(potential.vsh.ncols());
    let shell_rows = basis.nsh.min(potential.vsh.nrows());
    let nat = structure.natoms.min(potential.vat.nrows());
    for spin in 0..nspin_vsh {
        for ish in 0..shell_rows {
            let iat = basis.sh2at[ish];
            if iat < nat {
                potential.vsh[[ish, spin]] += potential.vat[[iat, spin]];
            }
        }
    }
}

fn prepare_potential_for_fock(potential: &mut Potential, basis: &BasisSet, structure: &Structure) {
    if potential.nspin == 0 {
        return;
    }
    let nspin_vsh = potential.nspin.min(potential.vat.ncols()).min(potential.vsh.ncols());
    let shell_rows = basis.nsh.min(potential.vsh.nrows());
    let nat = structure.natoms.min(potential.vat.nrows());
    let nspin_vao = nspin_vsh.min(potential.vao.ncols());

    for spin in 0..nspin_vao {
        for ish in 0..shell_rows {
            let iat = basis.sh2at[ish];
            let phi = if iat < nat {
                potential.vat[[iat, spin]]
            } else {
                0.0
            };
            let v_shell = potential.vsh[[ish, spin]] + phi;
            potential.vsh[[ish, spin]] = v_shell;

            let iao = basis.iao_sh[ish];
            let nbf = basis.nao_sh[ish];
            for iao_local in 0..nbf {
                potential.vao[[iao + iao_local, spin]] += v_shell;
            }
        }
    }

    for spin in nspin_vao..nspin_vsh {
        for ish in 0..shell_rows {
            let iat = basis.sh2at[ish];
            if iat < nat {
                potential.vsh[[ish, spin]] += potential.vat[[iat, spin]];
            }
        }
    }
}

/// Shared kernel for applying density-dependent potential to Fock matrix.
/// Uses a single AOxAO traversal while preserving the per-entry subtraction
/// order of overlap, then dipole, then quadrupole shifts.
pub fn apply_prepared_density_dependent_potential_kernel(
    mut fock_a: Option<&mut Array2<f64>>,
    scale_a: f64,
    mut fock_b: Option<&mut Array2<f64>>,
    scale_b: f64,
    overlap: &Array2<f64>,
    potential: &Potential,
    basis: &BasisSet,
    ispin: usize,
    dipole_integrals: Option<&[Array2<f64>; 3]>,
    quadrupole_integrals: Option<&[Array2<f64>; 6]>,
) {
    let nao = basis.nao();

    match (dipole_integrals, quadrupole_integrals) {
        (Some(dip), Some(quad)) => {
            for mu in 0..nao {
                let mu_at = basis.ao2at[mu];
                let vao_mu = potential.vao[[mu, ispin]];
                for nu in 0..nao {
                    let nu_at = basis.ao2at[nu];
                    let vao_nu = potential.vao[[nu, ispin]];
                    let base = overlap[[mu, nu]] * 0.5 * (vao_mu + vao_nu);
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * base;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * base;
                    }

                    let mut dip_shift = 0.0;
                    for ic in 0..3 {
                        dip_shift += 0.5 * dip[ic][[mu, nu]] * potential.vdp[[ic, nu_at, ispin]]
                            + 0.5 * dip[ic][[nu, mu]] * potential.vdp[[ic, mu_at, ispin]];
                    }
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * dip_shift;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * dip_shift;
                    }

                    let mut quad_shift = 0.0;
                    for ic in 0..6 {
                        quad_shift += 0.5 * quad[ic][[mu, nu]] * potential.vqp[[ic, nu_at, ispin]]
                            + 0.5 * quad[ic][[nu, mu]] * potential.vqp[[ic, mu_at, ispin]];
                    }
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * quad_shift;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * quad_shift;
                    }
                }
            }
        }
        (Some(dip), None) => {
            for mu in 0..nao {
                let mu_at = basis.ao2at[mu];
                let vao_mu = potential.vao[[mu, ispin]];
                for nu in 0..nao {
                    let nu_at = basis.ao2at[nu];
                    let vao_nu = potential.vao[[nu, ispin]];
                    let base = overlap[[mu, nu]] * 0.5 * (vao_mu + vao_nu);
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * base;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * base;
                    }

                    let mut dip_shift = 0.0;
                    for ic in 0..3 {
                        dip_shift += 0.5 * dip[ic][[mu, nu]] * potential.vdp[[ic, nu_at, ispin]]
                            + 0.5 * dip[ic][[nu, mu]] * potential.vdp[[ic, mu_at, ispin]];
                    }
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * dip_shift;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * dip_shift;
                    }
                }
            }
        }
        (None, Some(quad)) => {
            for mu in 0..nao {
                let mu_at = basis.ao2at[mu];
                let vao_mu = potential.vao[[mu, ispin]];
                for nu in 0..nao {
                    let nu_at = basis.ao2at[nu];
                    let vao_nu = potential.vao[[nu, ispin]];
                    let base = overlap[[mu, nu]] * 0.5 * (vao_mu + vao_nu);
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * base;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * base;
                    }

                    let mut quad_shift = 0.0;
                    for ic in 0..6 {
                        quad_shift += 0.5 * quad[ic][[mu, nu]] * potential.vqp[[ic, nu_at, ispin]]
                            + 0.5 * quad[ic][[nu, mu]] * potential.vqp[[ic, mu_at, ispin]];
                    }
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * quad_shift;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * quad_shift;
                    }
                }
            }
        }
        (None, None) => {
            for mu in 0..nao {
                let vao_mu = potential.vao[[mu, ispin]];
                for nu in 0..nao {
                    let vao_nu = potential.vao[[nu, ispin]];
                    let base = overlap[[mu, nu]] * 0.5 * (vao_mu + vao_nu);
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * base;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * base;
                    }
                }
            }
        }
    }
}

/// Apply density-dependent potential to a single Fock matrix.
pub fn apply_prepared_density_dependent_potential(
    fock: &mut Array2<f64>,
    overlap: &Array2<f64>,
    potential: &Potential,
    basis: &BasisSet,
    ispin: usize,
    scale: f64,
    dipole_integrals: Option<&[Array2<f64>; 3]>,
    quadrupole_integrals: Option<&[Array2<f64>; 6]>,
) {
    apply_prepared_density_dependent_potential_kernel(
        Some(fock),
        scale,
        None::<&mut Array2<f64>>,
        0.0,
        overlap,
        potential,
        basis,
        ispin,
        dipole_integrals,
        quadrupole_integrals,
    );
}

/// Apply density-dependent potential to two Fock matrices with different scales.
/// Avoids recomputing shifts when both matrices need the same potential.
pub fn apply_prepared_density_dependent_potential_pair(
    fock_a: &mut Array2<f64>,
    scale_a: f64,
    fock_b: &mut Array2<f64>,
    scale_b: f64,
    overlap: &Array2<f64>,
    potential: &Potential,
    basis: &BasisSet,
    ispin: usize,
    dipole_integrals: Option<&[Array2<f64>; 3]>,
    quadrupole_integrals: Option<&[Array2<f64>; 6]>,
) {
    apply_prepared_density_dependent_potential_kernel(
        Some(fock_a),
        scale_a,
        Some(fock_b),
        scale_b,
        overlap,
        potential,
        basis,
        ispin,
        dipole_integrals,
        quadrupole_integrals,
    );
}

fn apply_prepared_density_dependent_potential_from_integrals(
    fock: &mut Array2<f64>,
    overlap: &Array2<f64>,
    potential: &Potential,
    basis: &BasisSet,
    ispin: usize,
    scale: f64,
    integrals: &HamiltonianIntegrals,
) {
    for col_shell in 0..integrals.overlap_shells.len() {
        for span in integrals.overlap_blocks(col_shell) {
            for col_offset in 0..span.ncols {
                let mu = span.col_start + col_offset;
                let vao_mu = potential.vao[[mu, ispin]];
                for row_offset in 0..span.nrows {
                    let nu = span.row_start + row_offset;
                    let vao_nu = potential.vao[[nu, ispin]];
                    let base = overlap[[mu, nu]] * 0.5 * (vao_mu + vao_nu);
                    fock[[mu, nu]] -= scale * base;
                }
            }
        }
    }

    for col_shell in 0..integrals.multipole_fock_shells.len() {
        for fock_ref in integrals.multipole_fock_refs(col_shell) {
            let block = &integrals.multipole_blocks[fock_ref.block_idx];
            let reverse = block.reverse(integrals);
            let (col_len, row_len, col_start, row_start) = if fock_ref.transposed {
                (
                    block.span.nrows,
                    block.span.ncols,
                    block.span.row_start,
                    block.span.col_start,
                )
            } else {
                (
                    block.span.ncols,
                    block.span.nrows,
                    block.span.col_start,
                    block.span.row_start,
                )
            };
            for col_offset in 0..col_len {
                let mu = col_start + col_offset;
                let mu_at = basis.ao2at[mu];
                for row_offset in 0..row_len {
                    let nu = row_start + row_offset;
                    let nu_at = basis.ao2at[nu];
                    let (src_row_offset, src_col_offset) = if fock_ref.transposed {
                        (col_offset, row_offset)
                    } else {
                        (row_offset, col_offset)
                    };

                    let mut dip_shift = 0.0;
                    for ic in 0..3 {
                        let stored = block.dipole_value(ic, src_row_offset, src_col_offset);
                        let reverse_value = reverse
                            .map(|reverse_block| {
                                reverse_block.dipole_value(ic, col_offset, row_offset)
                            })
                            .unwrap_or(0.0);
                        let (d_nu_mu, d_mu_nu) = if fock_ref.transposed {
                            (reverse_value, stored)
                        } else {
                            (stored, reverse_value)
                        };
                        dip_shift += 0.5 * d_mu_nu * potential.vdp[[ic, nu_at, ispin]]
                            + 0.5 * d_nu_mu * potential.vdp[[ic, mu_at, ispin]];
                    }
                    fock[[mu, nu]] -= scale * dip_shift;

                    let mut quad_shift = 0.0;
                    for ic in 0..6 {
                        let stored = block.quadrupole_value(ic, src_row_offset, src_col_offset);
                        let reverse_value = reverse
                            .map(|reverse_block| {
                                reverse_block.quadrupole_value(ic, col_offset, row_offset)
                            })
                            .unwrap_or(0.0);
                        let (q_nu_mu, q_mu_nu) = if fock_ref.transposed {
                            (reverse_value, stored)
                        } else {
                            (stored, reverse_value)
                        };
                        quad_shift += 0.5 * q_mu_nu * potential.vqp[[ic, nu_at, ispin]]
                            + 0.5 * q_nu_mu * potential.vqp[[ic, mu_at, ispin]];
                    }
                    fock[[mu, nu]] -= scale * quad_shift;
                }
            }
        }
    }
}

fn apply_prepared_density_dependent_potential_from_scratch_integrals(
    fock: &mut Array2<f64>,
    overlap: &Array2<f64>,
    potential: &ScfPotentialScratch,
    basis: &BasisSet,
    ispin: usize,
    scale: f64,
    integrals: &HamiltonianIntegrals,
) {
    for col_shell in 0..integrals.overlap_shells.len() {
        let vsh_col = potential.vsh[[col_shell, ispin]];
        for span in integrals.overlap_blocks(col_shell) {
            let vsh_row = potential.vsh[[span.row_shell, ispin]];
            let shell_scale = 0.5 * (vsh_col + vsh_row);
            for col_offset in 0..span.ncols {
                let mu = span.col_start + col_offset;
                for row_offset in 0..span.nrows {
                    let nu = span.row_start + row_offset;
                    let base = overlap[[mu, nu]] * shell_scale;
                    fock[[mu, nu]] -= scale * base;
                }
            }
        }
    }

    for col_shell in 0..integrals.multipole_fock_shells.len() {
        for fock_ref in integrals.multipole_fock_refs(col_shell) {
            let block = &integrals.multipole_blocks[fock_ref.block_idx];
            let reverse = block.reverse(integrals);
            let (col_len, row_len, col_start, row_start) = if fock_ref.transposed {
                (
                    block.span.nrows,
                    block.span.ncols,
                    block.span.row_start,
                    block.span.col_start,
                )
            } else {
                (
                    block.span.ncols,
                    block.span.nrows,
                    block.span.col_start,
                    block.span.row_start,
                )
            };
            for col_offset in 0..col_len {
                let mu = col_start + col_offset;
                let mu_at = basis.ao2at[mu];
                for row_offset in 0..row_len {
                    let nu = row_start + row_offset;
                    let nu_at = basis.ao2at[nu];
                    let (src_row_offset, src_col_offset) = if fock_ref.transposed {
                        (col_offset, row_offset)
                    } else {
                        (row_offset, col_offset)
                    };

                    let mut dip_shift = 0.0;
                    for ic in 0..3 {
                        let stored = block.dipole_value(ic, src_row_offset, src_col_offset);
                        let reverse_value = reverse
                            .map(|reverse_block| {
                                reverse_block.dipole_value(ic, col_offset, row_offset)
                            })
                            .unwrap_or(0.0);
                        let (d_nu_mu, d_mu_nu) = if fock_ref.transposed {
                            (reverse_value, stored)
                        } else {
                            (stored, reverse_value)
                        };
                        dip_shift += 0.5 * d_mu_nu * potential.vdp[[ic, nu_at, ispin]]
                            + 0.5 * d_nu_mu * potential.vdp[[ic, mu_at, ispin]];
                    }
                    fock[[mu, nu]] -= scale * dip_shift;

                    let mut quad_shift = 0.0;
                    for ic in 0..6 {
                        let stored = block.quadrupole_value(ic, src_row_offset, src_col_offset);
                        let reverse_value = reverse
                            .map(|reverse_block| {
                                reverse_block.quadrupole_value(ic, col_offset, row_offset)
                            })
                            .unwrap_or(0.0);
                        let (q_nu_mu, q_mu_nu) = if fock_ref.transposed {
                            (reverse_value, stored)
                        } else {
                            (stored, reverse_value)
                        };
                        quad_shift += 0.5 * q_mu_nu * potential.vqp[[ic, nu_at, ispin]]
                            + 0.5 * q_nu_mu * potential.vqp[[ic, mu_at, ispin]];
                    }
                    fock[[mu, nu]] -= scale * quad_shift;
                }
            }
        }
    }
}

fn apply_prepared_density_dependent_potential_pair_from_scratch_integrals(
    fock_a: &mut Array2<f64>,
    scale_a: f64,
    fock_b: &mut Array2<f64>,
    scale_b: f64,
    overlap: &Array2<f64>,
    potential: &ScfPotentialScratch,
    basis: &BasisSet,
    ispin: usize,
    integrals: &HamiltonianIntegrals,
) {
    for col_shell in 0..integrals.overlap_shells.len() {
        let vsh_col = potential.vsh[[col_shell, ispin]];
        for span in integrals.overlap_blocks(col_shell) {
            let vsh_row = potential.vsh[[span.row_shell, ispin]];
            let shell_scale = 0.5 * (vsh_col + vsh_row);
            for col_offset in 0..span.ncols {
                let mu = span.col_start + col_offset;
                for row_offset in 0..span.nrows {
                    let nu = span.row_start + row_offset;
                    let base = overlap[[mu, nu]] * shell_scale;
                    fock_a[[mu, nu]] -= scale_a * base;
                    fock_b[[mu, nu]] -= scale_b * base;
                }
            }
        }
    }

    for col_shell in 0..integrals.multipole_fock_shells.len() {
        for fock_ref in integrals.multipole_fock_refs(col_shell) {
            let block = &integrals.multipole_blocks[fock_ref.block_idx];
            let reverse = block.reverse(integrals);
            let (col_len, row_len, col_start, row_start) = if fock_ref.transposed {
                (
                    block.span.nrows,
                    block.span.ncols,
                    block.span.row_start,
                    block.span.col_start,
                )
            } else {
                (
                    block.span.ncols,
                    block.span.nrows,
                    block.span.col_start,
                    block.span.row_start,
                )
            };
            for col_offset in 0..col_len {
                let mu = col_start + col_offset;
                let mu_at = basis.ao2at[mu];
                for row_offset in 0..row_len {
                    let nu = row_start + row_offset;
                    let nu_at = basis.ao2at[nu];
                    let (src_row_offset, src_col_offset) = if fock_ref.transposed {
                        (col_offset, row_offset)
                    } else {
                        (row_offset, col_offset)
                    };

                    let mut dip_shift = 0.0;
                    for ic in 0..3 {
                        let stored = block.dipole_value(ic, src_row_offset, src_col_offset);
                        let reverse_value = reverse
                            .map(|reverse_block| {
                                reverse_block.dipole_value(ic, col_offset, row_offset)
                            })
                            .unwrap_or(0.0);
                        let (d_nu_mu, d_mu_nu) = if fock_ref.transposed {
                            (reverse_value, stored)
                        } else {
                            (stored, reverse_value)
                        };
                        dip_shift += 0.5 * d_mu_nu * potential.vdp[[ic, nu_at, ispin]]
                            + 0.5 * d_nu_mu * potential.vdp[[ic, mu_at, ispin]];
                    }
                    fock_a[[mu, nu]] -= scale_a * dip_shift;
                    fock_b[[mu, nu]] -= scale_b * dip_shift;

                    let mut quad_shift = 0.0;
                    for ic in 0..6 {
                        let stored = block.quadrupole_value(ic, src_row_offset, src_col_offset);
                        let reverse_value = reverse
                            .map(|reverse_block| {
                                reverse_block.quadrupole_value(ic, col_offset, row_offset)
                            })
                            .unwrap_or(0.0);
                        let (q_nu_mu, q_mu_nu) = if fock_ref.transposed {
                            (reverse_value, stored)
                        } else {
                            (stored, reverse_value)
                        };
                        quad_shift += 0.5 * q_mu_nu * potential.vqp[[ic, nu_at, ispin]]
                            + 0.5 * q_nu_mu * potential.vqp[[ic, mu_at, ispin]];
                    }
                    fock_a[[mu, nu]] -= scale_a * quad_shift;
                    fock_b[[mu, nu]] -= scale_b * quad_shift;
                }
            }
        }
    }
}

#[cfg(test)]
fn apply_coulomb_potential(
    fock: &mut Array2<f64>,
    overlap: &Array2<f64>,
    potential: &[f64],
    basis: &BasisSet,
    structure: &Structure,
) {
    let mut pot = Potential::new(structure, basis, 1, false);
    for (iat, val) in potential.iter().enumerate().take(structure.natoms) {
        pot.vat[[iat, 0]] = *val;
    }
    apply_density_dependent_potential(fock, overlap, &mut pot, basis, structure, None, None);
}

/// Compute SCF energy matching Fortran decomposition:
///   E = tr(H0 * D) + E_coulomb(charges) + E_3rd_order(charges)
/// Reference: tblite/src/tblite/scf/iterator.f90::get_electronic_energy + coulomb%get_energy
fn compute_scf_energy_fortran(
    iter: usize,
    h0: &Array2<f64>,
    wfn: &Wavefunction,
    hamiltonian: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
    coulomb: Option<&EffectiveCoulomb>,
    shell_cache: Option<&mut ShellCoulombCache>,
    spin_polarization: Option<&SpinPolarization>,
    cn: Option<&[f64]>,
    runtime: Option<ScfRuntime<'_>>,
    kt: f64,
    dispersion: Option<&dyn DispersionType>,
    dcache: Option<&mut ContainerCache>,
    icache: Option<&mut ContainerCache>,
    multipole_input: &mut MultipoleInputScratch,
    multipole: Option<&Multipole>,
) -> Result<f64> {
    // 1. Electronic energy: E_el = tr(H0 * D) = sum_mu sum_nu H0(nu,mu)*D(nu,mu)
    let e_electronic = wfn
        .density
        .iter()
        .map(|density| {
            h0.iter()
                .zip(density.iter())
                .map(|(h, d)| h * d)
                .sum::<f64>()
        })
        .sum::<f64>();

    // 2. Coulomb energy: 0.5 * qsh^T * A * qsh (shell-resolved effective Coulomb).
    let e_coulomb = match (coulomb, shell_cache) {
        (Some(_), Some(cache)) if hamiltonian.is_gfn2() => model_shell_coulomb_energy(cache, wfn)?,
        _ => legacy_shell_coulomb_energy(structure, basis, wfn),
    };

    // 3. Third-order energy from shell charges
    let e_3rd = if hamiltonian.is_gfn2() {
        let third_order = runtime
            .and_then(|shared| shared.third_order)
            .ok_or_else(|| {
                Error::InvalidInput("missing prepared GFN2 third-order interaction".to_string())
            })?;
        third_order.total_energy(wfn, structure)
    } else {
        compute_third_order_energy(hamiltonian, wfn, structure, basis)
    };
    let e_disp = if let (Some(dispersion), Some(dcache)) = (dispersion, dcache) {
        let ctx = Context::default();
        dispersion.get_energy(&ctx, structure, dcache, wfn)?
    } else {
        0.0
    };
    let e_interactions = if let (Some(interactions), Some(icache)) =
        (runtime.and_then(|shared| shared.interactions), icache)
    {
        let ctx = Context::default();
        interactions.get_energy(&ctx, structure, icache, wfn)?
    } else {
        0.0
    };
    let e_spin = spin_polarization
        .map(|interaction| interaction.get_energy(structure, wfn))
        .unwrap_or(0.0);
    // Use provided multipole (scratch cache), fallback to runtime multipole for backward compat
    let multipole_for_energy = multipole.or_else(|| runtime.and_then(|shared| shared.multipole));
    if hamiltonian.is_gfn2() && multipole_for_energy.is_none() {
        return Err(Error::InvalidInput(
            "missing prepared GFN2 multipole model".to_string(),
        ));
    }
    let (e_aes, e_axc) = if hamiltonian.is_gfn2() {
        compute_gfn2_multipole_energies(wfn, structure, cn, multipole_for_energy, multipole_input)
    } else {
        (0.0, 0.0)
    };
    let e_entropy = electronic_entropy_correction(wfn, kt);
    let total = e_electronic
        + e_coulomb
        + e_3rd
        + e_disp
        + e_interactions
        + e_spin
        + e_aes
        + e_axc
        + e_entropy;

    if std::env::var("CTB_DEBUG_ENERGY").is_ok() {
        eprintln!(
            "DBG_SCF_ENERGY iter={} total={:.16e} e_el={:.16e} e_coul={:.16e} e_3rd={:.16e} e_disp={:.16e} e_int={:.16e} e_spin={:.16e} e_aes={:.16e} e_axc={:.16e} e_ts={:.16e}",
            iter,
            total,
            e_electronic,
            e_coulomb,
            e_3rd,
            e_disp,
            e_interactions,
            e_spin,
            e_aes,
            e_axc,
            e_entropy
        );
        eprintln!(
            "  [energy] iter={} nao={} total={:.8} e_el={:.8} e_coul={:.8} e_3rd={:.8} e_disp={:.8} e_int={:.8} e_spin={:.8} e_aes={:.8} e_axc={:.8} e_ts={:.8}",
            iter,
            h0.nrows(),
            total,
            e_electronic,
            e_coulomb,
            e_3rd,
            e_disp,
            e_interactions,
            e_spin,
            e_aes,
            e_axc,
            e_entropy
        );
        eprintln!(
            "  [energy] H0 diagonal: {:?}",
            (0..h0.nrows()).map(|i| h0[[i, i]]).collect::<Vec<_>>()
        );
        eprintln!(
            "  [energy] D  diagonal: {:?}",
            (0..h0.nrows())
                .map(|i| wfn
                    .density
                    .iter()
                    .map(|density| density[[i, i]])
                    .sum::<f64>())
                .collect::<Vec<_>>()
        );
    }

    Ok(total)
}

fn electronic_entropy_correction(wfn: &Wavefunction, kt: f64) -> f64 {
    if kt <= 0.0 {
        return 0.0;
    }

    #[inline]
    fn occ_log_term(occ: f64) -> f64 {
        // Limit occ->0/1 is exactly zero and avoids log(0) instabilities.
        if occ <= 1.0e-14 || occ >= 1.0 - 1.0e-14 {
            0.0
        } else {
            occ * occ.ln() + (1.0 - occ) * (1.0 - occ).ln()
        }
    }

    let mut sum = 0.0;
    for spin in 0..wfn.raw_spin_channels().min(wfn.focc.len()) {
        for &f in wfn.focc[spin].iter() {
            let occ = f.clamp(0.0, 1.0);
            sum += occ_log_term(occ);
        }
    }

    sum * kt
}

/// Add GFN2 multipole potential terms (AES/AXC) to the SCC potential.
///
/// Requires a cached `Multipole` model. This function no longer builds its own
/// model to avoid duplicate work - the model should be built once per SCF
/// iteration and reused for both energy and potential calculations.
fn add_gfn2_multipole_potential_terms(
    wfn: &Wavefunction,
    structure: &Structure,
    _cn: Option<&[f64]>,
    model: Option<&Multipole>,
    potential: &mut ScfPotentialScratch,
    multipole_input: &mut MultipoleInputScratch,
) {
    let ispin = 0usize;
    let nat = structure
        .natoms
        .min(potential.vat.nrows())
        .min(wfn.qat.get(ispin).map(|q| q.len()).unwrap_or(0));
    if nat == 0 {
        return;
    }

    let Some(inputs) = multipole_input.prepare(wfn, nat, ispin) else {
        return;
    };

    // Use cached model - no fallback construction to avoid duplicate work.
    // The multipole model should be built once per SCF iteration and cached
    // in ScfScratch::multipole.
    let Some(model) = model else {
        return;
    };

    model.accumulate_potential_into(
        inputs.charges.as_ref(),
        inputs.dipoles,
        inputs.quadrupoles_fortran,
        potential,
        ispin,
    );
}

/// Compute GFN2 multipole energies (AES/AXC).
///
/// Requires a cached `Multipole` model. This function no longer builds its own
/// model to avoid duplicate work - the model should be built once per SCF
/// iteration and reused for both energy and potential calculations.
fn compute_gfn2_multipole_energies(
    wfn: &Wavefunction,
    structure: &Structure,
    _cn: Option<&[f64]>,
    model: Option<&Multipole>,
    multipole_input: &mut MultipoleInputScratch,
) -> (f64, f64) {
    let ispin = 0usize;
    let nat = structure
        .natoms
        .min(wfn.qat.get(ispin).map(|q| q.len()).unwrap_or(0));
    if nat == 0 {
        return (0.0, 0.0);
    }

    let Some(inputs) = multipole_input.prepare(wfn, nat, ispin) else {
        return (0.0, 0.0);
    };

    // Use cached model - no fallback construction to avoid duplicate work.
    // The multipole model should be built once per SCF iteration and cached
    // in ScfScratch::multipole.
    let Some(model) = model else {
        return (0.0, 0.0);
    };

    let (e_aes, e_axc) = model.energy_terms(
        inputs.charges.as_ref(),
        inputs.dipoles,
        inputs.quadrupoles_fortran,
    );
    if std::env::var("CTB_DEBUG_MULTIPOLE").is_ok() {
        eprintln!(
            "DBG_AESAXC {:.12} {:.12} {:.12}",
            e_aes,
            e_axc,
            e_aes + e_axc
        );
    }
    (e_aes, e_axc)
}

/// Compute third-order Coulomb energy: E_3 = 1/3 * sum_A Gamma_A * q_A^3
fn compute_third_order_energy(
    hamiltonian: &CoreHamiltonian,
    wfn: &Wavefunction,
    structure: &Structure,
    basis: &BasisSet,
) -> f64 {
    if wfn.qat.is_empty() || wfn.qat[0].len() < structure.natoms {
        return 0.0;
    }

    if hamiltonian.is_gfn2() {
        let Some((hubbard_derivs, _)) =
            gfn2_shell_hubbard_derivs(structure, basis, hamiltonian.mshell)
        else {
            return 0.0;
        };

        let mut energy = 0.0;
        for iat in 0..structure.natoms {
            let z = structure.elements[iat].atomic_number() as usize;
            if z == 0 || z > hubbard_derivs.len() {
                continue;
            }

            let is = basis.ish_at[iat];
            let nsh = basis.nsh_at[iat].min(hamiltonian.mshell);
            for local_ish in 0..nsh {
                let ish = is + local_ish;
                let gamma = hubbard_derivs[z - 1][local_ish];
                if gamma.abs() < 1e-15 {
                    continue;
                }
                let qsh = if !wfn.qsh.is_empty() && wfn.qsh[0].len() > ish {
                    wfn.qsh[0][ish]
                } else {
                    0.0
                };
                energy += gamma * qsh.powi(3) / 3.0;
            }
        }
        return energy;
    }

    // Legacy path for non-GFN2 models.
    let max_z = structure
        .elements
        .iter()
        .map(|e| e.atomic_number() as usize)
        .max()
        .unwrap_or(0);
    if max_z == 0 {
        return 0.0;
    }

    let mut energy = 0.0;
    for iat in 0..structure.natoms {
        let element = structure.elements[iat];
        let type_i = hamiltonian
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or(0);
        if type_i >= hamiltonian.kq2.ncols() {
            continue;
        }

        let is = basis.ish_at[iat];
        let nsh = basis.nsh_at[iat].min(hamiltonian.mshell);

        for local_ish in 0..nsh {
            let ish = is + local_ish;
            let gamma = hamiltonian.kq2[[local_ish, type_i]];
            if gamma.abs() < 1e-15 {
                continue;
            }
            let qsh = if !wfn.qsh.is_empty() && wfn.qsh[0].len() > ish {
                wfn.qsh[0][ish]
            } else {
                0.0
            };
            energy += gamma * qsh.powi(3) / 3.0;
        }
    }

    energy
}

/// Build SCC potential for the next Fock assembly.
fn update_scc_potential_for_fock(
    hamiltonian: &CoreHamiltonian,
    wfn: &Wavefunction,
    structure: &Structure,
    basis: &BasisSet,
    coulomb: Option<&EffectiveCoulomb>,
    shell_cache: Option<&mut ShellCoulombCache>,
    spin_polarization: Option<&SpinPolarization>,
    cn: Option<&[f64]>,
    runtime: Option<ScfRuntime<'_>>,
    dispersion: Option<&dyn DispersionType>,
    dcache: Option<&mut ContainerCache>,
    icache: Option<&mut ContainerCache>,
    scratch: &mut ScfScratch,
) -> Result<()> {
    scratch.ensure_scc_potential(structure, basis, wfn.nspin.max(1));
    // Prefer scratch multipole cache (GFN2), fallback to runtime multipole
    let multipole = scratch
        .multipole
        .as_ref()
        .or_else(|| runtime.and_then(|shared| shared.multipole));
    let scc_potential = &mut scratch.scc_potential;
    let multipole_input = &mut scratch.multipole_input;
    let disp_vat = &mut scratch.disp_vat;
    build_scc_potential_with_coulomb(
        hamiltonian,
        wfn,
        structure,
        basis,
        coulomb,
        shell_cache,
        spin_polarization,
        cn,
        runtime.and_then(|shared| shared.third_order),
        multipole,
        scc_potential,
        multipole_input,
    )?;
    if let (Some(dispersion), Some(dcache)) = (dispersion, dcache) {
        let ctx = Context::default();
        prepare_disp_vat_buffer(disp_vat, structure.natoms);
        dispersion.get_potential_into(&ctx, structure, dcache, wfn, disp_vat)?;
        for (iat, v) in disp_vat.iter().copied().enumerate().take(structure.natoms) {
            scc_potential.vat[[iat, 0]] += v;
        }
    }
    if let (Some(interactions), Some(icache)) =
        (runtime.and_then(|shared| shared.interactions), icache)
    {
        let ctx = Context::default();
        interactions.get_potential(&ctx, structure, icache, wfn, scc_potential)?;
    }
    prepare_shell_potential_for_fock(scc_potential, basis, structure);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::container::{ContainerCache, InteractionList, InteractionType};
    use crate::lapack::solve_generalized_eigenvalue_sygvd;
    use crate::lapack::{solve_generalized_eigenvalue_sygvr, take_last_sygvr_reduced_solution};
    use mctc::env::Real;
    use mctc::io::{read_structure, CoordinateUnit, Element};
    use nalgebra::{DMatrix, Point3};
    use ndarray::{Array1, Array2};
    use std::path::PathBuf;

    struct MockAtomPotentialSolvation {
        vat: Array1<Real>,
    }

    impl MockAtomPotentialSolvation {
        fn new(vat: Vec<Real>) -> Self {
            Self {
                vat: Array1::from_vec(vat),
            }
        }
    }

    impl InteractionType for MockAtomPotentialSolvation {
        fn label(&self) -> &'static str {
            "mock atom potential interaction"
        }

        fn variable_info(&self) -> PotentialInfo {
            PotentialInfo::atom_resolved()
        }

        fn get_potential(
            &self,
            _ctx: &Context,
            structure: &Structure,
            _cache: &mut ContainerCache,
            _wavefunction: &Wavefunction,
            potential: &mut ScfPotentialScratch,
        ) -> Result<()> {
            if self.vat.len() != structure.natoms {
                return Err(Error::InvalidInput(
                    "mock interaction vat dimension mismatch".to_string(),
                ));
            }
            for (iat, value) in self.vat.iter().copied().enumerate().take(structure.natoms) {
                potential.vat[[iat, 0]] += value;
            }
            Ok(())
        }
    }

    fn frobenius_norm(matrix: &Array2<Real>) -> Real {
        matrix
            .iter()
            .map(|value| value * value)
            .sum::<Real>()
            .sqrt()
    }

    fn diagonal_matrix(values: &Array1<Real>) -> Array2<Real> {
        Array2::from_diag(values)
    }

    fn max_abs_diff(lhs: &Array2<Real>, rhs: &Array2<Real>) -> Real {
        lhs.iter()
            .zip(rhs.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, Real::max)
    }

    fn array2_to_dmatrix(values: &Array2<Real>) -> DMatrix<Real> {
        let flat = values.iter().copied().collect::<Vec<_>>();
        DMatrix::from_row_slice(values.nrows(), values.ncols(), &flat)
    }

    fn dmatrix_to_array2(values: &DMatrix<Real>) -> Array2<Real> {
        Array2::from_shape_fn((values.nrows(), values.ncols()), |(i, j)| values[(i, j)])
    }

    fn with_env_var<R>(key: &str, value: &str, f: impl FnOnce() -> R) -> R {
        let prev = std::env::var_os(key);
        std::env::set_var(key, value);
        let result = f();
        if let Some(prev) = prev {
            std::env::set_var(key, prev);
        } else {
            std::env::remove_var(key);
        }
        result
    }

    fn build_tio2_first_step_fock() -> (Array2<Real>, Array2<Real>) {
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/parity_systems/TiO2_rutile.poscar");
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let geometry = build_scf_geometry_cache(&h0, &basis, &structure, None, None).unwrap();
        let target_electrons = reference_electron_count(&h0, &basis, &structure);
        let spin = validate_spin_occupation_model(&structure, target_electrons, false).unwrap();
        let wfn = initial_guess_sad(&h0, &basis, &structure, spin, target_electrons).unwrap();

        let overlap = geometry.integrals.overlap.clone();
        let fock = build_fock_matrix(
            &h0,
            &geometry.h0_matrix,
            &wfn,
            &overlap,
            &structure,
            &basis,
            &geometry.integrals,
        )
        .unwrap();
        (fock, overlap)
    }

    #[test]
    fn test_scf_iteration() {
        // Create a simple H2 molecule
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();

        // Create basis set and Hamiltonian
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        // Create SCF settings
        let settings = ScfSettings::default();

        // Run SCF iterations
        let result = scf_iterate(&structure, &basis, &h0, &settings).unwrap();

        // Check that SCF converged
        assert_eq!(result.status, ConvergenceStatus::FullyConverged);
        assert!(result.iterations <= settings.convergence.max_iter);
    }

    #[test]
    fn test_scf_energy() {
        // Create a simple H2 molecule
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();

        // Create basis set and Hamiltonian
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        // Create SCF settings
        let settings = ScfSettings::default();

        // Run SCF iterations
        let result = scf_iterate(&structure, &basis, &h0, &settings).unwrap();

        assert!(result.energy.is_finite());
    }

    #[test]
    fn test_scf_fails_on_missing_cgto_mapping() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();

        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        let mut broken_basis = basis.clone();
        let ish = broken_basis.ish_at[0];
        let ityp = broken_basis.sh2type[ish];
        let idx = ityp;
        broken_basis.cgtos[idx].clear();

        let err = scf_iterate(&structure, &broken_basis, &h0, &ScfSettings::default())
            .expect_err("missing shell/type mapping must fail explicitly");
        match err {
            Error::Basis(msg) => assert!(msg.contains("missing CGTO mapping")),
            other => panic!("expected Basis error, got {:?}", other),
        }
    }

    #[test]
    fn test_scf_accepts_odd_electron_with_fortran_default_uhf() {
        let structure =
            Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        let result = scf_iterate(&structure, &basis, &h0, &ScfSettings::default())
            .expect("odd-electron default should map to UHF parity-compatible setup");
        assert_eq!(result.wavefunction.nspin, 2);
        assert_eq!(result.wavefunction.nel.len(), 2);
        assert!((result.wavefunction.nel[0] - 1.0).abs() < 1e-12);
        assert!((result.wavefunction.nel[1] - 0.0).abs() < 1e-12);
    }

    #[test]
    fn test_validate_spin_occupation_model_spin_polarized_even_electron_forces_two_spin_channels() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
        )
        .unwrap();

        let spin = validate_spin_occupation_model(&structure, structure.nelectrons(), true)
            .expect("spin-polarized even-electron model setup should succeed");

        assert_eq!(spin.nspin, 2);
        assert_eq!(spin.nuhf, 0);
        assert_eq!(spin.nalpha, 1);
        assert_eq!(spin.nbeta, 1);
    }

    #[test]
    fn test_scf_apply_spin_occupation_rhf_writes_raw_channels() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
        let spin = SpinOccupation {
            nspin: 1,
            nuhf: 0,
            nalpha: 1,
            nbeta: 1,
        };

        apply_spin_occupation_to_wavefunction(&mut wfn, spin, structure.nelectrons());

        assert_eq!(wfn.nspin, 1);
        assert_eq!(wfn.nel, vec![1.0, 1.0]);
        assert_eq!(wfn.focc.len(), 2);
        assert!((wfn.focc[0].sum() - 1.0).abs() < 1.0e-12);
        assert!((wfn.focc[1].sum() - 1.0).abs() < 1.0e-12);
        assert_eq!(wfn.focc[0][0], 1.0);
        assert_eq!(wfn.focc[1][0], 1.0);
        assert_eq!(wfn.focc[0], wfn.focc[1]);
    }

    #[test]
    fn test_scf_accepts_uhf_request_with_valid_parity() {
        let mut structure =
            Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        structure.num_unpaired = 1;
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        let result = scf_iterate(&structure, &basis, &h0, &ScfSettings::default())
            .expect("parity-valid UHF request should proceed");
        assert_eq!(result.wavefunction.nspin, 2);
        assert_eq!(result.wavefunction.nel.len(), 2);
    }

    #[test]
    fn test_scf_rejects_invalid_spin_parity_request() {
        let mut structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
        )
        .unwrap();
        structure.num_unpaired = 1;
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        let err = scf_iterate(&structure, &basis, &h0, &ScfSettings::default())
            .expect_err("parity-incompatible spin request must error");
        match err {
            Error::InvalidInput(msg) => {
                assert!(msg.contains("invalid spin request"));
                assert!(msg.contains("parity"));
            }
            other => panic!("expected InvalidInput error, got {:?}", other),
        }
    }

    #[test]
    fn test_scf_default_initial_guess_is_fortran_sad() {
        assert!(matches!(
            ScfSettings::default().initial_guess,
            InitialGuess::Sad
        ));
    }

    #[test]
    fn test_sad_initial_guess_keeps_neutral_step0_state_zero() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.758602, 0.0, 0.504284),
                Point3::new(-0.758602, 0.0, 0.504284),
            ],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        let target_electrons = reference_electron_count(&h0, &basis, &structure);
        let spin = validate_spin_occupation_model(&structure, target_electrons, false).unwrap();
        let wfn = initial_guess_sad(&h0, &basis, &structure, spin, target_electrons).unwrap();

        assert!(wfn.density[0].iter().all(|x| x.abs() < 1e-12));
        assert!(wfn.qat[0].iter().all(|x| x.abs() < 1e-12));
        assert!(wfn.qsh[0].iter().all(|x| x.abs() < 1e-12));
        assert!(wfn.dpat[0].iter().all(|x| x.abs() < 1e-12));
        assert!(wfn.qpat[0].iter().all(|x| x.abs() < 1e-12));

        let info = PotentialInfo::shell_resolved()
            .with_dipole(Resolution::AtomResolved)
            .with_quadrupole(Resolution::AtomResolved);
        let mixed = pack_mixed_state(&wfn, &basis, structure.natoms, info);
        assert!(mixed.iter().all(|x| x.abs() < 1e-12));
    }

    #[test]
    fn test_sad_initial_guess_conserves_total_charge_and_shell_partition() {
        let mut structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        structure.total_charge = 1.0;
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        let target_electrons = reference_electron_count(&h0, &basis, &structure);
        let spin = validate_spin_occupation_model(&structure, target_electrons, false).unwrap();
        let wfn = initial_guess_sad(&h0, &basis, &structure, spin, target_electrons).unwrap();

        let total_q: f64 = wfn.qat[0].iter().sum();
        assert!((total_q - structure.total_charge).abs() < 1e-12);
        assert!((wfn.qat[0][0] - 0.5).abs() < 1e-12);
        assert!((wfn.qat[0][1] - 0.5).abs() < 1e-12);
        assert_eq!(wfn.qsh[0].len(), basis.nsh());
        assert!((wfn.qsh[0][basis.ish_at[0]] - 0.5).abs() < 1e-12);
        assert!((wfn.qsh[0][basis.ish_at[1]] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn test_compute_charges_matches_tblite_uhf_charge_magnetization() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        assert_eq!(
            basis.nsh(),
            2,
            "expected one shell per H atom for this test"
        );

        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
        wfn.initialize_occupation(2, 2);
        wfn.n0sh = vec![1.0; basis.nsh()];
        wfn.n0at = vec![1.0; structure.natoms];

        let overlap = Array2::eye(basis.nao());
        let ao0 = basis.iao_sh[basis.ish_at[0]];
        let ao1 = basis.iao_sh[basis.ish_at[1]];
        wfn.density[0][[ao0, ao0]] = 0.7;
        wfn.density[0][[ao1, ao1]] = 0.2;
        wfn.density[1][[ao0, ao0]] = 0.1;
        wfn.density[1][[ao1, ao1]] = 0.4;

        wfn.compute_charges(&overlap);

        assert!((wfn.qsh[0][0] - 0.2).abs() < 1.0e-12);
        assert!((wfn.qsh[0][1] - 0.4).abs() < 1.0e-12);
        assert!((wfn.qsh[1][0] + 0.6).abs() < 1.0e-12);
        assert!((wfn.qsh[1][1] - 0.2).abs() < 1.0e-12);

        assert!((wfn.qat[0][0] - 0.2).abs() < 1.0e-12);
        assert!((wfn.qat[0][1] - 0.4).abs() < 1.0e-12);
        assert!((wfn.qat[1][0] + 0.6).abs() < 1.0e-12);
        assert!((wfn.qat[1][1] - 0.2).abs() < 1.0e-12);
    }

    #[test]
    fn test_refresh_mulliken_channels_preserves_rhf_uhf_total_channel_parity() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let overlap = Array2::from_shape_vec((2, 2), vec![1.0, 10.0, 20.0, 2.0]).unwrap();
        let dipole_integrals = [
            Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![5.0, 6.0, 7.0, 8.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![9.0, 10.0, 11.0, 12.0]).unwrap(),
        ];
        let quadrupole_integrals = [
            Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![5.0, 6.0, 7.0, 8.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![9.0, 10.0, 11.0, 12.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![13.0, 14.0, 15.0, 16.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![17.0, 18.0, 19.0, 20.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![21.0, 22.0, 23.0, 24.0]).unwrap(),
        ];

        let mut rhf = Wavefunction::new(&basis, &structure).unwrap();
        rhf.initialize_occupation(2, 1);
        rhf.n0sh = vec![1.0, 2.0];
        rhf.n0at = vec![1.0, 1.0];
        rhf.density[0] = Array2::from_shape_vec((2, 2), vec![1.5, 1.0, 4.5, 6.0]).unwrap();

        let mut uhf = Wavefunction::new(&basis, &structure).unwrap();
        uhf.initialize_occupation(2, 2);
        uhf.n0sh = vec![1.0, 2.0];
        uhf.n0at = vec![1.0, 1.0];
        uhf.density[0] = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        uhf.density[1] = Array2::from_shape_vec((2, 2), vec![0.5, -1.0, 1.5, 2.0]).unwrap();

        rhf.refresh_mulliken_channels(&overlap, &dipole_integrals, &quadrupole_integrals);
        uhf.refresh_mulliken_channels(&overlap, &dipole_integrals, &quadrupole_integrals);

        assert_eq!(rhf.qsh[0], uhf.qsh[0]);
        assert_eq!(rhf.qat[0], uhf.qat[0]);
        assert_eq!(rhf.dpat[0], uhf.dpat[0]);
        assert_eq!(rhf.qpat[0], uhf.qpat[0]);
        assert!(uhf.qat[1].iter().any(|value| value.abs() > 0.0));
    }

    #[test]
    fn test_refresh_mulliken_channels_keeps_charge_refresh_when_multipoles_are_invalid() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let overlap = Array2::from_shape_vec((2, 2), vec![1.0, 10.0, 20.0, 2.0]).unwrap();
        let invalid_dipole_integrals = [
            Array2::zeros((1, 1)),
            Array2::zeros((1, 1)),
            Array2::zeros((1, 1)),
        ];
        let invalid_quadrupole_integrals = [
            Array2::zeros((1, 1)),
            Array2::zeros((1, 1)),
            Array2::zeros((1, 1)),
            Array2::zeros((1, 1)),
            Array2::zeros((1, 1)),
            Array2::zeros((1, 1)),
        ];

        let mut expected = Wavefunction::new(&basis, &structure).unwrap();
        expected.initialize_occupation(2, 2);
        expected.n0sh = vec![1.0, 2.0];
        expected.n0at = vec![1.0, 1.0];
        expected.density[0] = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        expected.density[1] = Array2::from_shape_vec((2, 2), vec![0.5, -1.0, 1.5, 2.0]).unwrap();

        let mut fused = expected.clone();

        expected.compute_charges(&overlap);
        fused.dpat[0].fill(9.0);
        fused.dpat[1].fill(-9.0);
        fused.qpat[0].fill(7.0);
        fused.qpat[1].fill(-7.0);

        fused.refresh_mulliken_channels(
            &overlap,
            &invalid_dipole_integrals,
            &invalid_quadrupole_integrals,
        );

        assert_eq!(fused.qsh, expected.qsh);
        assert_eq!(fused.qat, expected.qat);
        assert!(fused
            .dpat
            .iter()
            .all(|tensor| tensor.iter().all(|value| value.abs() < 1.0e-12)));
        assert!(fused
            .qpat
            .iter()
            .all(|tensor| tensor.iter().all(|value| value.abs() < 1.0e-12)));
    }

    #[test]
    fn test_refresh_mulliken_channels_keeps_quadrupoles_when_dipoles_are_invalid() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let overlap = Array2::from_shape_vec((2, 2), vec![1.0, 10.0, 20.0, 2.0]).unwrap();
        let invalid_dipole_integrals = [
            Array2::zeros((1, 1)),
            Array2::zeros((1, 1)),
            Array2::zeros((1, 1)),
        ];
        let quadrupole_integrals = [
            Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![5.0, 6.0, 7.0, 8.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![9.0, 10.0, 11.0, 12.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![13.0, 14.0, 15.0, 16.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![17.0, 18.0, 19.0, 20.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![21.0, 22.0, 23.0, 24.0]).unwrap(),
        ];

        let mut expected = Wavefunction::new(&basis, &structure).unwrap();
        expected.initialize_occupation(2, 2);
        expected.n0sh = vec![1.0, 2.0];
        expected.n0at = vec![1.0, 1.0];
        expected.density[0] = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        expected.density[1] = Array2::from_shape_vec((2, 2), vec![0.5, -1.0, 1.5, 2.0]).unwrap();

        let mut fused = expected.clone();

        fused.refresh_mulliken_channels(&overlap, &invalid_dipole_integrals, &quadrupole_integrals);

        assert_eq!(fused.qsh[0], Array1::from_vec(vec![-20.5, -55.0]));
        assert_eq!(fused.qsh[1], Array1::from_vec(vec![-60.5, -19.0]));
        assert_eq!(fused.qat[0], Array1::from_vec(vec![-20.5, -55.0]));
        assert_eq!(fused.qat[1], Array1::from_vec(vec![-60.5, -19.0]));
        assert_eq!(
            fused.qpat[0],
            Array2::from_shape_vec(
                (6, 2),
                vec![
                    -15.0, -26.0, -39.0, -54.0, -87.0, -110.0, -63.0, -82.0, -111.0, -138.0,
                    -135.0, -166.0,
                ],
            )
            .unwrap()
        );
        assert_eq!(
            fused.qpat[1],
            Array2::from_shape_vec(
                (6, 2),
                vec![
                    -5.0, -14.0, -13.0, -34.0, -29.0, -74.0, -21.0, -54.0, -37.0, -94.0, -45.0,
                    -114.0,
                ],
            )
            .unwrap()
        );
        assert!(fused
            .dpat
            .iter()
            .all(|tensor| tensor.iter().all(|value| value.abs() < 1.0e-12)));
    }

    #[test]
    fn test_sparse_refresh_mulliken_channels_matches_dense_refresh() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let overlap = Array2::from_shape_vec((2, 2), vec![1.0, 10.0, 20.0, 2.0]).unwrap();
        let dipole_integrals = [
            Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![5.0, 6.0, 7.0, 8.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![9.0, 10.0, 11.0, 12.0]).unwrap(),
        ];
        let quadrupole_integrals = [
            Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![5.0, 6.0, 7.0, 8.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![9.0, 10.0, 11.0, 12.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![13.0, 14.0, 15.0, 16.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![17.0, 18.0, 19.0, 20.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![21.0, 22.0, 23.0, 24.0]).unwrap(),
        ];
        let integrals = HamiltonianIntegrals::from_dense(
            &basis,
            overlap.clone(),
            dipole_integrals.clone(),
            quadrupole_integrals.clone(),
        );

        let mut dense = Wavefunction::new(&basis, &structure).unwrap();
        dense.initialize_occupation(2, 2);
        dense.n0sh = vec![1.0, 2.0];
        dense.n0at = vec![1.0, 1.0];
        dense.density[0] = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        dense.density[1] = Array2::from_shape_vec((2, 2), vec![0.5, -1.0, 1.5, 2.0]).unwrap();

        let mut sparse = dense.clone();

        dense.refresh_mulliken_channels(&overlap, &dipole_integrals, &quadrupole_integrals);
        sparse.refresh_mulliken_channels_from_integrals(&integrals);

        assert_eq!(dense.qsh, sparse.qsh);
        assert_eq!(dense.qat, sparse.qat);
        assert_eq!(dense.dpat, sparse.dpat);
        assert_eq!(dense.qpat, sparse.qpat);
    }

    #[test]
    fn test_sparse_refresh_mulliken_channels_keeps_atom_only_fallback_without_shell_mapping() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let overlap = Array2::from_shape_vec((2, 2), vec![1.0, 0.1, 0.1, 1.0]).unwrap();
        let dipole_integrals = [
            Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![0.5, 1.5, 2.5, 3.5]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![0.25, 1.25, 2.25, 3.25]).unwrap(),
        ];
        let quadrupole_integrals = [
            Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![5.0, 6.0, 7.0, 8.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![9.0, 10.0, 11.0, 12.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![13.0, 14.0, 15.0, 16.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![17.0, 18.0, 19.0, 20.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![21.0, 22.0, 23.0, 24.0]).unwrap(),
        ];
        let integrals = HamiltonianIntegrals::from_dense(
            &basis,
            overlap.clone(),
            dipole_integrals.clone(),
            quadrupole_integrals.clone(),
        );

        let mut dense = Wavefunction::new(&basis, &structure).unwrap();
        dense.initialize_occupation(2, 2);
        dense.n0sh = vec![1.0, 2.0];
        dense.n0at = vec![1.0, 1.0];
        dense.density[0] = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        dense.density[1] = Array2::from_shape_vec((2, 2), vec![0.5, -1.0, 1.5, 2.0]).unwrap();

        let mut sparse = dense.clone();
        dense.ao_to_shell.truncate(1);
        sparse.ao_to_shell.truncate(1);

        dense.refresh_mulliken_channels(&overlap, &dipole_integrals, &quadrupole_integrals);
        sparse.refresh_mulliken_channels_from_integrals(&integrals);

        assert_eq!(dense.dpat, sparse.dpat);
        assert_eq!(dense.qpat, sparse.qpat);
    }

    #[test]
    fn test_sparse_fock_matches_dense_with_asymmetric_reverse_only_multipoles() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let overlap = Array2::from_shape_vec((2, 2), vec![1.0, 0.25, 0.25, 1.0]).unwrap();
        let dipole_integrals = [
            Array2::from_shape_vec((2, 2), vec![0.0, 1.5, 0.0, 0.0]).unwrap(),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
        ];
        let quadrupole_integrals = [
            Array2::from_shape_vec((2, 2), vec![0.0, -2.0, 0.0, 0.0]).unwrap(),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
        ];
        let integrals = HamiltonianIntegrals::from_dense(
            &basis,
            overlap.clone(),
            dipole_integrals.clone(),
            quadrupole_integrals.clone(),
        );

        let mut potential = Potential::new(&structure, &basis, 1, false);
        potential.vao[[0, 0]] = 0.4;
        potential.vao[[1, 0]] = -0.3;
        potential.vdp[[0, 0, 0]] = 0.7;
        potential.vdp[[0, 1, 0]] = -0.2;
        potential.vqp[[0, 0, 0]] = -0.5;
        potential.vqp[[0, 1, 0]] = 0.25;

        let mut dense_fock = Array2::zeros((2, 2));
        let mut sparse_fock = Array2::zeros((2, 2));
        apply_prepared_density_dependent_potential(
            &mut dense_fock,
            &overlap,
            &potential,
            &basis,
            0,
            1.0,
            Some(&dipole_integrals),
            Some(&quadrupole_integrals),
        );
        apply_prepared_density_dependent_potential_from_integrals(
            &mut sparse_fock,
            &overlap,
            &potential,
            &basis,
            0,
            1.0,
            &integrals,
        );

        for (lhs, rhs) in dense_fock.iter().zip(sparse_fock.iter()) {
            assert!((lhs - rhs).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_sparse_fock_matches_dense_with_asymmetric_forward_only_multipoles() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let overlap = Array2::from_shape_vec((2, 2), vec![1.0, 0.25, 0.25, 1.0]).unwrap();
        let dipole_integrals = [
            Array2::from_shape_vec((2, 2), vec![0.0, 0.0, 1.5, 0.0]).unwrap(),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
        ];
        let quadrupole_integrals = [
            Array2::from_shape_vec((2, 2), vec![0.0, 0.0, -2.0, 0.0]).unwrap(),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
            Array2::zeros((2, 2)),
        ];
        let integrals = HamiltonianIntegrals::from_dense(
            &basis,
            overlap.clone(),
            dipole_integrals.clone(),
            quadrupole_integrals.clone(),
        );

        let mut potential = Potential::new(&structure, &basis, 1, false);
        potential.vao[[0, 0]] = 0.4;
        potential.vao[[1, 0]] = -0.3;
        potential.vdp[[0, 0, 0]] = 0.7;
        potential.vdp[[0, 1, 0]] = -0.2;
        potential.vqp[[0, 0, 0]] = -0.5;
        potential.vqp[[0, 1, 0]] = 0.25;

        let mut dense_fock = Array2::zeros((2, 2));
        let mut sparse_fock = Array2::zeros((2, 2));
        apply_prepared_density_dependent_potential(
            &mut dense_fock,
            &overlap,
            &potential,
            &basis,
            0,
            1.0,
            Some(&dipole_integrals),
            Some(&quadrupole_integrals),
        );
        apply_prepared_density_dependent_potential_from_integrals(
            &mut sparse_fock,
            &overlap,
            &potential,
            &basis,
            0,
            1.0,
            &integrals,
        );

        for (lhs, rhs) in dense_fock.iter().zip(sparse_fock.iter()) {
            assert!((lhs - rhs).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_tio2_first_step_prepared_fock_matches_legacy_builder() {
        use mctc::io::{read_structure, CoordinateUnit};
        use std::path::PathBuf;

        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/parity_systems/TiO2_rutile.poscar");
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let geometry = build_scf_geometry_cache(&h0, &basis, &structure, None, None).unwrap();
        let target_electrons = reference_electron_count(&h0, &basis, &structure);
        let spin = validate_spin_occupation_model(&structure, target_electrons, false).unwrap();
        let wfn = initial_guess_sad(&h0, &basis, &structure, spin, target_electrons).unwrap();

        let legacy = build_fock_matrix(
            &h0,
            &geometry.h0_matrix,
            &wfn,
            &geometry.integrals.overlap,
            &structure,
            &basis,
            &geometry.integrals,
        )
        .unwrap();

        let prepared_runtime = prepare_gfn2_scf_runtime(&structure, &basis, &h0, None).unwrap();
        let mut scratch = ScfScratch::new(&structure, &basis, basis.nao(), wfn.nspin);
        update_scc_potential_for_fock(
            &h0,
            &wfn,
            &structure,
            &basis,
            None,
            None,
            None,
            None,
            Some(prepared_runtime.as_runtime(None)),
            None,
            None,
            None,
            &mut scratch,
        )
        .unwrap();
        let mut prepared = geometry.h0_matrix.clone();
        apply_prepared_density_dependent_potential_from_scratch_integrals(
            &mut prepared,
            &geometry.integrals.overlap,
            &scratch.scc_potential,
            &basis,
            0,
            1.0,
            &geometry.integrals,
        );

        for (lhs, rhs) in prepared.iter().zip(legacy.iter()) {
            assert!((lhs - rhs).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_tio2_fock_builder_into_matches_allocating_builder() {
        use mctc::io::{read_structure, CoordinateUnit};
        use std::path::PathBuf;

        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/parity_systems/TiO2_rutile.poscar");
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let geometry = build_scf_geometry_cache(&h0, &basis, &structure, None, None).unwrap();
        let target_electrons = reference_electron_count(&h0, &basis, &structure);
        let spin = validate_spin_occupation_model(&structure, target_electrons, false).unwrap();
        let wfn = initial_guess_sad(&h0, &basis, &structure, spin, target_electrons).unwrap();

        let expected = build_fock_matrix(
            &h0,
            &geometry.h0_matrix,
            &wfn,
            &geometry.integrals.overlap,
            &structure,
            &basis,
            &geometry.integrals,
        )
        .unwrap();

        let mut actual = Array2::zeros(geometry.h0_matrix.dim());
        build_fock_matrix_into(
            &mut actual,
            &h0,
            &geometry.h0_matrix,
            &wfn,
            &geometry.integrals.overlap,
            &structure,
            &basis,
            &geometry.integrals,
        )
        .unwrap();

        for (lhs, rhs) in actual.iter().zip(expected.iter()) {
            assert!((lhs - rhs).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_bf3_first_step_prepared_solver_matches_direct_solver() {
        use crate::lapack::{
            solve_generalized_eigenvalue_sygvd, solve_generalized_eigenvalue_sygvr,
        };
        use crate::scf::solver::GeneralizedEigenSolver;

        let structure = Structure::new(
            vec![
                Element::Boron,
                Element::Fluorine,
                Element::Fluorine,
                Element::Fluorine,
            ],
            vec![
                Point3::new(0.0, 0.0, -0.70219600),
                Point3::new(0.0, 1.17878372, 0.23406533),
                Point3::new(1.02096915, -0.58939186, 0.23406533),
                Point3::new(-1.02096915, -0.58939186, 0.23406533),
            ],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let geometry = build_scf_geometry_cache(&h0, &basis, &structure, None, None).unwrap();
        let target_electrons = reference_electron_count(&h0, &basis, &structure);
        let spin = validate_spin_occupation_model(&structure, target_electrons, false).unwrap();
        let wfn = initial_guess_sad(&h0, &basis, &structure, spin, target_electrons).unwrap();

        let overlap = &geometry.integrals.overlap;
        let fock = build_fock_matrix(
            &h0,
            &geometry.h0_matrix,
            &wfn,
            overlap,
            &structure,
            &basis,
            &geometry.integrals,
        )
        .unwrap();

        let (vals_direct_gvr, vecs_direct_gvr) =
            solve_generalized_eigenvalue_sygvr(&fock, overlap).unwrap();
        let (vals_direct_gvd, vecs_direct_gvd) =
            solve_generalized_eigenvalue_sygvd(&fock, overlap).unwrap();

        let mut prepared_solver = GeneralizedEigenSolver::new(overlap.nrows()).unwrap();
        prepared_solver.prepare_overlap(overlap).unwrap();
        let mut fock_prepared = fock.clone();
        let mut vals_prepared = Array1::zeros(fock.nrows());
        prepared_solver
            .solve_values_into_prepared_in_place(&mut fock_prepared, overlap, &mut vals_prepared)
            .unwrap();

        let eval_diff_gvr = vals_direct_gvr
            .iter()
            .zip(vals_prepared.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let eval_diff_gvd = vals_direct_gvd
            .iter()
            .zip(vals_prepared.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let ortho_err_prepared = crate::scf::solver::check_orthonormality(&fock_prepared, overlap);

        eprintln!(
            "BF3 prepared solver check: max|gvr-prepared|={:.16e} max|gvd-prepared|={:.16e} ortho={:.16e} eval1_prepared={:.16e} eval1_gvr={:.16e} eval1_gvd={:.16e}",
            eval_diff_gvr,
            eval_diff_gvd,
            ortho_err_prepared,
            vals_prepared[0],
            vals_direct_gvr[0],
            vals_direct_gvd[0]
        );

        let vec_diff_gvr = (&vecs_direct_gvr.mapv(f64::abs) - &fock_prepared.mapv(f64::abs))
            .iter()
            .map(|x| x.abs())
            .fold(0.0_f64, f64::max);
        let vec_diff_gvd = (&vecs_direct_gvd.mapv(f64::abs) - &fock_prepared.mapv(f64::abs))
            .iter()
            .map(|x| x.abs())
            .fold(0.0_f64, f64::max);

        eprintln!(
            "BF3 prepared solver vectors: max|gvr-prepared|={:.16e} max|gvd-prepared|={:.16e}",
            vec_diff_gvr, vec_diff_gvd
        );

        assert!(
            eval_diff_gvr < 1.0e-8,
            "prepared sygvr eigenvalues drift from direct sygvr: {eval_diff_gvr:e}"
        );
        assert!(
            vec_diff_gvr < 1.0e-6,
            "prepared sygvr eigenvectors drift from direct sygvr: {vec_diff_gvr:e}"
        );
        assert!(
            eval_diff_gvd < 1.0e-8,
            "prepared sygvr eigenvalues drift from sygvd: {eval_diff_gvd:e}"
        );
        assert!(
            vec_diff_gvd < 1.0e-6,
            "prepared sygvr eigenvectors drift from sygvd: {vec_diff_gvd:e}"
        );
    }

    #[test]
    fn test_tio2_first_step_prepared_solver_matches_direct_solver() {
        use crate::lapack::{
            solve_generalized_eigenvalue_sygvd, solve_generalized_eigenvalue_sygvr,
        };
        use crate::scf::solver::GeneralizedEigenSolver;
        use mctc::io::{read_structure, CoordinateUnit};
        use std::path::PathBuf;

        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/parity_systems/TiO2_rutile.poscar");
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let geometry = build_scf_geometry_cache(&h0, &basis, &structure, None, None).unwrap();
        let target_electrons = reference_electron_count(&h0, &basis, &structure);
        let spin = validate_spin_occupation_model(&structure, target_electrons, false).unwrap();
        let wfn = initial_guess_sad(&h0, &basis, &structure, spin, target_electrons).unwrap();

        let overlap = &geometry.integrals.overlap;
        let fock = build_fock_matrix(
            &h0,
            &geometry.h0_matrix,
            &wfn,
            overlap,
            &structure,
            &basis,
            &geometry.integrals,
        )
        .unwrap();

        let (vals_direct_gvr, vecs_direct_gvr) =
            solve_generalized_eigenvalue_sygvr(&fock, overlap).unwrap();
        let (vals_direct_gvd, vecs_direct_gvd) =
            solve_generalized_eigenvalue_sygvd(&fock, overlap).unwrap();

        let mut prepared_solver = GeneralizedEigenSolver::new(overlap.nrows()).unwrap();
        prepared_solver.prepare_overlap(overlap).unwrap();
        let mut fock_prepared = fock.clone();
        let mut vals_prepared = Array1::zeros(fock.nrows());
        prepared_solver
            .solve_values_into_prepared_in_place(&mut fock_prepared, overlap, &mut vals_prepared)
            .unwrap();

        let eval_diff_gvr = vals_direct_gvr
            .iter()
            .zip(vals_prepared.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let eval_diff_gvd = vals_direct_gvd
            .iter()
            .zip(vals_prepared.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let ortho_err_prepared = crate::scf::solver::check_orthonormality(&fock_prepared, overlap);

        eprintln!(
            "TiO2 prepared solver check: max|gvr-prepared|={:.16e} max|gvd-prepared|={:.16e} ortho={:.16e} eval1_prepared={:.16e} eval1_gvr={:.16e} eval1_gvd={:.16e}",
            eval_diff_gvr,
            eval_diff_gvd,
            ortho_err_prepared,
            vals_prepared[0],
            vals_direct_gvr[0],
            vals_direct_gvd[0]
        );

        let vec_diff_gvr = (&vecs_direct_gvr.mapv(f64::abs) - &fock_prepared.mapv(f64::abs))
            .iter()
            .map(|x| x.abs())
            .fold(0.0_f64, f64::max);
        let vec_diff_gvd = (&vecs_direct_gvd.mapv(f64::abs) - &fock_prepared.mapv(f64::abs))
            .iter()
            .map(|x| x.abs())
            .fold(0.0_f64, f64::max);

        eprintln!(
            "TiO2 prepared solver vectors: max|gvr-prepared|={:.16e} max|gvd-prepared|={:.16e}",
            vec_diff_gvr, vec_diff_gvd
        );

        assert!(
            eval_diff_gvr < 1.0e-8,
            "prepared solver eigenvalues drift from direct sygvr: {eval_diff_gvr:e}"
        );
        assert!(
            vec_diff_gvr < 1.0e-6,
            "prepared solver eigenvectors drift from direct sygvr: {vec_diff_gvr:e}"
        );
        assert!(
            eval_diff_gvd < 1.0e-8,
            "prepared solver eigenvalues drift from sygvd: {eval_diff_gvd:e}"
        );
        assert!(
            vec_diff_gvd < 1.0e-6,
            "prepared solver eigenvectors drift from sygvd: {vec_diff_gvd:e}"
        );
    }

    #[test]
    fn test_tio2_first_step_sygvr_residual_breakdown() {
        let (fock, overlap) = build_tio2_first_step_fock();
        let (evals, vecs) = with_env_var("CTB_DEBUG_PROJECTOR", "1", || {
            solve_generalized_eigenvalue_sygvr(&fock, &overlap).unwrap()
        });
        let (reduced_matrix, reduced_evals, reduced_vectors) =
            take_last_sygvr_reduced_solution().expect("reduced debug solution");

        let generalized_residual =
            fock.dot(&vecs) - overlap.dot(&vecs.dot(&diagonal_matrix(&evals)));
        let reduced_residual = reduced_matrix.dot(&reduced_vectors)
            - reduced_vectors.dot(&diagonal_matrix(&reduced_evals));

        let overlap_dm = array2_to_dmatrix(&overlap);
        let overlap_cholesky = overlap_dm
            .cholesky()
            .expect("TiO2 overlap should be SPD")
            .unpack();
        let upper = overlap_cholesky.transpose();
        let upper_inv = upper
            .clone()
            .try_inverse()
            .expect("TiO2 overlap Cholesky should be invertible");
        let reference_reduced =
            upper_inv.transpose() * array2_to_dmatrix(&fock) * upper_inv.clone();
        let reference_reduced = dmatrix_to_array2(&reference_reduced);

        let reduced_matrix_diff = max_abs_diff(&reduced_matrix, &reference_reduced);
        let reduced_rel =
            frobenius_norm(&reduced_residual) / frobenius_norm(&reduced_matrix).max(1.0);
        let generalized_rel =
            frobenius_norm(&generalized_residual) / frobenius_norm(&fock).max(1.0);

        assert!(
            reduced_rel < 1.0e-10,
            "TiO2 reduced residual too large: {reduced_rel:.3e}"
        );
        assert!(
            generalized_rel < 1.0e-10,
            "TiO2 generalized residual too large: {generalized_rel:.3e}"
        );
        assert!(
            reduced_matrix_diff < 1.0e-10,
            "TiO2 reduced matrix drift too large: {reduced_matrix_diff:.3e}"
        );
    }

    #[test]
    fn test_multipole_input_scratch_uses_fortran_quadrupole_order() {
        let structure =
            Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
        wfn.qat[0][0] = 1.25;
        wfn.dpat[0][[0, 0]] = 2.0;
        wfn.dpat[0][[1, 0]] = 3.0;
        wfn.dpat[0][[2, 0]] = 4.0;
        wfn.qpat[0][[0, 0]] = 10.0;
        wfn.qpat[0][[1, 0]] = 11.0;
        wfn.qpat[0][[2, 0]] = 12.0;
        wfn.qpat[0][[3, 0]] = 13.0;
        wfn.qpat[0][[4, 0]] = 14.0;
        wfn.qpat[0][[5, 0]] = 15.0;

        let mut scratch = MultipoleInputScratch::default();
        let inputs = scratch
            .prepare(&wfn, structure.natoms, 0)
            .expect("valid multipole");

        assert_eq!(inputs.charges.as_ref(), &[1.25]);
        assert_eq!(inputs.dipoles[[0, 0]], 2.0);
        assert_eq!(inputs.dipoles[[1, 0]], 3.0);
        assert_eq!(inputs.dipoles[[2, 0]], 4.0);
        assert_eq!(inputs.quadrupoles_fortran[[0, 0]], 10.0);
        assert_eq!(inputs.quadrupoles_fortran[[1, 0]], 11.0);
        assert_eq!(inputs.quadrupoles_fortran[[2, 0]], 12.0);
        assert_eq!(inputs.quadrupoles_fortran[[3, 0]], 13.0);
        assert_eq!(inputs.quadrupoles_fortran[[4, 0]], 14.0);
        assert_eq!(inputs.quadrupoles_fortran[[5, 0]], 15.0);
    }

    #[test]
    fn test_prepared_solver_matches_direct_sygvd_on_tio2_rutile_fixture() {
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/parity_systems/TiO2_rutile.poscar");
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();

        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let geometry = build_scf_geometry_cache(&h0, &basis, &structure, None, None).unwrap();
        let target_electrons = reference_electron_count(&h0, &basis, &structure);
        let spin = validate_spin_occupation_model(&structure, target_electrons, false).unwrap();
        let wfn = initial_guess_sad(&h0, &basis, &structure, spin, target_electrons).unwrap();

        let overlap = &geometry.integrals.overlap;
        let fock = build_fock_matrix(
            &h0,
            &geometry.h0_matrix,
            &wfn,
            overlap,
            &structure,
            &basis,
            &geometry.integrals,
        )
        .unwrap();

        let (vals_direct, vecs_direct) =
            solve_generalized_eigenvalue_sygvd(&fock, overlap).unwrap();

        let mut prepared_solver = GeneralizedEigenSolver::new(overlap.nrows()).unwrap();
        prepared_solver.prepare_overlap(overlap).unwrap();
        let mut fock_prepared = fock.clone();
        let mut vals_prepared = Array1::zeros(fock.nrows());
        prepared_solver
            .solve_values_into_prepared_in_place(&mut fock_prepared, overlap, &mut vals_prepared)
            .unwrap();

        let eval_diff = vals_direct
            .iter()
            .zip(vals_prepared.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let vec_diff = (&vecs_direct.mapv(f64::abs) - &fock_prepared.mapv(f64::abs))
            .iter()
            .map(|x| x.abs())
            .fold(0.0_f64, f64::max);

        assert!(
            eval_diff < 1.0e-8,
            "prepared sygvd eigenvalues drift on TiO2 fixture: {eval_diff:e}"
        );
        assert!(
            vec_diff < 1.0e-6,
            "prepared sygvd eigenvectors drift on TiO2 fixture: {vec_diff:e}"
        );
    }

    #[test]
    fn test_scf_loop_reuses_prepared_solver_in_hot_path() {
        let source = std::fs::read_to_string(
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/scf/iterator.rs"),
        )
        .expect("iterator source");
        let setup_start = source
            .find("// Compute and cache one-electron multipole integrals for this SCF cycle.")
            .expect("SCF setup start");
        let solve_start = source
            .find("// Solve eigenvalue problem")
            .expect("SCF solve start");
        let solve_end = source
            .find("// Update occupation numbers (if using Fermi-Dirac)")
            .expect("SCF solve end");
        let scf_setup = &source[setup_start..solve_start];
        let scf_solve = &source[solve_start..solve_end];

        assert!(
            scf_setup
                .contains("let mut eigensolver = GeneralizedEigenSolver::new(overlap.nrows())?;"),
            "SCF loop should prepare a reusable eigensolver before iteration"
        );
        assert!(
            scf_setup.contains("eigensolver.prepare_overlap(overlap)?;"),
            "SCF loop should prepare overlap once before the hot solve loop"
        );
        assert!(
            !scf_solve.contains("solve_generalized_eigenvalue(fock, overlap)?"),
            "SCF hot path should not rebuild the generalized eigensolver every solve"
        );
        assert!(
            scf_solve.contains("eigensolver.solve_values_into_prepared_in_place("),
            "SCF hot path should reuse the prepared eigensolver workspace"
        );
    }

    #[test]
    fn test_scf_collect_info_false_skips_dipole_history() {
        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.758602, 0.0, 0.504284),
            Point3::new(-0.758602, 0.0, 0.504284),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let mut settings = ScfSettings::default();
        settings.collect_info = false;

        let result = scf_iterate(&structure, &basis, &h0, &settings).unwrap();

        assert!(result.info.dipole_history.is_empty());
        assert!(result.info.dipole_magnitude_history.is_empty());
        assert!(result.info.final_dipole.is_none());
        assert!(result.info.energy_history.is_empty());
    }

    #[test]
    fn test_pack_unpack_mixed_state_roundtrips_all_spin_channels() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let nat = structure.natoms;

        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
        wfn.initialize_occupation(2, 2);
        wfn.qsh[0] = Array1::from_vec(vec![0.2, 0.4]);
        wfn.qsh[1] = Array1::from_vec(vec![-0.6, 0.2]);
        wfn.dpat[0][[0, 0]] = 0.1;
        wfn.dpat[0][[2, 1]] = 0.3;
        wfn.dpat[1][[0, 0]] = -0.4;
        wfn.dpat[1][[1, 1]] = 0.2;
        wfn.qpat[0][[0, 0]] = 0.5;
        wfn.qpat[0][[5, 1]] = -0.1;
        wfn.qpat[1][[1, 0]] = -0.7;
        wfn.qpat[1][[4, 1]] = 0.6;
        recompute_atomic_charges_from_shell(&mut wfn, &basis);

        let info = PotentialInfo::shell_resolved()
            .with_dipole(Resolution::AtomResolved)
            .with_quadrupole(Resolution::AtomResolved);
        let mixed = pack_mixed_state(&wfn, &basis, nat, info);
        assert_eq!(mixed.len(), wfn.nspin * (basis.nsh() + 9 * nat));

        let mut restored = Wavefunction::new(&basis, &structure).unwrap();
        restored.initialize_occupation(2, 2);
        unpack_mixed_state(&mut restored, &basis, nat, info, &mixed);

        assert_eq!(restored.qsh[0], wfn.qsh[0]);
        assert_eq!(restored.qsh[1], wfn.qsh[1]);
        assert_eq!(restored.qat[0], wfn.qat[0]);
        assert_eq!(restored.qat[1], wfn.qat[1]);
        assert_eq!(restored.dpat[0], wfn.dpat[0]);
        assert_eq!(restored.dpat[1], wfn.dpat[1]);
        assert_eq!(restored.qpat[0], wfn.qpat[0]);
        assert_eq!(restored.qpat[1], wfn.qpat[1]);
    }

    #[test]
    fn test_pack_unpack_mixed_state_atom_charge_only_uses_qat() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
        wfn.initialize_occupation(2, 1);
        wfn.qat[0] = Array1::from_vec(vec![0.25, -0.25]);
        wfn.qsh[0] = Array1::from_vec(vec![9.0, 9.0]);

        let info = PotentialInfo::atom_resolved();
        let mixed = pack_mixed_state(&wfn, &basis, structure.natoms, info);
        assert_eq!(mixed.len(), structure.natoms);
        assert_eq!(mixed[0], 0.25);
        assert_eq!(mixed[1], -0.25);

        let mut restored = Wavefunction::new(&basis, &structure).unwrap();
        restored.initialize_occupation(2, 1);
        unpack_mixed_state(&mut restored, &basis, structure.natoms, info, &mixed);

        assert_eq!(restored.qat[0], wfn.qat[0]);
        assert!(restored.qsh[0].iter().all(|v| v.abs() < 1.0e-12));
    }

    #[test]
    fn test_mixer_dimension_matches_tblite_channel_layout() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let nat = structure.natoms;

        assert_eq!(
            mixer_dimension(&basis, nat, PotentialInfo::atom_resolved()),
            nat
        );
        assert_eq!(
            mixer_dimension(&basis, nat, PotentialInfo::shell_resolved()),
            basis.nsh()
        );
        assert_eq!(
            mixer_dimension(
                &basis,
                nat,
                PotentialInfo::shell_resolved()
                    .with_dipole(Resolution::AtomResolved)
                    .with_quadrupole(Resolution::AtomResolved),
            ),
            basis.nsh() + 9 * nat
        );
    }

    #[test]
    fn test_eeq_initial_guess_conserves_total_charge() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.758602, 0.0, 0.504284),
                Point3::new(-0.758602, 0.0, 0.504284),
            ],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let geometry = build_scf_geometry_cache(&h0, &basis, &structure, None, None).unwrap();

        let target_electrons = reference_electron_count(&h0, &basis, &structure);
        let spin = validate_spin_occupation_model(&structure, target_electrons, false).unwrap();
        let wfn =
            initial_guess_eeq(&h0, &basis, &structure, &geometry, spin, target_electrons).unwrap();
        let total_q: f64 = wfn.qat[0].iter().sum();
        assert!((total_q - structure.total_charge).abs() < 1e-8);
        assert_eq!(wfn.qsh[0].len(), basis.nsh());
        assert!(wfn.density[0].iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_scf_info_includes_dipole_history_and_final_dipole() {
        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.758602, 0.0, 0.504284),
            Point3::new(-0.758602, 0.0, 0.504284),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let settings = ScfSettings::default();

        let result = scf_iterate(&structure, &basis, &h0, &settings).unwrap();

        assert!(!result.info.dipole_history.is_empty());
        assert_eq!(
            result.info.dipole_history.len(),
            result.info.energy_history.len()
        );
        assert!(result.info.final_dipole.is_some());
        assert!(result.info.summary().contains("Dipole moment:"));
    }

    #[test]
    fn test_apply_coulomb_potential_matches_overlap_weighted_form() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let nao = basis.nao();
        let mut fock = Array2::zeros((nao, nao));
        let mut overlap = Array2::zeros((nao, nao));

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

        overlap[[ao0, ao0]] = 1.0;
        overlap[[ao1, ao1]] = 1.0;
        overlap[[ao0, ao1]] = 0.2;
        overlap[[ao1, ao0]] = 0.2;

        let potential = vec![1.2, -0.3];
        apply_coulomb_potential(&mut fock, &overlap, &potential, &basis, &structure);

        let expected_00 = -1.2;
        let expected_11 = 0.3;
        let expected_01 = -0.5 * (1.2 - 0.3) * 0.2;

        assert!((fock[[ao0, ao0]] - expected_00).abs() < 1e-12);
        assert!((fock[[ao1, ao1]] - expected_11).abs() < 1e-12);
        assert!((fock[[ao0, ao1]] - expected_01).abs() < 1e-12);
        assert!((fock[[ao1, ao0]] - expected_01).abs() < 1e-12);
    }

    #[test]
    fn test_apply_density_dependent_potential_includes_shell_term() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let nao = basis.nao();
        let mut fock = Array2::zeros((nao, nao));
        let overlap = Array2::eye(nao);
        let mut pot = Potential::new(&structure, &basis, 1, false);

        let ish = basis.ish_at[0];
        pot.vsh[[ish, 0]] = 0.4;

        apply_density_dependent_potential(
            &mut fock, &overlap, &mut pot, &basis, &structure, None, None,
        );

        let iao = basis.iao_sh[ish];
        assert!((fock[[iao, iao]] + 0.4).abs() < 1e-12);
    }

    #[test]
    fn test_apply_density_dependent_potential_applies_all_channels() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let nao = basis.nao();
        let mut fock = Array2::zeros((nao, nao));
        let mut overlap = Array2::zeros((nao, nao));
        let mut pot = Potential::new(&structure, &basis, 1, false);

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
        let ish0 = basis.ish_at[0];

        // vat + vsh + vao channels
        pot.vat[[0, 0]] = 1.0;
        pot.vat[[1, 0]] = -2.0;
        pot.vsh[[ish0, 0]] = 0.5;
        pot.vao[[ao0, 0]] = 0.25;

        // vdp + vqp channels (atom-resolved, mapped to AO via ao2at)
        pot.vdp[[0, 0, 0]] = 0.3; // x-component on atom 0
        pot.vqp[[0, 0, 0]] = 0.4; // xx-component on atom 0

        overlap[[ao0, ao0]] = 1.0;
        overlap[[ao1, ao1]] = 1.0;
        overlap[[ao0, ao1]] = 0.2;
        overlap[[ao1, ao0]] = 0.2;

        let mut dip = [
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
        ];
        dip[0][[ao0, ao0]] = 1.0;
        dip[0][[ao1, ao1]] = 1.5;
        dip[0][[ao0, ao1]] = 0.2;
        dip[0][[ao1, ao0]] = 0.2;

        let mut quad = [
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
        ];
        quad[0][[ao0, ao0]] = 0.7;
        quad[0][[ao1, ao1]] = 0.9;
        quad[0][[ao0, ao1]] = 0.1;
        quad[0][[ao1, ao0]] = 0.1;

        apply_density_dependent_potential(
            &mut fock,
            &overlap,
            &mut pot,
            &basis,
            &structure,
            Some(&dip),
            Some(&quad),
        );

        let vao0 = 1.0 + 0.5 + 0.25;
        let vao1 = -2.0;
        let expected_00 = -1.0 * vao0 - 1.0 * 0.3 - 0.7 * 0.4;
        let expected_11 = -1.0 * vao1;
        let expected_01 = -0.2 * 0.5 * (vao0 + vao1) - 0.2 * 0.5 * 0.3 - 0.1 * 0.5 * 0.4;

        assert!((fock[[ao0, ao0]] - expected_00).abs() < 1e-12);
        assert!((fock[[ao1, ao1]] - expected_11).abs() < 1e-12);
        assert!((fock[[ao0, ao1]] - expected_01).abs() < 1e-12);
        assert!((fock[[ao1, ao0]] - expected_01).abs() < 1e-12);
    }

    #[test]
    fn test_prepare_shell_potential_for_fock_accumulates_shell_channel_only() {
        let elements = vec![Element::Oxygen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.9, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut pot = ScfPotentialScratch::new(&structure, &basis, 2);

        for iat in 0..structure.natoms {
            pot.vat[[iat, 0]] = 0.3 * (iat as f64 + 1.0);
            pot.vat[[iat, 1]] = -0.2 * (iat as f64 + 1.0);
        }
        for ish in 0..basis.nsh {
            pot.vsh[[ish, 0]] = 0.05 * (ish as f64 + 1.0);
            pot.vsh[[ish, 1]] = -0.04 * (ish as f64 + 1.0);
        }
        let mut expected_vsh = pot.vsh.clone();
        for spin in 0..pot.nspin {
            for ish in 0..basis.nsh {
                let shell_value = expected_vsh[[ish, spin]] + pot.vat[[basis.sh2at[ish], spin]];
                expected_vsh[[ish, spin]] = shell_value;
            }
        }

        prepare_shell_potential_for_fock(&mut pot, &basis, &structure);

        assert_eq!(pot.vsh, expected_vsh);
    }

    #[test]
    fn test_materialize_ao_overlap_potential_matches_legacy_preparation_without_ao_local_term() {
        let elements = vec![Element::Oxygen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.9, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut scratch = ScfPotentialScratch::new(&structure, &basis, 2);
        let mut legacy = Potential::new(&structure, &basis, 2, false);

        for iat in 0..structure.natoms {
            let up = 0.3 * (iat as f64 + 1.0);
            let down = -0.2 * (iat as f64 + 1.0);
            scratch.vat[[iat, 0]] = up;
            scratch.vat[[iat, 1]] = down;
            legacy.vat[[iat, 0]] = up;
            legacy.vat[[iat, 1]] = down;
        }
        for ish in 0..basis.nsh {
            let up = 0.05 * (ish as f64 + 1.0);
            let down = -0.04 * (ish as f64 + 1.0);
            scratch.vsh[[ish, 0]] = up;
            scratch.vsh[[ish, 1]] = down;
            legacy.vsh[[ish, 0]] = up;
            legacy.vsh[[ish, 1]] = down;
        }

        prepare_shell_potential_for_fock(&mut scratch, &basis, &structure);
        prepare_potential_for_fock(&mut legacy, &basis, &structure);
        let materialized = materialize_ao_overlap_potential(&scratch, &structure, &basis);

        assert_eq!(materialized.vat, legacy.vat);
        assert_eq!(materialized.vsh, legacy.vsh);
        assert_eq!(materialized.vao, legacy.vao);
    }

    #[test]
    fn test_apply_prepared_density_dependent_potential_pair_matches_separate_calls() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let nao = basis.nao();

        let mut overlap = Array2::zeros((nao, nao));
        overlap.diag_mut().fill(1.0);
        if nao > 1 {
            overlap[[0, 1]] = 0.2;
            overlap[[1, 0]] = 0.2;
        }

        let mut pot = Potential::new(&structure, &basis, 2, false);
        pot.vao[[0, 0]] = 0.7;
        pot.vao[[0, 1]] = -0.3;
        if nao > 1 {
            pot.vao[[1, 0]] = 0.4;
            pot.vao[[1, 1]] = -0.2;
        }
        pot.vdp[[0, 0, 0]] = 0.1;
        pot.vdp[[1, 1.min(structure.natoms - 1), 1]] = -0.2;
        pot.vqp[[0, 0, 0]] = 0.3;
        pot.vqp[[1, 1.min(structure.natoms - 1), 1]] = -0.1;

        let mut dip = [
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
        ];
        dip[0].diag_mut().fill(1.0);
        let mut quad = [
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
        ];
        quad[0].diag_mut().fill(0.5);

        let h0 = Array2::eye(nao);
        let mut up_ref = h0.clone();
        let mut dn_ref = h0.clone();
        apply_prepared_density_dependent_potential(
            &mut up_ref,
            &overlap,
            &pot,
            &basis,
            0,
            1.0,
            Some(&dip),
            Some(&quad),
        );
        apply_prepared_density_dependent_potential(
            &mut dn_ref,
            &overlap,
            &pot,
            &basis,
            0,
            1.0,
            Some(&dip),
            Some(&quad),
        );
        apply_prepared_density_dependent_potential(
            &mut up_ref,
            &overlap,
            &pot,
            &basis,
            1,
            1.0,
            Some(&dip),
            Some(&quad),
        );
        apply_prepared_density_dependent_potential(
            &mut dn_ref,
            &overlap,
            &pot,
            &basis,
            1,
            -1.0,
            Some(&dip),
            Some(&quad),
        );

        let mut up_fused = h0.clone();
        let mut dn_fused = h0.clone();
        apply_prepared_density_dependent_potential_pair(
            &mut up_fused,
            1.0,
            &mut dn_fused,
            1.0,
            &overlap,
            &pot,
            &basis,
            0,
            Some(&dip),
            Some(&quad),
        );
        apply_prepared_density_dependent_potential_pair(
            &mut up_fused,
            1.0,
            &mut dn_fused,
            -1.0,
            &overlap,
            &pot,
            &basis,
            1,
            Some(&dip),
            Some(&quad),
        );

        let max_up = up_ref
            .iter()
            .zip(up_fused.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let max_dn = dn_ref
            .iter()
            .zip(dn_fused.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_up < 1.0e-12, "up-channel mismatch: {max_up:e}");
        assert!(max_dn < 1.0e-12, "down-channel mismatch: {max_dn:e}");
    }

    fn apply_prepared_density_dependent_potential_kernel_legacy_reference(
        mut fock_a: Option<&mut Array2<f64>>,
        scale_a: f64,
        mut fock_b: Option<&mut Array2<f64>>,
        scale_b: f64,
        overlap: &Array2<f64>,
        potential: &Potential,
        basis: &BasisSet,
        ispin: usize,
        dipole_integrals: Option<&[Array2<f64>; 3]>,
        quadrupole_integrals: Option<&[Array2<f64>; 6]>,
    ) {
        let nao = basis.nao();

        for mu in 0..nao {
            for nu in 0..nao {
                let base = overlap[[mu, nu]]
                    * 0.5
                    * (potential.vao[[mu, ispin]] + potential.vao[[nu, ispin]]);
                if let Some(fock) = fock_a.as_mut() {
                    fock[[mu, nu]] -= scale_a * base;
                }
                if let Some(fock) = fock_b.as_mut() {
                    fock[[mu, nu]] -= scale_b * base;
                }
            }
        }

        if let Some(dip) = dipole_integrals {
            for mu in 0..nao {
                let mu_at = basis.ao2at[mu];
                for nu in 0..nao {
                    let nu_at = basis.ao2at[nu];
                    let mut shift = 0.0;
                    for ic in 0..3 {
                        shift += 0.5 * dip[ic][[mu, nu]] * potential.vdp[[ic, nu_at, ispin]]
                            + 0.5 * dip[ic][[nu, mu]] * potential.vdp[[ic, mu_at, ispin]];
                    }
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * shift;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * shift;
                    }
                }
            }
        }

        if let Some(quad) = quadrupole_integrals {
            for mu in 0..nao {
                let mu_at = basis.ao2at[mu];
                for nu in 0..nao {
                    let nu_at = basis.ao2at[nu];
                    let mut shift = 0.0;
                    for ic in 0..6 {
                        shift += 0.5 * quad[ic][[mu, nu]] * potential.vqp[[ic, nu_at, ispin]]
                            + 0.5 * quad[ic][[nu, mu]] * potential.vqp[[ic, mu_at, ispin]];
                    }
                    if let Some(fock) = fock_a.as_mut() {
                        fock[[mu, nu]] -= scale_a * shift;
                    }
                    if let Some(fock) = fock_b.as_mut() {
                        fock[[mu, nu]] -= scale_b * shift;
                    }
                }
            }
        }
    }

    #[test]
    fn test_apply_prepared_density_dependent_potential_kernel_matches_legacy_three_pass() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let nao = basis.nao();

        let mut overlap = Array2::zeros((nao, nao));
        for mu in 0..nao {
            overlap[[mu, mu]] = 1.0 + 0.1 * mu as f64;
            for nu in 0..mu {
                let val = 0.05 * (1.0 + (mu + nu) as f64);
                overlap[[mu, nu]] = val;
                overlap[[nu, mu]] = val;
            }
        }

        let mut pot = Potential::new(&structure, &basis, 2, false);
        for mu in 0..nao {
            pot.vao[[mu, 0]] = 0.2 * (mu as f64 + 1.0);
            pot.vao[[mu, 1]] = -0.15 * (mu as f64 + 1.0);
        }
        for ic in 0..3 {
            for iat in 0..structure.natoms {
                pot.vdp[[ic, iat, 0]] = 0.03 * (ic as f64 + iat as f64 + 1.0);
                pot.vdp[[ic, iat, 1]] = -0.02 * (ic as f64 + iat as f64 + 1.0);
            }
        }
        for ic in 0..6 {
            for iat in 0..structure.natoms {
                pot.vqp[[ic, iat, 0]] = 0.01 * (ic as f64 + 2.0 * iat as f64 + 1.0);
                pot.vqp[[ic, iat, 1]] = -0.015 * (ic as f64 + 2.0 * iat as f64 + 1.0);
            }
        }

        let mut dip = [
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
        ];
        for ic in 0..3 {
            for mu in 0..nao {
                for nu in 0..nao {
                    dip[ic][[mu, nu]] = 0.02 * (ic as f64 + 1.0) * (1.0 + mu as f64 + nu as f64);
                }
            }
        }

        let mut quad = [
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
        ];
        for ic in 0..6 {
            for mu in 0..nao {
                for nu in 0..nao {
                    quad[ic][[mu, nu]] =
                        0.005 * (ic as f64 + 1.0) * (1.0 + 2.0 * mu as f64 + nu as f64);
                }
            }
        }

        for ispin in 0..2 {
            for use_dipole in [false, true] {
                for use_quadrupole in [false, true] {
                    let dip_opt = use_dipole.then_some(&dip);
                    let quad_opt = use_quadrupole.then_some(&quad);

                    let mut single_ref = Array2::eye(nao);
                    let mut single_actual = Array2::eye(nao);
                    apply_prepared_density_dependent_potential_kernel_legacy_reference(
                        Some(&mut single_ref),
                        1.25,
                        None::<&mut Array2<f64>>,
                        0.0,
                        &overlap,
                        &pot,
                        &basis,
                        ispin,
                        dip_opt,
                        quad_opt,
                    );
                    apply_prepared_density_dependent_potential_kernel(
                        Some(&mut single_actual),
                        1.25,
                        None::<&mut Array2<f64>>,
                        0.0,
                        &overlap,
                        &pot,
                        &basis,
                        ispin,
                        dip_opt,
                        quad_opt,
                    );

                    let single_max = single_ref
                        .iter()
                        .zip(single_actual.iter())
                        .map(|(lhs, rhs)| (lhs - rhs).abs())
                        .fold(0.0_f64, f64::max);
                    assert!(
                        single_max < 1.0e-12,
                        "single mismatch spin={ispin} dip={use_dipole} quad={use_quadrupole}: {single_max:e}"
                    );

                    let mut pair_ref_a = Array2::eye(nao);
                    let mut pair_ref_b = Array2::eye(nao);
                    let mut pair_actual_a = Array2::eye(nao);
                    let mut pair_actual_b = Array2::eye(nao);
                    apply_prepared_density_dependent_potential_kernel_legacy_reference(
                        Some(&mut pair_ref_a),
                        1.0,
                        Some(&mut pair_ref_b),
                        -0.75,
                        &overlap,
                        &pot,
                        &basis,
                        ispin,
                        dip_opt,
                        quad_opt,
                    );
                    apply_prepared_density_dependent_potential_kernel(
                        Some(&mut pair_actual_a),
                        1.0,
                        Some(&mut pair_actual_b),
                        -0.75,
                        &overlap,
                        &pot,
                        &basis,
                        ispin,
                        dip_opt,
                        quad_opt,
                    );

                    let pair_max_a = pair_ref_a
                        .iter()
                        .zip(pair_actual_a.iter())
                        .map(|(lhs, rhs)| (lhs - rhs).abs())
                        .fold(0.0_f64, f64::max);
                    let pair_max_b = pair_ref_b
                        .iter()
                        .zip(pair_actual_b.iter())
                        .map(|(lhs, rhs)| (lhs - rhs).abs())
                        .fold(0.0_f64, f64::max);
                    assert!(
                        pair_max_a < 1.0e-12,
                        "pair A mismatch spin={ispin} dip={use_dipole} quad={use_quadrupole}: {pair_max_a:e}"
                    );
                    assert!(
                        pair_max_b < 1.0e-12,
                        "pair B mismatch spin={ispin} dip={use_dipole} quad={use_quadrupole}: {pair_max_b:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_build_core_hamiltonian_uses_assembled_shell_terms() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.8, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        h0.selfenergy[[0, 0]] = 0.75;
        h0.kcn[[0, 0]] = 0.35;
        h0.hscale[[0, 0, 0, 0]] = 1.4;
        h0.shpoly[[0, 0]] = 0.25;

        let integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
        let cn = vec![0.2, 0.6];
        let shell_selfenergy =
            compute_shell_selfenergy_from_cn(&h0, &basis, &structure, &cn).unwrap();

        let assembled_from_cn =
            build_core_hamiltonian(&h0, &basis, &structure, &integrals, Some(&cn), None).unwrap();
        let assembled_from_shells = build_core_hamiltonian(
            &h0,
            &basis,
            &structure,
            &integrals,
            None,
            Some(&shell_selfenergy),
        )
        .unwrap();
        let assembled_without_cn =
            build_core_hamiltonian(&h0, &basis, &structure, &integrals, None, None).unwrap();

        let max_delta = assembled_from_cn
            .iter()
            .zip(assembled_from_shells.iter())
            .map(|(lhs, rhs)| (lhs - rhs).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_delta < 1e-12,
            "cached shell terms changed H0 assembly: {max_delta:e}"
        );

        let cn_effect = assembled_from_cn
            .iter()
            .zip(assembled_without_cn.iter())
            .map(|(lhs, rhs)| (lhs - rhs).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            cn_effect > 1e-8,
            "CN-dependent shell terms did not affect H0 assembly"
        );
    }

    #[test]
    fn test_build_fock_matrix_matches_core_when_dynamic_terms_disabled() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.8, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        h0.kcn.fill(0.0);
        h0.kcn_en.fill(0.0);
        h0.kq1.fill(0.0);
        h0.kq2.fill(0.0);

        let integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
        wfn.density[0].fill(0.0);
        wfn.qat[0].fill(0.0);
        wfn.dpat[0].fill(0.0);
        wfn.qpat[0].fill(0.0);

        let core = build_core_hamiltonian(&h0, &basis, &structure, &integrals, None, None).unwrap();
        let fock = build_fock_matrix(
            &h0,
            &core,
            &wfn,
            &integrals.overlap,
            &structure,
            &basis,
            &integrals,
        )
        .unwrap();

        for i in 0..basis.nao() {
            for j in 0..basis.nao() {
                assert!((fock[[i, j]] - core[[i, j]]).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn test_build_scc_potential_couples_effective_and_thirdorder_terms() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();

        wfn.qat[0][0] = 0.3;
        wfn.qat[0][1] = -0.3;
        wfn.qsh[0][0] = 0.3;
        wfn.qsh[0][1] = -0.3;
        wfn.dpat[0][(0, 1)] = 0.2;

        let pot = build_scc_potential(&h0, &wfn, &structure, &basis, None);
        let charge_only = crate::coulomb::charge::ChargeCoulomb::from_gfn2()
            .potential(&[0.3, -0.3], &structure.positions);

        assert!((pot.vat[[0, 0]] - charge_only[0]).abs() > 1e-6);
        assert!(pot.vsh[[basis.ish_at[0], 0]].abs() > 0.0);
    }

    #[test]
    fn test_build_fock_from_h0_injects_solvation_atom_potential() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.8, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        h0.kcn.fill(0.0);
        h0.kcn_en.fill(0.0);
        h0.kq1.fill(0.0);
        h0.kq2.fill(0.0);

        let integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
        let h0_matrix =
            build_core_hamiltonian(&h0, &basis, &structure, &integrals, None, None).unwrap();
        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
        wfn.qat[0].fill(0.0);
        wfn.qsh[0].fill(0.0);
        wfn.dpat[0].fill(0.0);
        wfn.qpat[0].fill(0.0);

        let mut interactions = InteractionList::new();
        interactions.push(Box::new(MockAtomPotentialSolvation::new(vec![0.25, -0.10])));
        let mut interaction_cache = ContainerCache::new();
        let prepared_runtime = prepare_gfn2_scf_runtime(&structure, &basis, &h0, None).unwrap();
        let runtime = ScfRuntime {
            cn: None,
            shell_selfenergy: None,
            multipole: Some(&prepared_runtime.multipole),
            third_order: Some(&prepared_runtime.third_order),
            geometry: Some(&prepared_runtime.geometry),
            interactions: Some(&interactions),
        };
        let mut scratch = ScfScratch::new(&structure, &basis, basis.nao(), wfn.nspin);
        update_scc_potential_for_fock(
            &h0,
            &wfn,
            &structure,
            &basis,
            None,
            None,
            None,
            None,
            Some(runtime),
            None,
            None,
            Some(&mut interaction_cache),
            &mut scratch,
        )
        .unwrap();
        let potential = &scratch.scc_potential;
        let mut fock = h0_matrix.clone();
        apply_prepared_density_dependent_potential_from_scratch_integrals(
            &mut fock,
            &integrals.overlap,
            potential,
            &basis,
            0,
            1.0,
            &integrals,
        );

        assert!((potential.vat[[0, 0]] - 0.25).abs() < 1.0e-12);
        assert!((potential.vat[[1, 0]] + 0.10).abs() < 1.0e-12);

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

        let delta00 = fock[[ao0, ao0]] - h0_matrix[[ao0, ao0]];
        let delta11 = fock[[ao1, ao1]] - h0_matrix[[ao1, ao1]];
        assert!(delta00 < -1.0e-8);
        assert!(delta11 > 1.0e-8);
    }

    #[test]
    fn test_build_scc_potential_with_coulomb_requires_prepared_gfn2_models() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let wfn = Wavefunction::new(&basis, &structure).unwrap();
        let mut potential = ScfPotentialScratch::new(&structure, &basis, wfn.nspin.max(1));
        let mut multipole_input = MultipoleInputScratch::default();

        let err = build_scc_potential_with_coulomb(
            &h0,
            &wfn,
            &structure,
            &basis,
            None,
            None,
            None,
            None,
            None,
            None,
            &mut potential,
            &mut multipole_input,
        )
        .expect_err("GFN2 SCC potential should require prepared models");

        assert!(
            err.to_string()
                .contains("prepared GFN2 third-order interaction"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_ensure_scc_potential_reuses_matching_buffer_without_reset() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut scratch = ScfScratch::new(&structure, &basis, basis.nao(), 1);

        scratch.scc_potential.vat[[0, 0]] = 1.5;
        scratch.scc_potential.vsh[[0, 0]] = -0.25;

        scratch.ensure_scc_potential(&structure, &basis, 1);

        assert_eq!(scratch.scc_potential.vat[[0, 0]], 1.5);
        assert_eq!(scratch.scc_potential.vsh[[0, 0]], -0.25);
    }

    #[test]
    fn test_ensure_disp_vat_reuses_matching_buffer_and_zeroes_contents() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut scratch = ScfScratch::new(&structure, &basis, basis.nao(), 1);

        let disp_vat = &mut scratch.disp_vat;
        prepare_disp_vat_buffer(disp_vat, structure.natoms);
        disp_vat[0] = 1.25;
        disp_vat[1] = -0.75;
        let first_ptr = disp_vat.as_ptr();

        prepare_disp_vat_buffer(disp_vat, structure.natoms);
        assert_eq!(disp_vat.len(), structure.natoms);
        assert!(disp_vat.iter().all(|&v| v == 0.0));
        assert_eq!(disp_vat.as_ptr(), first_ptr);

        prepare_disp_vat_buffer(disp_vat, structure.natoms + 1);
        assert_eq!(disp_vat.len(), structure.natoms + 1);
        assert!(disp_vat.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_compute_scf_energy_fortran_requires_prepared_gfn2_third_order() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
        let h0_matrix =
            build_core_hamiltonian(&h0, &basis, &structure, &integrals, None, None).unwrap();
        let wfn = Wavefunction::new(&basis, &structure).unwrap();
        let mut multipole_input = MultipoleInputScratch::default();

        let err = compute_scf_energy_fortran(
            1,
            &h0_matrix,
            &wfn,
            &h0,
            &structure,
            &basis,
            None,
            None,
            None,
            None,
            None,
            0.0,
            None,
            None,
            None,
            &mut multipole_input,
            None,
        )
        .expect_err("GFN2 energy should require a prepared third-order interaction");

        assert!(
            err.to_string()
                .contains("prepared GFN2 third-order interaction"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_compute_third_order_energy_gfn2_uses_shell_angular_mapping() {
        // Mn shells are ordered (d, s, p), so this verifies shell->l mapping.
        let structure =
            Structure::new(vec![Element::Manganese], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();

        wfn.qsh[0].fill(0.0);
        let is = basis.ish_at[0];
        let nsh = basis.nsh_at[0].min(h0.mshell);
        for local_ish in 0..nsh {
            wfn.qsh[0][is + local_ish] = 1.0 + local_ish as f64;
        }

        let computed = compute_third_order_energy(&h0, &wfn, &structure, &basis);
        let z = Element::Manganese.atomic_number() as usize;
        let base = crate::xtb::gfn2_coulomb_data::GFN2_HUBBARD_DERIVS[z];
        let ntypes = basis.nsh_id.len();

        let mut expected = 0.0;
        for local_ish in 0..nsh {
            let ish = is + local_ish;
            let shell_type = basis.sh2type[ish];
            let idx = local_ish * ntypes + shell_type;
            let l = basis.cgtos[idx][0].angular;
            let l_idx = l.min(
                crate::xtb::gfn2_coulomb_data::GFN2_SHELL_HUBBARD_DERIVS
                    .len()
                    .saturating_sub(1),
            );
            let shell_factor = crate::xtb::gfn2_coulomb_data::GFN2_SHELL_HUBBARD_DERIVS[l_idx];
            let gamma = base * shell_factor;
            let q = wfn.qsh[0][ish];
            expected += gamma * q.powi(3) / 3.0;
        }

        assert!((computed - expected).abs() < 1.0e-12);
    }
}
