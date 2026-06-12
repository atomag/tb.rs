use crate::basis::BasisSet;
use crate::container::ContainerCache;
use crate::coulomb::multipole::MultipoleInputScratch;
use crate::coulomb::{
    shell_coulomb_cache, EffectiveCoulomb, Multipole, ShellCoulombCache, ThirdOrderInteraction,
};
use crate::disp::d4::D4Dispersion;
use crate::disp::r#type::DispersionType;
use crate::error::{Error, Result};
use crate::scf::dense_fock::DenseFockContribution;
use crate::scf::geometry::{build_gfn2_third_order_interaction, build_scf_geometry_cache};
use crate::scf::potential::ScfPotentialScratch;
use crate::wavefunction::Wavefunction;
use crate::xtb::gxtb_aes::GxtbAnisotropicElectrostatics;
use crate::xtb::gxtb_exchange::GxtbMfxOfxDenseFock;
use crate::xtb::gxtb_shell_tb::GxtbShellTbRuntime;
use crate::xtb::gxtb_spin::GxtbSpinPolarization;
use crate::xtb::h0::{
    CoreHamiltonian, H0PreparedMetadata, HamiltonianIntegrals, MullikenProjectionCache,
    SparseIntegralKernelCache,
};
use mctc::env::Real;
use mctc::io::Element;
use mctc::io::Structure;
use ndarray::{Array1, Array2};
use std::ops::{Deref, DerefMut};
use std::time::Duration;

#[derive(Debug, Clone)]
pub(crate) struct ScfGeometryCache {
    pub integrals: HamiltonianIntegrals,
    pub sparse_kernel_cache: SparseIntegralKernelCache,
    pub mulliken_projection_cache: MullikenProjectionCache,
    pub h0_matrix: Array2<f64>,
}

pub(crate) struct PreparedGfn2ScfRuntime {
    pub(crate) geometry: ScfGeometryCache,
    pub(crate) multipole: Multipole,
    pub(crate) third_order: ThirdOrderInteraction,
}

#[derive(Default)]
pub(crate) struct PreparedSinglepointScfState {
    cn: Option<Vec<Real>>,
    shell_selfenergy: Option<Vec<Real>>,
    dsedcn: Option<Vec<Real>>,
    shell_elements: Vec<Element>,
    shell_local_indices: Vec<usize>,
    cn_shell: Vec<Real>,
    shell_cache: Option<ShellCoulombCache>,
    multipole: Option<Multipole>,
    third_order: Option<ThirdOrderInteraction>,
    gxtb_aes: Option<GxtbAnisotropicElectrostatics>,
    gxtb_shell_tb_runtime: Option<GxtbShellTbRuntime>,
    gxtb_spin_polarization: Option<GxtbSpinPolarization>,
    gxtb_dispersion: Option<D4Dispersion>,
    gxtb_dispersion_cache: Option<ContainerCache>,
    dense_fock: Option<Box<dyn DenseFockContribution>>,
    dense_fock_auto_gxtb: bool,
    h0_metadata: H0PreparedMetadata,
    geometry: Option<ScfGeometryCache>,
}

impl PreparedGfn2ScfRuntime {
    pub(crate) fn third_order(&self) -> &ThirdOrderInteraction {
        &self.third_order
    }

    pub(crate) fn multipole(&self) -> &Multipole {
        &self.multipole
    }

    pub(crate) fn geometry(&self) -> &ScfGeometryCache {
        &self.geometry
    }
}

impl PreparedSinglepointScfState {
    pub(crate) fn set_cn(&mut self, values: Option<Vec<Real>>) {
        match values {
            Some(values) => match self.cn.as_mut() {
                Some(existing) if existing.len() == values.len() => existing.clone_from(&values),
                _ => self.cn = Some(values),
            },
            None => self.cn = None,
        }
    }

    pub(crate) fn shell_selfenergy(&self) -> Option<&[Real]> {
        self.shell_selfenergy.as_deref()
    }

    pub(crate) fn dsedcn(&self) -> Option<&[Real]> {
        self.dsedcn.as_deref()
    }

    pub(crate) fn shell_cache_mut(&mut self) -> Option<&mut ShellCoulombCache> {
        self.shell_cache.as_mut()
    }

    #[cfg(test)]
    pub(crate) fn has_shell_cache(&self) -> bool {
        self.shell_cache.is_some()
    }

    pub(crate) fn multipole(&self) -> Option<&Multipole> {
        self.multipole.as_ref()
    }

    /// Install a dense AO-space SCF contribution such as g-xTB MFX/OFX.
    ///
    /// Explicit callers can still install a probe or a more complete recovered
    /// exchange object. The g-xTB runtime installs the verified default MFX/OFX
    /// paper terms during `prepare` only when this slot is empty.
    #[allow(dead_code)]
    pub(crate) fn set_dense_fock_contribution(
        &mut self,
        contribution: Option<Box<dyn DenseFockContribution>>,
    ) {
        self.dense_fock = contribution;
        self.dense_fock_auto_gxtb = false;
    }

    pub(crate) fn take_geometry_cache(&mut self) -> Option<ScfGeometryCache> {
        self.geometry.take()
    }

    pub(crate) fn borrow_parts<'a>(
        &'a mut self,
    ) -> (
        Option<&'a [Real]>,
        Option<&'a [Real]>,
        Option<&'a Multipole>,
        Option<&'a ThirdOrderInteraction>,
        Option<&'a ScfGeometryCache>,
        Option<&'a mut ShellCoulombCache>,
        Option<&'a GxtbAnisotropicElectrostatics>,
        Option<&'a mut GxtbShellTbRuntime>,
        Option<&'a GxtbSpinPolarization>,
        Option<&'a mut dyn DenseFockContribution>,
        Option<&'a dyn DispersionType>,
        Option<&'a mut ContainerCache>,
    ) {
        let Self {
            cn,
            shell_selfenergy,
            shell_cache,
            multipole,
            third_order,
            gxtb_aes,
            gxtb_shell_tb_runtime,
            gxtb_spin_polarization,
            gxtb_dispersion,
            gxtb_dispersion_cache,
            dense_fock,
            dense_fock_auto_gxtb: _,
            geometry,
            ..
        } = self;
        (
            cn.as_deref(),
            shell_selfenergy.as_deref(),
            multipole.as_ref(),
            third_order.as_ref(),
            geometry.as_ref(),
            shell_cache.as_mut(),
            gxtb_aes.as_ref(),
            gxtb_shell_tb_runtime.as_mut(),
            gxtb_spin_polarization.as_ref(),
            dense_fock
                .as_deref_mut()
                .map(|contribution| contribution as &mut dyn DenseFockContribution),
            gxtb_dispersion
                .as_ref()
                .map(|dispersion| dispersion as &dyn DispersionType),
            gxtb_dispersion_cache.as_mut(),
        )
    }

    pub(crate) fn prepare(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        hamiltonian: &CoreHamiltonian,
        coulomb: &EffectiveCoulomb,
    ) -> Result<()> {
        let cn_owned = self.cn.take();
        let result = (|| {
            let cn = cn_owned.as_deref();
            self.prepare_shell_metadata(structure, basis);
            self.build_shell_cn_hamiltonian_terms_into(hamiltonian, structure, basis, cn)?;

            if hamiltonian.is_gfn2() {
                if let Some(shell_cache) = self.shell_cache.as_mut() {
                    shell_cache.rebuild_in_place(coulomb, structure, basis)?;
                } else {
                    self.shell_cache = Some(shell_coulomb_cache(coulomb, structure, basis)?);
                }
                if self.third_order.is_none() {
                    self.third_order = Some(build_gfn2_third_order_interaction(
                        structure,
                        basis,
                        hamiltonian.mshell,
                    )?);
                }
                self.multipole = Some(Multipole::from_gfn2(structure, cn)?);
            } else {
                self.shell_cache = None;
                self.third_order = None;
                self.multipole = None;
            }
            if hamiltonian.is_gxtb() {
                let cn = cn.ok_or_else(|| {
                    Error::InvalidInput(
                        "g-xTB prepared SCF state requires internal coordination numbers"
                            .to_string(),
                    )
                })?;
                self.gxtb_shell_tb_runtime =
                    Some(GxtbShellTbRuntime::from_gxtb_tables(structure, basis, cn)?);
                self.gxtb_aes = Some(GxtbAnisotropicElectrostatics::from_gxtb_tables(structure)?);
                self.gxtb_spin_polarization =
                    Some(GxtbSpinPolarization::from_gxtb_tables(structure, basis)?);
                self.gxtb_dispersion = Some(D4Dispersion::from_gxtb_binary_wired(structure));
                let dispersion = self
                    .gxtb_dispersion
                    .as_ref()
                    .expect("g-xTB D4S-rev dispersion must be installed");
                let cache = self
                    .gxtb_dispersion_cache
                    .get_or_insert_with(ContainerCache::new);
                dispersion.update(structure, cache)?;
                if self.dense_fock_auto_gxtb || self.dense_fock.is_none() {
                    self.dense_fock = Some(Box::new(
                        GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(structure, basis)?,
                    ));
                    self.dense_fock_auto_gxtb = true;
                }
            } else {
                self.gxtb_aes = None;
                self.gxtb_shell_tb_runtime = None;
                self.gxtb_spin_polarization = None;
                self.gxtb_dispersion = None;
                self.gxtb_dispersion_cache = None;
                if self.dense_fock_auto_gxtb {
                    self.dense_fock = None;
                    self.dense_fock_auto_gxtb = false;
                }
            }

            let shell_selfenergy = self.shell_selfenergy.as_deref();
            let geometry = build_scf_geometry_cache(
                hamiltonian,
                basis,
                structure,
                cn,
                shell_selfenergy,
                Some(&mut self.h0_metadata),
            )?;
            self.geometry = Some(geometry);
            Ok(())
        })();
        self.cn = cn_owned;
        result
    }

    fn prepare_shell_metadata(&mut self, structure: &Structure, basis: &BasisSet) {
        if self.shell_elements.len() == basis.nsh
            && self.shell_local_indices.len() == basis.nsh
            && self.cn_shell.len() == basis.nsh
        {
            let mut offset = 0usize;
            let matches = (0..structure.natoms).all(|iat| {
                let nsh = basis.nsh_at[iat];
                let mut local_ok = true;
                for local_ish in 0..nsh {
                    local_ok &= self.shell_elements[offset] == structure.elements[iat]
                        && self.shell_local_indices[offset] == local_ish;
                    offset += 1;
                }
                local_ok
            });
            if matches {
                return;
            }
        }

        self.shell_elements.clear();
        self.shell_local_indices.clear();
        self.cn_shell.resize(basis.nsh, 0.0);
        self.shell_elements.reserve(basis.nsh);
        self.shell_local_indices.reserve(basis.nsh);
        for iat in 0..structure.natoms {
            for local_ish in 0..basis.nsh_at[iat] {
                self.shell_elements.push(structure.elements[iat]);
                self.shell_local_indices.push(local_ish);
            }
        }
    }

    fn build_shell_cn_hamiltonian_terms_into(
        &mut self,
        hamiltonian: &CoreHamiltonian,
        structure: &Structure,
        basis: &BasisSet,
        cn: Option<&[Real]>,
    ) -> Result<()> {
        self.cn_shell.resize(basis.nsh, 0.0);
        let mut offset = 0usize;
        for iat in 0..structure.natoms {
            let cn_i = cn.and_then(|vals| vals.get(iat)).copied().unwrap_or(0.0);
            for _ in 0..basis.nsh_at[iat] {
                self.cn_shell[offset] = cn_i;
                offset += 1;
            }
        }
        if self.shell_selfenergy.as_ref().map(|v| v.len()) != Some(basis.nsh) {
            self.shell_selfenergy = Some(vec![0.0; basis.nsh]);
        }
        if self.dsedcn.as_ref().map(|v| v.len()) != Some(basis.nsh) {
            self.dsedcn = Some(vec![0.0; basis.nsh]);
        }
        hamiltonian.get_selfenergy_batch_into(
            &self.shell_elements,
            &self.shell_local_indices,
            cn.map(|_| self.cn_shell.as_slice()),
            None,
            None,
            self.shell_selfenergy
                .as_mut()
                .expect("shell selfenergy buffer must exist"),
            Some(self.dsedcn.as_mut().expect("dsedcn buffer must exist")),
            None,
        )?;
        Ok(())
    }

    #[cfg(test)]
    fn gxtb_dispersion_for_tests(&mut self) -> Option<(&D4Dispersion, &mut ContainerCache)> {
        match (
            self.gxtb_dispersion.as_ref(),
            self.gxtb_dispersion_cache.as_mut(),
        ) {
            (Some(dispersion), Some(cache)) => Some((dispersion, cache)),
            _ => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn set_gxtb_dispersion_for_tests(
        &mut self,
        dispersion: Option<D4Dispersion>,
        structure: &Structure,
    ) -> Result<()> {
        self.gxtb_dispersion = dispersion;
        match self.gxtb_dispersion.as_ref() {
            Some(dispersion) => {
                let cache = self
                    .gxtb_dispersion_cache
                    .get_or_insert_with(ContainerCache::new);
                dispersion.update(structure, cache)
            }
            None => {
                self.gxtb_dispersion_cache = None;
                Ok(())
            }
        }
    }
}

pub(crate) struct ScfScratch {
    pub(crate) scc_potential: ScfPotentialScratch,
    pub(crate) multipole_input: MultipoleInputScratch,
    pub(crate) disp_vat: Array1<f64>,
    /// Owned cache for GFN2 multipole matrices.
    /// Used to avoid rebuilding matrices twice per SCC iteration.
    pub(crate) multipole: Option<Multipole>,
}

impl ScfScratch {
    pub(crate) fn new(structure: &Structure, basis: &BasisSet, _nao: usize, nspin: usize) -> Self {
        Self {
            scc_potential: ScfPotentialScratch::new(structure, basis, nspin.max(1)),
            multipole_input: MultipoleInputScratch::default(),
            disp_vat: Array1::zeros(structure.natoms),
            multipole: None,
        }
    }

    pub(crate) fn ensure_scc_potential(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        nspin: usize,
    ) {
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

pub(crate) fn prepare_disp_vat_buffer(disp_vat: &mut Array1<f64>, natoms: usize) {
    if disp_vat.len() != natoms {
        *disp_vat = Array1::zeros(natoms);
    } else {
        disp_vat.fill(0.0);
    }
}

#[derive(Debug, Default, Clone)]
pub(crate) struct ScfTimingSummary {
    pub(crate) scf_loop_time: Duration,
    pub(crate) fock_build_time: Duration,
    pub(crate) scc_potential_time: Duration,
    pub(crate) eigensolver_prepare_time: Duration,
    pub(crate) eigensolver_time: Duration,
    pub(crate) occupation_time: Duration,
    pub(crate) density_build_time: Duration,
    pub(crate) mulliken_refresh_time: Duration,
    pub(crate) energy_time: Duration,
    pub(crate) mixer_next_time: Duration,
    pub(crate) mixer_get_time: Duration,
    pub(crate) mixer_set_time: Duration,
    pub(crate) mixer_diff_time: Duration,
    pub(crate) dipole_diagnostics_time: Duration,
    pub(crate) fock_calls: usize,
    pub(crate) solver_calls: usize,
}

impl ScfTimingSummary {
    pub(crate) fn from_env() -> Option<Self> {
        std::env::var_os("TB_DEBUG_SCF_TIMING").map(|_| Self::default())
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

    pub(crate) fn emit(&self, iterations: usize, nspin: usize) {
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
        let per_iter = iterations.max(1) as f64;
        let occupation_avg_ms = 1_000.0 * self.occupation_time.as_secs_f64() / per_iter;
        let density_avg_ms = 1_000.0 * self.density_build_time.as_secs_f64() / per_iter;
        let mulliken_avg_ms = 1_000.0 * self.mulliken_refresh_time.as_secs_f64() / per_iter;
        let energy_avg_ms = 1_000.0 * self.energy_time.as_secs_f64() / per_iter;
        let mixer_next_avg_ms = 1_000.0 * self.mixer_next_time.as_secs_f64() / per_iter;
        let mixer_get_avg_ms = 1_000.0 * self.mixer_get_time.as_secs_f64() / per_iter;
        let mixer_set_avg_ms = 1_000.0 * self.mixer_set_time.as_secs_f64() / per_iter;
        let mixer_diff_avg_ms = 1_000.0 * self.mixer_diff_time.as_secs_f64() / per_iter;
        let dipole_avg_ms = 1_000.0 * self.dipole_diagnostics_time.as_secs_f64() / per_iter;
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
        eprintln!(
            "DBG_SCF_TIMING_BUCKET name=occupation total_ms={:.3} avg_ms={:.3} pct={:.2}",
            1_000.0 * self.occupation_time.as_secs_f64(),
            occupation_avg_ms,
            Self::pct(self.occupation_time, self.scf_loop_time)
        );
        eprintln!(
            "DBG_SCF_TIMING_BUCKET name=density_build total_ms={:.3} avg_ms={:.3} pct={:.2}",
            1_000.0 * self.density_build_time.as_secs_f64(),
            density_avg_ms,
            Self::pct(self.density_build_time, self.scf_loop_time)
        );
        eprintln!(
            "DBG_SCF_TIMING_BUCKET name=mulliken_refresh total_ms={:.3} avg_ms={:.3} pct={:.2}",
            1_000.0 * self.mulliken_refresh_time.as_secs_f64(),
            mulliken_avg_ms,
            Self::pct(self.mulliken_refresh_time, self.scf_loop_time)
        );
        eprintln!(
            "DBG_SCF_TIMING_BUCKET name=energy total_ms={:.3} avg_ms={:.3} pct={:.2}",
            1_000.0 * self.energy_time.as_secs_f64(),
            energy_avg_ms,
            Self::pct(self.energy_time, self.scf_loop_time)
        );
        eprintln!(
            "DBG_SCF_TIMING_BUCKET name=mixer.next total_ms={:.3} avg_ms={:.3} pct={:.2}",
            1_000.0 * self.mixer_next_time.as_secs_f64(),
            mixer_next_avg_ms,
            Self::pct(self.mixer_next_time, self.scf_loop_time)
        );
        eprintln!(
            "DBG_SCF_TIMING_BUCKET name=mixer.get total_ms={:.3} avg_ms={:.3} pct={:.2}",
            1_000.0 * self.mixer_get_time.as_secs_f64(),
            mixer_get_avg_ms,
            Self::pct(self.mixer_get_time, self.scf_loop_time)
        );
        eprintln!(
            "DBG_SCF_TIMING_BUCKET name=mixer.set total_ms={:.3} avg_ms={:.3} pct={:.2}",
            1_000.0 * self.mixer_set_time.as_secs_f64(),
            mixer_set_avg_ms,
            Self::pct(self.mixer_set_time, self.scf_loop_time)
        );
        eprintln!(
            "DBG_SCF_TIMING_BUCKET name=mixer.diff total_ms={:.3} avg_ms={:.3} pct={:.2}",
            1_000.0 * self.mixer_diff_time.as_secs_f64(),
            mixer_diff_avg_ms,
            Self::pct(self.mixer_diff_time, self.scf_loop_time)
        );
        eprintln!(
            "DBG_SCF_TIMING_BUCKET name=dipole_diagnostics total_ms={:.3} avg_ms={:.3} pct={:.2}",
            1_000.0 * self.dipole_diagnostics_time.as_secs_f64(),
            dipole_avg_ms,
            Self::pct(self.dipole_diagnostics_time, self.scf_loop_time)
        );
    }
}

pub(crate) struct RestartWavefunctionGuard<'a> {
    restart_slot: &'a mut Option<Wavefunction>,
    wavefunction: Option<Wavefunction>,
    committed: bool,
}

impl<'a> RestartWavefunctionGuard<'a> {
    pub(crate) fn new(
        restart_slot: &'a mut Option<Wavefunction>,
        wavefunction: Wavefunction,
    ) -> Self {
        Self {
            restart_slot,
            wavefunction: Some(wavefunction),
            committed: false,
        }
    }

    pub(crate) fn into_inner(mut self) -> Wavefunction {
        self.committed = true;
        self.wavefunction
            .take()
            .expect("restart wavefunction guard missing wavefunction")
    }
}

impl Deref for RestartWavefunctionGuard<'_> {
    type Target = Wavefunction;

    fn deref(&self) -> &Self::Target {
        self.wavefunction
            .as_ref()
            .expect("restart wavefunction guard missing wavefunction")
    }
}

impl DerefMut for RestartWavefunctionGuard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.wavefunction
            .as_mut()
            .expect("restart wavefunction guard missing wavefunction")
    }
}

impl Drop for RestartWavefunctionGuard<'_> {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        if let Some(wfn) = self.wavefunction.take() {
            *self.restart_slot = Some(wfn);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::r#type::Cgto;
    use crate::basis::BasisSet;
    use crate::disp::d4::{
        GXTB_D4SREV_A1, GXTB_D4SREV_A2, GXTB_D4SREV_BINARY_PAIR_SCALE,
        GXTB_D4SREV_BINARY_THREE_BODY_SCALE, GXTB_D4SREV_S6, GXTB_D4SREV_S8, GXTB_D4SREV_S9,
    };
    use crate::disp::r#type::DispersionType;
    use mctc::io::Element;
    use nalgebra::Point3;
    use ndarray::array;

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
    fn prepared_gxtb_state_installs_binary_wired_d4srev_dispersion_and_cache() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::from_atom_cgtos(
            &structure,
            vec![
                vec![Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.1],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                }],
                vec![Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![0.9],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                }],
            ],
        )
        .unwrap();
        let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).unwrap();
        let coulomb = EffectiveCoulomb::from_gfn1();
        let mut prepared = PreparedSinglepointScfState::default();
        prepared.set_cn(Some(vec![0.4, 0.7]));

        prepared
            .prepare(&structure, &basis, &h0, &coulomb)
            .expect("prepare g-xTB state with binary-wired D4S-rev");

        let (dispersion, mut cache) = prepared
            .gxtb_dispersion_for_tests()
            .expect("prepared g-xTB state should own D4S-rev dispersion");
        assert_eq!(
            dispersion.params().s6,
            GXTB_D4SREV_BINARY_PAIR_SCALE * GXTB_D4SREV_S6
        );
        assert_eq!(
            dispersion.params().s8,
            GXTB_D4SREV_BINARY_PAIR_SCALE * GXTB_D4SREV_S8
        );
        assert_eq!(
            dispersion.param.s9,
            GXTB_D4SREV_BINARY_THREE_BODY_SCALE * GXTB_D4SREV_S9
        );
        assert_eq!(dispersion.param.a1, GXTB_D4SREV_A1);
        assert_eq!(dispersion.param.a2, GXTB_D4SREV_A2);
        assert!(cache.raw.is_some(), "D4S-rev cache should be initialized");

        let ctx = crate::context::Context::default();
        let mut wfn = Wavefunction::default();
        wfn.qat = vec![array![0.05, -0.05]];
        assert_eq!(
            dispersion
                .get_energy(&ctx, &structure, &mut cache, &wfn)
                .expect("binary-wired D4S-rev energy should evaluate"),
            0.0
        );
    }
}
