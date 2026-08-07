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
use crate::xtb::gxtb::{GxtbModel, GxtbModelCache, GxtbPreparedPreScfComponents};
use crate::xtb::gxtb_aes::GxtbAnisotropicElectrostatics;
use crate::xtb::gxtb_exchange::GxtbMfxOfxDenseFock;
use crate::xtb::gxtb_shell_tb::GxtbShellTbRuntime;
use crate::xtb::gxtb_spin::GxtbSpinPolarization;
use crate::xtb::h0::{
    CoreHamiltonian, H0PreparedMetadata, HamiltonianIntegrals, MullikenProjectionCache,
    SparseIntegralKernelCache,
};
use mctc::env::Real;
use mctc::io::{Element, PeriodicBoundary, Structure};
use ndarray::{Array1, Array2};
use std::ops::{Deref, DerefMut};
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug, Clone)]
pub(crate) enum ScfIntegralStorage {
    Owned(Arc<HamiltonianIntegrals>),
    GxtbPrepared(Arc<GxtbPreparedPreScfComponents>),
}

impl Deref for ScfIntegralStorage {
    type Target = HamiltonianIntegrals;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Owned(integrals) => integrals,
            Self::GxtbPrepared(components) => &components.scf_integrals,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum ScfH0Storage {
    Owned(Arc<Array2<Real>>),
    GxtbPrepared(Arc<GxtbPreparedPreScfComponents>),
}

impl Deref for ScfH0Storage {
    type Target = Array2<Real>;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Owned(matrix) => matrix,
            Self::GxtbPrepared(components) => &components.one_electron.hamiltonian,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ScfGeometryCache {
    pub integrals: ScfIntegralStorage,
    pub sparse_kernel_cache: SparseIntegralKernelCache,
    pub mulliken_projection_cache: MullikenProjectionCache,
    pub h0_matrix: ScfH0Storage,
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
    gxtb_pre_scf_components: Option<Arc<GxtbPreparedPreScfComponents>>,
    gxtb_model: Option<GxtbModel>,
    gxtb_model_cache: Option<GxtbModelCache>,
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

    /// Install paper-level pre-SCF g-xTB components for the next SCF prepare.
    ///
    /// When present, the SCF geometry consumes the prepared SI Eq. 15/SI Eq. 62
    /// one-electron matrix `H_EHT + H_ACP` instead of the generic bare H0
    /// matrix. Callers still pass the same H0-adapted q-vSZP basis and internal
    /// CN vector so the runtime can validate AO ordering and CN consistency.
    pub(crate) fn set_gxtb_pre_scf_components(
        &mut self,
        components: Option<Arc<GxtbPreparedPreScfComponents>>,
    ) {
        self.gxtb_pre_scf_components = components;
    }

    #[cfg(test)]
    pub(crate) fn gxtb_pre_scf_components(&self) -> Option<&GxtbPreparedPreScfComponents> {
        self.gxtb_pre_scf_components.as_deref()
    }

    pub(crate) fn shared_gxtb_pre_scf_components(
        &self,
    ) -> Option<Arc<GxtbPreparedPreScfComponents>> {
        self.gxtb_pre_scf_components.as_ref().map(Arc::clone)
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

    pub(crate) fn update_gxtb_dispersion_cache(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<()> {
        let dispersion = self.gxtb_dispersion.as_ref().ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB SCF preparation did not install its binary-wired D4 object".to_string(),
            )
        })?;
        dispersion.update(structure, cache)
    }

    pub(crate) fn borrow_parts(
        &mut self,
    ) -> (
        Option<&[Real]>,
        Option<&[Real]>,
        Option<&Multipole>,
        Option<&ThirdOrderInteraction>,
        Option<&ScfGeometryCache>,
        Option<&mut ShellCoulombCache>,
        Option<&GxtbAnisotropicElectrostatics>,
        Option<&mut GxtbShellTbRuntime>,
        Option<&GxtbSpinPolarization>,
        Option<&GxtbPreparedPreScfComponents>,
        Option<&GxtbModel>,
        Option<&mut GxtbModelCache>,
        Option<&mut dyn DenseFockContribution>,
        Option<&dyn DispersionType>,
        Option<&mut ContainerCache>,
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
            gxtb_pre_scf_components,
            gxtb_model,
            gxtb_model_cache,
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
            gxtb_pre_scf_components.as_deref(),
            gxtb_model.as_ref(),
            gxtb_model_cache.as_mut(),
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
                // `ref/tblite/src/tblite/cutoff.f90::get_translations` and
                // `adjlist.f90` establish that periodic real-space consumers
                // operate on the shared lattice-image topology.  The g-xTB
                // pre-SCF state already owns that source-backed translation
                // set.  Reusing the molecular zero-image constructor here
                // made the normal SCF TB3 energy/potential discontinuous when
                // an atom crossed a cell face, while the derivative runtime
                // correctly used the explicit images.
                self.gxtb_shell_tb_runtime = Some(match self.gxtb_pre_scf_components.as_ref() {
                    Some(components) => GxtbShellTbRuntime::from_gxtb_tables_with_translations(
                        structure,
                        basis,
                        cn,
                        components.state.translations(),
                    )?,
                    None if structure.periodic == PeriodicBoundary::None => {
                        GxtbShellTbRuntime::from_gxtb_tables(structure, basis, cn)?
                    }
                    None => {
                        return Err(Error::InvalidInput(
                            "periodic g-xTB SCF requires shared pre-SCF lattice translations"
                                .to_string(),
                        ));
                    }
                });
                self.gxtb_aes = Some(
                    GxtbAnisotropicElectrostatics::from_gxtb_tables_with_coordination_numbers(
                        structure, cn,
                    )?,
                );
                self.gxtb_spin_polarization =
                    Some(GxtbSpinPolarization::from_gxtb_tables(structure, basis)?);
                let model = GxtbModel::from_gxtb_tables(structure)?;
                self.gxtb_model_cache = Some(model.new_cache());
                self.gxtb_model = Some(model);
                self.gxtb_dispersion = Some(D4Dispersion::from_gxtb_binary_wired(structure));
                // SinglepointRuntime owns the one D4 cache used by both the
                // pre-SCF classical evaluation and the prepared SCF hook.
                // Keeping another cache here duplicates the O(N²) D4 geometry
                // and kernel state for the full SCF lifetime.
                self.gxtb_dispersion_cache = None;
                if self.dense_fock_auto_gxtb || self.dense_fock.is_none() {
                    self.dense_fock = Some(Box::new(
                        GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_production_defaults(
                            structure, basis,
                        )?,
                    ));
                    self.dense_fock_auto_gxtb = true;
                }
            } else {
                self.gxtb_aes = None;
                self.gxtb_shell_tb_runtime = None;
                self.gxtb_spin_polarization = None;
                self.gxtb_dispersion = None;
                self.gxtb_dispersion_cache = None;
                self.gxtb_model = None;
                self.gxtb_model_cache = None;
                if self.dense_fock_auto_gxtb {
                    self.dense_fock = None;
                    self.dense_fock_auto_gxtb = false;
                }
            }

            let shell_selfenergy = self.shell_selfenergy.as_deref();
            let geometry = if hamiltonian.is_gxtb() && self.gxtb_pre_scf_components.is_some() {
                self.gxtb_geometry_from_prepared_components(
                    structure,
                    basis,
                    cn.expect("g-xTB CN was validated before geometry preparation"),
                )?
            } else {
                let mut geometry = build_scf_geometry_cache(
                    hamiltonian,
                    basis,
                    structure,
                    cn,
                    shell_selfenergy,
                    Some(&mut self.h0_metadata),
                )?;
                if hamiltonian.is_gxtb() {
                    self.apply_gxtb_pre_scf_one_electron_matrix(
                        &mut geometry,
                        structure,
                        basis,
                        cn.expect("g-xTB CN was validated before geometry preparation"),
                    )?;
                }
                geometry
            };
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
        if let Some(cn) = cn {
            if cn.len() != structure.natoms {
                return Err(Error::InvalidInput(format!(
                    "SCF runtime needs {} coordination numbers, got {}",
                    structure.natoms,
                    cn.len()
                )));
            }
        }
        self.cn_shell.resize(basis.nsh, 0.0);
        let mut offset = 0usize;
        for iat in 0..structure.natoms {
            let cn_i = cn.map(|vals| vals[iat]).unwrap_or(0.0);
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

    fn apply_gxtb_pre_scf_one_electron_matrix(
        &self,
        geometry: &mut ScfGeometryCache,
        structure: &Structure,
        basis: &BasisSet,
        cn: &[Real],
    ) -> Result<()> {
        let Some(components) = self.gxtb_pre_scf_components.as_deref() else {
            return Ok(());
        };
        validate_gxtb_pre_scf_components_for_geometry(components, structure, basis, cn)?;
        let prepared_h0 = &components.one_electron.hamiltonian;
        if prepared_h0.dim() != geometry.h0_matrix.dim() {
            return Err(Error::InvalidInput(format!(
                "g-xTB prepared one-electron matrix dimensions {:?} do not match SCF geometry H0 dimensions {:?}",
                prepared_h0.dim(),
                geometry.h0_matrix.dim()
            )));
        }

        geometry.h0_matrix = ScfH0Storage::GxtbPrepared(
            self.gxtb_pre_scf_components
                .as_ref()
                .expect("validated g-xTB prepared components")
                .clone(),
        );
        Ok(())
    }

    /// Build the normal-basis SCF geometry from the exact integral/H0 bundle
    /// already produced by g-xTB pre-SCF assembly.
    ///
    /// The previous route rebuilt the same normal q-vSZP overlap and multipole
    /// integrals through `build_scf_geometry_cache`, assembled a raw H0 matrix,
    /// and then immediately replaced only that matrix with the prepared g-xTB
    /// result.  The equality test below pins the prepared and rebuilt integral
    /// bundles before this execution-only reuse is enabled.
    fn gxtb_geometry_from_prepared_components(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        cn: &[Real],
    ) -> Result<ScfGeometryCache> {
        let components = self.gxtb_pre_scf_components.as_deref().ok_or_else(|| {
            Error::InvalidInput("g-xTB prepared geometry needs pre-SCF components".to_string())
        })?;
        validate_gxtb_pre_scf_components_for_geometry(components, structure, basis, cn)?;
        if components.scf_integrals.overlap.dim() != (basis.nao(), basis.nao()) {
            return Err(Error::InvalidInput(format!(
                "g-xTB prepared SCF overlap dimensions {:?} do not match basis AO dimensions {}x{}",
                components.scf_integrals.overlap.dim(),
                basis.nao(),
                basis.nao()
            )));
        }
        let prepared_owner = self
            .gxtb_pre_scf_components
            .as_ref()
            .expect("validated g-xTB prepared components")
            .clone();
        let sparse_kernel_cache =
            SparseIntegralKernelCache::from_integrals(&prepared_owner.scf_integrals);
        let mulliken_projection_cache =
            MullikenProjectionCache::from_basis(basis, basis.nsh(), structure.natoms);
        Ok(ScfGeometryCache {
            integrals: ScfIntegralStorage::GxtbPrepared(prepared_owner.clone()),
            sparse_kernel_cache,
            mulliken_projection_cache,
            h0_matrix: ScfH0Storage::GxtbPrepared(prepared_owner),
        })
    }

    #[cfg(test)]
    fn gxtb_dispersion_for_tests(&self) -> Option<&D4Dispersion> {
        self.gxtb_dispersion.as_ref()
    }

    #[cfg(test)]
    fn has_owned_gxtb_dispersion_cache_for_tests(&self) -> bool {
        self.gxtb_dispersion_cache.is_some()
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

fn validate_gxtb_pre_scf_components_for_geometry(
    components: &GxtbPreparedPreScfComponents,
    structure: &Structure,
    basis: &BasisSet,
    cn: &[Real],
) -> Result<()> {
    let expected_atomic_numbers = structure
        .elements
        .iter()
        .map(|element| element.atomic_number() as usize)
        .collect::<Vec<_>>();
    if components.state.atomic_numbers() != expected_atomic_numbers.as_slice() {
        return Err(Error::InvalidInput(
            "g-xTB prepared pre-SCF components do not match the SCF structure atomic numbers"
                .to_string(),
        ));
    }

    let state_cn = components.state.coordination_numbers().internal();
    if state_cn.len() != cn.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB prepared internal CN length {} does not match SCF CN length {}",
            state_cn.len(),
            cn.len()
        )));
    }
    for (iat, (&expected, &actual)) in state_cn.iter().zip(cn.iter()).enumerate() {
        if (expected - actual).abs() > 1.0e-12 {
            return Err(Error::InvalidInput(format!(
                "g-xTB prepared internal CN for atom {iat} ({expected:.16e}) does not match SCF CN ({actual:.16e})"
            )));
        }
    }

    // SCF basis is the normal descriptor q-vSZP (`acp_basis`); H0-adapted CGTO
    // stays on `h0_basis` for EHT assembly only. Layout (shell/AO map) matches.
    let prepared_basis = &components.acp_basis;
    let same_layout = prepared_basis.maxl == basis.maxl
        && prepared_basis.nsh == basis.nsh
        && prepared_basis.nao == basis.nao
        && prepared_basis.nsh_id == basis.nsh_id
        && prepared_basis.nsh_at == basis.nsh_at
        && prepared_basis.nao_sh == basis.nao_sh
        && prepared_basis.iao_sh == basis.iao_sh
        && prepared_basis.ish_at == basis.ish_at
        && prepared_basis.atomic_numbers == basis.atomic_numbers
        && prepared_basis.atom_types == basis.atom_types
        && prepared_basis.sh2type == basis.sh2type
        && prepared_basis.ao2at == basis.ao2at
        && prepared_basis.ao2sh == basis.ao2sh
        && prepared_basis.sh2at == basis.sh2at;
    if !same_layout {
        return Err(Error::InvalidInput(
            "g-xTB prepared normal q-vSZP descriptor basis layout does not match the SCF basis"
                .to_string(),
        ));
    }
    let prepared_dim = components.one_electron.hamiltonian.dim();
    if prepared_dim != (basis.nao(), basis.nao()) {
        return Err(Error::InvalidInput(format!(
            "g-xTB prepared one-electron matrix dimensions {:?} do not match basis AO dimensions {}x{}",
            prepared_dim,
            basis.nao(),
            basis.nao()
        )));
    }
    let component_dims = [
        components.one_electron.h_eht.dim(),
        components.one_electron.h_h1_anisotropy.dim(),
        components.one_electron.h_acp.dim(),
    ];
    let compact_runtime_components = component_dims.iter().all(|dim| *dim == (0, 0));
    if !compact_runtime_components && component_dims.iter().any(|dim| *dim != prepared_dim) {
        return Err(Error::InvalidInput(format!(
            "g-xTB prepared one-electron component dimensions H_EHT={:?}, H_H1_aniso={:?}, H_ACP={:?} do not match Hamiltonian dimensions {:?}",
            component_dims[0],
            component_dims[1],
            component_dims[2],
            prepared_dim
        )));
    }

    Ok(())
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
        let target_nspin = nspin.max(1);
        Self {
            scc_potential: ScfPotentialScratch::new(structure, basis, target_nspin),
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
    pub(crate) trah_sigma_time: Duration,
    pub(crate) trah_sigma_fock_time: Duration,
    /// Dense AO contribution (g-xTB MFX/OFX/KFOCK) evaluated inside the energy
    /// stage. This is the exchange build that also seeds the next Fock cache.
    pub(crate) dense_fock_energy_time: Duration,
    /// Dense AO contribution applied during Fock assembly. In the released
    /// g-xTB topology this normally replays the cache seeded by the energy
    /// stage, so it measures the cache application plus the shell lowering.
    pub(crate) dense_fock_add_time: Duration,
    /// AO Fock channel assembly from `H0`, overlap and the SCC potential,
    /// excluding both the SCC potential build and the dense contribution.
    pub(crate) fock_h0_assembly_time: Duration,
    pub(crate) dense_fock_energy_calls: usize,
    pub(crate) dense_fock_add_calls: usize,
    pub(crate) fock_calls: usize,
    pub(crate) solver_calls: usize,
    pub(crate) trah_sigma_calls: usize,
    pub(crate) trah_sigma_fock_builds: usize,
}

impl ScfTimingSummary {
    pub(crate) fn from_env() -> Option<Self> {
        diagnostic_env_var_os!("TB_DEBUG_SCF_TIMING").map(|_| Self::default())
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
        let trah_sigma_avg_ms = if self.trah_sigma_calls > 0 {
            1_000.0 * self.trah_sigma_time.as_secs_f64() / self.trah_sigma_calls as f64
        } else {
            0.0
        };
        let trah_sigma_fock_avg_ms = if self.trah_sigma_fock_builds > 0 {
            1_000.0 * self.trah_sigma_fock_time.as_secs_f64() / self.trah_sigma_fock_builds as f64
        } else {
            0.0
        };

        eprintln!(
            "DBG_SCF_TIMING iterations={} nspin={} fock_calls={} solver_calls={} trah_sigma_calls={} trah_sigma_fock_builds={} total_loop_ms={:.3}",
            iterations,
            nspin,
            self.fock_calls,
            self.solver_calls,
            self.trah_sigma_calls,
            self.trah_sigma_fock_builds,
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
        eprintln!(
            "DBG_SCF_TIMING_BUCKET name=trah.sigma total_ms={:.3} avg_ms={:.3} pct={:.2}",
            1_000.0 * self.trah_sigma_time.as_secs_f64(),
            trah_sigma_avg_ms,
            Self::pct(self.trah_sigma_time, self.scf_loop_time)
        );
        eprintln!(
            "DBG_SCF_TIMING_BUCKET name=trah.sigma_fock_build total_ms={:.3} avg_ms={:.3} pct={:.2}",
            1_000.0 * self.trah_sigma_fock_time.as_secs_f64(),
            trah_sigma_fock_avg_ms,
            Self::pct(self.trah_sigma_fock_time, self.scf_loop_time)
        );

        let dense_energy_avg_ms = if self.dense_fock_energy_calls > 0 {
            1_000.0 * self.dense_fock_energy_time.as_secs_f64()
                / self.dense_fock_energy_calls as f64
        } else {
            0.0
        };
        eprintln!(
            "DBG_SCF_TIMING_BUCKET name=energy.dense_fock total_ms={:.3} avg_ms={:.3} pct={:.2} calls={}",
            1_000.0 * self.dense_fock_energy_time.as_secs_f64(),
            dense_energy_avg_ms,
            Self::pct(self.dense_fock_energy_time, self.scf_loop_time),
            self.dense_fock_energy_calls
        );
        let energy_other = self
            .energy_time
            .checked_sub(self.dense_fock_energy_time)
            .unwrap_or_default();
        eprintln!(
            "DBG_SCF_TIMING_BUCKET name=energy.other total_ms={:.3} avg_ms={:.3} pct={:.2}",
            1_000.0 * energy_other.as_secs_f64(),
            1_000.0 * energy_other.as_secs_f64() / per_iter,
            Self::pct(energy_other, self.scf_loop_time)
        );
        let dense_add_avg_ms = if self.dense_fock_add_calls > 0 {
            1_000.0 * self.dense_fock_add_time.as_secs_f64() / self.dense_fock_add_calls as f64
        } else {
            0.0
        };
        eprintln!(
            "DBG_SCF_TIMING_BUCKET name=fock.dense_fock_add total_ms={:.3} avg_ms={:.3} pct={:.2} calls={}",
            1_000.0 * self.dense_fock_add_time.as_secs_f64(),
            dense_add_avg_ms,
            Self::pct(self.dense_fock_add_time, self.scf_loop_time),
            self.dense_fock_add_calls
        );
        eprintln!(
            "DBG_SCF_TIMING_BUCKET name=fock.h0_assembly total_ms={:.3} avg_ms={:.3} pct={:.2}",
            1_000.0 * self.fock_h0_assembly_time.as_secs_f64(),
            1_000.0 * self.fock_h0_assembly_time.as_secs_f64() / per_iter,
            Self::pct(self.fock_h0_assembly_time, self.scf_loop_time)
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
    use crate::basis::BasisSet;
    use crate::xtb::gxtb::GxtbModel;
    use crate::xtb::gxtb_shell_tb::GxtbThirdOrderShellTb;
    use mctc::io::{Element, Lattice, PeriodicBoundary};
    use nalgebra::{Matrix3, Point3};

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
    fn prepared_periodic_gxtb_state_routes_shared_translations_into_tb3_runtime() {
        let lattice_length = 8.0;
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.51 * lattice_length, 0.0, 0.0),
            ],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::identity() * lattice_length),
            PeriodicBoundary::Bulk,
        );
        let model = GxtbModel::from_gxtb_tables(&structure).expect("periodic H2 g-xTB model");
        let components = model
            .prepare_periodic_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .expect("periodic H2 pre-SCF components");
        let h0 = CoreHamiltonian::new_gxtb(&structure, &components.h0_basis)
            .expect("periodic H2 g-xTB H0");
        let coulomb = EffectiveCoulomb::from_gfn1();
        let expected_periodic = GxtbThirdOrderShellTb::from_gxtb_tables_with_translations(
            &structure,
            &components.acp_basis,
            components.state.coordination_numbers().internal(),
            components.state.translations(),
        )
        .expect("explicit-image periodic H2 TB3 model");
        let zero_only = GxtbThirdOrderShellTb::from_gxtb_tables(
            &structure,
            &components.acp_basis,
            components.state.coordination_numbers().internal(),
        )
        .expect("zero-only periodic H2 TB3 control");

        let periodic_vs_zero = expected_periodic
            .tau_matrix()
            .iter()
            .zip(zero_only.tau_matrix().iter())
            .map(|(periodic, zero)| (periodic - zero).abs())
            .fold(0.0_f64, Real::max);
        assert!(
            periodic_vs_zero > 1.0e-8,
            "periodic H2 fixture must distinguish explicit-image TB3 from zero-only TB3"
        );

        let mut prepared = PreparedSinglepointScfState::default();
        prepared.set_cn(Some(
            components.state.coordination_numbers().internal().to_vec(),
        ));
        prepared.set_gxtb_pre_scf_components(Some(components.clone().into()));
        prepared
            .prepare(&structure, &components.acp_basis, &h0, &coulomb)
            .expect("prepare periodic H2 SCF runtime");
        let (_, _, _, _, _, _, _, shell_tb, _, _, _, _, _, _, _) = prepared.borrow_parts();
        let runtime_tb3 = shell_tb
            .expect("periodic g-xTB runtime shell TB")
            .third_order();
        let max_error = runtime_tb3
            .tau_matrix()
            .iter()
            .zip(expected_periodic.tau_matrix().iter())
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f64, Real::max);
        assert!(
            max_error <= 1.0e-14,
            "normal periodic g-xTB SCF runtime dropped shared TB3 translations: max tau error={max_error:.16e}"
        );
    }

    #[test]
    fn prepared_gxtb_state_installs_recovered_binary_dispersion_by_default() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = Arc::new(
            model
                .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
                .expect("prepare finite g-xTB pre-SCF components"),
        );
        let basis = components.acp_basis.clone();
        let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).unwrap();
        let coulomb = EffectiveCoulomb::from_gfn1();
        let mut prepared = PreparedSinglepointScfState::default();
        prepared.set_cn(Some(
            components.state.coordination_numbers().internal().to_vec(),
        ));

        prepared
            .prepare(&structure, &basis, &h0, &coulomb)
            .expect("prepare g-xTB state with default binary-parity SCF hooks");

        assert!(
            prepared.gxtb_dispersion_for_tests().is_some(),
            "recovered released-binary D4 dispersion should be installed in the default g-xTB SCF hook"
        );
        assert!(
            !prepared.has_owned_gxtb_dispersion_cache_for_tests(),
            "default g-xTB SCF preparation must not retain a second D4 cache"
        );
    }

    #[test]
    fn prepared_gxtb_state_uses_prescf_one_electron_matrix_for_geometry_h0() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = Arc::new(
            model
                .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
                .expect("prepare finite g-xTB pre-SCF components"),
        );
        let h0 = CoreHamiltonian::new_gxtb(&structure, &components.h0_basis)
            .expect("build g-xTB H0 defaults");
        let coulomb = EffectiveCoulomb::from_gfn1();
        let mut prepared = PreparedSinglepointScfState::default();
        prepared.set_cn(Some(
            components.state.coordination_numbers().internal().to_vec(),
        ));
        prepared.set_gxtb_pre_scf_components(Some(components.clone()));

        prepared
            .prepare(&structure, &components.acp_basis, &h0, &coulomb)
            .expect("prepare g-xTB state with pre-SCF one-electron matrix");

        let acp_max = components
            .one_electron
            .h_acp
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        assert!(
            acp_max > 1.0e-12,
            "water fixture must exercise a non-zero ACP contribution"
        );
        let (_, _, _, _, geometry, _, _, _, _, _, _, _, _, _, _) = prepared.borrow_parts();
        let geometry = geometry.expect("prepared geometry should be available");
        assert!(
            std::ptr::eq::<HamiltonianIntegrals>(&*geometry.integrals, &components.scf_integrals),
            "g-xTB SCF geometry must share the prepared integral bundle"
        );
        assert!(
            std::ptr::eq::<Array2<Real>>(
                &*geometry.h0_matrix,
                &components.one_electron.hamiltonian,
            ),
            "g-xTB SCF geometry must share the prepared one-electron matrix"
        );
        assert_eq!(
            geometry.h0_matrix.dim(),
            components.one_electron.hamiltonian.dim()
        );
        for ((row, col), actual) in geometry.h0_matrix.indexed_iter() {
            let expected = components.one_electron.hamiltonian[[row, col]];
            assert!(
                (*actual - expected).abs() <= 1.0e-14,
                "geometry H0 differs from prepared H_EHT + H_ACP at ({row}, {col}): actual={:.16e}, expected={:.16e}",
                actual,
                expected
            );
        }
        let overlap_error = geometry
            .integrals
            .overlap
            .iter()
            .zip(components.scf_integrals.overlap.iter())
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f64, Real::max);
        let geometry_dipole = geometry
            .integrals
            .materialize_dipole_dense(components.acp_basis.nao());
        let prepared_dipole = components
            .scf_integrals
            .materialize_dipole_dense(components.acp_basis.nao());
        let dipole_error = geometry_dipole
            .iter()
            .flat_map(|matrix| matrix.iter())
            .zip(prepared_dipole.iter().flat_map(|matrix| matrix.iter()))
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f64, Real::max);
        assert!(
            overlap_error <= 1.0e-14 && dipole_error <= 1.0e-14,
            "SCF rebuild differs from prepared normal-basis integrals: overlap={overlap_error:.16e} dipole={dipole_error:.16e}"
        );
    }
}
