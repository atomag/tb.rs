//! Thin tight-binding adapter over the canonical [`dispersion::d4::engine::D4Dispersion`].
//!
//! All numerical D4, D4S, and revD4 kernels live in the `dftd4` crate; this module
//! bridges `tb`'s [`ContainerCache`], [`ElectronicState`], [`PotentialInfo`], and
//! [`Error`] types.

use std::borrow::Cow;

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2, Array3, ArrayView1};

use crate::container::ContainerCache;
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::scf::info::PotentialInfo;

pub(crate) use dispersion::d4::charges::{solve_eeq2019_charges, solve_eeq_charges};
pub use dispersion::d4::damping::{RationalDampingParameters, ScreenedDampingParameters};
pub use dispersion::d4::dispersion::RealspaceCutoff;
pub use dispersion::d4::engine::{
    dispersion_kernel_entry, fill_dispersion_kernel, fill_dispersion_kernel_with_indices,
    D4DebugState, D4DispersionModel, D4SRevFixedChargeDerivativeComponents, D4SRevSourceState,
    DispersionCache, GxtbD4SRevResidentF32, GFN2_D4_DAMPING, GXTB_D4_A1, GXTB_D4_A2, GXTB_D4_ALP,
    GXTB_D4_CUTOFF_CN, GXTB_D4_CUTOFF_DISP2, GXTB_D4_CUTOFF_DISP3, GXTB_D4_S6, GXTB_D4_S8,
    GXTB_D4_S9, GXTB_D4_SCREENING_BETA, GXTB_D4_SCREENING_RS,
};
pub(crate) use dispersion::d4::model::DispersionModel;
pub use dispersion::d4::model::{dzeta, weight_cn, zeta, D4Model, D4QMod, D4SModel};
pub(crate) use dispersion::d4::ncoord::{get_coordination_number, get_coordination_number_d4};
pub use dispersion::d4::RevD4Model;

type EnergyCurvature = (Real, Array1<Real>, Array2<Real>);

const LABEL: &str = "self-consistent DFT-D4 dispersion";

fn map_d4_error(err: dispersion::d4::Error) -> Error {
    match err {
        dispersion::d4::Error::InvalidInput(msg) => Error::InvalidInput(msg),
        dispersion::d4::Error::Numerical(msg) => Error::Numerical(msg),
        dispersion::d4::Error::Shape(e) => Error::InvalidInput(e.to_string()),
        dispersion::d4::Error::Geometry(e) => Error::from(e),
    }
}

fn wavefunction_charge_slice<'a>(wavefunction: &'a ElectronicState, nat: usize) -> Cow<'a, [Real]> {
    let Some(qat) = wavefunction.qat.first() else {
        return Cow::Owned(vec![0.0; nat]);
    };
    if qat.len() != nat {
        return Cow::Owned(vec![0.0; nat]);
    }
    if let Some(slice) = qat.as_slice_memory_order() {
        Cow::Borrowed(slice)
    } else {
        Cow::Owned(qat.iter().copied().collect())
    }
}

fn ensure_cache<'a>(
    structure: &Structure,
    cache: &'a mut ContainerCache,
) -> Result<&'a mut DispersionCache> {
    let need_reset = match cache.raw.as_mut() {
        Some(raw) => match raw.downcast_mut::<DispersionCache>() {
            Some(existing) => existing.cn.len() != structure.natoms,
            None => true,
        },
        None => true,
    };
    if need_reset {
        cache.label = Some(LABEL.to_string());
        cache.raw = Some(Box::new(DispersionCache::new(0)));
    }
    cache
        .raw
        .as_mut()
        .and_then(|raw| raw.downcast_mut::<DispersionCache>())
        .ok_or_else(|| {
            Error::InvalidInput("failed to access D4 dispersion cache container".to_string())
        })
}

fn require_cache<'a>(cache: &'a mut ContainerCache) -> Result<&'a mut DispersionCache> {
    cache
        .raw
        .as_mut()
        .and_then(|raw| raw.downcast_mut::<DispersionCache>())
        .ok_or_else(|| {
            Error::InvalidInput(
                "D4 cache not initialized; call dispersion.update before get_energy/get_potential"
                    .to_string(),
            )
        })
}

/// Self-consistent DFT-D4 / D4S / revD4 dispersion adapter for tight-binding SCF.
#[derive(Debug)]
pub struct D4Dispersion {
    inner: dispersion::d4::D4Dispersion,
}

impl D4Dispersion {
    #[inline]
    pub fn with_cutoff_widths(mut self, widths: [Real; 2]) -> Result<Self> {
        self.inner = self.inner.with_cutoff_widths(widths).map_err(map_d4_error)?;
        Ok(self)
    }

    #[inline]
    pub fn with_cutoff(mut self, cutoff: RealspaceCutoff) -> Result<Self> {
        self.inner = self.inner.with_cutoff(cutoff).map_err(map_d4_error)?;
        Ok(self)
    }

    #[inline]
    pub fn with_variational_atm_derivatives(mut self) -> Self {
        self.inner = self.inner.with_variational_atm_derivatives();
        self
    }

    #[inline]
    pub fn standard(
        structure: &Structure,
        damping: RationalDampingParameters,
        qmod: D4QMod,
    ) -> Self {
        Self {
            inner: dispersion::d4::D4Dispersion::standard(structure, damping, qmod),
        }
    }

    #[inline]
    pub fn smooth(structure: &Structure, damping: RationalDampingParameters, qmod: D4QMod) -> Self {
        Self {
            inner: dispersion::d4::D4Dispersion::smooth(structure, damping, qmod),
        }
    }

    #[inline]
    pub fn revised_smooth(structure: &Structure, damping: RationalDampingParameters) -> Self {
        Self {
            inner: dispersion::d4::D4Dispersion::revised_smooth(structure, damping),
        }
    }

    #[inline]
    pub fn from_gfn2(structure: &Structure) -> Self {
        Self {
            inner: dispersion::d4::D4Dispersion::from_gfn2(structure),
        }
    }

    #[inline]
    pub fn from_gxtb(structure: &Structure) -> Self {
        Self {
            inner: dispersion::d4::D4Dispersion::from_gxtb(structure),
        }
    }

    #[cfg(any(test, feature = "gxtb-audit"))]
    #[doc(hidden)]
    #[inline]
    pub fn from_inactive_released_binary_audit(structure: &Structure) -> Self {
        Self {
            inner: dispersion::d4::D4Dispersion::from_inactive_released_binary_audit(structure),
        }
    }

    #[inline]
    pub const fn model(&self) -> &D4DispersionModel {
        self.inner.model()
    }

    #[inline]
    pub fn standard_model(&self) -> Option<&D4Model> {
        self.inner.standard_model()
    }

    #[inline]
    pub const fn damping(&self) -> RationalDampingParameters {
        self.inner.damping()
    }

    #[inline]
    pub(crate) fn lattice_kernel_parameters(&self) -> ([[f32; 4]; 2], [f32; 2], f32) {
        self.inner.lattice_kernel_parameters()
    }

    #[inline]
    pub const fn cutoff(&self) -> RealspaceCutoff {
        self.inner.cutoff()
    }

    #[inline]
    pub fn rebuilt_for_geometry(&self, structure: &Structure) -> Result<Self> {
        Ok(Self {
            inner: self
                .inner
                .rebuilt_for_geometry(structure)
                .map_err(map_d4_error)?,
        })
    }

    #[inline]
    pub fn variable_info(&self) -> PotentialInfo {
        PotentialInfo::atom_resolved()
    }

    pub fn update(&self, structure: &Structure, cache: &mut ContainerCache) -> Result<()> {
        let d4_cache = ensure_cache(structure, cache)?;
        self.inner.update(structure, d4_cache).map_err(map_d4_error)
    }

    pub(crate) fn update_for_request(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
        derivatives: bool,
    ) -> Result<()> {
        let d4_cache = ensure_cache(structure, cache)?;
        self.inner
            .update_for_request(structure, d4_cache, derivatives)
            .map_err(map_d4_error)
    }

    pub fn non_scf_energy(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<Real> {
        let d4_cache = ensure_cache(structure, cache)?;
        self.inner
            .non_scf_energy(structure, d4_cache)
            .map_err(map_d4_error)
    }

    pub fn non_scf_energies(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<Array1<Real>> {
        let d4_cache = ensure_cache(structure, cache)?;
        self.inner
            .non_scf_energies(structure, d4_cache)
            .map_err(map_d4_error)
    }

    pub fn non_scf_energy_atomwise(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<(Real, Array1<Real>)> {
        let d4_cache = ensure_cache(structure, cache)?;
        self.inner
            .non_scf_energy_atomwise(structure, d4_cache)
            .map_err(map_d4_error)
    }

    pub(crate) fn non_scf_energy_atomwise_prepared(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<(Real, Array1<Real>)> {
        let d4_cache = require_cache(cache)?;
        self.inner
            .non_scf_energy_atomwise_prepared(structure, d4_cache)
            .map_err(map_d4_error)
    }

    pub fn non_scf_gradient_sigma(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<(Array2<Real>, Array2<Real>)> {
        let d4_cache = ensure_cache(structure, cache)?;
        self.inner
            .non_scf_gradient_sigma(structure, d4_cache)
            .map_err(map_d4_error)
    }

    pub fn non_scf_full(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<(Real, Array2<Real>, Array2<Real>)> {
        let d4_cache = ensure_cache(structure, cache)?;
        self.inner
            .non_scf_full(structure, d4_cache)
            .map_err(map_d4_error)
    }

    pub fn non_scf_full_atomwise(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<(Real, Array1<Real>, Array2<Real>, Array2<Real>)> {
        let d4_cache = ensure_cache(structure, cache)?;
        self.inner
            .non_scf_full_atomwise(structure, d4_cache)
            .map_err(map_d4_error)
    }

    pub(crate) fn non_scf_full_atomwise_prepared(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<(Real, Array1<Real>, Array2<Real>, Array2<Real>)> {
        let d4_cache = require_cache(cache)?;
        self.inner
            .non_scf_full_atomwise_prepared(structure, d4_cache)
            .map_err(map_d4_error)
    }

    pub fn scf_energy(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
    ) -> Result<Real> {
        let d4_cache = require_cache(cache)?;
        let q = wavefunction_charge_slice(wavefunction, structure.natoms);
        self.inner
            .scf_energy(structure, d4_cache, q.as_ref())
            .map_err(map_d4_error)
    }

    pub fn accumulate_scf_energy(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
        energy: &mut Real,
    ) -> Result<()> {
        let d4_cache = require_cache(cache)?;
        let q = wavefunction_charge_slice(wavefunction, structure.natoms);
        self.inner
            .accumulate_scf_energy(structure, d4_cache, q.as_ref(), energy)
            .map_err(map_d4_error)
    }

    pub fn scf_energies(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
    ) -> Result<Array1<Real>> {
        let d4_cache = require_cache(cache)?;
        let q = wavefunction_charge_slice(wavefunction, structure.natoms);
        self.inner
            .scf_energies(structure, d4_cache, q.as_ref())
            .map_err(map_d4_error)
    }

    pub fn scf_gradient(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
    ) -> Result<Array2<Real>> {
        let d4_cache = require_cache(cache)?;
        let q = wavefunction_charge_slice(wavefunction, structure.natoms);
        self.inner
            .scf_gradient(structure, d4_cache, q.as_ref())
            .map_err(map_d4_error)
    }

    pub fn accumulate_scf_gradient_sigma(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
    ) -> Result<()> {
        let d4_cache = require_cache(cache)?;
        let q = wavefunction_charge_slice(wavefunction, structure.natoms);
        self.inner
            .accumulate_scf_gradient_sigma(structure, d4_cache, q.as_ref(), gradient, sigma)
            .map_err(map_d4_error)
    }

    pub fn scf_gradient_sigma(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
    ) -> Result<(Array2<Real>, Array2<Real>)> {
        let d4_cache = require_cache(cache)?;
        let q = wavefunction_charge_slice(wavefunction, structure.natoms);
        self.inner
            .scf_gradient_sigma(structure, d4_cache, q.as_ref())
            .map_err(map_d4_error)
    }

    pub fn accumulate_scf_gradient_sigma_response(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
        base_wavefunction: &ElectronicState,
        response_wavefunction: &ElectronicState,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
    ) -> Result<()> {
        let d4_cache = require_cache(cache)?;
        let q = wavefunction_charge_slice(base_wavefunction, structure.natoms);
        let dq = wavefunction_charge_slice(response_wavefunction, structure.natoms);
        self.inner
            .accumulate_scf_gradient_sigma_response(
                structure,
                d4_cache,
                q.as_ref(),
                dq.as_ref(),
                gradient,
                sigma,
            )
            .map_err(map_d4_error)
    }

    pub fn scf_potential(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
    ) -> Result<Array1<Real>> {
        let d4_cache = require_cache(cache)?;
        let q = wavefunction_charge_slice(wavefunction, structure.natoms);
        self.inner
            .scf_potential(structure, d4_cache, q.as_ref())
            .map_err(map_d4_error)
    }

    pub fn accumulate_scf_potential(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &ElectronicState,
        potential: &mut Array1<Real>,
    ) -> Result<()> {
        let d4_cache = require_cache(cache)?;
        let q = wavefunction_charge_slice(wavefunction, structure.natoms);
        self.inner
            .accumulate_scf_potential(structure, d4_cache, q.as_ref(), potential)
            .map_err(map_d4_error)
    }

    pub fn accumulate_scf_potential_response(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
        base_wavefunction: &ElectronicState,
        response_wavefunction: &ElectronicState,
        potential: &mut Array1<Real>,
    ) -> Result<()> {
        let d4_cache = require_cache(cache)?;
        let q = wavefunction_charge_slice(base_wavefunction, structure.natoms);
        let dq = wavefunction_charge_slice(response_wavefunction, structure.natoms);
        self.inner
            .accumulate_scf_potential_response(
                structure,
                d4_cache,
                q.as_ref(),
                dq.as_ref(),
                potential,
            )
            .map_err(map_d4_error)
    }

    pub fn d4srev_source_state_from_charge(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
        q: &Array1<Real>,
    ) -> Result<D4SRevSourceState> {
        let d4_cache = ensure_cache(structure, cache)?;
        self.inner
            .d4srev_source_state_from_charge(structure, d4_cache, q)
            .map_err(map_d4_error)
    }

    #[cfg(feature = "webgpu")]
    pub(crate) fn prepare_d4srev_resident_f32(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<GxtbD4SRevResidentF32> {
        let d4_cache = ensure_cache(structure, cache)?;
        self.inner
            .prepare_d4srev_resident_f32(structure, d4_cache)
            .map_err(map_d4_error)
    }

    pub fn d4srev_coordination_numbers(&self, structure: &Structure) -> Result<Array1<Real>> {
        self.inner
            .d4srev_coordination_numbers(structure)
            .map_err(map_d4_error)
    }

    pub fn d4srev_two_body_energy_from_charge_and_coordination(
        &self,
        structure: &Structure,
        q: &Array1<Real>,
        coordination_numbers: &Array1<Real>,
    ) -> Result<Real> {
        self.inner
            .d4srev_two_body_energy_from_charge_and_coordination(
                structure,
                q,
                coordination_numbers,
            )
            .map_err(map_d4_error)
    }

    pub fn d4srev_fixed_charge_derivative_components(
        &self,
        structure: &Structure,
        q: &Array1<Real>,
    ) -> Result<D4SRevFixedChargeDerivativeComponents> {
        self.inner
            .d4srev_fixed_charge_derivative_components(structure, q)
            .map_err(map_d4_error)
    }

    pub fn debug_state_from_charge(
        &self,
        structure: &Structure,
        cache: &mut ContainerCache,
        q: &Array1<Real>,
    ) -> Result<D4DebugState> {
        let d4_cache = ensure_cache(structure, cache)?;
        self.inner
            .debug_state_from_charge(structure, d4_cache, q)
            .map_err(map_d4_error)
    }

    pub fn rev_nuclear_curvature(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        charge_first: &Array2<Real>,
        charge_second: &Array3<Real>,
    ) -> Result<[EnergyCurvature; 2]> {
        self.inner
            .rev_nuclear_curvature(structure, charges, charge_first, charge_second)
            .map_err(map_d4_error)
    }

    pub(crate) fn rev_nuclear_response(
        &self,
        structure: &Structure,
        charges: &Array1<Real>,
        charge_first: &Array2<Real>,
        raman: Option<([ArrayView1<'_, Real>; 3], &mut Array2<Real>, &mut Array2<Real>)>,
        hessian_requested: bool,
        charge_curvature: impl FnOnce(ArrayView1<'_, Real>, &mut Array2<Real>) -> Result<()>,
    ) -> Result<(
        Option<[EnergyCurvature; 2]>,
        Array1<Real>,
        Array2<Real>,
        Array2<Real>,
    )> {
        let mut callback_error: Option<Error> = None;
        let outcome = self.inner.rev_nuclear_response(
            structure,
            charges,
            charge_first,
            raman,
            hessian_requested,
            |weights, hessian| match charge_curvature(weights, hessian) {
                Ok(()) => Ok(()),
                Err(err) => {
                    callback_error = Some(err);
                    Err(dispersion::d4::Error::InvalidInput("callback failed".into()))
                }
            },
        );
        if let Some(err) = callback_error {
            return Err(err);
        }
        outcome.map_err(map_d4_error)
    }
}
