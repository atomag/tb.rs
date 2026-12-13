//! Analytic fixed-geometry Fock response of the native closed-shell g-xTB model.
//!
//! # Derivation
//!
//! The restricted physical Fock is `F[P] = H0 + L[V(q(P))] + K[P]`:
//!
//! * `H0` (EEHT, static H1, ACP) is density independent;
//! * `q(P) = (qsh, qat, dipoles, quadrupoles)` is the affine Mulliken map
//!   (`q = q_ref - pop(P)` for shell/atom charges, linear for multipoles), so its
//!   tangent is `q(dP) - q(0)`;
//! * `V = dE_SCC/dq` is the SCC potential and `L` the linear AO lowering with the
//!   overlap/multipole integrals. The tangent is `L[dV]`, `dV = (d2E/dq dq) dq` with
//!   analytic second derivatives: TB1 (erf gate, `f''`), TB2 (linear), TB3
//!   (`dV_i = 2 dq_i g_i u_i + 2 q_i g_i du_i + (2/3) sum_j tau_ji g_j q_j dq_j`), TB4
//!   (`dV_i = g_i q_i^2 dq_i/2`), AES (homogeneous quadratic, so linear potential),
//!   charge repulsion (`E = Z^T M Z / 2`, `dV_i = Z'' dq_i (MZ)_i + Z'_i (M(Z' dq))_i`),
//!   and D4S-rev (`E = n^T K n / 2`, `n = a + b tanh(c q + d)`);
//! * `K[P]` is the released exclusive KFOCK exchange. Its AO cache is linear in `P` at
//!   fixed shell charges, the one-center tensor is affine in the shell charges, and the
//!   shell response is a homogeneous quadratic form in `P`; with `q` linear in `P`,
//!   `K[P] = K1(P) + K2(P, P)`. Its tangent is the exact polarization
//!   `(K[P + dP] - K[P - dP])/2` through the production kernel (no step size, no
//!   truncation error; conditional on the degree bound, which the tests assert). Hand
//!   derivation of the recovered KFOCK kernels is deferred.
//!
//! The collinear spin term has no restricted charge-channel response.

use super::*;
use crate::properties::MolecularPolarizability;
pub use crate::xtb::h0::GxtbCartesianDerivativeComponent;
pub use crate::xtb::singlepoint::{
    GxtbExchangeMixedDerivative, GxtbPotentialAndExchangeMixedDerivative,
    GxtbPotentialSectorMixedDerivative, GxtbTbAesMixedDerivative,
};
use crate::xtb::singlepoint::{
    xtb_gxtb_explicit_nuclear_derivative_contraction_unrestricted_with_runtime,
    xtb_gxtb_explicit_nuclear_derivative_contraction_with_runtime,
    xtb_gxtb_fock_jvp_unrestricted_with_runtime, xtb_gxtb_fock_jvp_with_runtime,
    xtb_gxtb_potential_and_exchange_mixed_derivative_unrestricted_with_runtime,
    xtb_gxtb_potential_and_exchange_mixed_derivative_with_runtime,
    xtb_gxtb_shell_preconditioner_kernels_with_runtime,
    xtb_gxtb_unit_field_ao_lowering_gradient_with_runtime,
    xtb_gxtb_unit_field_focks_with_runtime, GxtbFockJvpSectors,
};
use ndarray::Array1;

/// Reusable closed-shell Fock Jacobian operator `dF[P]/dP` at one AO density.
///
/// The operator borrows its calculation, so geometry cannot change while it is
/// alive. The reference density is not required to be an SCF solution: the
/// Jacobian of the physical Fock at an arbitrary symmetric `P` is returned.
pub struct GxtbFockResponse<'a> {
    calc: &'a GxtbCalculation,
    wfn: ElectronicState,
    options: ScfOptions,
    pub(in crate::xtb::gxtb) runtime: SinglepointExecutionRuntime,
}

impl GxtbCalculation {
    fn fock_response_runtime(
        &self,
        _geometry: &std::sync::Arc<super::super::PreparedSystem>,
    ) -> SinglepointExecutionRuntime {
        #[allow(unused_mut)]
        let mut runtime = SinglepointExecutionRuntime::for_session();
        #[cfg(feature = "webgpu")]
        if self.system.prepared_structure().periodic == mctc::io::PeriodicBoundary::None
            && self.method.execution().scf.uses_resident_scf()
        {
            // The host derivative checks its charges against the forward solution.
            // Keep the density ledger through all three field directions.
            runtime.response_geometry = Some(std::sync::Arc::clone(_geometry));
        } else if let Some(context) = self.work.gxtb_preparation_context() {
            runtime.webgpu = Some(context.fork_session());
        }
        runtime
    }

    /// Install the projected density and Mulliken moments for one response call.
    /// Restore the accepted SCF reference on success, error, or unwind.
    pub(in crate::xtb::gxtb) fn with_response_density<T>(
        &mut self,
        density: Vec<Array2<Real>>,
        run: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let structure = self.system.prepared_structure();
        let prepared = self
            .system
            .prepared_components(structure, super::super::ResponseLevel::Energy)?
            .ok_or_else(|| Error::InvalidInput("missing response geometry".into()))?;
        let integrals = if prepared.scf_integrals.overlap.is_empty() {
            &self
                .density_component_geometry(&self.method.model_for_structure(structure)?)?
                .scf_integrals
        } else {
            &prepared.scf_integrals
        };
        use crate::electronic::integrals::{MullikenProjectionCache, SparseIntegralKernelCache};
        let sparse = SparseIntegralKernelCache::from_integrals(integrals);
        let map = MullikenProjectionCache::from_basis(
            &prepared.acp_basis,
            prepared.acp_basis.nsh,
            structure.natoms,
        );
        let accepted = self
            .state()?
            .ok_or_else(|| Error::InvalidInput("missing response density".into()))?;
        let mut reference = super::fixed_curvature::moment_buffers(
            &prepared.acp_basis, structure.natoms, accepted.nspin,
        );
        reference.n0sh.clone_from(&accepted.n0sh);
        reference.density = density;
        reference.refresh_mulliken_channels_from_integrals_precomputed(integrals, &sparse, &map);
        let state = self.state.get_mut().expect("accepted state");
        let mut swap = |state: &mut ElectronicState| {
            std::mem::swap(&mut state.density, &mut reference.density);
            std::mem::swap(&mut state.qat, &mut reference.qat);
            std::mem::swap(&mut state.qsh, &mut reference.qsh);
            std::mem::swap(&mut state.dpat, &mut reference.dpat);
            std::mem::swap(&mut state.qpat, &mut reference.qpat);
        };
        swap(state);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(self)));
        swap(self.state.get_mut().expect("accepted state"));
        result.unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    }

    /// A derivative runtime borrows the accepted interaction geometry for this call.
    pub(in crate::xtb::gxtb) fn with_response_interactions<T>(
        &mut self, run: impl FnOnce(&Self, &mut crate::container::ContainerCache) -> Result<T>,
    ) -> Result<T> {
        let mut cache=std::mem::take(self.work.interaction_cache_mut());
        let result=run(self,&mut cache);
        *self.work.interaction_cache_mut()=cache;
        result
    }

    /// Build the analytic Fock Jacobian operator at the restricted AO density `density`.
    ///
    /// Scope: closed shell, molecule or 3D periodic Gamma point, with supported
    /// quadratic charge interactions. The geometry supplies the same integrals and
    /// lattice-summed potential kernels as the Fock.
    pub fn fock_response(
        &self,
        density: &Array2<Real>,
        options: &ScfOptions,
    ) -> Result<GxtbFockResponse<'_>> {
        self.require_gamma_state()?;
        let structure = self.system.prepared_structure();
        if !self.system.interactions.supports_quadratic_charge()
            || self.system.dispersion_kind() != crate::disp::DispersionKind::D4
            || !matches!(
                structure.periodic,
                mctc::io::PeriodicBoundary::None | mctc::io::PeriodicBoundary::Bulk
            )
        {
            return Err(Error::InvalidInput(
                "analytic Fock response requires molecular or 3D periodic Gamma-point g-xTB with supported quadratic charge interactions"
                    .into(),
            ));
        }
        let n = self.nao();
        if density.dim() != (n, n) || density.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidInput("invalid reference density".into()));
        }
        let model = self.method.model_for_structure(structure)?;
        let prepared = self
            .system
            .prepared_components(structure, super::super::ResponseLevel::Energy)?
            .ok_or_else(|| Error::InvalidInput("response workspace has no prepared geometry".into()))?;
        let geometry = if !prepared.scf_integrals.overlap.is_empty() {
            &prepared
        } else {
            self.density_component_geometry(&model)?
        };
        let wfn = model.fixed_density_wavefunction_from_density_channels(
            structure,
            &geometry.acp_basis,
            &geometry.scf_integrals,
            std::slice::from_ref(density),
        )?;
        if wfn.nspin.max(1) != 1 {
            return Err(Error::InvalidInput("analytic Fock response is closed-shell only".into()));
        }
        let mut resp_options = self.options(options);
        resp_options.include_stabilizers = false;
        resp_options.gxtb_execution = crate::xtb::gxtb::scf::ExecutionPolicy::cpu_reference();
        Ok(GxtbFockResponse {
            calc: self,
            wfn,
            options: resp_options,
            runtime: self.fock_response_runtime(geometry),
        })
    }
}

impl GxtbFockResponse<'_> {
    /// Reference-density Mulliken/multipole state used by the operator.
    pub fn state(&self) -> &ElectronicState {
        &self.wfn
    }

    pub(in crate::xtb::gxtb) fn apply_sectors(
        &mut self,
        d_density: &Array2<Real>,
        sectors: GxtbFockJvpSectors,
    ) -> Result<(Array2<Real>, Array1<Real>)> {
        xtb_gxtb_fock_jvp_with_runtime(
            self.calc.system.prepared_structure(),
            &self.calc.system,
            &self.wfn,
            d_density,
            &self.options,
            sectors,
            &mut self.runtime,
        )
    }

    /// Physical restricted Fock `F[P]` at the reference density.
    pub fn fock(&mut self) -> Result<Array2<Real>> {
        let mut focks = crate::xtb::singlepoint::xtb_gxtb_fixed_density_focks_with_runtime(
            self.calc.system.prepared_structure(),
            &self.calc.system,
            &self.wfn,
            &self.options,
            &mut self.runtime,
        )?;
        Ok(focks.remove(0))
    }

    /// AO overlap matrix of the prepared geometry.
    pub fn overlap(&self) -> Result<Array2<Real>> {
        Ok(self.calc.overlap()?.clone())
    }

    /// Number of doubly occupied orbitals implied by the reference density (`Tr[P S]/2`).
    pub fn n_occupied(&self) -> Result<usize> {
        let s = self.overlap()?;
        let electrons = (&self.wfn.density[0] * &s).sum();
        let nocc = (electrons / 2.0).round();
        if (electrons - 2.0 * nocc).abs() > 1e-3 {
            return Err(Error::InvalidInput(format!(
                "reference density has {electrons} electrons; closed-shell response needs an even integer count"
            )));
        }
        Ok(nocc as usize)
    }

    /// Exact `dF[P] . dP` for a symmetric AO density change (Hartree per unit dP).
    pub fn apply(&mut self, d_density: &Array2<Real>) -> Result<Array2<Real>> {
        self.apply_sectors(d_density, GxtbFockJvpSectors::ALL).map(|(f,_)|f)
    }

    /// Evaluate the exact potential-sector and dense-exchange mixed derivative `T_a`
    /// and H0/Pulay/q-vSZP ladder handoffs for differentiating `Tr[D_F . F[P_0, R]]`
    /// with respect to `R` at fixed `(P_0, D_F)`.
    pub fn potential_and_exchange_mixed_derivative(
        &mut self,
        d_density: &Array2<Real>,
    ) -> Result<GxtbPotentialAndExchangeMixedDerivative> {
        xtb_gxtb_potential_and_exchange_mixed_derivative_with_runtime(
            self.calc.system.prepared_structure(),
            &self.calc.system,
            &self.wfn,
            d_density,
            &self.options,
            &mut self.runtime,
        )
    }

    /// Evaluate the per-component and total potential-sector mixed derivative
    /// `(d^2 E_comp / dq dR) . dq` for weight density `d_density`.
    pub fn potential_sector_mixed_derivative(
        &mut self,
        d_density: &Array2<Real>,
    ) -> Result<GxtbPotentialSectorMixedDerivative> {
        Ok(self
            .potential_and_exchange_mixed_derivative(d_density)?
            .potential_sector)
    }

    /// Evaluate the dense-exchange mixed derivative and ladder handoffs for weight density `d_density`.
    pub fn exchange_mixed_derivative(
        &mut self,
        d_density: &Array2<Real>,
    ) -> Result<GxtbExchangeMixedDerivative> {
        Ok(self
            .potential_and_exchange_mixed_derivative(d_density)?
            .exchange)
    }

    /// Evaluate the complete explicit nuclear derivative contraction
    /// `d/dR|_{P_0, D_F, D_S} (Tr[D_F . F[P_0; R]] + Tr[D_S . S(R)])`.
    pub fn explicit_nuclear_derivative_contraction(
        &mut self,
        d_fock: &Array2<Real>,
        d_overlap: &Array2<Real>,
    ) -> Result<GxtbCartesianDerivativeComponent> {
        xtb_gxtb_explicit_nuclear_derivative_contraction_with_runtime(
            self.calc.system.prepared_structure(),
            &self.calc.system,
            &self.wfn,
            d_fock,
            d_overlap,
            &self.options,
            &mut self.runtime,
        )
    }

    /// Build the three unit electric-field AO Fock perturbation matrices `[F^{F_x}, F^{F_y}, F^{F_z}]`.
    pub fn unit_field_focks(&mut self) -> Result<[Array2<Real>; 3]> {
        xtb_gxtb_unit_field_focks_with_runtime(
            self.calc.system.prepared_structure(),
            &self.calc.system,
            &self.options,
            &mut self.runtime,
        )
    }

    /// Evaluate the explicit AO-integral and q-vSZP basis derivative of `Tr[P_tot . F^{F_beta}(R_0, R)]`.
    pub fn unit_field_ao_lowering_gradient(
        &mut self,
        total_density: &Array2<Real>,
        beta: usize,
    ) -> Result<GxtbCartesianDerivativeComponent> {
        xtb_gxtb_unit_field_ao_lowering_gradient_with_runtime(
            self.calc.system.prepared_structure(),
            &self.calc.system,
            &self.options,
            &mut self.runtime,
            total_density,
            beta,
        )
    }

    /// Assemble the symmetric `(nsh, nsh)` SCC shell-charge Hessian kernel
    /// for Woodbury CPKS preconditioning.
    pub(in crate::xtb::gxtb) fn shell_preconditioner_kernels(&mut self) -> Result<Vec<Array2<Real>>> {
        xtb_gxtb_shell_preconditioner_kernels_with_runtime(
            self.calc.system.prepared_structure(),
            &self.calc.system,
            &self.wfn,
            &self.options,
            1,
            &mut self.runtime,
        )
    }

    /// Basis set of the prepared geometry.
    pub(in crate::xtb::gxtb) fn basis(&self) -> &crate::basis::BasisSet {
        self.calc.basis()
    }

    /// Borrowed AO overlap matrix of the prepared geometry.
    pub(in crate::xtb::gxtb) fn overlap_ref(&self) -> Result<&Array2<Real>> {
        self.calc.overlap()
    }

    #[cfg(test)]
    pub(crate) fn apply_exchange_sector(&mut self, d: &Array2<Real>) -> Result<Array2<Real>> {
        self.apply_sectors(d, GxtbFockJvpSectors { potential: false, exchange: true }).map(|(f,_)|f)
    }
}

impl crate::xtb::gxtb::orbital_response::ClosedShellOrbitalResponse<GxtbFockResponse<'_>> {
    /// Evaluate the total nuclear gradient and virial `dPhi(C(R), eps(R))/dR` for a scalar
    /// functional with canonical-orbital partials `phi_c = dPhi/dC` and `phi_eps = dPhi/d eps`
    /// using a single Z-vector solve followed by the explicit nuclear derivative contraction.
    pub fn nuclear_derivative(
        &mut self,
        phi_c: &Array2<Real>,
        phi_eps: &Array1<Real>,
        options: &crate::xtb::gxtb::orbital_response::CpksOptions,
    ) -> Result<(
        GxtbCartesianDerivativeComponent,
        crate::xtb::gxtb::orbital_response::OrbitalAdjoint,
    )> {
        self.nuclear_derivative_with_fock_and_overlap(phi_c, phi_eps, None, None, options)
    }

    /// Evaluate the total nuclear gradient and virial for a scalar functional with canonical-orbital
    /// partials `phi_c`, `phi_eps` and optional direct AO Fock/overlap partials `phi_fock`, `phi_overlap`.
    pub fn nuclear_derivative_with_fock_and_overlap(
        &mut self,
        phi_c: &Array2<Real>,
        phi_eps: &Array1<Real>,
        phi_fock: Option<&Array2<Real>>,
        phi_overlap: Option<&Array2<Real>>,
        options: &crate::xtb::gxtb::orbital_response::CpksOptions,
    ) -> Result<(
        GxtbCartesianDerivativeComponent,
        crate::xtb::gxtb::orbital_response::OrbitalAdjoint,
    )> {
        let adj = self.adjoint_with_fock_and_overlap(phi_c, phi_eps, phi_fock, phi_overlap, options)?;
        let comp = self
            .jacobian_mut()
            .explicit_nuclear_derivative_contraction(&adj.fock_density, &adj.overlap_density)?;
        Ok((comp, adj))
    }
}

/// Reusable unrestricted (`nspin == 2`) Fock Jacobian operator `dF[P_a, P_b]/d[P_a, P_b]`
/// at one pair of spin-resolved AO densities.
pub struct GxtbUnrestrictedFockResponse<'a> {
    calc: &'a GxtbCalculation,
    wfn: ElectronicState,
    options: ScfOptions,
    pub(in crate::xtb::gxtb) runtime: SinglepointExecutionRuntime,
}

impl GxtbCalculation {
    /// Build the analytic unrestricted Fock Jacobian operator at the spin-resolved AO densities
    /// `density = [P_alpha, P_beta]` for a molecule or 3D periodic Gamma point.
    pub fn unrestricted_fock_response(
        &self,
        density: &[Array2<Real>; 2],
        options: &ScfOptions,
    ) -> Result<GxtbUnrestrictedFockResponse<'_>> {
        self.require_gamma_state()?;
        let structure = self.system.prepared_structure();
        if !self.system.interactions.supports_quadratic_charge()
            || self.system.dispersion_kind() != crate::disp::DispersionKind::D4
            || !matches!(
                structure.periodic,
                mctc::io::PeriodicBoundary::None | mctc::io::PeriodicBoundary::Bulk
            )
        {
            return Err(Error::InvalidInput(
                "analytic unrestricted Fock response requires molecular or 3D periodic Gamma-point g-xTB with supported quadratic charge interactions"
                    .into(),
            ));
        }
        let n = self.nao();
        for s in 0..2 {
            if density[s].dim() != (n, n) || density[s].iter().any(|x| !x.is_finite()) {
                return Err(Error::InvalidInput(
                    "invalid unrestricted reference density".into(),
                ));
            }
        }
        let model = self.method.model_for_structure(structure)?;
        let prepared = self
            .system
            .prepared_components(structure, super::super::ResponseLevel::Energy)?
            .ok_or_else(|| {
                Error::InvalidInput("response workspace has no prepared geometry".into())
            })?;
        let geometry = if !prepared.scf_integrals.overlap.is_empty() {
            &prepared
        } else {
            self.density_component_geometry(&model)?
        };
        let wfn = model.fixed_density_wavefunction_from_density_channels(
            structure,
            &geometry.acp_basis,
            &geometry.scf_integrals,
            density,
        )?;
        if wfn.nspin != 2 {
            return Err(Error::InvalidInput(
                "unrestricted Fock response requires two spin channels".into(),
            ));
        }
        let mut resp_options = self.options(options);
        resp_options.include_stabilizers = false;
        resp_options.gxtb_execution = crate::xtb::gxtb::scf::ExecutionPolicy::cpu_reference();
        Ok(GxtbUnrestrictedFockResponse {
            calc: self,
            wfn,
            options: resp_options,
            runtime: self.fock_response_runtime(geometry),
        })
    }
}

impl GxtbUnrestrictedFockResponse<'_> {
    /// Reference-density Mulliken/multipole state used by the operator.
    pub fn state(&self) -> &ElectronicState {
        &self.wfn
    }

    pub(in crate::xtb::gxtb) fn apply_sectors(
        &mut self,
        d_density: &[Array2<Real>; 2],
        sectors: GxtbFockJvpSectors,
    ) -> Result<([Array2<Real>; 2], Array1<Real>)> {
        xtb_gxtb_fock_jvp_unrestricted_with_runtime(
            self.calc.system.prepared_structure(),
            &self.calc.system,
            &self.wfn,
            d_density,
            &self.options,
            sectors,
            &mut self.runtime,
        )
    }

    /// Physical unrestricted Fock matrices `[F_alpha, F_beta]` at the reference densities.
    pub fn focks(&mut self) -> Result<[Array2<Real>; 2]> {
        let mut focks = crate::xtb::singlepoint::xtb_gxtb_fixed_density_focks_with_runtime(
            self.calc.system.prepared_structure(),
            &self.calc.system,
            &self.wfn,
            &self.options,
            &mut self.runtime,
        )?;
        let f1 = focks.pop().ok_or_else(|| {
            Error::InvalidInput("unrestricted fixed-density Fock missing beta channel".into())
        })?;
        let f0 = focks.pop().ok_or_else(|| {
            Error::InvalidInput("unrestricted fixed-density Fock missing alpha channel".into())
        })?;
        Ok([f0, f1])
    }

    /// AO overlap matrix of the prepared geometry.
    pub fn overlap(&self) -> Result<Array2<Real>> {
        Ok(self.calc.overlap()?.clone())
    }

    /// Exact `dF[P_a, P_b] . [dP_a, dP_b]` for symmetric AO density changes.
    pub fn apply(&mut self, d_density: &[Array2<Real>; 2]) -> Result<[Array2<Real>; 2]> {
        self.apply_sectors(d_density, GxtbFockJvpSectors::ALL).map(|(f,_)|f)
    }

    /// Evaluate the exact potential-sector and dense-exchange mixed derivative `T_a`
    /// and H0/Pulay/q-vSZP ladder handoffs for differentiating `sum_s Tr[D_{Fs} . F_s[P_0, R]]`
    /// with respect to `R` at fixed `(P_0, D_F)`.
    pub fn potential_and_exchange_mixed_derivative(
        &mut self,
        d_density: &[Array2<Real>; 2],
    ) -> Result<GxtbPotentialAndExchangeMixedDerivative> {
        xtb_gxtb_potential_and_exchange_mixed_derivative_unrestricted_with_runtime(
            self.calc.system.prepared_structure(),
            &self.calc.system,
            &self.wfn,
            d_density,
            &self.options,
            &mut self.runtime,
        )
    }

    /// Evaluate the complete explicit nuclear derivative contraction
    /// `d/dR|_{P_0, D_F, D_S} (sum_s Tr[D_{Fs} . F_s[P_0; R]] + Tr[D_S . S(R)])`.
    pub fn explicit_nuclear_derivative_contraction(
        &mut self,
        d_fock: &[Array2<Real>; 2],
        d_overlap: &Array2<Real>,
    ) -> Result<GxtbCartesianDerivativeComponent> {
        xtb_gxtb_explicit_nuclear_derivative_contraction_unrestricted_with_runtime(
            self.calc.system.prepared_structure(),
            &self.calc.system,
            &self.wfn,
            d_fock,
            d_overlap,
            &self.options,
            &mut self.runtime,
        )
    }

    /// Assemble the symmetric `(nsh, nsh)` SCC shell-charge and spin Hessian kernels
    /// for Woodbury CPKS preconditioning.
    pub(in crate::xtb::gxtb) fn shell_preconditioner_kernels(&mut self) -> Result<Vec<Array2<Real>>> {
        xtb_gxtb_shell_preconditioner_kernels_with_runtime(
            self.calc.system.prepared_structure(),
            &self.calc.system,
            &self.wfn,
            &self.options,
            2,
            &mut self.runtime,
        )
    }

    /// Build the three unit electric-field AO Fock perturbation matrices `[F^{F_x}, F^{F_y}, F^{F_z}]`.
    pub fn unit_field_focks(&mut self) -> Result<[Array2<Real>; 3]> {
        xtb_gxtb_unit_field_focks_with_runtime(
            self.calc.system.prepared_structure(),
            &self.calc.system,
            &self.options,
            &mut self.runtime,
        )
    }

    /// Evaluate the explicit AO-integral and q-vSZP basis derivative of `Tr[P_tot . F^{F_beta}(R_0, R)]`.
    pub fn unit_field_ao_lowering_gradient(
        &mut self,
        total_density: &Array2<Real>,
        beta: usize,
    ) -> Result<GxtbCartesianDerivativeComponent> {
        xtb_gxtb_unit_field_ao_lowering_gradient_with_runtime(
            self.calc.system.prepared_structure(),
            &self.calc.system,
            &self.options,
            &mut self.runtime,
            total_density,
            beta,
        )
    }
}

impl GxtbCalculation {
    fn compute_analytical_polarizability_and_dipole_derivatives(
        &mut self,
        options: &ScfOptions,
        need_dipole_derivatives: bool,
    ) -> Result<(MolecularPolarizability, Option<Array2<Real>>)> {
        self.require_gamma_state()?;
        if self.system.structure.periodic != mctc::io::PeriodicBoundary::None {
            return Err(Error::UnsupportedProperty(
                "molecular polarizability and dipole derivatives are unavailable for periodic systems"
                    .into(),
            ));
        }
        if self.last_total_energy().is_none() || self.state()?.is_none() {
            let res = self.energy(options)?;
            if !res.convergence.converged {
                return Err(Error::Numerical(
                    "SCF did not converge for analytical polarizability/dipole derivatives".into(),
                ));
            }
        }
        let (polarizability, derivatives) =
            self.molecular_field_response(options, need_dipole_derivatives)?;
        Ok((polarizability, need_dipole_derivatives.then_some(derivatives)))
    }

    /// Compute the static molecular dipole polarizability tensor analytically via coupled-perturbed /
    /// Z-vector orbital response (3 linear solves, no finite-field SCF runs), supporting both
    /// closed-shell (`nspin == 1`) and spin-unrestricted (`nspin == 2`) references.
    pub fn polarizability(
        &mut self,
        options: &ScfOptions,
    ) -> Result<MolecularPolarizability> {
        Ok(self
            .compute_analytical_polarizability_and_dipole_derivatives(options, false)?
            .0)
    }

    /// Compute the analytical Cartesian dipole moment derivatives `d mu_beta / d R_{A,alpha}`
    /// with shape `(3 * natoms, 3)` in atomic units ($e$), supporting both closed-shell
    /// (`nspin == 1`) and spin-unrestricted (`nspin == 2`) references.
    pub fn analytical_dipole_derivatives(&mut self, options: &ScfOptions) -> Result<Array2<Real>> {
        if self.structure().periodic == mctc::io::PeriodicBoundary::None
            && self.supports_nuclear_hessian(options)
        {
            return self.nuclear_dipole_derivatives(options).map(|(_, dipole)| dipole);
        }
        Ok(self
            .compute_analytical_polarizability_and_dipole_derivatives(options, true)?
            .1
            .expect("requested dipole derivatives"))
    }

    /// Jointly compute the static molecular polarizability tensor and the analytical Cartesian
    /// dipole derivatives `(3 * natoms, 3)` from the same 3 Z-vector solves.
    pub fn analytical_polarizability_and_dipole_derivatives(
        &mut self,
        options: &ScfOptions,
    ) -> Result<(MolecularPolarizability, Array2<Real>)> {
        let (pol, dmu) =
            self.compute_analytical_polarizability_and_dipole_derivatives(options, true)?;
        Ok((pol, dmu.expect("requested dipole derivatives")))
    }
}

impl
    crate::xtb::gxtb::orbital_response::UnrestrictedOrbitalResponse<
        GxtbUnrestrictedFockResponse<'_>,
    >
{
    /// Evaluate the total nuclear gradient and virial `dPhi(C_s(R), eps_s(R))/dR` for a scalar
    /// functional with canonical-orbital partials `phi_c = [dPhi/dC_a, dPhi/dC_b]` and
    /// `phi_eps = [dPhi/d eps_a, dPhi/d eps_b]` using a single coupled Z-vector solve followed
    /// by the explicit unrestricted nuclear derivative contraction.
    pub fn nuclear_derivative(
        &mut self,
        phi_c: &[Array2<Real>; 2],
        phi_eps: &[Array1<Real>; 2],
        options: &crate::xtb::gxtb::orbital_response::CpksOptions,
    ) -> Result<(
        GxtbCartesianDerivativeComponent,
        crate::xtb::gxtb::orbital_response::UnrestrictedOrbitalAdjoint,
    )> {
        self.nuclear_derivative_with_fock_and_overlap(phi_c, phi_eps, None, None, options)
    }

    /// Evaluate the total nuclear gradient and virial for a scalar functional with canonical-orbital
    /// partials `phi_c`, `phi_eps` and optional direct AO Fock/overlap partials `phi_fock`, `phi_overlap`.
    pub fn nuclear_derivative_with_fock_and_overlap(
        &mut self,
        phi_c: &[Array2<Real>; 2],
        phi_eps: &[Array1<Real>; 2],
        phi_fock: Option<&[Array2<Real>; 2]>,
        phi_overlap: Option<&Array2<Real>>,
        options: &crate::xtb::gxtb::orbital_response::CpksOptions,
    ) -> Result<(
        GxtbCartesianDerivativeComponent,
        crate::xtb::gxtb::orbital_response::UnrestrictedOrbitalAdjoint,
    )> {
        let adj = self.adjoint_with_fock_and_overlap(phi_c, phi_eps, phi_fock, phi_overlap, options)?;
        let comp = self
            .jacobian_mut()
            .explicit_nuclear_derivative_contraction(&adj.fock_density, &adj.overlap_density)?;
        Ok((comp, adj))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;

    pub(crate) fn molecule(name: &str) -> (Structure, f64) {
        let (elements, coords, charge): (Vec<Element>, Vec<[f64; 3]>, f64) = match name {
            "H2" => (vec![Element::Hydrogen, Element::Hydrogen], vec![[0.0, 0.0, 0.0], [0.0, 0.0, 1.45]], 0.0),
            "LiH" => (vec![Element::Lithium, Element::Hydrogen], vec![[0.0, 0.0, 0.0], [0.1, 0.0, 3.05]], 0.0),
            "H2O" => (
                vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
                vec![[0.1, 0.2, 0.3], [1.5, 0.1, 0.9], [-0.4, 1.6, -0.1]],
                0.0,
            ),
            "NH3" => (
                vec![Element::Nitrogen, Element::Hydrogen, Element::Hydrogen, Element::Hydrogen],
                vec![[0.0, 0.05, 0.1], [1.95, 0.2, -0.4], [-0.9, 1.5, -0.55], [-0.5, -1.3, -0.95]],
                0.0,
            ),
            "OH-" => (
                vec![Element::Oxygen, Element::Hydrogen],
                vec![[0.0, 0.0, 0.0], [0.1, 0.0, 1.85]],
                -1.0,
            ),
            other => panic!("unknown molecule {other}"),
        };
        let mut s = Structure::new(
            elements,
            coords.iter().map(|c| Point3::new(c[0], c[1], c[2])).collect(),
        )
        .unwrap();
        s.total_charge = charge;
        (s, charge)
    }

    pub(crate) fn converged(name: &str) -> (GxtbCalculation, Array2<Real>, ScfOptions) {
        let (s, _) = molecule(name);
        let mut calc = Gxtb::default().prepare(s).unwrap();
        let options = ScfOptions::default();
        assert!(calc.energy(&options).unwrap().convergence.converged);
        let density = calc.state().unwrap().unwrap().density[0].clone();
        (calc, density, options)
    }

    pub(crate) fn symmetric_direction(n: usize, seed: u64, scale: f64) -> Array2<Real> {
        let mut x = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut next = move || {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((x >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let mut d = Array2::<Real>::zeros((n, n));
        for i in 0..n {
            for j in 0..=i {
                let v = next();
                d[[i, j]] = v;
                d[[j, i]] = v;
            }
        }
        let norm = d.iter().map(|v| v * v).sum::<f64>().sqrt();
        d * (scale / norm)
    }

    fn max_abs(a: &Array2<Real>) -> f64 {
        a.iter().map(|x| x.abs()).fold(0.0, f64::max)
    }

    /// The exchange tangent is an exact polarization valid for degree <= 2. A cubic term
    /// would make the tangent depend on the unit scale: JVP(t d) must equal t JVP(d).
    #[test]
    fn exchange_degree_is_two() {
        for name in ["H2O", "NH3", "OH-"] {
            let (calc, p, options) = converged(name);
            let n = p.nrows();
            let mut op = calc.fock_response(&p, &options).unwrap();
            let d = symmetric_direction(n, 5, 1.0);
            let base = op.apply_exchange_sector(&d).unwrap();
            for t in [0.5_f64, 2.0, -1.0] {
                let scaled = op.apply_exchange_sector(&(&d * t)).unwrap();
                let err = max_abs(&(&scaled - &(&base * t)));
                println!("EXCHANGE_DEGREE {name} t={t} err={err:.3e}");
                assert!(err < 1e-12, "{name}: exchange tangent is not linear in the scale (degree>2?) {err:e}");
            }
        }
    }

    #[test]
    fn molecular_fock_jacobian_is_reciprocal() {
        for name in ["H2O", "LiH", "NH3"] {
            let (calc, p, options) = converged(name);
            let left = symmetric_direction(p.nrows(), 17, 0.2);
            let right = symmetric_direction(p.nrows(), 31, 0.4);
            let mut op = calc.fock_response(&p, &options).unwrap();
            let jl = op.apply(&left).unwrap();
            let jr = op.apply(&right).unwrap();
            let lhs = (&left * &jr).sum();
            let rhs = (&right * &jl).sum();
            assert!(lhs.abs() > 1e-8);
            assert!((lhs - rhs).abs() < 1e-10, "{name}: {lhs} vs {rhs}");
        }
    }

    #[cfg(feature = "webgpu")]
    #[test]
    fn webgpu_analytical_polarizability_and_dipole_derivatives_match_cpu() {
        if crate::scf::f32_native::WebGpuContext::request_blocking().is_err() {
            return;
        }
        let mut h2o = molecule("H2O").0;
        h2o.num_unpaired = 0;
        let mut nh2 = Structure::new(
            vec![Element::Nitrogen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.12),
                Point3::new(0.0, 1.51, -0.82),
                Point3::new(0.0, -1.51, -0.82),
            ],
        )
        .unwrap();
        nh2.num_unpaired = 1;

        for (name, mol, is_open_shell, init_mag) in [
            ("H2O (closed)", h2o, false, None),
            ("NH2 (doublet)", nh2, true, Some(vec![1.0, 0.0, 0.0])),
        ] {
            let options = ScfOptions {
                initial_magnetic_moments: init_mag,
                ..Default::default()
            };
            let base_method = if is_open_shell {
                Gxtb::default().with_spin_polarization()
            } else {
                Gxtb::default()
            };
            let mut cpu_calc = base_method
                .clone()
                .with_response_level(super::super::super::ResponseLevel::Gradient)
                .prepare(mol.clone())
                .unwrap();
            let (pol_ana, dmu_ana) = cpu_calc
                .analytical_polarizability_and_dipole_derivatives(&options)
                .unwrap();

            let gpu_method = base_method
                .with_execution(crate::xtb::gxtb::scf::ExecutionPolicy::resident_webgpu_required())
                .with_response_level(super::super::super::ResponseLevel::Gradient);
            let mut gpu_calc = gpu_method.prepare(mol).unwrap();
            let (pol_gpu, dmu_gpu) = gpu_calc
                .analytical_polarizability_and_dipole_derivatives(&options)
                .unwrap();
            let gpu_pol_diff = (pol_gpu.isotropic_au - pol_ana.isotropic_au).abs();
            let gpu_dmu_diff = (&dmu_gpu - &dmu_ana)
                .iter()
                .map(|x| x.abs())
                .fold(0.0_f64, f64::max);
            println!(
                "GXTB_GPU_ANA_POL_DMU {name:<14} iso_pol_diff={gpu_pol_diff:.3e} max_dmu_diff={gpu_dmu_diff:.3e}"
            );
            assert!(
                gpu_pol_diff < 5e-3,
                "{name}: WebGPU vs CPU analytical polarizability diff {gpu_pol_diff:e}"
            );
            assert!(
                gpu_dmu_diff < 5e-3,
                "{name}: WebGPU vs CPU analytical dipole deriv diff {gpu_dmu_diff:e}"
            );
        }
    }
}
