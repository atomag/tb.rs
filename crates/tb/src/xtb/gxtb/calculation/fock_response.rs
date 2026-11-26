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
    runtime: SinglepointExecutionRuntime,
}

impl GxtbCalculation {
    /// Build the analytic Fock Jacobian operator at the restricted AO density `density`.
    ///
    /// Scope: closed shell, molecule or 3D periodic Gamma point, with no auxiliary
    /// interactions. The prepared geometry supplies the same periodic integrals and
    /// lattice-summed potential kernels as the Fock.
    pub fn fock_response(
        &self,
        density: &Array2<Real>,
        options: &ScfOptions,
    ) -> Result<GxtbFockResponse<'_>> {
        self.require_gamma_state()?;
        let structure = self.system.prepared_structure();
        if self.has_interactions()
            || self.system.dispersion.scf_d4().is_none()
            || !matches!(
                structure.periodic,
                mctc::io::PeriodicBoundary::None | mctc::io::PeriodicBoundary::Bulk
            )
        {
            return Err(Error::InvalidInput(
                "analytic Fock response requires molecular or 3D periodic Gamma-point g-xTB without auxiliary interactions"
                    .into(),
            ));
        }
        let n = self.basis().nao();
        if density.dim() != (n, n) || density.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidInput("invalid reference density".into()));
        }
        let model = self.method.model_for_structure(structure)?;
        let prepared = self
            .system
            .prepared_components(structure, super::super::ResponseLevel::Energy)?
            .ok_or_else(|| Error::InvalidInput("response workspace has no prepared geometry".into()))?;
        let scf_integrals = if !prepared.scf_integrals.overlap.is_empty() {
            &prepared.scf_integrals
        } else {
            &self.density_component_geometry(&model)?.scf_integrals
        };
        let wfn = model.fixed_density_wavefunction_from_density_channels(
            structure,
            &prepared.acp_basis,
            scf_integrals,
            std::slice::from_ref(density),
        )?;
        if wfn.nspin.max(1) != 1 {
            return Err(Error::InvalidInput("analytic Fock response is closed-shell only".into()));
        }
        let mut resp_options = self.options(options);
        resp_options.gxtb_execution = crate::xtb::gxtb::scf::ExecutionPolicy::cpu_reference();
        #[allow(unused_mut)]
        let mut runtime = SinglepointExecutionRuntime::for_session();
        #[cfg(feature = "webgpu")]
        if let Some(context) = self.work.gxtb_preparation_context() {
            runtime.webgpu = Some(context.fork_session());
        }
        Ok(GxtbFockResponse {
            calc: self,
            wfn,
            options: resp_options,
            runtime,
        })
    }
}

impl GxtbFockResponse<'_> {
    /// Reference-density Mulliken/multipole state used by the operator.
    pub fn state(&self) -> &ElectronicState {
        &self.wfn
    }

    fn apply_sectors(
        &mut self,
        d_density: &Array2<Real>,
        sectors: GxtbFockJvpSectors,
    ) -> Result<Array2<Real>> {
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
        self.apply_sectors(d_density, GxtbFockJvpSectors::ALL)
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

    #[cfg(test)]
    pub(crate) fn apply_potential_sector(&mut self, d: &Array2<Real>) -> Result<Array2<Real>> {
        self.apply_sectors(d, GxtbFockJvpSectors { potential: true, exchange: false })
    }

    #[cfg(test)]
    pub(crate) fn apply_exchange_sector(&mut self, d: &Array2<Real>) -> Result<Array2<Real>> {
        self.apply_sectors(d, GxtbFockJvpSectors { potential: false, exchange: true })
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
    runtime: SinglepointExecutionRuntime,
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
        if self.has_interactions()
            || self.system.dispersion.scf_d4().is_none()
            || !matches!(
                structure.periodic,
                mctc::io::PeriodicBoundary::None | mctc::io::PeriodicBoundary::Bulk
            )
        {
            return Err(Error::InvalidInput(
                "analytic unrestricted Fock response requires molecular or 3D periodic Gamma-point g-xTB without auxiliary interactions"
                    .into(),
            ));
        }
        let n = self.basis().nao();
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
        let scf_integrals = if !prepared.scf_integrals.overlap.is_empty() {
            &prepared.scf_integrals
        } else {
            &self.density_component_geometry(&model)?.scf_integrals
        };
        let wfn = model.fixed_density_wavefunction_from_density_channels(
            structure,
            &prepared.acp_basis,
            scf_integrals,
            density,
        )?;
        if wfn.nspin != 2 {
            return Err(Error::InvalidInput(
                "unrestricted Fock response requires two spin channels".into(),
            ));
        }
        let mut resp_options = self.options(options);
        resp_options.gxtb_execution = crate::xtb::gxtb::scf::ExecutionPolicy::cpu_reference();
        #[allow(unused_mut)]
        let mut runtime = SinglepointExecutionRuntime::for_session();
        #[cfg(feature = "webgpu")]
        if let Some(context) = self.work.gxtb_preparation_context() {
            runtime.webgpu = Some(context.fork_session());
        }
        Ok(GxtbUnrestrictedFockResponse {
            calc: self,
            wfn,
            options: resp_options,
            runtime,
        })
    }
}

impl GxtbUnrestrictedFockResponse<'_> {
    /// Reference-density Mulliken/multipole state used by the operator.
    pub fn state(&self) -> &ElectronicState {
        &self.wfn
    }

    fn apply_sectors(
        &mut self,
        d_density: &[Array2<Real>; 2],
        sectors: GxtbFockJvpSectors,
    ) -> Result<[Array2<Real>; 2]> {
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
        self.apply_sectors(d_density, GxtbFockJvpSectors::ALL)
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
        use crate::xtb::gxtb::orbital_response::{
            ClosedShellOrbitalResponse, CpksOptions, DegeneratePolicy, UnrestrictedOrbitalResponse,
        };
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
        let state = self
            .state()?
            .ok_or_else(|| Error::InvalidInput("missing g-xTB state after SCF".into()))?;
        let nat = self.system.structure.natoms;
        let cpks_opts = CpksOptions {
            degeneracy_threshold: 1e-6,
            degenerate_policy: DegeneratePolicy::Flag,
            ..Default::default()
        };
        let mut alpha_raw = [[0.0_f64; 3]; 3];
        let mut dip_derivs = need_dipole_derivatives.then(|| Array2::<Real>::zeros((3 * nat, 3)));

        match state.density.len() {
            1 => {
                let p0 = state.density[0].clone();
                let nao = p0.nrows();
                let mut op = self.fock_response(&p0, options)?;
                let qat = op.state().qat[0].clone();
                let s_mat = op.overlap()?;
                let f0 = op.fock()?;
                let nocc = op.n_occupied()?;
                let f_fields = op.unit_field_focks()?;
                let mut resp = ClosedShellOrbitalResponse::new(op, &f0, &s_mat, nocc)?;
                let c0 = resp.coefficients().clone();
                let c_occ = c0.slice(ndarray::s![.., ..nocc]).to_owned();
                let zero_eps = Array1::<Real>::zeros(nao);
                for beta in 0..3 {
                    let fc = f_fields[beta].dot(&c_occ);
                    let mut phi_c = Array2::<Real>::zeros((nao, nao));
                    for mu in 0..nao {
                        for i in 0..nocc {
                            phi_c[[mu, i]] = -4.0 * fc[[mu, i]];
                        }
                    }
                    if let Some(ref mut dmu) = dip_derivs {
                        let (comp_relax, adj) =
                            resp.nuclear_derivative(&phi_c, &zero_eps, &cpks_opts)?;
                        let lowering = resp
                            .jacobian_mut()
                            .unit_field_ao_lowering_gradient(&p0, beta)?;
                        for gamma in 0..3 {
                            alpha_raw[beta][gamma] =
                                (&adj.fock_density * &f_fields[gamma]).sum();
                        }
                        for iat in 0..nat {
                            dmu[[3 * iat + beta, beta]] += qat[iat];
                            for dir in 0..3 {
                                dmu[[3 * iat + dir, beta]] += comp_relax.gradient[[iat, dir]]
                                    - lowering.gradient[[iat, dir]];
                            }
                        }
                    } else {
                        let adj = resp.adjoint(&phi_c, &zero_eps, &cpks_opts)?;
                        for gamma in 0..3 {
                            alpha_raw[beta][gamma] =
                                (&adj.fock_density * &f_fields[gamma]).sum();
                        }
                    }
                }
            }
            2 => {
                let p_spin = [state.density[0].clone(), state.density[1].clone()];
                let p_tot = &p_spin[0] + &p_spin[1];
                let nao = p_tot.nrows();
                let mut op = self.unrestricted_fock_response(&p_spin, options)?;
                let qat = op.state().qat[0].clone();
                let s_mat = op.overlap()?;
                let f0 = op.focks()?;
                let mut nocc = [0usize; 2];
                for s in 0..2 {
                    let elec = (&p_spin[s] * &s_mat).sum();
                    let n_s = elec.round();
                    if (elec - n_s).abs() > 1e-3 {
                        return Err(Error::InvalidInput(format!(
                            "unrestricted spin channel {s} has non-integer electron count {elec}; analytical response requires integer occupations"
                        )));
                    }
                    nocc[s] = n_s as usize;
                }
                let f_fields = op.unit_field_focks()?;
                let mut resp = UnrestrictedOrbitalResponse::new(op, &f0, &s_mat, nocc)?;
                let c0 = resp.coefficients().clone();
                let zero_eps = [Array1::<Real>::zeros(nao), Array1::<Real>::zeros(nao)];
                for beta in 0..3 {
                    let phi_c: [Array2<Real>; 2] = std::array::from_fn(|s| {
                        let no = nocc[s];
                        let mut m = Array2::<Real>::zeros((nao, nao));
                        if no > 0 {
                            let c_occ = c0[s].slice(ndarray::s![.., ..no]).to_owned();
                            let fc = f_fields[beta].dot(&c_occ);
                            for mu in 0..nao {
                                for i in 0..no {
                                    m[[mu, i]] = -2.0 * fc[[mu, i]];
                                }
                            }
                        }
                        m
                    });
                    if let Some(ref mut dmu) = dip_derivs {
                        let (comp_relax, adj) =
                            resp.nuclear_derivative(&phi_c, &zero_eps, &cpks_opts)?;
                        let lowering = resp
                            .jacobian_mut()
                            .unit_field_ao_lowering_gradient(&p_tot, beta)?;
                        for gamma in 0..3 {
                            alpha_raw[beta][gamma] = (&adj.fock_density[0] * &f_fields[gamma])
                                .sum()
                                + (&adj.fock_density[1] * &f_fields[gamma]).sum();
                        }
                        for iat in 0..nat {
                            dmu[[3 * iat + beta, beta]] += qat[iat];
                            for dir in 0..3 {
                                dmu[[3 * iat + dir, beta]] += comp_relax.gradient[[iat, dir]]
                                    - lowering.gradient[[iat, dir]];
                            }
                        }
                    } else {
                        let adj = resp.adjoint(&phi_c, &zero_eps, &cpks_opts)?;
                        for gamma in 0..3 {
                            alpha_raw[beta][gamma] = (&adj.fock_density[0] * &f_fields[gamma])
                                .sum()
                                + (&adj.fock_density[1] * &f_fields[gamma]).sum();
                        }
                    }
                }
            }
            other => {
                return Err(Error::InvalidInput(format!(
                    "unsupported density channel count {other} for analytical response"
                )));
            }
        }

        let mut tensor = [[0.0_f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                tensor[i][j] = 0.5 * (alpha_raw[i][j] + alpha_raw[j][i]);
            }
        }
        Ok((MolecularPolarizability::from_tensor(tensor), dip_derivs))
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

    /// Central FD of the oracle Fock (test only) split into pre-exchange and total.
    fn fd_focks(
        calc: &GxtbCalculation,
        p: &Array2<Real>,
        d: &Array2<Real>,
        h: f64,
        options: &ScfOptions,
    ) -> (Array2<Real>, Array2<Real>) {
        let structure = calc.system.prepared_structure();
        let model = calc.method.model_for_structure(structure).unwrap();
        let prepared = calc
            .system
            .prepared_components(structure, super::super::super::ResponseLevel::Energy)
            .unwrap()
            .unwrap();
        let eval = |density: &Array2<Real>| {
            let wfn = model
                .fixed_density_wavefunction_from_density_channels(
                    structure,
                    &prepared.acp_basis,
                    &prepared.scf_integrals,
                    std::slice::from_ref(density),
                )
                .unwrap();
            let ledger = calc.fixed_density_full_ledger(&wfn, options).unwrap();
            let total = ledger.matrices.hamiltonian.unwrap().remove(0);
            (ledger.fock_before_dense_exchange[0].clone(), total)
        };
        let central = |step: f64| {
            let (pre_p, tot_p) = eval(&(p + &(d * step)));
            let (pre_m, tot_m) = eval(&(p - &(d * step)));
            ((pre_p - pre_m) / (2.0 * step), (tot_p - tot_m) / (2.0 * step))
        };
        let (a1, b1) = central(h);
        let (a2, b2) = central(h / 2.0);
        // Richardson: removes the O(h^2) truncation of the oracle itself.
        ((a2.clone() * 4.0 - a1) / 3.0, (b2.clone() * 4.0 - b1) / 3.0)
    }

    fn max_abs(a: &Array2<Real>) -> f64 {
        a.iter().map(|x| x.abs()).fold(0.0, f64::max)
    }

    /// Converge SCF with a uniform field and return (density, Fock at that density, S).
    fn field_state(name: &str, field: [f64; 3]) -> (Array2<Real>, Array2<Real>) {
        let (s, _) = molecule(name);
        let mut calc = Gxtb::default().prepare(s).unwrap();
        let options = ScfOptions {
            external_electric_field: Some(field),
            energy_threshold: 1e-13,
            density_threshold: 1e-11,
            max_iterations: 300,
            ..Default::default()
        };
        assert!(calc.energy(&options).unwrap().convergence.converged);
        let p = calc.state().unwrap().unwrap().density[0].clone();
        let model = calc.method.model_for_structure(calc.system.prepared_structure()).unwrap();
        let prepared = calc
            .system
            .prepared_components(calc.system.prepared_structure(), super::super::super::ResponseLevel::Energy)
            .unwrap()
            .unwrap();
        let wfn = model
            .fixed_density_wavefunction_from_density_channels(
                calc.system.prepared_structure(),
                &prepared.acp_basis,
                &prepared.scf_integrals,
                std::slice::from_ref(&p),
            )
            .unwrap();
        let ledger = calc.fixed_density_full_ledger(&wfn, &options).unwrap();
        (p, ledger.matrices.hamiltonian.unwrap().remove(0))
    }

    #[test]
    fn field_orbital_response_matches_converged_scf_differences() {
        use crate::xtb::gxtb::orbital_response::*;
        for name in ["H2", "LiH", "H2O", "NH3", "OH-"] {
            let (calc, _p0, options) = converged(name);
            // Tighten the reference to the oracle's accuracy.
            let tight = ScfOptions {
                energy_threshold: 1e-13,
                density_threshold: 1e-11,
                max_iterations: 300,
                ..options.clone()
            };
            let mut calc = calc;
            assert!(calc.energy(&tight).unwrap().convergence.converged);
            let p0 = calc.state().unwrap().unwrap().density[0].clone();
            let _ = p0.clone();
            let mut op = calc.fock_response(&p0, &tight).unwrap();
            let s = op.overlap().unwrap();
            let f0 = op.fock().unwrap();
            let nocc = op.n_occupied().unwrap();
            let n = s.nrows();
            let direction = [0.3_f64, -0.5, 0.8];
            // Explicit dF/dE at fixed P: exactly linear in the field, so a unit-field
            // difference of the production fixed-density Fock is exact (test only).
            let probe = 1e-3;
            let f_with_field = {
                let structure = calc.system.prepared_structure();
                let model = calc.method.model_for_structure(structure).unwrap();
                let prepared = calc.system.prepared_components(structure, super::super::super::ResponseLevel::Energy).unwrap().unwrap();
                let wfn = model.fixed_density_wavefunction_from_density_channels(
                    structure, &prepared.acp_basis, &prepared.scf_integrals, std::slice::from_ref(&p0)).unwrap();
                let opts = ScfOptions { external_electric_field: Some([probe * direction[0], probe * direction[1], probe * direction[2]]), ..tight.clone() };
                calc.fixed_density_full_ledger(&wfn, &opts).unwrap().matrices.hamiltonian.unwrap().remove(0)
            };
            let fx = (&f_with_field - &f0) / probe;
            let jac_op = calc.fock_response(&p0, &tight).unwrap();
            let mut resp = ClosedShellOrbitalResponse::new(jac_op, &f0, &s, nocc).unwrap();
            let opts = CpksOptions { degeneracy_threshold: 1e-6, degenerate_policy: DegeneratePolicy::Flag, ..Default::default() };
            let deriv = resp.derivative(&fx, None, &opts).unwrap();
            // Oracle: converged SCF at +-h*direction.
            let oracle = |h: f64| {
                let fld = [h * direction[0], h * direction[1], h * direction[2]];
                let (p, f) = field_state(name, fld);
                let (eps, mut c) = generalized_eigh(&f, &s).unwrap();
                let c0 = resp.coefficients().clone();
                for q in 0..n {
                    let dot: f64 = (0..n).map(|mu| (s.dot(&c0.column(q)))[mu] * c[[mu, q]]).sum();
                    if dot < 0.0 { for mu in 0..n { c[[mu, q]] = -c[[mu, q]]; } }
                }
                (p, eps, c)
            };
            let central = |h: f64| {
                let (pp, ep, cp) = oracle(h);
                let (pm, em, cm) = oracle(-h);
                ((pp - pm) / (2.0 * h), (ep - em) / (2.0 * h), (cp - cm) / (2.0 * h))
            };
            for h in [1e-3, 5e-4] {
                let (a, b, _) = central(h);
                println!(
                    "FIELD_FD_SCAN {name} h={h:e} raw_dP_err={:.3e} raw_d_eps_err={:.3e}",
                    max_abs(&(&deriv.d_density - &a)),
                    (&deriv.d_eps - &b).iter().fold(0.0_f64, |a, v| a.max(v.abs()))
                );
            }
            let (a1, b1, c1) = central(5e-4);
            let (a2, b2, c2) = central(2.5e-4);
            let dp_fd = (a2 * 4.0 - a1) / 3.0;
            let de_fd = (b2 * 4.0 - b1) / 3.0;
            let dc_fd = (c2 * 4.0 - c1) / 3.0;
            let err_p = max_abs(&(&deriv.d_density - &dp_fd));
            let err_e = (&deriv.d_eps - &de_fd).iter().fold(0.0_f64, |a, v| a.max(v.abs()));
            // Compare dC only for orbitals not in a degenerate pair.
            let mut err_c: f64 = 0.0;
            for q in 0..n {
                if deriv.degenerate_pairs.iter().any(|&(a, b)| a == q || b == q) { continue; }
                for mu in 0..n {
                    err_c = err_c.max((deriv.d_c[[mu, q]] - dc_fd[[mu, q]]).abs());
                }
            }
            println!(
                "FIELD_CPKS {name} nocc={nocc} nao={n} |dP|={:.3e} dP_err={err_p:.3e} d_eps_err={err_e:.3e} dC_err={err_c:.3e} \
                 degenerate_pairs={} cpks_iters={} residual={:.2e}",
                max_abs(&dp_fd), deriv.degenerate_pairs.len(), deriv.iterations, deriv.residual
            );
            assert!(err_p < 3e-7 && err_e < 3e-7 && err_c < 1e-6, "{name}: field CPKS mismatch");
        }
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
    fn bulk_fock_response_matches_density_and_nuclear_fd() {
        let (structure, _) = molecule("LiH");
        let lattice = nalgebra::Matrix3::new(
            10.0, 0.4, 0.1,
            0.0, 11.0, 0.2,
            0.0, 0.0, 12.0,
        );
        check_bulk_native_response("LiH", structure, lattice, (3.5, 4.5));
    }

    #[test]
    fn bulk_boundary_h2_native_orbitals_match_fd() {
        let structure = Structure::new(
            vec![Element::Hydrogen; 2],
            vec![Point3::new(0.4, 0.3, 0.5), Point3::new(6.95, 0.5, 0.65)],
        ).unwrap();
        let lattice = nalgebra::Matrix3::new(
            8.0, 0.4, 0.1,
            0.0, 9.0, 0.2,
            0.0, 0.0, 10.0,
        );
        check_bulk_native_response("H2 across boundary", structure, lattice, (2.5, 3.5));
    }

    fn check_bulk_native_response(
        name: &str,
        structure: Structure,
        lattice: nalgebra::Matrix3<f64>,
        radii: (f64, f64),
    ) {
        use crate::xtb::gxtb::orbital_response::{
            generalized_eigh, ClosedShellOrbitalResponse, CpksOptions, DegeneratePolicy,
        };
        let structure = structure.with_lattice(
            mctc::io::Lattice::new(lattice),
            mctc::io::PeriodicBoundary::Bulk,
        );
        let method = Gxtb::default()
            .with_gamma_exchange_truncation(radii.0, radii.1)
            .unwrap();
        let options = ScfOptions {
            energy_threshold: 1e-12,
            density_threshold: 1e-10,
            max_iterations: 300,
            ..Default::default()
        };
        let mut calc = method.clone().prepare(structure.clone()).unwrap();
        assert!(calc.energy(&options).unwrap().convergence.converged);
        let p = calc.state().unwrap().unwrap().density[0].clone();
        let n = p.nrows();
        let d_fock = symmetric_direction(n, 31, 0.45);
        let d_overlap = symmetric_direction(n, 47, 0.35);
        let mut op = calc.fock_response(&p, &options).unwrap();
        let fock = op.fock().unwrap();

        // A different cell at fixed atom positions and density must change the
        // result, so this oracle includes a nonzero periodic-image contribution.
        let larger = structure.clone().with_lattice(
            mctc::io::Lattice::new(lattice * 2.0),
            mctc::io::PeriodicBoundary::Bulk,
        );
        let larger_calc = method.clone().prepare(larger).unwrap();
        let larger_fock = larger_calc.fock_response(&p, &options).unwrap().fock().unwrap();
        let image_signal = max_abs(&(&fock - &larger_fock));
        assert!(image_signal > 1e-6, "periodic Fock image signal is too small: {image_signal:e}");

        let jvp = op.apply(&d_fock).unwrap();
        let (_, fd_jvp) = fd_focks(&calc, &p, &d_fock, 4e-3, &options);
        let jvp_err = max_abs(&(&jvp - &fd_jvp));
        assert!(jvp_err < 1e-7, "Bulk Fock JVP error {jvp_err:e}");

        let analytic = op
            .explicit_nuclear_derivative_contraction(&d_fock, &d_overlap)
            .unwrap();
        let scalar = |geometry: Structure| {
            let displaced = method.clone().prepare(geometry).unwrap();
            let mut response = displaced.fock_response(&p, &options).unwrap();
            let f = response.fock().unwrap();
            let s = response.overlap().unwrap();
            (&d_fock * &f).sum() + (&d_overlap * &s).sum()
        };
        let h = 1e-4;
        let mut max_err = 0.0_f64;
        for dir in 0..3 {
            let displaced = |step: f64| {
                let mut geometry = structure.clone();
                geometry.positions[0][dir] += step;
                scalar(geometry)
            };
            let d1 = (displaced(h) - displaced(-h)) / (2.0 * h);
            let d2 = (displaced(h / 2.0) - displaced(-h / 2.0)) / h;
            let fd = (4.0 * d2 - d1) / 3.0;
            max_err = max_err.max((analytic.gradient[[0, dir]] - fd).abs());
            assert!(
                analytic.gradient.column(dir).sum().abs() < 1e-10,
                "Bulk response violates translation invariance"
            );
        }
        assert!(analytic.gradient.iter().all(|x| x.is_finite()));
        println!(
            "BULK_FOCK_RESPONSE {name} image_signal={image_signal:.3e} jvp_err={jvp_err:.3e} nuclear_err={max_err:.3e}"
        );
        assert!(max_err < 1e-8, "Bulk Fock nuclear derivative error {max_err:e}");

        // A block-invariant orbital functional tests the implicit native SCF
        // response on the same periodic image chart as the corrected energy.
        let overlap = op.overlap().unwrap();
        let occupied = op.n_occupied().unwrap();
        let mut response = ClosedShellOrbitalResponse::new(
            calc.fock_response(&p, &options).unwrap(), &fock, &overlap, occupied,
        ).unwrap();
        let c = response.coefficients().clone();
        let a = symmetric_direction(n, 73, 0.5);
        let weights = Array1::from_shape_fn(n, |i| if i < occupied { 0.25 } else { -0.15 });
        let phi_eps = Array1::from_shape_fn(n, |i| if i < occupied { 0.07 } else { 0.03 });
        let ac = a.dot(&c);
        let phi_c = Array2::from_shape_fn((n, n), |(mu, i)| 2.0 * weights[i] * ac[[mu, i]]);
        let (orbital_gradient, adjoint) = response.nuclear_derivative(
            &phi_c, &phi_eps, &CpksOptions {
                degenerate_policy: DegeneratePolicy::Flag,
                ..Default::default()
            },
        ).unwrap();
        let orbital_scalar = |geometry: Structure| {
            let mut displaced = method.clone().prepare(geometry).unwrap();
            assert!(displaced.energy(&options).unwrap().convergence.converged);
            let density = displaced.state().unwrap().unwrap().density[0].clone();
            let mut operator = displaced.fock_response(&density, &options).unwrap();
            let (eps, coeff) = generalized_eigh(
                &operator.fock().unwrap(), &operator.overlap().unwrap(),
            ).unwrap();
            let ac = a.dot(&coeff);
            phi_eps.dot(&eps) + (0..n).map(|i| {
                weights[i] * (0..n).map(|mu| coeff[[mu, i]] * ac[[mu, i]]).sum::<f64>()
            }).sum::<f64>()
        };
        let mut orbital_error = 0.0_f64;
        for axis in 0..3 {
            let scalar_at = |step: f64| {
                let mut geometry = structure.clone();
                geometry.positions[0][axis] += step;
                orbital_scalar(geometry)
            };
            let d1 = (scalar_at(h) - scalar_at(-h)) / (2.0 * h);
            let d2 = (scalar_at(0.5 * h) - scalar_at(-0.5 * h)) / h;
            let fd = (4.0 * d2 - d1) / 3.0;
            orbital_error = orbital_error.max((orbital_gradient.gradient[[0, axis]] - fd).abs());
        }
        println!("BULK_ORBITAL_RESPONSE {name} error={orbital_error:.3e} residual={:.3e}", adjoint.residual);
        assert!(orbital_error < 5e-7, "{name}: periodic native orbital derivative error {orbital_error:e}");
    }

    #[test]
    fn full_fock_jvp_matches_fd_oracle() {
        for name in ["H2", "LiH", "H2O", "NH3", "OH-"] {
            let (calc, p, options) = converged(name);
            let n = p.nrows();
            let mut op = calc.fock_response(&p, &options).unwrap();
            for seed in [1u64, 2] {
                let d = symmetric_direction(n, seed, 0.5);
                let analytic = op.apply(&d).unwrap();
                let exchange = op.apply_exchange_sector(&d).unwrap();
                let (fd_pre, fd_total) = fd_focks(&calc, &p, &d, 4e-3, &options);
                let err = max_abs(&(&analytic - &fd_total));
                let ex_err = max_abs(&(&exchange - &(&fd_total - &fd_pre)));
                println!(
                    "FULL_JVP {name} seed={seed} max|F'|={:.3e} max|Fx'|={:.3e} total_err={err:.3e} exchange_err={ex_err:.3e}",
                    max_abs(&fd_total),
                    max_abs(&exchange)
                );
                assert!(err < 1e-7, "{name}: full JVP error {err:e}");
            }
        }
    }

    #[test]
    fn potential_sector_matches_fd_oracle() {
        for name in ["H2", "LiH", "H2O", "NH3", "OH-"] {
            let (calc, p, options) = converged(name);
            let n = p.nrows();
            let mut op = calc.fock_response(&p, &options).unwrap();
            for seed in [1u64, 2] {
                let d = symmetric_direction(n, seed, 0.5);
                let analytic = op.apply_potential_sector(&d).unwrap();
                let (fd_pre, _fd_total) = fd_focks(&calc, &p, &d, 4e-3, &options);
                let err = max_abs(&(&analytic - &fd_pre));
                println!("POTENTIAL_SECTOR {name} seed={seed} max|F'|={:.3e} err={err:.3e}", max_abs(&fd_pre));
                assert!(err < 1e-7, "{name}: potential-sector JVP error {err:e}");
            }
        }
    }

    #[test]
    fn potential_and_exchange_mixed_derivatives_match_fd_oracle() {
        use crate::container::ContainerCache;
        use crate::disp::d4::D4Dispersion;
        use crate::scf::build_integral_bundle_for_structure;
        use crate::scf::dense_fock::{DenseFockContribution, DenseFockInput};
        use crate::xtb::gxtb::charge::Expansion;
        use crate::xtb::gxtb::environment::gxtb_internal_coordination_numbers_with_derivatives;
        use crate::xtb::gxtb::exchange::Fock as ExchangeFock;
        use crate::xtb::gxtb::multipole::Electrostatics;
        use crate::xtb::gxtb::scf::RuntimeCache;
        use crate::xtb::qvszp::gxtb_qvszp_basis_table;
        use crate::xtb::singlepoint::gxtb_exchange_fixed_qeff_mixed_derivative_with_shell_charges;

        const NAMES: [&str; 17] = [
            "tb1_onsite",
            "tb1_offsite",
            "tb1",
            "tb2",
            "tb3",
            "tb4",
            "aes_charge_dipole",
            "aes_dipole_dipole",
            "aes_charge_quadrupole",
            "aes_dipole_quadrupole",
            "aes_quadrupole_quadrupole",
            "aes",
            "route_b_repulsion",
            "dispersion",
            "potential_total",
            "exchange_fixed_q",
            "exchange_full_fixed_qeff",
        ];

        for mol_name in ["H2", "LiH", "H2O", "NH3", "OH-"] {
            let (calc, p0, options) = converged(mol_name);
            let structure = calc.system.prepared_structure().clone();
            let nat = structure.natoms;
            let nao = p0.nrows();
            let d_density = symmetric_direction(nao, 17, 0.4);

            let mut op = calc.fock_response(&p0, &options).unwrap();
            let wfn_0 = op.state().clone();
            let mixed = op
                .potential_and_exchange_mixed_derivative(&d_density)
                .unwrap();
            let resp_0 = mixed.response_state.clone();

            let model = calc.method.model_for_structure(&structure).unwrap();
            let ref_components = calc
                .system
                .prepared_components(&structure, super::super::super::ResponseLevel::Gradient)
                .unwrap()
                .unwrap();
            let qeff_0 = ref_components.state.qvszp_effective_charges().to_vec();
            let qat_0 = wfn_0.qat[0].clone();
            let qsh_0 = wfn_0.qsh[0].clone();
            let dip_0 = wfn_0.dpat[0].clone();
            let quad_0 = wfn_0.qpat[0].clone();
            let dq_at = resp_0.qat[0].clone();
            let dq_sh = resp_0.qsh[0].clone();
            let d_dip = resp_0.dpat[0].clone();
            let d_quad = resp_0.qpat[0].clone();

            let mut live_exchange = model
                .mfx_ofx_dense_fock_from_pre_scf_state_with_gxtb_defaults(
                    &structure,
                    &ref_components.acp_basis,
                    &ref_components.state,
                )
                .unwrap();
            let (exchange_split, exch_fixed_q, exch_full_fixed_qeff) =
                gxtb_exchange_fixed_qeff_mixed_derivative_with_shell_charges(
                    &structure,
                    &ref_components,
                    &mut live_exchange,
                    &p0,
                    &d_density,
                    &qsh_0,
                    &dq_sh,
                )
                .unwrap();
            assert_eq!(exchange_split, mixed.exchange);

            let analytic_grads: [&Array2<Real>; 17] = [
                &mixed.potential_sector.tb1_onsite.gradient,
                &mixed.potential_sector.tb1_offsite.gradient,
                &mixed.potential_sector.tb1.gradient,
                &mixed.potential_sector.tb2.gradient,
                &mixed.potential_sector.tb3.gradient,
                &mixed.potential_sector.tb4.gradient,
                &mixed.potential_sector.aes_charge_dipole.gradient,
                &mixed.potential_sector.aes_dipole_dipole.gradient,
                &mixed.potential_sector.aes_charge_quadrupole.gradient,
                &mixed.potential_sector.aes_dipole_quadrupole.gradient,
                &mixed.potential_sector.aes_quadrupole_quadrupole.gradient,
                &mixed.potential_sector.aes.gradient,
                &mixed.potential_sector.route_b_repulsion.gradient,
                &mixed.potential_sector.dispersion.gradient,
                &mixed.potential_sector.total.gradient,
                &exch_fixed_q.gradient,
                &exch_full_fixed_qeff.gradient,
            ];

            let eval_scalars = |disp_mol: &Structure| -> [Real; 17] {
                let disp_model = calc.method.model_for_structure(disp_mol).unwrap();
                let disp_components = disp_model
                    .prepare_runtime_pre_scf_components_with_gxtb_defaults_for_capability(
                        disp_mol,
                        disp_mol.total_charge,
                        super::super::super::ResponseLevel::Energy,
                    )
                    .unwrap();
                let (internal_cn, _, _) = gxtb_internal_coordination_numbers_with_derivatives(
                    disp_mol,
                    disp_components.state.translations(),
                )
                .unwrap();
                let mut shell_tb = Expansion::from_gxtb_tables_with_translations(
                    disp_mol,
                    &disp_components.acp_basis,
                    internal_cn.as_slice(),
                    disp_components.state.translations(),
                )
                .unwrap();
                let tb_resp = shell_tb
                    .energy_response(&disp_components.acp_basis, &wfn_0, &resp_0)
                    .unwrap();

                let aes = Electrostatics::from_gxtb_tables_with_coordination_numbers(
                    disp_mol,
                    internal_cn.as_slice(),
                )
                .unwrap();
                let q_plus = &qat_0 + &dq_at;
                let q_minus = &qat_0 - &dq_at;
                let dip_plus = &dip_0 + &d_dip;
                let dip_minus = &dip_0 - &d_dip;
                let quad_plus = &quad_0 + &d_quad;
                let quad_minus = &quad_0 - &d_quad;
                let aes_plus = aes
                    .energy_terms(
                        disp_mol,
                        q_plus.as_slice().unwrap(),
                        &dip_plus,
                        &quad_plus,
                    )
                    .unwrap();
                let aes_minus = aes
                    .energy_terms(
                        disp_mol,
                        q_minus.as_slice().unwrap(),
                        &dip_minus,
                        &quad_minus,
                    )
                    .unwrap();
                let aes_cd = 0.5 * (aes_plus.charge_dipole - aes_minus.charge_dipole);
                let aes_dd = 0.5 * (aes_plus.dipole_dipole - aes_minus.dipole_dipole);
                let aes_cq = 0.5 * (aes_plus.charge_quadrupole - aes_minus.charge_quadrupole);
                let aes_dq = 0.5 * (aes_plus.dipole_quadrupole - aes_minus.dipole_quadrupole);
                let aes_qq =
                    0.5 * (aes_plus.quadrupole_quadrupole - aes_minus.quadrupole_quadrupole);
                let aes_tot = aes_cd + aes_dd + aes_cq + aes_dq + aes_qq;

                let mut model_cache = RuntimeCache::new(nat);
                let mut vat_rep = vec![0.0; nat];
                disp_model
                    .repulsion_charge_potential_from_pre_scf_state_with_charges(
                        &disp_components.state,
                        qat_0.as_slice().unwrap(),
                        &mut model_cache,
                        &mut vat_rep,
                    )
                    .unwrap();
                let rep_scalar: Real = dq_at
                    .iter()
                    .zip(vat_rep.iter())
                    .map(|(&dq, &v)| dq * v)
                    .sum();

                let d4 = D4Dispersion::from_gxtb(disp_mol);
                let mut d4_cache = ContainerCache::new();
                d4.update(disp_mol, &mut d4_cache).unwrap();
                let vat_d4 = d4.scf_potential(disp_mol, &mut d4_cache, &wfn_0).unwrap();
                let disp_scalar = dq_at.dot(&vat_d4);

                let pot_tot = tb_resp.total + aes_tot + rep_scalar + disp_scalar;

                // Exchange scalars at fixed reference qeff_0:
                let table = gxtb_qvszp_basis_table();
                let basis = table
                    .gxtb_descriptor_basis_set(disp_mol, &qeff_0)
                    .unwrap();
                let integrals = build_integral_bundle_for_structure(&basis, disp_mol).unwrap();
                let mut exch =
                    ExchangeFock::from_gxtb_tables_with_gxtb_defaults(disp_mol, &basis).unwrap();
                let p_plus = [&p0 + &d_density];
                let p_minus = [&p0 - &d_density];
                let p_base = [p0.clone()];
                let qsh_plus = &qsh_0 + &dq_sh;
                let qsh_minus = &qsh_0 - &dq_sh;
                let ek_p_plus = exch
                    .energy(DenseFockInput {
                        structure: disp_mol,
                        basis: &basis,
                        overlap: &integrals.overlap,
                        density: &p_plus,
                        nspin: 1,
                        charge_shell_charges: Some(qsh_0.view()),
                    })
                    .unwrap();
                let ek_p_minus = exch
                    .energy(DenseFockInput {
                        structure: disp_mol,
                        basis: &basis,
                        overlap: &integrals.overlap,
                        density: &p_minus,
                        nspin: 1,
                        charge_shell_charges: Some(qsh_0.view()),
                    })
                    .unwrap();
                let ek_q_plus = exch
                    .energy(DenseFockInput {
                        structure: disp_mol,
                        basis: &basis,
                        overlap: &integrals.overlap,
                        density: &p_base,
                        nspin: 1,
                        charge_shell_charges: Some(qsh_plus.view()),
                    })
                    .unwrap();
                let ek_q_minus = exch
                    .energy(DenseFockInput {
                        structure: disp_mol,
                        basis: &basis,
                        overlap: &integrals.overlap,
                        density: &p_base,
                        nspin: 1,
                        charge_shell_charges: Some(qsh_minus.view()),
                    })
                    .unwrap();
                let exch_fixed_q_scalar =
                    0.5 * (ek_p_plus - ek_p_minus + ek_q_plus - ek_q_minus);

                let disp_wfn = disp_model
                    .fixed_density_wavefunction_from_density_channels(
                        disp_mol,
                        &basis,
                        &integrals,
                        std::slice::from_ref(&p0),
                    )
                    .unwrap();
                let mut k_fock = vec![Array2::<Real>::zeros((nao, nao))];
                exch.add_fock(
                    DenseFockInput {
                        structure: disp_mol,
                        basis: &basis,
                        overlap: &integrals.overlap,
                        density: std::slice::from_ref(&p0),
                        nspin: 1,
                        charge_shell_charges: Some(disp_wfn.qsh[0].view()),
                    },
                    &mut k_fock,
                )
                .unwrap();
                let mut k_mat = k_fock.remove(0);
                for r in 0..nao {
                    for c in 0..r {
                        k_mat[[r, c]] = k_mat[[c, r]];
                    }
                }
                let exch_full_scalar: Real = (&d_density * &k_mat).sum();

                [
                    tb_resp.first_order_onsite,
                    tb_resp.first_order_offsite,
                    tb_resp.first_order_onsite + tb_resp.first_order_offsite,
                    tb_resp.second_order,
                    tb_resp.third_order,
                    tb_resp.fourth_order,
                    aes_cd,
                    aes_dd,
                    aes_cq,
                    aes_dq,
                    aes_qq,
                    aes_tot,
                    rep_scalar,
                    disp_scalar,
                    pot_tot,
                    exch_fixed_q_scalar,
                    exch_full_scalar,
                ]
            };

            let h = 1.0e-4;
            let mut max_errs = [0.0_f64; 17];
            for iat in 0..nat {
                for dir in 0..3 {
                    let displace = |delta: f64| -> [Real; 17] {
                        let mut disp = structure.clone();
                        disp.positions[iat][dir] += delta;
                        eval_scalars(&disp)
                    };
                    let p1 = displace(h);
                    let m1 = displace(-h);
                    let p2 = displace(0.5 * h);
                    let m2 = displace(-0.5 * h);
                    for comp in 0..17 {
                        let c1 = (p1[comp] - m1[comp]) / (2.0 * h);
                        let c2 = (p2[comp] - m2[comp]) / h;
                        let fd = (4.0 * c2 - c1) / 3.0;
                        let analytic = analytic_grads[comp][[iat, dir]];
                        let err = (analytic - fd).abs();
                        max_errs[comp] = max_errs[comp].max(err);
                    }
                }
            }

            for (comp, &err) in max_errs.iter().enumerate() {
                println!(
                    "TA_MIXED_FD {mol_name:<4} {:<26} max_err={err:.3e}",
                    NAMES[comp]
                );
                assert!(
                    err < 1.0e-8,
                    "{mol_name} {} mixed-derivative FD mismatch: {err:e} >= 1e-8",
                    NAMES[comp]
                );
            }
        }
    }

    #[test]
    fn explicit_and_zvector_nuclear_orbital_derivatives_match_displaced_scf_fd() {
        use crate::xtb::gxtb::orbital_response::{
            generalized_eigh, ClosedShellOrbitalResponse, CpksOptions, DegeneratePolicy,
        };

        for mol_name in ["H2", "LiH", "H2O", "NH3", "OH-"] {
            let (s0, _) = molecule(mol_name);
            let nat = s0.natoms;
            let tight = ScfOptions {
                energy_threshold: 1e-13,
                density_threshold: 1e-11,
                max_iterations: 300,
                ..Default::default()
            };
            let mut calc = Gxtb::default().prepare(s0.clone()).unwrap();
            assert!(calc.energy(&tight).unwrap().convergence.converged);
            let p0 = calc.state().unwrap().unwrap().density[0].clone();
            let nao = p0.nrows();

            // 1. Test explicit_nuclear_derivative_contraction(D_F, D_S) against FD of
            //    Tr[D_F . F[P_0; R]] + Tr[D_S . S(R)] at fixed (P_0, D_F, D_S).
            let d_fock = symmetric_direction(nao, 31, 0.45);
            let d_overlap = symmetric_direction(nao, 47, 0.35);
            let mut op = calc.fock_response(&p0, &tight).unwrap();
            let explicit_analytic = op
                .explicit_nuclear_derivative_contraction(&d_fock, &d_overlap)
                .unwrap();

            let eval_explicit_scalar = |disp_mol: &Structure| -> Real {
                let disp_calc = Gxtb::default().prepare(disp_mol.clone()).unwrap();
                let model = disp_calc
                    .method
                    .model_for_structure(disp_calc.system.prepared_structure())
                    .unwrap();
                let prepared = disp_calc
                    .system
                    .prepared_components(
                        disp_calc.system.prepared_structure(),
                        super::super::super::ResponseLevel::Energy,
                    )
                    .unwrap()
                    .unwrap();
                let wfn = model
                    .fixed_density_wavefunction_from_density_channels(
                        disp_calc.system.prepared_structure(),
                        &prepared.acp_basis,
                        &prepared.scf_integrals,
                        std::slice::from_ref(&p0),
                    )
                    .unwrap();
                let ledger = disp_calc.fixed_density_full_ledger(&wfn, &tight).unwrap();
                let f_disp = ledger.matrices.hamiltonian.unwrap().remove(0);
                let s_disp = &prepared.scf_integrals.overlap;
                (&d_fock * &f_disp).sum() + (&d_overlap * s_disp).sum()
            };

            let h = 1.0e-4;
            let mut max_explicit_err = 0.0_f64;
            for iat in 0..nat {
                for dir in 0..3 {
                    let displace = |delta: f64| -> Real {
                        let mut disp = s0.clone();
                        disp.positions[iat][dir] += delta;
                        eval_explicit_scalar(&disp)
                    };
                    let c1 = (displace(h) - displace(-h)) / (2.0 * h);
                    let c2 = (displace(0.5 * h) - displace(-0.5 * h)) / h;
                    let fd = (4.0 * c2 - c1) / 3.0;
                    let err = (explicit_analytic.gradient[[iat, dir]] - fd).abs();
                    max_explicit_err = max_explicit_err.max(err);
                }
            }
            println!("EXPLICIT_NUC_FD {mol_name:<4} max_err={max_explicit_err:.3e}");
            assert!(
                max_explicit_err < 1.0e-8,
                "{mol_name}: explicit nuclear derivative contraction FD mismatch {max_explicit_err:e}"
            );

            // 2. Test full Z-vector orbital response nuclear_derivative(Phi_C, Phi_eps)
            //    against displaced-SCF FD of a gauge-invariant orbital functional
            //    Phi(C, eps) = sum_p w_p (C^T A C)_{pp} + sum_p b_p eps_p.
            let s_mat = op.overlap().unwrap();
            let f0_mat = op.fock().unwrap();
            let nocc = op.n_occupied().unwrap();
            let jac = calc.fock_response(&p0, &tight).unwrap();
            let mut resp = ClosedShellOrbitalResponse::new(jac, &f0_mat, &s_mat, nocc).unwrap();
            let c0 = resp.coefficients().clone();
            let eps0 = resp.energies().clone();

            let a_mat = symmetric_direction(nao, 73, 0.5);
            let mut w_orb = Array1::<Real>::from_shape_fn(nao, |p| 0.25 * ((p as f64) * 0.37 - 0.8).sin());
            let mut phi_eps = Array1::<Real>::from_shape_fn(nao, |p| 0.15 * ((p as f64) * 0.53 + 0.4).cos());
            // Equalize weights across degenerate same-block pairs so Phi(C, eps) is gauge-invariant.
            for p in 0..nao {
                for q in p + 1..nao {
                    if (p < nocc) == (q < nocc) && (eps0[p] - eps0[q]).abs() < 1e-5 {
                        let w_avg = 0.5 * (w_orb[p] + w_orb[q]);
                        w_orb[p] = w_avg;
                        w_orb[q] = w_avg;
                        let e_avg = 0.5 * (phi_eps[p] + phi_eps[q]);
                        phi_eps[p] = e_avg;
                        phi_eps[q] = e_avg;
                    }
                }
            }
            // Phi(C, eps) = sum_p w_p (C^T A C)_{pp} + phi_eps . eps
            // => (Phi_C)_{mu, p} = 2 w_p (A C)_{mu, p}
            let ac0 = a_mat.dot(&c0);
            let mut phi_c = Array2::<Real>::zeros((nao, nao));
            for mu in 0..nao {
                for p in 0..nao {
                    phi_c[[mu, p]] = 2.0 * w_orb[p] * ac0[[mu, p]];
                }
            }
            let cpks_opts = CpksOptions {
                degeneracy_threshold: 1e-5,
                degenerate_policy: DegeneratePolicy::Flag,
                ..Default::default()
            };
            let (zvec_analytic, adj) = resp
                .nuclear_derivative(&phi_c, &phi_eps, &cpks_opts)
                .unwrap();

            let eval_scf_orbital_scalar = |disp_mol: &Structure| -> Real {
                let mut disp_calc = Gxtb::default().prepare(disp_mol.clone()).unwrap();
                assert!(disp_calc.energy(&tight).unwrap().convergence.converged);
                let p_disp = disp_calc.state().unwrap().unwrap().density[0].clone();
                let mut disp_op = disp_calc.fock_response(&p_disp, &tight).unwrap();
                let s_disp = disp_op.overlap().unwrap();
                let f_disp = disp_op.fock().unwrap();
                let (eps_disp, c_disp) = generalized_eigh(&f_disp, &s_disp).unwrap();
                let ac = a_mat.dot(&c_disp);
                let mut val = phi_eps.dot(&eps_disp);
                for p in 0..nao {
                    let mut diag_p = 0.0;
                    for mu in 0..nao {
                        diag_p += c_disp[[mu, p]] * ac[[mu, p]];
                    }
                    val += w_orb[p] * diag_p;
                }
                val
            };

            let h_scf = 2.0e-4;
            let mut max_zvec_err = 0.0_f64;
            for iat in 0..nat {
                for dir in 0..3 {
                    let displace = |delta: f64| -> Real {
                        let mut disp = s0.clone();
                        disp.positions[iat][dir] += delta;
                        eval_scf_orbital_scalar(&disp)
                    };
                    let c1 = (displace(h_scf) - displace(-h_scf)) / (2.0 * h_scf);
                    let c2 = (displace(0.5 * h_scf) - displace(-0.5 * h_scf)) / h_scf;
                    let fd = (4.0 * c2 - c1) / 3.0;
                    let err = (zvec_analytic.gradient[[iat, dir]] - fd).abs();
                    max_zvec_err = max_zvec_err.max(err);
                }
            }
            println!(
                "ZVEC_NUC_FD {mol_name:<4} max_err={max_zvec_err:.3e} zvec_iters={} residual={:.2e}",
                adj.iterations, adj.residual
            );
            assert!(
                max_zvec_err < 5.0e-7,
                "{mol_name}: Z-vector orbital nuclear derivative FD mismatch {max_zvec_err:e}"
            );
        }
    }

    #[test]
    #[ignore = "timing report: caffeine CPU Fock JVP and CPKS"]
    fn caffeine_timing() {
        use crate::xtb::gxtb::orbital_response::*;
        // PubChem CID 2519 3D conformer (Angstrom), same file as the stda caffeine example.
        let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../stda/tests/fixtures/optical/caffeine.xyz")).unwrap();
        let mut elements = Vec::new();
        let mut pos = Vec::new();
        let b = 1.0 / 0.529177210903;
        for line in text.lines() {
            let t: Vec<&str> = line.split_whitespace().collect();
            if t.len() != 4 { continue; }
            let (Ok(el), Ok(x), Ok(y), Ok(z)) = (Element::from_symbol(t[0]), t[1].parse::<f64>(), t[2].parse::<f64>(), t[3].parse::<f64>()) else { continue };
            elements.push(el);
            pos.push(Point3::new(x * b, y * b, z * b));
        }
        println!("CAFFEINE atoms={}", elements.len());
        let s = Structure::new(elements, pos).unwrap();
        let mut calc = Gxtb::default().prepare(s).unwrap();
        let options = ScfOptions { energy_threshold: 1e-12, density_threshold: 1e-10, max_iterations: 300, ..Default::default() };
        let t = std::time::Instant::now();
        assert!(calc.energy(&options).unwrap().convergence.converged);
        println!("CAFFEINE scf_s={:.2}", t.elapsed().as_secs_f64());
        let p = calc.state().unwrap().unwrap().density[0].clone();
        let mut op = calc.fock_response(&p, &options).unwrap();
        let n = p.nrows();
        let sm = op.overlap().unwrap();
        let f0 = op.fock().unwrap();
        let nocc = op.n_occupied().unwrap();
        let d = symmetric_direction(n, 1, 0.1);
        let _ = op.apply(&d).unwrap();
        let t = std::time::Instant::now();
        let reps = 3;
        for _ in 0..reps { let _ = op.apply(&d).unwrap(); }
        println!("CAFFEINE nao={n} nocc={nocc} jvp_s={:.3}", t.elapsed().as_secs_f64() / reps as f64);
        let mut fx = symmetric_direction(n, 7, 0.05);
        fx = fx * 1.0;
        let jac = calc.fock_response(&p, &options).unwrap();
        let mut resp = ClosedShellOrbitalResponse::new(jac, &f0, &sm, nocc).unwrap();
        let t = std::time::Instant::now();
        let deriv = resp.derivative(&fx, None, &CpksOptions { degenerate_policy: DegeneratePolicy::Flag, ..Default::default() }).unwrap();
        println!("CAFFEINE cpks_s={:.3} iters={} residual={:.1e} jvps={}", t.elapsed().as_secs_f64(), deriv.iterations, deriv.residual, resp.jacobian_products());
        let phi_c = symmetric_direction(n, 9, 1.0);
        let phi_e = ndarray::Array1::zeros(n);
        let t = std::time::Instant::now();
        let adj = resp.adjoint(&phi_c, &phi_e, &CpksOptions { degenerate_policy: DegeneratePolicy::Flag, ..Default::default() }).unwrap();
        println!("CAFFEINE zvector_s={:.3} iters={} residual={:.1e}", t.elapsed().as_secs_f64(), adj.iterations, adj.residual);
    }

    #[test]
    fn analytical_polarizability_and_dipole_derivatives_match_fd_closed_and_open_shell() {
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
        let mut ch3 = Structure::new(
            vec![
                Element::Carbon,
                Element::Hydrogen,
                Element::Hydrogen,
                Element::Hydrogen,
            ],
            vec![
                Point3::new(0.0, 0.0, 0.05),
                Point3::new(2.04, 0.0, 0.0),
                Point3::new(-1.02, 1.766, 0.0),
                Point3::new(-1.02, -1.766, 0.0),
            ],
        )
        .unwrap();
        ch3.num_unpaired = 1;
        let mut o2_triplet = Structure::new(
            vec![Element::Oxygen, Element::Oxygen],
            vec![Point3::new(0.0, 0.0, -1.14), Point3::new(0.0, 0.0, 1.14)],
        )
        .unwrap();
        o2_triplet.num_unpaired = 2;

        for (name, mol, is_open_shell, init_mag) in [
            ("H2O (closed)", h2o.clone(), false, None),
            ("NH2 (doublet)", nh2.clone(), true, Some(vec![1.0, 0.0, 0.0])),
            ("CH3 (doublet)", ch3.clone(), true, Some(vec![1.0, 0.0, 0.0, 0.0])),
            ("O2 (triplet)", o2_triplet.clone(), true, Some(vec![1.0, 1.0])),
        ] {
            let options = ScfOptions {
                energy_threshold: 1e-13,
                density_threshold: 1e-11,
                max_iterations: 300,
                initial_magnetic_moments: init_mag,
                ..Default::default()
            };
            let base_method = if is_open_shell {
                Gxtb::default().with_spin_polarization()
            } else {
                Gxtb::default()
            };
            let mut calc = base_method
                .clone()
                .with_response_level(super::super::super::ResponseLevel::Gradient)
                .prepare(mol.clone())
                .unwrap();
            let (pol_ana, dmu_ana) = calc
                .analytical_polarizability_and_dipole_derivatives(&options)
                .unwrap();

            // 1. Compare static polarizability against finite-field dipole derivative.
            let step = 5e-4;
            let mut reference = [[0.0; 3]; 3];
            for axis in 0..3 {
                let mut dipoles = [[0.0; 3]; 2];
                for (slot, sign) in [1.0, -1.0].into_iter().enumerate() {
                    let mut field = [0.0; 3];
                    field[axis] = sign * step;
                    let mut probe = base_method.clone().prepare(mol.clone()).unwrap();
                    let mut settings = options.clone();
                    settings.external_electric_field = Some(field);
                    dipoles[slot] = probe.dipole_moment(&settings).unwrap();
                }
                for row in 0..3 {
                    reference[row][axis] = (dipoles[0][row] - dipoles[1][row]) / (2.0 * step);
                }
            }
            let mut max_pol_err = 0.0_f64;
            for i in 0..3 {
                for j in 0..3 {
                    max_pol_err = max_pol_err
                        .max((pol_ana.tensor_au[i][j] - reference[i][j]).abs());
                }
            }

            // 2. Compare dipole derivatives against central finite differences of dipole_moment.
            let h = 2e-4;
            let mut dmu_fd = Array2::<Real>::zeros((3 * mol.natoms, 3));
            for iat in 0..mol.natoms {
                for dir in 0..3 {
                    let mut plus = mol.clone();
                    let mut minus = mol.clone();
                    plus.positions[iat][dir] += h;
                    minus.positions[iat][dir] -= h;
                    let mut calc_p = base_method.clone().prepare(plus).unwrap();
                    let mut calc_m = base_method.clone().prepare(minus).unwrap();
                    let mu_p = calc_p.dipole_moment(&options).unwrap();
                    let mu_m = calc_m.dipole_moment(&options).unwrap();
                    for beta in 0..3 {
                        dmu_fd[[3 * iat + dir, beta]] = (mu_p[beta] - mu_m[beta]) / (2.0 * h);
                    }
                }
            }
            let max_dmu_err = (&dmu_ana - &dmu_fd)
                .iter()
                .map(|x| x.abs())
                .fold(0.0_f64, f64::max);
            println!(
                "GXTB_ANA_POL_DMU {name:<14} iso_pol={:.4} max_pol_err={max_pol_err:.3e} max_dmu_err={max_dmu_err:.3e}",
                pol_ana.isotropic_au
            );
            assert!(
                max_pol_err < 5e-5,
                "{name}: analytical vs finite-field polarizability mismatch {max_pol_err:e}"
            );
            assert!(
                max_dmu_err < 5e-5,
                "{name}: analytical vs FD dipole derivative mismatch {max_dmu_err:e}"
            );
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
                .with_execution(crate::xtb::gxtb::scf::ExecutionPolicy::webgpu_required())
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
