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
        let options = ScfOptions { energy_tolerance: 1e-12, density_tolerance: 1e-10, max_iter: 300, ..Default::default() };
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
