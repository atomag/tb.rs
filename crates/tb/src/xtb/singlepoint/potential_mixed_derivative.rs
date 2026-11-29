// Analytic mixed derivatives T_a = (d/dR)|_{P_0, D_F} Tr[D_F . (F[P_0, R] - H_0(R))]
// for the density-dependent SCC potential sector V(q, R) and dense exchange K[P, q_sh, R].
//
// Given a reference density P_0 (in `wfn`) and a symmetric AO weight matrix D_F, let
//   dq = q(D_F) - q(0) = (dq_sh, dq_at, dmu, dTheta)
// be the linear Mulliken/multipole response induced by D_F at geometry R (computed by
// `gxtb_density_response_state`).
//
// At fixed (P_0, D_F), the nuclear derivative of Tr[D_F . F_SCC+K[P_0, R]] splits into:
//   1. Explicit fixed-charge potential-sector mixed derivatives:
//        (d^2 E_comp / dq dR) . dq = (d/dR)|_{q_0, dq} (dq^T V_comp(q_0; R))
//      for Shell-TB (TB1 onsite, TB1 offsite, TB2, TB3, TB4), AES (all 5 multipole ranks),
//      charge-dependent repulsion (route B), and D4S-rev dispersion.
//   2. Explicit dense-exchange mixed derivative and ladder handoffs:
//      Since K[P, q_sh; R]_{mu,nu} = cache(P, q_sh; R)_{mu,nu}
//                                    - (1/2) S_{mu,nu}(R) (r_{sh(mu)}(P; R) + r_{sh(nu)}(P; R)),
//      where E_K(P, q_sh; R) = (1/2) Tr[P . cache(P, q_sh; R)] is homogeneous quadratic in P
//      and affine in q_sh, and r_sh(P; R) = dE_K/dq_sh is homogeneous quadratic in P and
//      independent of q_sh, we have at every geometry R:
//        Tr[D_F . K[P_0, q_0; R]] = Tr[D_F . cache(P_0, q_0; R)] + r_sh(P_0; R)^T dq_sh(D_F; R)
//                                 = (E_K(P_0 + D_F, q_0; R) - E_K(P_0 - D_F, q_0; R)) / 2
//                                 + (E_K(P_0, q_0 + dq_sh; R) - E_K(P_0, q_0 - dq_sh; R)) / 2.
//      Varying P at fixed q_0 and varying q_sh at fixed P_0 separately avoids the cubic
//      P^2 q_sh cross term and yields exact algebraic polarization identities with no step
//      size and zero truncation error:
//        * explicit_mulliken_bocorr = (G_explicit(P_0 + D_F, q_0) - G_explicit(P_0 - D_F, q_0)) / 2
//        * density_overlap_handoff_adjoint (dA_P) = (A(P_0 + D_F, q_0) - A(P_0 - D_F, q_0)) / 2
//        * shell_charge_overlap_handoff_adjoint (dA_q) = (A(P_0, q_0 + dq_sh) - A(P_0, q_0 - dq_sh)) / 2
//        * overlap_handoff_adjoint = dA_P + dA_q
//        * shell_potential_handoff (dr_sh) = (r_sh(P_0 + D_F) - r_sh(P_0 - D_F)) / 2  (lowered with P_0)
//        * base_shell_potential_handoff = r_sh(P_0)                                   (lowered with D_F)
//        * qsh_for_qvszp = dq_sh, base_qsh_for_qvszp = q_0.

/// Exact explicit mixed term from a molecular quadratic charge interaction.
fn quadratic_interaction_mixed_component(
    mol: &Structure,
    geometry_response: Option<&Array2<Real>>,
    delta_charge: &Array1<Real>,
) -> Result<GxtbCartesianDerivativeComponent> {
    let mut gradient = Array2::zeros((mol.natoms, 3));
    let mut sigma = Array2::zeros((3, 3));
    if let Some(response) = geometry_response {
        if response.dim() != (3 * mol.natoms, mol.natoms) {
            return Err(Error::InvalidInput("invalid quadratic charge geometry response".into()));
        }
        let mixed = response.dot(delta_charge);
        for atom in 0..mol.natoms {
            for axis in 0..3 {
                let value = mixed[3 * atom + axis];
                gradient[[atom, axis]] = value;
                for direction in 0..3 {
                    sigma[[axis, direction]] += value * mol.positions[atom][direction];
                }
            }
        }
    }
    Ok(GxtbCartesianDerivativeComponent { gradient, sigma })
}

/// Per-component fixed-charge nuclear gradient and virial mixed derivatives
/// `(d^2 E_comp / dq dR) . dq` for the g-xTB SCC potential sector.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbPotentialSectorMixedDerivative {
    /// TB1 onsite mixed derivative `(d^2 E_{TB1,onsite} / dq dR) . dq`.
    pub tb1_onsite: GxtbCartesianDerivativeComponent,
    /// TB1 offsite fixed-reference mixed derivative `(d^2 E_{TB1,offsite} / dq dR) . dq`.
    pub tb1_offsite: GxtbCartesianDerivativeComponent,
    /// Combined TB1 (`tb1_onsite + tb1_offsite`) mixed derivative.
    pub tb1: GxtbCartesianDerivativeComponent,
    /// TB2 screened shell-Coulomb mixed derivative `(d^2 E_{TB2} / dq dR) . dq`.
    pub tb2: GxtbCartesianDerivativeComponent,
    /// TB3 two-body cubic shell mixed derivative `(d^2 E_{TB3} / dq dR) . dq`.
    pub tb3: GxtbCartesianDerivativeComponent,
    /// TB4 onsite quartic shell mixed derivative (zero explicit geometry dependence).
    pub tb4: GxtbCartesianDerivativeComponent,
    /// AES charge-dipole mixed derivative `(d^2 E_{AES,q-mu} / dm dR) . dm`.
    pub aes_charge_dipole: GxtbCartesianDerivativeComponent,
    /// AES dipole-dipole mixed derivative `(d^2 E_{AES,mu-mu} / dm dR) . dm`.
    pub aes_dipole_dipole: GxtbCartesianDerivativeComponent,
    /// AES charge-quadrupole mixed derivative `(d^2 E_{AES,q-Theta} / dm dR) . dm`.
    pub aes_charge_quadrupole: GxtbCartesianDerivativeComponent,
    /// AES dipole-quadrupole mixed derivative `(d^2 E_{AES,mu-Theta} / dm dR) . dm`.
    pub aes_dipole_quadrupole: GxtbCartesianDerivativeComponent,
    /// AES quadrupole-quadrupole mixed derivative `(d^2 E_{AES,Theta-Theta} / dm dR) . dm`.
    pub aes_quadrupole_quadrupole: GxtbCartesianDerivativeComponent,
    /// Sum of the five AES rank mixed derivatives.
    pub aes: GxtbCartesianDerivativeComponent,
    /// Charge-dependent repulsion (route B) mixed derivative `(d^2 E_{rep} / dq dR) . dq`.
    pub route_b_repulsion: GxtbCartesianDerivativeComponent,
    /// Self-consistent D4S-rev dispersion mixed derivative `(d^2 E_{D4} / dq dR) . dq`.
    pub dispersion: GxtbCartesianDerivativeComponent,
    /// Explicit fixed-charge geometry response of physical quadratic interactions.
    pub interaction: GxtbCartesianDerivativeComponent,
    /// Sum of all explicit potential-sector mixed derivative components.
    pub total: GxtbCartesianDerivativeComponent,
}

/// Dense-exchange mixed derivative and H0/Pulay/q-vSZP ladder handoffs for direction `(D_F, dq_sh)`.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbExchangeMixedDerivative {
    /// Explicit Mulliken/gamma and bond-order coordinate/virial derivative for `(P_0, D_F, q_0)`.
    pub explicit_mulliken_bocorr: GxtbCartesianDerivativeComponent,
    /// Complete symmetric AO overlap-handoff adjoint `dA = dA_P + dA_q` for `charge_xmat`.
    pub overlap_handoff_adjoint: Array2<Real>,
    /// Density-polarized overlap-handoff adjoint `dA_P = (A(P_0 + D_F, q_0) - A(P_0 - D_F, q_0)) / 2`.
    pub density_overlap_handoff_adjoint: Array2<Real>,
    /// Shell-charge-polarized overlap-handoff adjoint `dA_q = (A(P_0, q_0 + dq_sh) - A(P_0, q_0 - dq_sh)) / 2`.
    pub shell_charge_overlap_handoff_adjoint: Array2<Real>,
    /// Tangent exchange shell-potential handoff `dr_sh = (r_sh(P_0 + D_F) - r_sh(P_0 - D_F)) / 2`
    /// to be lowered with reference density `P_0` in the H0 derivative ladder.
    pub shell_potential_handoff: Array1<Real>,
    /// Base exchange shell-potential handoff `r_sh(P_0)` to be lowered with response density `D_F`
    /// in the H0 derivative ladder.
    pub base_shell_potential_handoff: Array1<Real>,
    /// Linear shell-charge response `dq_sh = q_sh(D_F) - q_sh(0)` for q-vSZP handoff.
    pub qsh_for_qvszp: Array1<Real>,
    /// Reference shell charges `q_0 = q_sh(P_0)` for q-vSZP handoff.
    pub base_qsh_for_qvszp: Array1<Real>,
}

/// Complete potential-sector and dense-exchange mixed derivative `T_a` and ladder handoffs
/// for differentiating `Tr[D_F . F[P_0, R]]` with respect to `R` at fixed `(P_0, D_F)`.
#[derive(Debug, Clone)]
pub struct GxtbPotentialAndExchangeMixedDerivative {
    /// Linear Mulliken/multipole response state `dq = q(D_F) - q(0)` with `density[0] = D_F`.
    pub response_state: ElectronicState,
    /// Prepared tangent SCC potential `dV = (d^2 E_SCC / dq^2)|_{q_0} . dq` (with `vat` spread to `vsh`/`vao`),
    /// ready to be lowered against `P_0` in the H0 derivative ladder.
    pub scc_potential_response: ScfPotentialScratch,
    /// Prepared base SCC potential `V(q_0)` (with `vat` spread to `vsh`/`vao`),
    /// ready to be lowered against `D_F` in the H0 derivative ladder.
    pub base_scc_potential: ScfPotentialScratch,
    /// Per-component and total explicit fixed-charge potential-sector mixed derivatives.
    pub potential_sector: GxtbPotentialSectorMixedDerivative,
    /// Dense-exchange explicit mixed derivative and H0/Pulay/q-vSZP ladder handoffs.
    pub exchange: GxtbExchangeMixedDerivative,
    /// Combined explicit Cartesian nuclear gradient (`potential_sector.total.gradient + exchange.explicit_mulliken_bocorr.gradient`).
    pub gradient: Array2<Real>,
    /// Combined explicit strain derivative (`potential_sector.total.sigma + exchange.explicit_mulliken_bocorr.sigma`).
    pub sigma: Array2<Real>,
}

/// Shell-TB and AES subset of [`GxtbPotentialSectorMixedDerivative`].
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbTbAesMixedDerivative {
    pub tb1_onsite: GxtbCartesianDerivativeComponent,
    pub tb1_offsite: GxtbCartesianDerivativeComponent,
    pub tb1: GxtbCartesianDerivativeComponent,
    pub tb2: GxtbCartesianDerivativeComponent,
    pub tb3: GxtbCartesianDerivativeComponent,
    pub tb4: GxtbCartesianDerivativeComponent,
    pub aes_charge_dipole: GxtbCartesianDerivativeComponent,
    pub aes_dipole_dipole: GxtbCartesianDerivativeComponent,
    pub aes_charge_quadrupole: GxtbCartesianDerivativeComponent,
    pub aes_dipole_quadrupole: GxtbCartesianDerivativeComponent,
    pub aes_quadrupole_quadrupole: GxtbCartesianDerivativeComponent,
    pub aes: GxtbCartesianDerivativeComponent,
}

#[allow(clippy::too_many_arguments)]
pub fn gxtb_tb_aes_mixed_derivative_from_live_moments(
    mol: &Structure,
    components: &PreparedSystem,
    shell_tb: &mut Expansion,
    aes: &Electrostatics,
    atomic_charges: &Array1<Real>,
    shell_charges: &Array1<Real>,
    dipoles: &Array2<Real>,
    quadrupoles: &Array2<Real>,
    atomic_charge_response: &Array1<Real>,
    shell_charge_response: &Array1<Real>,
    dipole_response: &Array2<Real>,
    quadrupole_response: &Array2<Real>,
) -> Result<GxtbTbAesMixedDerivative> {
    if atomic_charges.len() != mol.natoms || atomic_charge_response.len() != mol.natoms {
        return Err(Error::InvalidInput(format!(
            "g-xTB TB/AES mixed derivative atomic-charge extent mismatch: got ({}, {}), expected {}",
            atomic_charges.len(),
            atomic_charge_response.len(),
            mol.natoms
        )));
    }
    if shell_charges.len() != components.acp_basis.nsh
        || shell_charge_response.len() != components.acp_basis.nsh
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB TB/AES mixed derivative shell-charge extent mismatch: got ({}, {}), expected {}",
            shell_charges.len(),
            shell_charge_response.len(),
            components.acp_basis.nsh
        )));
    }
    if dipoles.dim() != (3, mol.natoms) || dipole_response.dim() != (3, mol.natoms) {
        return Err(Error::InvalidInput(format!(
            "g-xTB TB/AES mixed derivative dipole extent mismatch: got ({:?}, {:?}), expected (3, {})",
            dipoles.dim(),
            dipole_response.dim(),
            mol.natoms
        )));
    }
    if quadrupoles.dim() != (6, mol.natoms) || quadrupole_response.dim() != (6, mol.natoms) {
        return Err(Error::InvalidInput(format!(
            "g-xTB TB/AES mixed derivative quadrupole extent mismatch: got ({:?}, {:?}), expected (6, {})",
            quadrupoles.dim(),
            quadrupole_response.dim(),
            mol.natoms
        )));
    }
    let internal_coordination = components
        .internal_coordination_derivatives
        .as_ref()
        .ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB TB/AES mixed derivative is missing the prepared internal-CN derivative bundle"
                    .to_string(),
            )
        })?;
    let internal_cn = internal_coordination.coordination_numbers();
    let internal_dcndr = internal_coordination.cartesian_derivatives();
    let internal_dcnd_l = internal_coordination.lattice_derivatives();

    let tb = shell_tb.fixed_charge_explicit_gradient_response_with_cn_lattice_derivatives(
        mol,
        &components.acp_basis,
        internal_cn,
        internal_dcndr,
        internal_dcnd_l,
        atomic_charges.view(),
        shell_charges.view(),
        atomic_charge_response.view(),
        shell_charge_response.view(),
    )?;

    // Each AES multipole rank energy and its scale adjoint are homogeneous quadratic forms
    // in m = (q_at, mu, Theta). The directional derivative along dm at m_0 is therefore given
    // exactly by the polarization identity (g_AES(m_0 + dm) - g_AES(m_0 - dm)) / 2.
    let q_plus = atomic_charges + atomic_charge_response;
    let q_minus = atomic_charges - atomic_charge_response;
    let dip_plus = dipoles + dipole_response;
    let dip_minus = dipoles - dipole_response;
    let quad_plus = quadrupoles + quadrupole_response;
    let quad_minus = quadrupoles - quadrupole_response;
    let q_plus_slice = q_plus.as_slice().ok_or_else(|| {
        Error::InvalidInput("g-xTB AES perturbed charges are not contiguous".to_string())
    })?;
    let q_minus_slice = q_minus.as_slice().ok_or_else(|| {
        Error::InvalidInput("g-xTB AES perturbed charges are not contiguous".to_string())
    })?;

    let (ranks_plus, ranks_minus) = if mol.periodic == PeriodicBoundary::None {
        (
            aes.finite_rank_gradient_sigma_and_scale_adjoints(
                mol,
                q_plus_slice,
                &dip_plus,
                &quad_plus,
            )?,
            aes.finite_rank_gradient_sigma_and_scale_adjoints(
                mol,
                q_minus_slice,
                &dip_minus,
                &quad_minus,
            )?,
        )
    } else {
        (
            aes.periodic_rank_gradient_sigma_and_scale_adjoints(
                mol,
                q_plus_slice,
                &dip_plus,
                &quad_plus,
            )?,
            aes.periodic_rank_gradient_sigma_and_scale_adjoints(
                mol,
                q_minus_slice,
                &dip_minus,
                &quad_minus,
            )?,
        )
    };

    let scale_dcn = gxtb_aes_dipole_response_scale_cn_derivatives(mol, internal_cn)?;
    let mut aes_components = Vec::with_capacity(5);
    for rank in 0..5 {
        let mut gradient = (&ranks_plus.gradient[rank] - &ranks_minus.gradient[rank]) * 0.5;
        let mut sigma = (&ranks_plus.sigma[rank] - &ranks_minus.sigma[rank]) * 0.5;
        let scale_adjoint =
            (&ranks_plus.scale_adjoint[rank] - &ranks_minus.scale_adjoint[rank]) * 0.5;
        apply_aes_scale_adjoint_cn_chain(
            mol,
            scale_adjoint.as_slice().expect("contiguous AES adjoint"),
            &scale_dcn,
            internal_dcndr,
            internal_dcnd_l,
            &mut gradient,
            &mut sigma,
        );
        if mol.periodic != PeriodicBoundary::None && (rank == 3 || rank == 4) {
            let raw = sigma.clone();
            for a in 0..3 {
                for b in 0..3 {
                    sigma[[a, b]] = 0.5 * (raw[[a, b]] + raw[[b, a]]);
                }
            }
        }
        aes_components.push(GxtbCartesianDerivativeComponent { gradient, sigma });
    }

    let (tb1_onsite, tb1_offsite, tb1, tb2, tb3) = if mol.periodic != PeriodicBoundary::None {
        let tb1_onsite = GxtbCartesianDerivativeComponent {
            gradient: tb.first_order_onsite.clone(),
            sigma: tb.first_order_onsite_sigma.clone(),
        };
        let tb1_offsite = GxtbCartesianDerivativeComponent {
            gradient: tb.first_order_offsite.clone(),
            sigma: tb.first_order_offsite_sigma.clone(),
        };
        let tb1 = GxtbCartesianDerivativeComponent {
            gradient: &tb.first_order_onsite + &tb.first_order_offsite,
            sigma: &tb.first_order_onsite_sigma + &tb.first_order_offsite_sigma,
        };
        let tb2 = GxtbCartesianDerivativeComponent {
            gradient: tb.second_order,
            sigma: tb.second_order_sigma,
        };
        let tb3 = GxtbCartesianDerivativeComponent {
            gradient: tb.third_order,
            sigma: tb.third_order_sigma,
        };
        (tb1_onsite, tb1_offsite, tb1, tb2, tb3)
    } else {
        let tb1_onsite = component_with_molecular_sigma(mol, tb.first_order_onsite.clone());
        let tb1_offsite = component_with_molecular_sigma(mol, tb.first_order_offsite.clone());
        let tb1 = component_with_molecular_sigma(
            mol,
            &tb.first_order_onsite + &tb.first_order_offsite,
        );
        let tb2 = component_with_molecular_sigma(mol, tb.second_order);
        let tb3 = component_with_molecular_sigma(mol, tb.third_order);
        (tb1_onsite, tb1_offsite, tb1, tb2, tb3)
    };
    let tb4 = component_with_molecular_sigma(mol, tb.fourth_order);

    let mut aes_total_gradient = Array2::<Real>::zeros((mol.natoms, 3));
    let mut aes_total_sigma = Array2::<Real>::zeros((3, 3));
    for comp in &aes_components {
        aes_total_gradient += &comp.gradient;
        aes_total_sigma += &comp.sigma;
    }
    let mut aes_iter = aes_components.into_iter();
    Ok(GxtbTbAesMixedDerivative {
        tb1_onsite,
        tb1_offsite,
        tb1,
        tb2,
        tb3,
        tb4,
        aes_charge_dipole: aes_iter.next().unwrap(),
        aes_dipole_dipole: aes_iter.next().unwrap(),
        aes_charge_quadrupole: aes_iter.next().unwrap(),
        aes_dipole_quadrupole: aes_iter.next().unwrap(),
        aes_quadrupole_quadrupole: aes_iter.next().unwrap(),
        aes: GxtbCartesianDerivativeComponent {
            gradient: aes_total_gradient,
            sigma: aes_total_sigma,
        },
    })
}

/// Evaluate the exact dense-exchange mixed derivative and ladder handoffs for `(P_0, D_F, q_0, dq_sh)`.
pub fn gxtb_exchange_runtime_mixed_derivative_split_with_shell_charges(
    mol: &Structure,
    components: &PreparedSystem,
    exchange: &mut ExchangeFock,
    base_density: &Array2<Real>,
    d_density: &Array2<Real>,
    base_shell_charges: &Array1<Real>,
    shell_charge_response: &Array1<Real>,
) -> Result<GxtbExchangeMixedDerivative> {
    if !exchange.supports_quadratic_density_response() {
        return Err(Error::InvalidInput(
            "analytic exchange mixed derivative requires the released exclusive KFOCK owner without local response"
                .to_string(),
        ));
    }
    let nao = components.acp_basis.nao();
    let nsh = components.acp_basis.nsh;
    if base_density.dim() != (nao, nao)
        || d_density.dim() != (nao, nao)
        || base_density.iter().any(|x| !x.is_finite())
        || d_density.iter().any(|x| !x.is_finite())
    {
        return Err(Error::InvalidInput(
            "g-xTB exchange mixed derivative requires finite square AO density matrices".to_string(),
        ));
    }
    if base_shell_charges.len() != nsh
        || shell_charge_response.len() != nsh
        || base_shell_charges.iter().any(|x| !x.is_finite())
        || shell_charge_response.iter().any(|x| !x.is_finite())
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB exchange mixed derivative needs {nsh} finite shell charges, got ({}, {})",
            base_shell_charges.len(),
            shell_charge_response.len()
        )));
    }

    let p_plus = [base_density + d_density];
    let p_minus = [base_density - d_density];
    let p_base = [base_density.clone()];
    let q_plus = base_shell_charges + shell_charge_response;
    let q_minus = base_shell_charges - shell_charge_response;

    // 1. Polarize P at fixed q_0:
    //    * explicit_mulliken_bocorr is homogeneous quadratic in P and independent of q_sh.
    //    * overlap_handoff_adjoint is homogeneous quadratic in P at fixed q_0.
    let deriv_p_plus = exchange.kfock_runtime_derivative_for_density_with_shell_charges(
        mol,
        &components.acp_basis,
        &components.scf_integrals.overlap,
        &p_plus,
        1,
        Some(base_shell_charges.view()),
    )?;
    let deriv_p_minus = exchange.kfock_runtime_derivative_for_density_with_shell_charges(
        mol,
        &components.acp_basis,
        &components.scf_integrals.overlap,
        &p_minus,
        1,
        Some(base_shell_charges.view()),
    )?;
    let explicit_gradient = (&deriv_p_plus.explicit_mulliken_bocorr_gradient
        - &deriv_p_minus.explicit_mulliken_bocorr_gradient)
        * 0.5;
    let explicit_sigma = (&deriv_p_plus.explicit_mulliken_bocorr_sigma
        - &deriv_p_minus.explicit_mulliken_bocorr_sigma)
        * 0.5;
    let density_overlap_handoff_adjoint =
        (&deriv_p_plus.overlap_handoff_adjoint - &deriv_p_minus.overlap_handoff_adjoint) * 0.5;

    // 2. Polarize q_sh at fixed P_0:
    //    * overlap_handoff_adjoint is affine in q_sh at fixed P_0.
    //    Separating P-polarization from q_sh-polarization eliminates the cubic P^2 * q_sh term.
    let deriv_q_plus = exchange.kfock_runtime_derivative_for_density_with_shell_charges(
        mol,
        &components.acp_basis,
        &components.scf_integrals.overlap,
        &p_base,
        1,
        Some(q_plus.view()),
    )?;
    let deriv_q_minus = exchange.kfock_runtime_derivative_for_density_with_shell_charges(
        mol,
        &components.acp_basis,
        &components.scf_integrals.overlap,
        &p_base,
        1,
        Some(q_minus.view()),
    )?;
    let shell_charge_overlap_handoff_adjoint =
        (&deriv_q_plus.overlap_handoff_adjoint - &deriv_q_minus.overlap_handoff_adjoint) * 0.5;
    let overlap_handoff_adjoint =
        &density_overlap_handoff_adjoint + &shell_charge_overlap_handoff_adjoint;

    // 3. Polarize the shell-potential handoff r_sh(P) = dE_K/dq_sh (homogeneous quadratic in P
    //    and independent of q_sh) and evaluate the base handoff r_sh(P_0) last so the live
    //    exchange owner retains the reference-state handoff.
    let mut eval_shell_handoff = |density_slice: &[Array2<Real>]| -> Result<Array1<Real>> {
        let mut scratch_fock = vec![Array2::<Real>::zeros((nao, nao))];
        exchange.add_fock(
            DenseFockInput {
                structure: mol,
                basis: &components.acp_basis,
                overlap: &components.scf_integrals.overlap,
                density: density_slice,
                nspin: 1,
                charge_shell_charges: Some(base_shell_charges.view()),
            },
            &mut scratch_fock,
        )?;
        Ok(exchange
            .last_shell_potential_handoff()
            .ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB exchange mixed derivative missing shell-potential handoff".to_string(),
                )
            })?
            .to_owned())
    };
    let r_plus = eval_shell_handoff(&p_plus)?;
    let r_minus = eval_shell_handoff(&p_minus)?;
    let shell_potential_handoff = (&r_plus - &r_minus) * 0.5;
    let base_shell_potential_handoff = eval_shell_handoff(&p_base)?;

    Ok(GxtbExchangeMixedDerivative {
        explicit_mulliken_bocorr: GxtbCartesianDerivativeComponent {
            gradient: explicit_gradient,
            sigma: explicit_sigma,
        },
        overlap_handoff_adjoint,
        density_overlap_handoff_adjoint,
        shell_charge_overlap_handoff_adjoint,
        shell_potential_handoff,
        base_shell_potential_handoff,
        qsh_for_qvszp: shell_charge_response.clone(),
        base_qsh_for_qvszp: base_shell_charges.clone(),
    })
}

/// Evaluate the standalone fixed-`qeff` dense-exchange mixed derivative:
///   * `fixed_shell_charges`: derivative of `Tr[D_F . cache(P_0, q_0; R)] + r_sh(P_0; R)^T dq_sh`
///     at fixed `(P_0, D_F, q_0, dq_sh, qeff)`, i.e. `explicit_mulliken_bocorr` plus the
///     fixed-basis overlap derivative contracted with `overlap_handoff_adjoint = dA_P + dA_q`.
///   * `with_shell_potential_overlap`: adds the fixed-basis overlap derivatives of `q_0(R)`
///     (contracted with `shell_potential_handoff` and `P_0`) and `dq_sh(R)` (contracted with
///     `base_shell_potential_handoff` and `D_F`), giving the full fixed-`qeff` derivative of
///     `Tr[D_F . K[P_0, q_sh(P_0; R); R]]`.
pub fn gxtb_exchange_fixed_qeff_mixed_derivative_with_shell_charges(
    mol: &Structure,
    components: &PreparedSystem,
    exchange: &mut ExchangeFock,
    base_density: &Array2<Real>,
    d_density: &Array2<Real>,
    base_shell_charges: &Array1<Real>,
    shell_charge_response: &Array1<Real>,
) -> Result<(
    GxtbExchangeMixedDerivative,
    GxtbCartesianDerivativeComponent,
    GxtbCartesianDerivativeComponent,
)> {
    if mol.periodic != PeriodicBoundary::None {
        return Err(Error::InvalidInput(
            "standalone fixed-qeff exchange mixed derivative is defined for finite molecules only"
                .to_string(),
        ));
    }
    let runtime_split = gxtb_exchange_runtime_mixed_derivative_split_with_shell_charges(
        mol,
        components,
        exchange,
        base_density,
        d_density,
        base_shell_charges,
        shell_charge_response,
    )?;

    let p_plus = [base_density + d_density];
    let p_minus = [base_density - d_density];
    let p_base = [base_density.clone()];
    let q_plus = base_shell_charges + shell_charge_response;
    let q_minus = base_shell_charges - shell_charge_response;

    let split_p_plus = exchange.kfock_derivative_split_for_density_with_shell_charges(
        mol,
        &components.acp_basis,
        &components.scf_integrals.overlap,
        &p_plus,
        1,
        Some(base_shell_charges.view()),
    )?;
    let split_p_minus = exchange.kfock_derivative_split_for_density_with_shell_charges(
        mol,
        &components.acp_basis,
        &components.scf_integrals.overlap,
        &p_minus,
        1,
        Some(base_shell_charges.view()),
    )?;
    let split_q_plus = exchange.kfock_derivative_split_for_density_with_shell_charges(
        mol,
        &components.acp_basis,
        &components.scf_integrals.overlap,
        &p_base,
        1,
        Some(q_plus.view()),
    )?;
    let split_q_minus = exchange.kfock_derivative_split_for_density_with_shell_charges(
        mol,
        &components.acp_basis,
        &components.scf_integrals.overlap,
        &p_base,
        1,
        Some(q_minus.view()),
    )?;

    let overlap_handoff_gradient = (&split_p_plus.overlap_handoff_gradient
        - &split_p_minus.overlap_handoff_gradient
        + &split_q_plus.overlap_handoff_gradient
        - &split_q_minus.overlap_handoff_gradient)
        * 0.5;
    let overlap_handoff_sigma = (&split_p_plus.overlap_handoff_sigma
        - &split_p_minus.overlap_handoff_sigma
        + &split_q_plus.overlap_handoff_sigma
        - &split_q_minus.overlap_handoff_sigma)
        * 0.5;

    let fixed_q_total = GxtbCartesianDerivativeComponent {
        gradient: &runtime_split.explicit_mulliken_bocorr.gradient + &overlap_handoff_gradient,
        sigma: &runtime_split.explicit_mulliken_bocorr.sigma + &overlap_handoff_sigma,
    };

    let shell_overlap_tangent = fixed_density_shell_potential_overlap_response(
        mol,
        &components.acp_basis,
        std::slice::from_ref(base_density),
        &runtime_split.shell_potential_handoff,
    )?;
    let shell_overlap_base = fixed_density_shell_potential_overlap_response(
        mol,
        &components.acp_basis,
        std::slice::from_ref(d_density),
        &runtime_split.base_shell_potential_handoff,
    )?;
    let full_fixed_qeff_total = GxtbCartesianDerivativeComponent {
        gradient: &fixed_q_total.gradient
            + &shell_overlap_tangent.gradient
            + &shell_overlap_base.gradient,
        sigma: &fixed_q_total.sigma + &shell_overlap_tangent.sigma + &shell_overlap_base.sigma,
    };

    Ok((runtime_split, fixed_q_total, full_fixed_qeff_total))
}

/// Evaluate the full potential-sector and dense-exchange mixed derivative `T_a` and ladder handoffs
/// at fixed `(P_0, D_F)` using a prepared single-point execution runtime.
pub(crate) fn xtb_gxtb_potential_and_exchange_mixed_derivative_with_runtime(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    wfn: &ElectronicState,
    d_density: &Array2<Real>,
    accuracy: &ScfOptions,
    runtime: &mut SinglepointExecutionRuntime,
) -> Result<GxtbPotentialAndExchangeMixedDerivative> {
    if !calc.h0.is_gxtb() {
        return Err(Error::InvalidInput(
            "g-xTB potential/exchange mixed derivative is implemented for native g-xTB only"
                .to_string(),
        ));
    }
    if wfn.nspin.max(1) != 1 || wfn.density.len() != 1 {
        return Err(Error::InvalidInput(
            "analytic potential/exchange mixed derivative is implemented for the closed-shell restricted channel only"
                .to_string(),
        ));
    }
    let nao = calc.basis.nao();
    if d_density.dim() != (nao, nao) || d_density.iter().any(|x| !x.is_finite()) {
        return Err(Error::InvalidInput(
            "mixed derivative weight density D_F must be a finite square AO matrix".to_string(),
        ));
    }

    prepare_singlepoint_runtime(
        runtime,
        mol,
        calc,
        true,
        accuracy.integral_cutoff,
        &accuracy.gxtb_execution,
        &accuracy.gxtb_adapter,
    )?;
    calc.dispersion.update(mol, &mut runtime.dispersion_cache)?;
    let interaction_kernel = prepare_quadratic_interaction_kernel(mol, calc, runtime)?;
    let interaction_geometry = if interaction_kernel.is_some() {
        Some(calc.interactions
            .quadratic_charge_geometry_response(mol, &mut runtime.interaction_cache, wfn)?
            .ok_or_else(|| Error::InvalidInput(
                "quadratic charge interaction has no analytic geometry response".into(),
            ))?)
    } else {
        None
    };


    let mut dispersion_cache = std::mem::take(&mut runtime.dispersion_cache);
    let result = (|| -> Result<GxtbPotentialAndExchangeMixedDerivative> {
        let prepared = runtime.scf.runtime_view_mut()?;
        let geometry = prepared.geometry.ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB potential/exchange mixed derivative is missing geometry cache".to_string(),
            )
        })?;
        let PreparedMethodScfRuntimeMut::Gxtb(gxtb) = prepared.method else {
            return Err(Error::InvalidInput(
                "g-xTB potential/exchange mixed derivative requires a prepared g-xTB runtime"
                    .to_string(),
            ));
        };
        let components = gxtb.pre_scf_components.as_deref().ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB potential/exchange mixed derivative is missing prepared pre-SCF components"
                    .to_string(),
            )
        })?;
        let internal_coordination = components
            .internal_coordination_derivatives
            .as_ref()
            .ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB potential/exchange mixed derivative is missing internal-CN derivatives"
                        .to_string(),
                )
            })?;

        let projection_cache = crate::electronic::integrals::MullikenProjectionCache::from_basis(
            &calc.basis,
            calc.basis.nsh(),
            mol.natoms,
        );
        let response_state = gxtb_density_response_state(
            wfn,
            d_density,
            &geometry.integrals,
            &geometry.sparse_kernel_cache,
            &projection_cache,
        );

        let qat_0 = wfn.qat.first().ok_or_else(|| {
            Error::InvalidInput("reference wavefunction is missing charge-channel qat".to_string())
        })?;
        let qsh_0 = wfn.qsh.first().ok_or_else(|| {
            Error::InvalidInput("reference wavefunction is missing charge-channel qsh".to_string())
        })?;
        let dip_0 = wfn.dpat.first().ok_or_else(|| {
            Error::InvalidInput("reference wavefunction is missing charge-channel dpat".to_string())
        })?;
        let quad_0 = wfn.qpat.first().ok_or_else(|| {
            Error::InvalidInput("reference wavefunction is missing charge-channel qpat".to_string())
        })?;

        let dq_at = response_state.qat.first().ok_or_else(|| {
            Error::InvalidInput("response wavefunction is missing charge-channel qat".to_string())
        })?;
        let dq_sh = response_state.qsh.first().ok_or_else(|| {
            Error::InvalidInput("response wavefunction is missing charge-channel qsh".to_string())
        })?;
        let d_dip = response_state.dpat.first().ok_or_else(|| {
            Error::InvalidInput("response wavefunction is missing charge-channel dpat".to_string())
        })?;
        let d_quad = response_state.qpat.first().ok_or_else(|| {
            Error::InvalidInput("response wavefunction is missing charge-channel qpat".to_string())
        })?;

        // 1. Prepare base SCC potential V(q_0) and tangent SCC potential dV = (d^2 E_SCC / dq^2) . dq
        //    for the downstream H0 derivative ladder.
        let gxtb_dispersion = gxtb.dispersion.as_ref();
        let mut base_scratch = ScfScratch::new(mol, &calc.basis, nao, 1);
        base_scratch.ensure_scc_potential(mol, &calc.basis, 1);
        base_scratch.scc_potential.reset();
        let mut response_scratch = ScfScratch::new(mol, &calc.basis, nao, 1);
        response_scratch.ensure_scc_potential(mol, &calc.basis, 1);
        response_scratch.scc_potential.reset();
        {
            use crate::scf::model::ScfMethodHooks;
            let mut hooks = crate::xtb::gxtb::scf::hooks::GxtbScfHooks::new(
                &gxtb.aes,
                &mut gxtb.shell_tb_runtime,
                &gxtb.spin_polarization,
                gxtb.pre_scf_components.as_deref(),
                &gxtb.model,
                &mut gxtb.model_cache,
                gxtb::scf::IterationPolicy::CpuF64,
                #[cfg(feature = "webgpu")]
                None,
            );
            hooks.add_potential(
                crate::scf::model::ScfMethodInput {
                    structure: mol,
                    basis: &calc.basis,
                    wavefunction: wfn,
                },
                &mut base_scratch.scc_potential,
                &mut base_scratch.multipole_input,
                &mut base_scratch.disp_vat,
            )?;
            hooks.add_potential_response(
                crate::scf::model::ScfMethodInput {
                    structure: mol,
                    basis: &calc.basis,
                    wavefunction: wfn,
                },
                &response_state,
                &mut response_scratch.scc_potential,
                &mut response_scratch.multipole_input,
                &mut response_scratch.disp_vat,
            )?;
        }
        if let Some(dispersion) = gxtb_dispersion {
            crate::scf::runtime::prepare_disp_vat_buffer(&mut base_scratch.disp_vat, mol.natoms);
            dispersion.accumulate_scf_potential(
                mol,
                &mut dispersion_cache,
                wfn,
                &mut base_scratch.disp_vat,
            )?;
            for (iat, v) in base_scratch
                .disp_vat
                .iter()
                .copied()
                .enumerate()
                .take(mol.natoms)
            {
                base_scratch.scc_potential.vat[[iat, 0]] += v;
            }

            crate::scf::runtime::prepare_disp_vat_buffer(
                &mut response_scratch.disp_vat,
                mol.natoms,
            );
            dispersion.accumulate_scf_potential_response(
                mol,
                &mut dispersion_cache,
                wfn,
                &response_state,
                &mut response_scratch.disp_vat,
            )?;
            for (iat, v) in response_scratch
                .disp_vat
                .iter()
                .copied()
                .enumerate()
                .take(mol.natoms)
            {
                response_scratch.scc_potential.vat[[iat, 0]] += v;
            }
        }
        if let Some(kernel) = &interaction_kernel {
            let base = kernel.dot(qat_0);
            let response = kernel.dot(dq_at);
            for atom in 0..mol.natoms {
                base_scratch.scc_potential.vat[[atom, 0]] += base[atom];
                response_scratch.scc_potential.vat[[atom, 0]] += response[atom];
            }
        }
        crate::scf::fock::prepare_shell_potential_for_fock(
            &mut base_scratch.scc_potential,
            &calc.basis,
            mol,
        );
        crate::scf::fock::prepare_shell_potential_for_fock(
            &mut response_scratch.scc_potential,
            &calc.basis,
            mol,
        );

        // 2. Evaluate explicit fixed-charge potential-sector mixed derivatives:
        //    Shell-TB (TB1 onsite, TB1 offsite, TB2, TB3, TB4) + AES (5 ranks).
        let tb_aes = gxtb_tb_aes_mixed_derivative_from_live_moments(
            mol,
            components,
            &mut gxtb.shell_tb_runtime,
            &gxtb.aes,
            qat_0,
            qsh_0,
            dip_0,
            quad_0,
            dq_at,
            dq_sh,
            d_dip,
            d_quad,
        )?;

        // 3. Evaluate charge-dependent repulsion (route B) mixed derivative.
        let qat_0_slice = qat_0.as_slice().ok_or_else(|| {
            Error::InvalidInput("reference atomic charges must be contiguous".to_string())
        })?;
        let dq_at_slice = dq_at.as_slice().ok_or_else(|| {
            Error::InvalidInput("response atomic charges must be contiguous".to_string())
        })?;
        let mut rep_gradient = Array2::<Real>::zeros((mol.natoms, 3));
        let mut rep_sigma = Array2::<Real>::zeros((3, 3));
        gxtb.model
            .repulsion_gradient_sigma_response_from_pre_scf_state_fixed_charges(
                &components.state,
                internal_coordination.cartesian_derivatives(),
                internal_coordination.lattice_derivatives(),
                qat_0_slice,
                dq_at_slice,
                &mut gxtb.model_cache,
                &mut rep_gradient,
                &mut rep_sigma,
            )?;
        let route_b_repulsion = GxtbCartesianDerivativeComponent {
            gradient: rep_gradient,
            sigma: rep_sigma,
        };

        // 4. Evaluate D4S-rev dispersion mixed derivative.
        let mut disp_gradient = Array2::<Real>::zeros((mol.natoms, 3));
        let mut disp_sigma = Array2::<Real>::zeros((3, 3));
        calc.dispersion.accumulate_scf_gradient_sigma_response(
            mol,
            &mut dispersion_cache,
            wfn,
            &response_state,
            &mut disp_gradient,
            &mut disp_sigma,
        )?;
        let dispersion = GxtbCartesianDerivativeComponent {
            gradient: disp_gradient,
            sigma: disp_sigma,
        };

        let interaction = quadratic_interaction_mixed_component(
            mol, interaction_geometry.as_ref(), dq_at,
        )?;
        let mut potential_total_gradient = Array2::<Real>::zeros((mol.natoms, 3));
        let mut potential_total_sigma = Array2::<Real>::zeros((3, 3));
        for owner in [
            &tb_aes.tb1,
            &tb_aes.tb2,
            &tb_aes.tb3,
            &tb_aes.tb4,
            &tb_aes.aes,
            &route_b_repulsion,
            &dispersion,
            &interaction,
        ] {
            potential_total_gradient += &owner.gradient;
            potential_total_sigma += &owner.sigma;
        }
        let potential_sector = GxtbPotentialSectorMixedDerivative {
            tb1_onsite: tb_aes.tb1_onsite,
            tb1_offsite: tb_aes.tb1_offsite,
            tb1: tb_aes.tb1,
            tb2: tb_aes.tb2,
            tb3: tb_aes.tb3,
            tb4: tb_aes.tb4,
            aes_charge_dipole: tb_aes.aes_charge_dipole,
            aes_dipole_dipole: tb_aes.aes_dipole_dipole,
            aes_charge_quadrupole: tb_aes.aes_charge_quadrupole,
            aes_dipole_quadrupole: tb_aes.aes_dipole_quadrupole,
            aes_quadrupole_quadrupole: tb_aes.aes_quadrupole_quadrupole,
            aes: tb_aes.aes,
            route_b_repulsion,
            dispersion,
            interaction,
            total: GxtbCartesianDerivativeComponent {
                gradient: potential_total_gradient,
                sigma: potential_total_sigma,
            },
        };

        // 5. Evaluate dense-exchange mixed derivative and ladder handoffs.
        let dense_fock = gxtb.dense_fock.as_deref_mut().ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB mixed derivative runtime is missing its live dense-exchange owner"
                    .to_string(),
            )
        })?;
        let live_exchange = dense_fock
            .as_any_mut()
            .downcast_mut::<ExchangeFock>()
            .ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB mixed derivative runtime dense-exchange owner has the wrong type"
                        .to_string(),
                )
            })?;
        let exchange = gxtb_exchange_runtime_mixed_derivative_split_with_shell_charges(
            mol,
            components,
            live_exchange,
            &wfn.density[0],
            d_density,
            qsh_0,
            dq_sh,
        )?;

        let gradient =
            &potential_sector.total.gradient + &exchange.explicit_mulliken_bocorr.gradient;
        let sigma = &potential_sector.total.sigma + &exchange.explicit_mulliken_bocorr.sigma;

        Ok(GxtbPotentialAndExchangeMixedDerivative {
            response_state,
            scc_potential_response: response_scratch.scc_potential,
            base_scc_potential: base_scratch.scc_potential,
            potential_sector,
            exchange,
            gradient,
            sigma,
        })
    })();
    runtime.dispersion_cache = dispersion_cache;
    result
}

/// Evaluate the complete explicit nuclear derivative contraction
/// `d/dR|_{P_0, D_F, D_S} (Tr[D_F . F[P_0; R]] + Tr[D_S . S(R)])`
/// for a closed-shell native g-xTB reference state `wfn` (`P_0 = wfn.density[0]`),
/// symmetric Fock weight `d_fock` (`D_F`), and symmetric overlap weight `d_overlap` (`D_S`).
pub(crate) fn xtb_gxtb_explicit_nuclear_derivative_contraction_with_runtime(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    wfn: &ElectronicState,
    d_fock: &Array2<Real>,
    d_overlap: &Array2<Real>,
    accuracy: &ScfOptions,
    runtime: &mut SinglepointExecutionRuntime,
) -> Result<GxtbCartesianDerivativeComponent> {
    let nao = calc.basis.nao();
    if d_overlap.dim() != (nao, nao) || d_overlap.iter().any(|x| !x.is_finite()) {
        return Err(Error::InvalidInput(
            "explicit nuclear derivative overlap weight D_S must be a finite square AO matrix"
                .to_string(),
        ));
    }
    let mixed = xtb_gxtb_potential_and_exchange_mixed_derivative_with_runtime(
        mol, calc, wfn, d_fock, accuracy, runtime,
    )?;
    let mut base_vao = Array2::<Real>::zeros((nao, 1));
    let base_potential = finalize_scf_potential_from_scratch(
        &mixed.base_scc_potential,
        &calc.basis,
        &mut base_vao,
    );
    let mut response_vao = Array2::<Real>::zeros((nao, 1));
    let response_potential = finalize_scf_potential_from_scratch(
        &mixed.scc_potential_response,
        &calc.basis,
        &mut response_vao,
    );
    // H0/Pulay sign convention: the ladder differentiates -Tr[charge_xmat . S(R)],
    // so pass charge_xmat = mixed.exchange.overlap_handoff_adjoint - D_S.
    let charge_xmat_df = &mixed.exchange.overlap_handoff_adjoint - d_overlap;
    let ladder_df = compute_gxtb_hamiltonian_ladder_response_gradient(
        mol,
        calc,
        accuracy,
        runtime,
        d_fock,
        &charge_xmat_df,
        &base_potential,
        Some(mixed.exchange.base_shell_potential_handoff.view()),
        Some(mixed.exchange.base_qsh_for_qvszp.view()),
        None,
    )?;
    let zero_xmat = Array2::<Real>::zeros((nao, nao));
    let ladder_p0 = compute_gxtb_ao_lowering_response_gradient(
        mol,
        calc,
        accuracy,
        runtime,
        &wfn.density[0],
        &zero_xmat,
        &response_potential,
        Some(mixed.exchange.shell_potential_handoff.view()),
        Some(mixed.exchange.qsh_for_qvszp.view()),
        None,
    )?;
    Ok(GxtbCartesianDerivativeComponent {
        gradient: &mixed.gradient + &ladder_df.gradient + &ladder_p0.gradient,
        sigma: &mixed.sigma + &ladder_df.sigma + &ladder_p0.sigma,
    })
}

/// Evaluate the exact dense-exchange mixed derivative and ladder handoffs for unrestricted
/// `([P_a, P_b], [D_Fa, D_Fb], q_0, dq_sh)`.
pub fn gxtb_exchange_runtime_mixed_derivative_split_unrestricted_with_shell_charges(
    mol: &Structure,
    components: &PreparedSystem,
    exchange: &mut ExchangeFock,
    base_density: &[Array2<Real>; 2],
    d_density: &[Array2<Real>; 2],
    base_shell_charges: &Array1<Real>,
    shell_charge_response: &Array1<Real>,
) -> Result<GxtbExchangeMixedDerivative> {
    if !exchange.supports_quadratic_density_response() {
        return Err(Error::InvalidInput(
            "analytic exchange mixed derivative requires the released exclusive KFOCK owner without local response"
                .to_string(),
        ));
    }
    let nao = components.acp_basis.nao();
    let nsh = components.acp_basis.nsh;
    for s in 0..2 {
        if base_density[s].dim() != (nao, nao)
            || d_density[s].dim() != (nao, nao)
            || base_density[s].iter().any(|x| !x.is_finite())
            || d_density[s].iter().any(|x| !x.is_finite())
        {
            return Err(Error::InvalidInput(
                "g-xTB unrestricted exchange mixed derivative requires finite square AO density matrices"
                    .to_string(),
            ));
        }
    }
    if base_shell_charges.len() != nsh
        || shell_charge_response.len() != nsh
        || base_shell_charges.iter().any(|x| !x.is_finite())
        || shell_charge_response.iter().any(|x| !x.is_finite())
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB exchange mixed derivative needs {nsh} finite shell charges, got ({}, {})",
            base_shell_charges.len(),
            shell_charge_response.len()
        )));
    }

    let p_plus = [
        &base_density[0] + &d_density[0],
        &base_density[1] + &d_density[1],
    ];
    let p_minus = [
        &base_density[0] - &d_density[0],
        &base_density[1] - &d_density[1],
    ];
    let p_base = [base_density[0].clone(), base_density[1].clone()];
    let q_plus = base_shell_charges + shell_charge_response;
    let q_minus = base_shell_charges - shell_charge_response;

    let deriv_p_plus = exchange.kfock_runtime_derivative_for_density_with_shell_charges(
        mol,
        &components.acp_basis,
        &components.scf_integrals.overlap,
        &p_plus,
        2,
        Some(base_shell_charges.view()),
    )?;
    let deriv_p_minus = exchange.kfock_runtime_derivative_for_density_with_shell_charges(
        mol,
        &components.acp_basis,
        &components.scf_integrals.overlap,
        &p_minus,
        2,
        Some(base_shell_charges.view()),
    )?;
    let explicit_gradient = (&deriv_p_plus.explicit_mulliken_bocorr_gradient
        - &deriv_p_minus.explicit_mulliken_bocorr_gradient)
        * 0.5;
    let explicit_sigma = (&deriv_p_plus.explicit_mulliken_bocorr_sigma
        - &deriv_p_minus.explicit_mulliken_bocorr_sigma)
        * 0.5;
    let density_overlap_handoff_adjoint =
        (&deriv_p_plus.overlap_handoff_adjoint - &deriv_p_minus.overlap_handoff_adjoint) * 0.5;

    let deriv_q_plus = exchange.kfock_runtime_derivative_for_density_with_shell_charges(
        mol,
        &components.acp_basis,
        &components.scf_integrals.overlap,
        &p_base,
        2,
        Some(q_plus.view()),
    )?;
    let deriv_q_minus = exchange.kfock_runtime_derivative_for_density_with_shell_charges(
        mol,
        &components.acp_basis,
        &components.scf_integrals.overlap,
        &p_base,
        2,
        Some(q_minus.view()),
    )?;
    let shell_charge_overlap_handoff_adjoint =
        (&deriv_q_plus.overlap_handoff_adjoint - &deriv_q_minus.overlap_handoff_adjoint) * 0.5;
    let overlap_handoff_adjoint =
        &density_overlap_handoff_adjoint + &shell_charge_overlap_handoff_adjoint;

    let mut eval_shell_handoff = |density_slice: &[Array2<Real>]| -> Result<Array1<Real>> {
        let mut scratch_fock = vec![
            Array2::<Real>::zeros((nao, nao)),
            Array2::<Real>::zeros((nao, nao)),
        ];
        exchange.add_fock(
            DenseFockInput {
                structure: mol,
                basis: &components.acp_basis,
                overlap: &components.scf_integrals.overlap,
                density: density_slice,
                nspin: 2,
                charge_shell_charges: Some(base_shell_charges.view()),
            },
            &mut scratch_fock,
        )?;
        Ok(exchange
            .last_shell_potential_handoff()
            .ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB exchange mixed derivative missing shell-potential handoff".to_string(),
                )
            })?
            .to_owned())
    };
    let r_plus = eval_shell_handoff(&p_plus)?;
    let r_minus = eval_shell_handoff(&p_minus)?;
    let shell_potential_handoff = (&r_plus - &r_minus) * 0.5;
    let base_shell_potential_handoff = eval_shell_handoff(&p_base)?;

    Ok(GxtbExchangeMixedDerivative {
        explicit_mulliken_bocorr: GxtbCartesianDerivativeComponent {
            gradient: explicit_gradient,
            sigma: explicit_sigma,
        },
        overlap_handoff_adjoint,
        density_overlap_handoff_adjoint,
        shell_charge_overlap_handoff_adjoint,
        shell_potential_handoff,
        base_shell_potential_handoff,
        qsh_for_qvszp: shell_charge_response.clone(),
        base_qsh_for_qvszp: base_shell_charges.clone(),
    })
}

/// Evaluate the full potential-sector and dense-exchange mixed derivative `T_a` and ladder handoffs
/// at fixed `([P_a, P_b], [D_Fa, D_Fb])` using a prepared single-point execution runtime.
pub(crate) fn xtb_gxtb_potential_and_exchange_mixed_derivative_unrestricted_with_runtime(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    wfn: &ElectronicState,
    d_density: &[Array2<Real>; 2],
    accuracy: &ScfOptions,
    runtime: &mut SinglepointExecutionRuntime,
) -> Result<GxtbPotentialAndExchangeMixedDerivative> {
    if !calc.h0.is_gxtb() {
        return Err(Error::InvalidInput(
            "g-xTB potential/exchange mixed derivative is implemented for native g-xTB only"
                .to_string(),
        ));
    }
    if wfn.nspin != 2 || wfn.density.len() < 2 {
        return Err(Error::InvalidInput(
            "unrestricted potential/exchange mixed derivative requires nspin == 2".to_string(),
        ));
    }
    let nao = calc.basis.nao();
    for channel in d_density {
        if channel.dim() != (nao, nao) || channel.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidInput(
                "mixed derivative weight density D_F must be finite square AO matrices".to_string(),
            ));
        }
    }

    prepare_singlepoint_runtime(
        runtime,
        mol,
        calc,
        true,
        accuracy.integral_cutoff,
        &accuracy.gxtb_execution,
        &accuracy.gxtb_adapter,
    )?;
    calc.dispersion.update(mol, &mut runtime.dispersion_cache)?;
    let interaction_kernel = prepare_quadratic_interaction_kernel(mol, calc, runtime)?;
    let interaction_geometry = if interaction_kernel.is_some() {
        Some(calc.interactions
            .quadratic_charge_geometry_response(mol, &mut runtime.interaction_cache, wfn)?
            .ok_or_else(|| Error::InvalidInput(
                "quadratic charge interaction has no analytic geometry response".into(),
            ))?)
    } else {
        None
    };


    let mut dispersion_cache = std::mem::take(&mut runtime.dispersion_cache);
    let result = (|| -> Result<GxtbPotentialAndExchangeMixedDerivative> {
        let prepared = runtime.scf.runtime_view_mut()?;
        let geometry = prepared.geometry.ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB potential/exchange mixed derivative is missing geometry cache".to_string(),
            )
        })?;
        let PreparedMethodScfRuntimeMut::Gxtb(gxtb) = prepared.method else {
            return Err(Error::InvalidInput(
                "g-xTB potential/exchange mixed derivative requires a prepared g-xTB runtime"
                    .to_string(),
            ));
        };
        let components = gxtb.pre_scf_components.as_deref().ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB potential/exchange mixed derivative is missing prepared pre-SCF components"
                    .to_string(),
            )
        })?;
        let internal_coordination = components
            .internal_coordination_derivatives
            .as_ref()
            .ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB potential/exchange mixed derivative is missing internal-CN derivatives"
                        .to_string(),
                )
            })?;

        let projection_cache = crate::electronic::integrals::MullikenProjectionCache::from_basis(
            &calc.basis,
            calc.basis.nsh(),
            mol.natoms,
        );
        let response_state = gxtb_unrestricted_density_response_state(
            wfn,
            d_density,
            &geometry.integrals,
            &geometry.sparse_kernel_cache,
            &projection_cache,
        );

        let qat_0 = wfn.qat.first().ok_or_else(|| {
            Error::InvalidInput("reference wavefunction is missing charge-channel qat".to_string())
        })?;
        let qsh_0 = wfn.qsh.first().ok_or_else(|| {
            Error::InvalidInput("reference wavefunction is missing charge-channel qsh".to_string())
        })?;
        let dip_0 = wfn.dpat.first().ok_or_else(|| {
            Error::InvalidInput("reference wavefunction is missing charge-channel dpat".to_string())
        })?;
        let quad_0 = wfn.qpat.first().ok_or_else(|| {
            Error::InvalidInput("reference wavefunction is missing charge-channel qpat".to_string())
        })?;

        let dq_at = response_state.qat.first().ok_or_else(|| {
            Error::InvalidInput("response wavefunction is missing charge-channel qat".to_string())
        })?;
        let dq_sh = response_state.qsh.first().ok_or_else(|| {
            Error::InvalidInput("response wavefunction is missing charge-channel qsh".to_string())
        })?;
        let d_dip = response_state.dpat.first().ok_or_else(|| {
            Error::InvalidInput("response wavefunction is missing charge-channel dpat".to_string())
        })?;
        let d_quad = response_state.qpat.first().ok_or_else(|| {
            Error::InvalidInput("response wavefunction is missing charge-channel qpat".to_string())
        })?;

        let gxtb_dispersion = gxtb.dispersion.as_ref();
        let mut base_scratch = ScfScratch::new(mol, &calc.basis, nao, 2);
        base_scratch.ensure_scc_potential(mol, &calc.basis, 2);
        base_scratch.scc_potential.reset();
        let mut response_scratch = ScfScratch::new(mol, &calc.basis, nao, 2);
        response_scratch.ensure_scc_potential(mol, &calc.basis, 2);
        response_scratch.scc_potential.reset();
        {
            use crate::scf::model::ScfMethodHooks;
            let mut hooks = crate::xtb::gxtb::scf::hooks::GxtbScfHooks::new(
                &gxtb.aes,
                &mut gxtb.shell_tb_runtime,
                &gxtb.spin_polarization,
                gxtb.pre_scf_components.as_deref(),
                &gxtb.model,
                &mut gxtb.model_cache,
                gxtb::scf::IterationPolicy::CpuF64,
                #[cfg(feature = "webgpu")]
                None,
            );
            hooks.add_potential(
                crate::scf::model::ScfMethodInput {
                    structure: mol,
                    basis: &calc.basis,
                    wavefunction: wfn,
                },
                &mut base_scratch.scc_potential,
                &mut base_scratch.multipole_input,
                &mut base_scratch.disp_vat,
            )?;
            hooks.add_potential_response(
                crate::scf::model::ScfMethodInput {
                    structure: mol,
                    basis: &calc.basis,
                    wavefunction: wfn,
                },
                &response_state,
                &mut response_scratch.scc_potential,
                &mut response_scratch.multipole_input,
                &mut response_scratch.disp_vat,
            )?;
        }
        if let Some(dispersion) = gxtb_dispersion {
            crate::scf::runtime::prepare_disp_vat_buffer(&mut base_scratch.disp_vat, mol.natoms);
            dispersion.accumulate_scf_potential(
                mol,
                &mut dispersion_cache,
                wfn,
                &mut base_scratch.disp_vat,
            )?;
            for (iat, v) in base_scratch
                .disp_vat
                .iter()
                .copied()
                .enumerate()
                .take(mol.natoms)
            {
                base_scratch.scc_potential.vat[[iat, 0]] += v;
            }

            crate::scf::runtime::prepare_disp_vat_buffer(
                &mut response_scratch.disp_vat,
                mol.natoms,
            );
            dispersion.accumulate_scf_potential_response(
                mol,
                &mut dispersion_cache,
                wfn,
                &response_state,
                &mut response_scratch.disp_vat,
            )?;
            for (iat, v) in response_scratch
                .disp_vat
                .iter()
                .copied()
                .enumerate()
                .take(mol.natoms)
            {
                response_scratch.scc_potential.vat[[iat, 0]] += v;
            }
        }
        if let Some(kernel) = &interaction_kernel {
            let base = kernel.dot(qat_0);
            let response = kernel.dot(dq_at);
            for atom in 0..mol.natoms {
                base_scratch.scc_potential.vat[[atom, 0]] += base[atom];
                response_scratch.scc_potential.vat[[atom, 0]] += response[atom];
            }
        }
        crate::scf::fock::prepare_shell_potential_for_fock(
            &mut base_scratch.scc_potential,
            &calc.basis,
            mol,
        );
        crate::scf::fock::prepare_shell_potential_for_fock(
            &mut response_scratch.scc_potential,
            &calc.basis,
            mol,
        );

        let tb_aes = gxtb_tb_aes_mixed_derivative_from_live_moments(
            mol,
            components,
            &mut gxtb.shell_tb_runtime,
            &gxtb.aes,
            qat_0,
            qsh_0,
            dip_0,
            quad_0,
            dq_at,
            dq_sh,
            d_dip,
            d_quad,
        )?;

        let qat_0_slice = qat_0.as_slice().ok_or_else(|| {
            Error::InvalidInput("reference atomic charges must be contiguous".to_string())
        })?;
        let dq_at_slice = dq_at.as_slice().ok_or_else(|| {
            Error::InvalidInput("response atomic charges must be contiguous".to_string())
        })?;
        let mut rep_gradient = Array2::<Real>::zeros((mol.natoms, 3));
        let mut rep_sigma = Array2::<Real>::zeros((3, 3));
        gxtb.model
            .repulsion_gradient_sigma_response_from_pre_scf_state_fixed_charges(
                &components.state,
                internal_coordination.cartesian_derivatives(),
                internal_coordination.lattice_derivatives(),
                qat_0_slice,
                dq_at_slice,
                &mut gxtb.model_cache,
                &mut rep_gradient,
                &mut rep_sigma,
            )?;
        let route_b_repulsion = GxtbCartesianDerivativeComponent {
            gradient: rep_gradient,
            sigma: rep_sigma,
        };

        let mut disp_gradient = Array2::<Real>::zeros((mol.natoms, 3));
        let mut disp_sigma = Array2::<Real>::zeros((3, 3));
        calc.dispersion.accumulate_scf_gradient_sigma_response(
            mol,
            &mut dispersion_cache,
            wfn,
            &response_state,
            &mut disp_gradient,
            &mut disp_sigma,
        )?;
        let dispersion = GxtbCartesianDerivativeComponent {
            gradient: disp_gradient,
            sigma: disp_sigma,
        };

        let interaction = quadratic_interaction_mixed_component(
            mol, interaction_geometry.as_ref(), dq_at,
        )?;
        let mut potential_total_gradient = Array2::<Real>::zeros((mol.natoms, 3));
        let mut potential_total_sigma = Array2::<Real>::zeros((3, 3));
        for owner in [
            &tb_aes.tb1,
            &tb_aes.tb2,
            &tb_aes.tb3,
            &tb_aes.tb4,
            &tb_aes.aes,
            &route_b_repulsion,
            &dispersion,
            &interaction,
        ] {
            potential_total_gradient += &owner.gradient;
            potential_total_sigma += &owner.sigma;
        }
        let potential_sector = GxtbPotentialSectorMixedDerivative {
            tb1_onsite: tb_aes.tb1_onsite,
            tb1_offsite: tb_aes.tb1_offsite,
            tb1: tb_aes.tb1,
            tb2: tb_aes.tb2,
            tb3: tb_aes.tb3,
            tb4: tb_aes.tb4,
            aes_charge_dipole: tb_aes.aes_charge_dipole,
            aes_dipole_dipole: tb_aes.aes_dipole_dipole,
            aes_charge_quadrupole: tb_aes.aes_charge_quadrupole,
            aes_dipole_quadrupole: tb_aes.aes_dipole_quadrupole,
            aes_quadrupole_quadrupole: tb_aes.aes_quadrupole_quadrupole,
            aes: tb_aes.aes,
            route_b_repulsion,
            dispersion,
            interaction,
            total: GxtbCartesianDerivativeComponent {
                gradient: potential_total_gradient,
                sigma: potential_total_sigma,
            },
        };

        let dense_fock = gxtb.dense_fock.as_deref_mut().ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB mixed derivative runtime is missing its live dense-exchange owner"
                    .to_string(),
            )
        })?;
        let live_exchange = dense_fock
            .as_any_mut()
            .downcast_mut::<ExchangeFock>()
            .ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB mixed derivative runtime dense-exchange owner has the wrong type"
                        .to_string(),
                )
            })?;
        let base_density = [wfn.density[0].clone(), wfn.density[1].clone()];
        let exchange = gxtb_exchange_runtime_mixed_derivative_split_unrestricted_with_shell_charges(
            mol,
            components,
            live_exchange,
            &base_density,
            d_density,
            qsh_0,
            dq_sh,
        )?;

        let gradient =
            &potential_sector.total.gradient + &exchange.explicit_mulliken_bocorr.gradient;
        let sigma = &potential_sector.total.sigma + &exchange.explicit_mulliken_bocorr.sigma;

        Ok(GxtbPotentialAndExchangeMixedDerivative {
            response_state,
            scc_potential_response: response_scratch.scc_potential,
            base_scc_potential: base_scratch.scc_potential,
            potential_sector,
            exchange,
            gradient,
            sigma,
        })
    })();
    runtime.dispersion_cache = dispersion_cache;
    result
}

/// Evaluate the complete explicit nuclear derivative contraction
/// `d/dR|_{P_0, D_F, D_S} (sum_{s=a,b} Tr[D_{Fs} . F_s[P_0; R]] + Tr[D_S . S(R)])`
/// for an unrestricted (`nspin == 2`) native g-xTB reference state `wfn`.
pub(crate) fn xtb_gxtb_explicit_nuclear_derivative_contraction_unrestricted_with_runtime(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    wfn: &ElectronicState,
    d_fock: &[Array2<Real>; 2],
    d_overlap: &Array2<Real>,
    accuracy: &ScfOptions,
    runtime: &mut SinglepointExecutionRuntime,
) -> Result<GxtbCartesianDerivativeComponent> {
    let nao = calc.basis.nao();
    if d_overlap.dim() != (nao, nao) || d_overlap.iter().any(|x| !x.is_finite()) {
        return Err(Error::InvalidInput(
            "explicit nuclear derivative overlap weight D_S must be a finite square AO matrix"
                .to_string(),
        ));
    }
    let mixed = xtb_gxtb_potential_and_exchange_mixed_derivative_unrestricted_with_runtime(
        mol, calc, wfn, d_fock, accuracy, runtime,
    )?;
    let mut base_vao = Array2::<Real>::zeros((nao, 2));
    let base_potential = finalize_scf_potential_from_scratch(
        &mixed.base_scc_potential,
        &calc.basis,
        &mut base_vao,
    );
    let mut response_vao = Array2::<Real>::zeros((nao, 2));
    let response_potential = finalize_scf_potential_from_scratch(
        &mixed.scc_potential_response,
        &calc.basis,
        &mut response_vao,
    );
    let d_fock_charge = &d_fock[0] + &d_fock[1];
    let d_fock_magnet = &d_fock[0] - &d_fock[1];
    let charge_xmat_df = &mixed.exchange.overlap_handoff_adjoint - d_overlap;
    let ladder_df = compute_gxtb_hamiltonian_ladder_response_gradient_with_spin_and_core_flag(
        mol,
        calc,
        accuracy,
        runtime,
        &d_fock_charge,
        Some(&d_fock_magnet),
        &charge_xmat_df,
        &base_potential,
        Some(mixed.exchange.base_shell_potential_handoff.view()),
        Some(mixed.exchange.base_qsh_for_qvszp.view()),
        None,
        true,
    )?;
    let p0_charge = &wfn.density[0] + &wfn.density[1];
    let p0_magnet = &wfn.density[0] - &wfn.density[1];
    let zero_xmat = Array2::<Real>::zeros((nao, nao));
    let ladder_p0 = compute_gxtb_hamiltonian_ladder_response_gradient_with_spin_and_core_flag(
        mol,
        calc,
        accuracy,
        runtime,
        &p0_charge,
        Some(&p0_magnet),
        &zero_xmat,
        &response_potential,
        Some(mixed.exchange.shell_potential_handoff.view()),
        Some(mixed.exchange.qsh_for_qvszp.view()),
        None,
        false,
    )?;
    Ok(GxtbCartesianDerivativeComponent {
        gradient: &mixed.gradient + &ladder_df.gradient + &ladder_p0.gradient,
        sigma: &mixed.sigma + &ladder_df.sigma + &ladder_p0.sigma,
    })
}
