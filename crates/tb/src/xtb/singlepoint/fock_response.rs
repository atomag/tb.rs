// Analytic fixed-geometry Fock Jacobian-vector product for closed-shell native g-xTB.
//
// F[P] is the physical restricted Fock built by `fixed_density_ledger_in_runtime`.
// This file evaluates dF[P] . dP for a symmetric AO density change dP without
// finite differences. Components (see `crate::xtb::gxtb::fock_response`):
//   * H0/ACP: density independent in the restricted Fock (zero tangent).
//   * SCC potential sector: dP -> (dq_sh, dq_at, dmu, dTheta) is linear, the
//     potential tangent uses analytic second derivatives (TB1-TB4, AES,
//     charge repulsion, D4S-rev), and the AO lowering is the same linear map as
//     the production Fock.
//   * Dense exchange: see `exchange_jacobian_vector` below.

/// Geometry-only physical charge kernel shared by analytic response workspaces.
/// Stabilizers are absent from the physical energy and its response.
pub(in crate::xtb) fn prepare_quadratic_interaction_kernel(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    cache: &mut crate::container::ContainerCache,
) -> Result<Option<Array2<Real>>> {
    if !calc.has_interactions() {
        return Ok(None);
    }
    calc.interactions.update(mol, cache)?;
    calc.interactions
        .quadratic_charge_kernel(mol, cache)?
        .map(Some)
        .ok_or_else(|| Error::InvalidInput(
            "analytic g-xTB response requires quadratic physical charge interactions".into(),
        ))
}

/// Linear charge/moment change produced by a density change `dP`.
///
/// The Mulliken map adds reference occupations to the charge channel.
/// Set those occupations to zero to obtain the linear response.
fn gxtb_density_response_state(
    base: &ElectronicState,
    d_density: &Array2<Real>,
    integrals: &HamiltonianIntegrals,
    sparse_cache: &SparseIntegralKernelCache,
    projection_cache: &crate::electronic::integrals::MullikenProjectionCache,
) -> ElectronicState {
    let mut response = base.clone();
    response.density[0].assign(d_density);
    response.n0sh.fill(0.0);
    response.refresh_mulliken_channels_from_integrals_precomputed(
        integrals,
        sparse_cache,
        projection_cache,
    );
    response.n0sh.clone_from(&base.n0sh);
    response
}

/// Linear charge/moment change produced by an unrestricted density change `d_density = [dP_a, dP_b]`.
fn gxtb_unrestricted_density_response_state(
    base: &ElectronicState,
    d_density: &[Array2<Real>; 2],
    integrals: &HamiltonianIntegrals,
    sparse_cache: &SparseIntegralKernelCache,
    projection_cache: &crate::electronic::integrals::MullikenProjectionCache,
) -> ElectronicState {
    let mut response = base.clone();
    response.density[0].assign(&d_density[0]);
    response.density[1].assign(&d_density[1]);
    response.n0sh.fill(0.0);
    response.refresh_mulliken_channels_from_integrals_precomputed(
        integrals,
        sparse_cache,
        projection_cache,
    );
    response.n0sh.clone_from(&base.n0sh);
    response
}

/// Which parts of the Jacobian-vector product to evaluate (diagnostic split).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GxtbFockJvpSectors {
    pub(crate) potential: bool,
    pub(crate) exchange: bool,
}

impl GxtbFockJvpSectors {
    pub(crate) const ALL: Self = Self { potential: true, exchange: true };
}

/// Exact `dF[P] . dP` for the restricted closed-shell fixed-density g-xTB Fock.
pub(crate) fn xtb_gxtb_fock_jvp_with_runtime(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    wfn: &ElectronicState,
    d_density: &Array2<Real>,
    accuracy: &ScfOptions,
    sectors: GxtbFockJvpSectors,
    runtime: &mut SinglepointExecutionRuntime,
) -> Result<(Array2<Real>, Array1<Real>)> {
    if !calc.h0.is_gxtb() {
        return Err(Error::InvalidInput(
            "Fock response is implemented for native g-xTB only".to_string(),
        ));
    }
    if wfn.nspin.max(1) != 1 || wfn.density.len() != 1 {
        return Err(Error::InvalidInput(
            "analytic Fock response is implemented for the closed-shell restricted channel only"
                .to_string(),
        ));
    }
    let nao = calc.basis.nao();
    if d_density.dim() != (nao, nao) || d_density.iter().any(|x| !x.is_finite()) {
        return Err(Error::InvalidInput(
            "Fock response density change must be a finite square AO matrix".to_string(),
        ));
    }
    prepare_singlepoint_runtime(
        runtime,
        mol,
        calc,
        false,
        accuracy.integral_cutoff,
        &accuracy.gxtb_execution,
        &accuracy.gxtb_adapter,
    )?;
    let interaction_kernel = if sectors.potential {
        prepare_quadratic_interaction_kernel(mol, calc, &mut runtime.interaction_cache)?
    } else {
        None
    };
    let mut dispersion_cache = std::mem::take(&mut runtime.dispersion_cache);
    let result = (|| -> Result<(Array2<Real>, Array1<Real>)> {
        let prepared = runtime.scf.runtime_view_mut()?;
        let geometry = prepared.geometry.ok_or_else(|| {
            Error::InvalidInput("Fock response missing geometry cache".to_string())
        })?;
        let PreparedMethodScfRuntimeMut::Gxtb(gxtb) = prepared.method else {
            return Err(Error::InvalidInput(
                "Fock response requires a prepared g-xTB runtime".to_string(),
            ));
        };
        let gxtb_dispersion = gxtb.dispersion.as_ref();
        let components = gxtb.pre_scf_components.as_deref().ok_or_else(|| {
            Error::InvalidInput("Fock response requires prepared g-xTB components".into())
        })?;
        let basis = &components.acp_basis;
        let response = gxtb_density_response_state(
            wfn,
            d_density,
            &geometry.integrals,
            &geometry.sparse_kernel_cache,
            &geometry.mulliken_projection_cache,
        );
        let mut fock = Array2::<Real>::zeros((nao, nao));
        if sectors.potential {
            let mut scratch = ScfScratch::new(mol, basis, nao, 1);
            scratch.ensure_scc_potential(mol, basis, 1);
            scratch.scc_potential.reset();
            let mut hooks = crate::xtb::gxtb::scf::hooks::GxtbScfHooks::new(
                &gxtb.aes,
                &mut gxtb.shell_tb_runtime,
                &gxtb.spin_polarization,
                Some(components),
                &gxtb.model,
                &mut gxtb.model_cache,
            );
            hooks.add_potential_response(
                crate::scf::model::ScfMethodInput {
                    structure: mol,
                    basis,
                    wavefunction: wfn,
                },
                &response,
                &mut scratch.scc_potential,
                &mut scratch.multipole_input,
                &mut scratch.disp_vat,
            )?;
            if let Some(dispersion) = gxtb_dispersion {
                crate::scf::runtime::prepare_disp_vat_buffer(&mut scratch.disp_vat, mol.natoms);
                dispersion.accumulate_scf_potential_response(
                    mol,
                    &mut dispersion_cache,
                    wfn,
                    &response,
                    &mut scratch.disp_vat,
                )?;
                for (iat, v) in scratch.disp_vat.iter().copied().enumerate().take(mol.natoms) {
                    scratch.scc_potential.vat[[iat, 0]] += v;
                }
            }
            if let Some(kernel) = &interaction_kernel {
                let potential = kernel.dot(&response.qat[0]);
                for (atom, value) in potential.iter().copied().enumerate() {
                    scratch.scc_potential.vat[[atom, 0]] += value;
                }
            }
            crate::scf::fock::prepare_shell_potential_for_fock(
                &mut scratch.scc_potential,
                basis,
                mol,
            );
            let zero_h0 = Array2::<Real>::zeros((nao, nao));
            build_restricted_fock_upper_from_scratch_integrals_cached(
                &mut fock,
                &zero_h0,
                &geometry.integrals.overlap,
                &scratch.scc_potential,
                basis,
                0,
                1.0,
                &geometry.integrals,
                &geometry.sparse_kernel_cache,
            );
            mirror_upper_to_lower_local(&mut fock);
        }
        if sectors.exchange {
            let delta = gxtb_exchange_jvp(
                mol,
                basis,
                &geometry.integrals.overlap,
                wfn,
                &response,
                d_density,
                gxtb.dense_fock.as_deref_mut(),
            )?;
            fock += &delta;
        }
        Ok((fock,response.qsh.into_iter().next().expect("total shell charge response")))
    })();
    runtime.dispersion_cache = dispersion_cache;
    result
}

/// Tangent of the dense exchange contribution, closed shell.
///
/// Structure of the released exclusive KFOCK owner (SI Eqs. 153-159, recovered
/// `get_kfock`): for a fixed shell-charge source the AO cache is linear in the
/// density, the one-center tensor `Lambda = alpha Lambda0 (1 - kq q)` and the
/// rotational scales are affine in the shell charges, and the shell-charge
/// response `r = dE_K/dq_sh` is a homogeneous quadratic form in `P` with
/// charge-independent coefficients. The shell charges are linear in `P`, so
///
///   F_K[P] = F1(P) + F2(P, P)           (F_K[0] = 0)
///
/// with F1 linear and F2 symmetric bilinear. For such a map the exact directional
/// derivative is `dF_K = F1(d) + 2 F2(P, d) = (F_K[P + d] - F_K[P - d]) / 2`,
/// an algebraic polarization identity with no step size and no truncation error.
/// The identity is conditional on the degree bound, which is asserted by
/// `exchange_degree_is_two` in the tests; owners that break the bound are rejected
/// by `supports_quadratic_density_response`.
fn gxtb_exchange_jvp(
    mol: &Structure,
    basis: &BasisSet,
    overlap: &Array2<Real>,
    wfn: &ElectronicState,
    response: &ElectronicState,
    d_density: &Array2<Real>,
    dense_fock: Option<&mut dyn DenseFockContribution>,
) -> Result<Array2<Real>> {
    let Some(dense) = dense_fock else {
        return Ok(Array2::zeros(d_density.raw_dim()));
    };
    let supported = dense
        .as_any_mut()
        .downcast_mut::<ExchangeFock>()
        .is_some_and(|fock| fock.supports_quadratic_density_response());
    if !supported {
        return Err(Error::InvalidInput(
            "analytic exchange response requires the released exclusive KFOCK owner without local response"
                .to_string(),
        ));
    }
    let nao = basis.nao();
    let build = |sign: Real, dense: &mut dyn DenseFockContribution| -> Result<Array2<Real>> {
        let density = vec![&wfn.density[0] + &(d_density * sign)];
        let qsh = &wfn.qsh[0] + &(&response.qsh[0] * sign);
        let mut fock = vec![Array2::<Real>::zeros((nao, nao))];
        dense.add_fock(
            DenseFockInput {
                structure: mol,
                basis,
                overlap,
                density: &density,
                nspin: 1,
                charge_shell_charges: Some(qsh.view()),
            },
            &mut fock,
        )?;
        Ok(fock.remove(0))
    };
    let plus = build(1.0, dense)?;
    let minus = build(-1.0, dense)?;
    let mut delta = (plus - minus) * 0.5;
    // Production keeps the upper triangle of the dense contribution; mirror it
    // exactly as the production Fock assembly does.
    mirror_upper_to_lower_local(&mut delta);
    Ok(delta)
}

/// Exact `dF[P_a, P_b] . [dP_a, dP_b]` for the unrestricted fixed-density g-xTB Fock.
pub(crate) fn xtb_gxtb_fock_jvp_unrestricted_with_runtime(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    wfn: &ElectronicState,
    d_density: &[Array2<Real>; 2],
    accuracy: &ScfOptions,
    sectors: GxtbFockJvpSectors,
    runtime: &mut SinglepointExecutionRuntime,
) -> Result<([Array2<Real>; 2], Array1<Real>)> {
    if !calc.h0.is_gxtb() {
        return Err(Error::InvalidInput(
            "Fock response is implemented for native g-xTB only".to_string(),
        ));
    }
    if wfn.nspin != 2 || wfn.density.len() < 2 {
        return Err(Error::InvalidInput(
            "unrestricted Fock response requires an unrestricted wavefunction (nspin == 2)"
                .to_string(),
        ));
    }
    let nao = calc.basis.nao();
    for channel in d_density {
        if channel.dim() != (nao, nao) || channel.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidInput(
                "Fock response density change must be finite square AO matrices".to_string(),
            ));
        }
    }
    prepare_singlepoint_runtime(
        runtime,
        mol,
        calc,
        false,
        accuracy.integral_cutoff,
        &accuracy.gxtb_execution,
        &accuracy.gxtb_adapter,
    )?;
    let interaction_kernel = if sectors.potential {
        prepare_quadratic_interaction_kernel(mol, calc, &mut runtime.interaction_cache)?
    } else {
        None
    };
    let mut dispersion_cache = std::mem::take(&mut runtime.dispersion_cache);
    let result = (|| -> Result<([Array2<Real>; 2], Array1<Real>)> {
        let prepared = runtime.scf.runtime_view_mut()?;
        let geometry = prepared.geometry.ok_or_else(|| {
            Error::InvalidInput("Fock response missing geometry cache".to_string())
        })?;
        let PreparedMethodScfRuntimeMut::Gxtb(gxtb) = prepared.method else {
            return Err(Error::InvalidInput(
                "Fock response requires a prepared g-xTB runtime".to_string(),
            ));
        };
        let gxtb_dispersion = gxtb.dispersion.as_ref();
        let components = gxtb.pre_scf_components.as_deref().ok_or_else(|| {
            Error::InvalidInput("Fock response requires prepared g-xTB components".into())
        })?;
        let basis = &components.acp_basis;
        let response = gxtb_unrestricted_density_response_state(
            wfn,
            d_density,
            &geometry.integrals,
            &geometry.sparse_kernel_cache,
            &geometry.mulliken_projection_cache,
        );
        let mut fock = [
            Array2::<Real>::zeros((nao, nao)),
            Array2::<Real>::zeros((nao, nao)),
        ];
        if sectors.potential {
            let mut scratch = ScfScratch::new(mol, basis, nao, 2);
            scratch.ensure_scc_potential(mol, basis, 2);
            scratch.scc_potential.reset();
            let mut hooks = crate::xtb::gxtb::scf::hooks::GxtbScfHooks::new(
                &gxtb.aes,
                &mut gxtb.shell_tb_runtime,
                &gxtb.spin_polarization,
                Some(components),
                &gxtb.model,
                &mut gxtb.model_cache,
            );
            hooks.add_potential_response(
                crate::scf::model::ScfMethodInput {
                    structure: mol,
                    basis,
                    wavefunction: wfn,
                },
                &response,
                &mut scratch.scc_potential,
                &mut scratch.multipole_input,
                &mut scratch.disp_vat,
            )?;
            if let Some(dispersion) = gxtb_dispersion {
                crate::scf::runtime::prepare_disp_vat_buffer(&mut scratch.disp_vat, mol.natoms);
                dispersion.accumulate_scf_potential_response(
                    mol,
                    &mut dispersion_cache,
                    wfn,
                    &response,
                    &mut scratch.disp_vat,
                )?;
                for (iat, v) in scratch.disp_vat.iter().copied().enumerate().take(mol.natoms) {
                    scratch.scc_potential.vat[[iat, 0]] += v;
                }
            }
            if let Some(kernel) = &interaction_kernel {
                let potential = kernel.dot(&response.qat[0]);
                for (atom, value) in potential.iter().copied().enumerate() {
                    scratch.scc_potential.vat[[atom, 0]] += value;
                }
            }
            crate::scf::fock::prepare_shell_potential_for_fock(
                &mut scratch.scc_potential,
                basis,
                mol,
            );
            let zero_h0 = Array2::<Real>::zeros((nao, nao));
            let lowered = build_final_fock_matrices_from_scratch_integrals_cached(
                2,
                &zero_h0,
                &geometry.integrals.overlap,
                &scratch.scc_potential,
                basis,
                &geometry.integrals,
                &geometry.sparse_kernel_cache,
            )?;
            fock[0].assign(&lowered[0]);
            fock[1].assign(&lowered[1]);
            mirror_upper_to_lower_local(&mut fock[0]);
            mirror_upper_to_lower_local(&mut fock[1]);
        }
        if sectors.exchange {
            let delta = gxtb_exchange_jvp_unrestricted(
                mol,
                basis,
                &geometry.integrals.overlap,
                wfn,
                &response,
                d_density,
                gxtb.dense_fock.as_deref_mut(),
            )?;
            fock[0] += &delta[0];
            fock[1] += &delta[1];
        }
        Ok((fock,response.qsh.into_iter().next().expect("total shell charge response")))
    })();
    runtime.dispersion_cache = dispersion_cache;
    result
}

fn gxtb_exchange_jvp_unrestricted(
    mol: &Structure,
    basis: &BasisSet,
    overlap: &Array2<Real>,
    wfn: &ElectronicState,
    response: &ElectronicState,
    d_density: &[Array2<Real>; 2],
    dense_fock: Option<&mut dyn DenseFockContribution>,
) -> Result<[Array2<Real>; 2]> {
    let nao = basis.nao();
    let Some(dense) = dense_fock else {
        return Ok([
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
        ]);
    };
    let supported = dense
        .as_any_mut()
        .downcast_mut::<ExchangeFock>()
        .is_some_and(|fock| fock.supports_quadratic_density_response());
    if !supported {
        return Err(Error::InvalidInput(
            "analytic exchange response requires the released exclusive KFOCK owner without local response"
                .to_string(),
        ));
    }
    let build = |sign: Real, dense: &mut dyn DenseFockContribution| -> Result<[Array2<Real>; 2]> {
        let density = vec![
            &wfn.density[0] + &(&d_density[0] * sign),
            &wfn.density[1] + &(&d_density[1] * sign),
        ];
        let qsh = &wfn.qsh[0] + &(&response.qsh[0] * sign);
        let mut fock = vec![
            Array2::<Real>::zeros((nao, nao)),
            Array2::<Real>::zeros((nao, nao)),
        ];
        dense.add_fock(
            DenseFockInput {
                structure: mol,
                basis,
                overlap,
                density: &density,
                nspin: 2,
                charge_shell_charges: Some(qsh.view()),
            },
            &mut fock,
        )?;
        let f1 = fock.pop().expect("beta channel");
        let f0 = fock.pop().expect("alpha channel");
        Ok([f0, f1])
    };
    let plus = build(1.0, dense)?;
    let minus = build(-1.0, dense)?;
    let mut delta0 = (&plus[0] - &minus[0]) * 0.5;
    let mut delta1 = (&plus[1] - &minus[1]) * 0.5;
    mirror_upper_to_lower_local(&mut delta0);
    mirror_upper_to_lower_local(&mut delta1);
    Ok([delta0, delta1])
}

/// Build the three unit electric-field AO Fock perturbation matrices `[F^{F_x}, F^{F_y}, F^{F_z}]`
/// satisfying `Tr[P_tot . F^{F_beta}(R)] = sum_A Z_{val,A} R_{A,beta} - mu_beta(R, P_tot)`.
pub(crate) fn xtb_gxtb_unit_field_focks_with_runtime(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    accuracy: &ScfOptions,
    runtime: &mut SinglepointExecutionRuntime,
) -> Result<[Array2<Real>; 3]> {
    prepare_singlepoint_runtime(
        runtime,
        mol,
        calc,
        false,
        accuracy.integral_cutoff,
        &accuracy.gxtb_execution,
        &accuracy.gxtb_adapter,
    )?;
    let geometry = runtime
        .scf
        .geometry()
        .ok_or_else(|| Error::InvalidInput("missing prepared geometry for unit-field Focks".into()))?;
    let nao = calc.basis.nao();
    let zero_h0 = Array2::<Real>::zeros((nao, nao));
    Ok(std::array::from_fn(|beta| {
        let mut scratch = ScfPotentialScratch::new(mol, &calc.basis, 1);
        for iat in 0..mol.natoms {
            scratch.vat[[iat, 0]] = -mol.positions[iat][beta];
            scratch.vdp[[beta, iat, 0]] = -1.0;
        }
        crate::scf::fock::prepare_shell_potential_for_fock(&mut scratch, &calc.basis, mol);
        let mut fock_lowering = Array2::<Real>::zeros((nao, nao));
        build_restricted_fock_upper_from_scratch_integrals_cached(
            &mut fock_lowering,
            &zero_h0,
            &geometry.integrals.overlap,
            &scratch,
            &calc.basis,
            0,
            1.0,
            &geometry.integrals,
            &geometry.sparse_kernel_cache,
        );
        mirror_upper_to_lower_local(&mut fock_lowering);
        fock_lowering
    }))
}

/// Evaluate the explicit AO-integral and q-vSZP basis derivative of `Tr[P_tot . F^{F_beta}(R_0, R)]`
/// with respect to `R` at fixed unit-field potential `vat[A] = -R_{0,A,beta}, vdp[beta, A] = -1`.
pub(crate) fn xtb_gxtb_unit_field_ao_lowering_gradient_with_runtime(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    accuracy: &ScfOptions,
    runtime: &mut SinglepointExecutionRuntime,
    total_density: &Array2<Real>,
    beta: usize,
) -> Result<GxtbCartesianDerivativeComponent> {
    let nao = calc.basis.nao();
    let mut scratch = ScfPotentialScratch::new(mol, &calc.basis, 1);
    for iat in 0..mol.natoms {
        scratch.vat[[iat, 0]] = -mol.positions[iat][beta];
        scratch.vdp[[beta, iat, 0]] = -1.0;
    }
    crate::scf::fock::prepare_shell_potential_for_fock(&mut scratch, &calc.basis, mol);
    let mut vao = Array2::<Real>::zeros((nao, 1));
    let v_fixed = finalize_scf_potential_from_scratch(&scratch, &calc.basis, &mut vao);
    let zero_xmat = Array2::<Real>::zeros((nao, nao));
    compute_gxtb_ao_lowering_response_gradient(
        mol,
        calc,
        accuracy,
        runtime,
        total_density,
        &zero_xmat,
        &v_fixed,
        None,
        None,
        None,
    )
}

/// Assemble the symmetric `(nsh, nsh)` SCC shell-charge (and optional spin) Hessian
/// kernels used by the Woodbury CPKS preconditioner.
pub(crate) fn xtb_gxtb_shell_preconditioner_kernels_with_runtime(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    wfn: &ElectronicState,
    accuracy: &ScfOptions,
    nspin: usize,
    runtime: &mut SinglepointExecutionRuntime,
) -> Result<Vec<Array2<Real>>> {
    if !calc.h0.is_gxtb() {
        return Err(Error::InvalidInput(
            "shell preconditioner kernels require native g-xTB".to_string(),
        ));
    }
    prepare_singlepoint_runtime(
        runtime,
        mol,
        calc,
        false,
        accuracy.integral_cutoff,
        &accuracy.gxtb_execution,
        &accuracy.gxtb_adapter,
    )?;
    let interaction_kernel =
        prepare_quadratic_interaction_kernel(mol, calc, &mut runtime.interaction_cache)?;
    let prepared = runtime.scf.runtime_view_mut()?;
    let PreparedMethodScfRuntimeMut::Gxtb(gxtb) = prepared.method else {
        return Err(Error::InvalidInput(
            "shell preconditioner kernels require a prepared g-xTB runtime".to_string(),
        ));
    };
    let components = gxtb.pre_scf_components.as_deref().ok_or_else(|| {
        Error::InvalidInput("shell preconditioner kernels require prepared g-xTB components".into())
    })?;
    let basis = &components.acp_basis;
    let mut charge_kernel = gxtb.shell_tb_runtime.shell_charge_hessian(basis, wfn)?;
    if let Some(kernel) = &interaction_kernel {
        for s in 0..basis.nsh {
            let a = basis.sh2at[s];
            for t in 0..basis.nsh {
                charge_kernel[[s, t]] += kernel[[a, basis.sh2at[t]]];
            }
        }
    }
    if nspin >= 2 {
        let spin_kernel = gxtb.spin_polarization.shell_spin_hessian();
        Ok(vec![charge_kernel, spin_kernel])
    } else {
        Ok(vec![charge_kernel])
    }
}
