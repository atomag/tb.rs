// Final post-SCF derivative writer sequence. Do not reorder physical owners.

fn resident_periodic_response_requested(
    mol: &Structure, calc: &impl PreparedXtbSystem, accuracy: &ScfOptions,
) -> bool {
    cfg!(feature = "webgpu")
        && calc.h0.is_gxtb() && mol.periodic == PeriodicBoundary::Bulk
        && accuracy.gxtb_execution.scf.resolve_for_geometry(calc.basis.nao(), mol.periodic)
            .uses_resident_scf()
}

/// Compute the full post-SCF gradient and stress ladder in tblite order.
fn compute_final_derivatives(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    wfn: &ElectronicState,
    final_potential: H0FinalPotentialRef<'_>,
    accuracy: &ScfOptions,
    runtime: &mut SinglepointExecutionRuntime,
    capture_periodic_trace: bool,
    exchange_shell_potential_handoff: Option<ArrayView1<'_, Real>>,
) -> Result<FinalDerivativeOutput> {
    #[cfg(feature = "webgpu")]
    if resident_periodic_response_requested(mol, calc, accuracy) {
        if capture_periodic_trace {
            return Err(Error::InvalidInput("resident response does not materialize the CPU writer trace".into()));
        }
        let owner = runtime.scf.gxtb_runtime().ok_or_else(|| Error::InvalidInput(
            "resident response has no method runtime".into()))?;
        let context = owner.webgpu.as_ref().ok_or_else(|| Error::InvalidInput(
            "resident response has no device context".into()))?;
        let prepared = owner.pre_scf_components.as_deref().ok_or_else(|| Error::InvalidInput(
            "resident response has no prepared geometry".into()))?;
        let d4 = owner.resident_d4.as_ref().ok_or_else(|| Error::InvalidInput(
            "resident response has no prepared revD4 charge law".into()))?;
        let (gradient, sigma) = context.gxtb_resident_nuclear_response(
            &owner.model, prepared, mol, accuracy.integral_cutoff, d4,
        )?;
        return Ok(FinalDerivativeOutput { gradient, sigma,
            #[cfg(feature = "gxtb-audit")]
            periodic_trace: Vec::new(),
        });
    }
    let xtb_calc = calc;

    let gradient_components = FinalDerivativeComponentMask::all();

    let (mut gradient, mut sigma) = runtime
        .final_derivative_scratch
        .take_gradient_sigma(mol.natoms);
    let mut d_edcn = runtime.final_derivative_scratch.take_d_edcn(mol.natoms);
    let ctx = Context::default();
    let mut gxtb_exchange_overlap_handoff_adjoint = None;
    let mut gxtb_exchange_shell_potential_handoff = None;
    let mut gxtb_finite_tb_aes_response = None;
    let mut gxtb_periodic_writer_ledger =
        GxtbPeriodicDerivativeWriterLedger::new(capture_periodic_trace);
    let mut timing = FinalDerivativeTimingSummary::from_env();
    let total_started = timing.as_ref().map(|_| Instant::now());

    if let Some(field) = accuracy.external_electric_field {
        // ref/tblite/src/tblite/external/field.f90:get_energy gives -E.(R_A q_A+d_A).
        // The H0 multipole response below already differentiates the density
        // and local dipole integrals. This is the remaining explicit R_A term,
        // at fixed accepted charges. A neutral system has zero net field force.
        let charges = wfn.qat.first().filter(|charges| charges.len() == mol.natoms)
            .ok_or_else(|| Error::InvalidInput(
                "electric-field derivatives require accepted atomic charges".into()))?;
        for (atom, position) in mol.positions.iter().enumerate() {
            let charge = charges[atom];
            for axis in 0..3 {
                gradient[[atom, axis]] -= charge * field[axis];
                for other in 0..3 {
                    // Retain the existing symmetric strain convention.
                    sigma[[axis, other]] -= 0.5 * charge
                        * (field[axis] * position[other] + field[other] * position[axis]);
                }
            }
        }
    }

    if gradient_components.classical {
        let classical = ensure_classical_prescf(mol, xtb_calc, true, runtime)?;
        if let Some(classical_grad) = classical.gradient.as_ref() {
            gradient += classical_grad;
        }
        if let Some(classical_sigma) = classical.sigma.as_ref() {
            sigma += classical_sigma;
        }
        if xtb_calc.h0.is_gxtb() && mol.periodic != PeriodicBoundary::None {
            gxtb_periodic_writer_ledger.record(
                GxtbPeriodicDerivativeWriter::ClassicalPreScf,
                &gradient,
                &sigma,
                &d_edcn,
            );
        }
    }
    let coord = runtime.coord.as_ref();
    debug_print_gradient_snapshot("repulsion", &gradient);
    debug_print_sigma_snapshot("repulsion", &sigma);
    debug_print_gradient_snapshot("dispersion", &gradient);
    debug_print_sigma_snapshot("dispersion", &sigma);

    debug_print_gradient_snapshot("classical_total", &gradient);
    debug_print_sigma_snapshot("classical_total", &sigma);

    if gradient_components.shell_coulomb && xtb_calc.h0.is_gfn2() && !wfn.qsh.is_empty() {
        let coord = coord.ok_or_else(|| {
            Error::InvalidInput("missing cached GFN2 coordination derivatives".to_string())
        })?;
        apply_gfn2_shell_and_multipole(
            mol,
            xtb_calc,
            wfn,
            &mut runtime.scf,
            &mut runtime.final_derivative_scratch,
            coord,
            &mut timing,
            &mut gradient,
            &mut sigma,
        )?;
    } else if gradient_components.shell_coulomb && !xtb_calc.h0.is_gxtb() {
        if let Some(charges) = wfn.qat.first() {
            let shell_started = timing.as_ref().map(|_| Instant::now());
            if charges.len() == mol.natoms {
                let coulomb = xtb_calc.gfn2_coulomb().ok_or_else(|| {
                    Error::InvalidInput(
                        "GFN2 derivatives require the GFN2 shell-Coulomb owner".into(),
                    )
                })?;
                let coulomb_grad =
                    coulomb.gradient(charges.as_slice().unwrap_or(&[]), &mol.positions);
                for (iat, g) in coulomb_grad.iter().enumerate().take(mol.natoms) {
                    gradient[[iat, 0]] += g[0];
                    gradient[[iat, 1]] += g[1];
                    gradient[[iat, 2]] += g[2];
                }
                sigma +=
                    &coulomb.calculate_sigma(charges.as_slice().unwrap_or(&[]), &mol.positions);
            }
            if let (Some(stats), Some(started)) = (timing.as_mut(), shell_started) {
                stats.shell_coulomb_time += started.elapsed();
            }
        }
    }
    debug_print_gradient_snapshot("after_coulomb", &gradient);
    debug_print_sigma_snapshot("after_coulomb", &sigma);

    if xtb_calc.h0.is_gxtb() && gradient_components.gxtb_aes {
        let aes_started = timing.as_ref().map(|_| Instant::now());
        gxtb_finite_tb_aes_response =
            apply_gxtb_tb_aes(mol, wfn, &mut runtime.scf, &mut gradient, &mut sigma)?;
        if let (Some(stats), Some(started)) = (timing.as_mut(), aes_started) {
            stats.gxtb_aes_time += started.elapsed();
        }
        debug_print_gradient_snapshot("after_gxtb_aes_explicit", &gradient);
        debug_print_sigma_snapshot("after_gxtb_aes_explicit", &sigma);
        if mol.periodic != PeriodicBoundary::None {
            gxtb_periodic_writer_ledger.record(
                GxtbPeriodicDerivativeWriter::TbAes,
                &gradient,
                &sigma,
                &d_edcn,
            );
        }
    }

    if gradient_components.dispersion {
        let dispersion_started = timing.as_ref().map(|_| Instant::now());
        xtb_calc.dispersion.accumulate_scf_gradient_sigma(
            mol,
            &mut runtime.dispersion_cache,
            wfn,
            &mut gradient,
            &mut sigma,
        )?;
        if let (Some(stats), Some(started)) = (timing.as_mut(), dispersion_started) {
            stats.dispersion_time += started.elapsed();
        }
        debug_print_gradient_snapshot("after_dispersion", &gradient);
        debug_print_sigma_snapshot("after_dispersion", &sigma);
        if xtb_calc.h0.is_gxtb() && mol.periodic != PeriodicBoundary::None {
            gxtb_periodic_writer_ledger.record(
                GxtbPeriodicDerivativeWriter::D4Pair,
                &gradient,
                &sigma,
                &d_edcn,
            );
        }
    }

    if xtb_calc.h0.is_gxtb() && gradient_components.dense_exchange {
        let dense_exchange_started = timing.as_ref().map(|_| Instant::now());
        if let Some(gxtb) = runtime.scf.gxtb_runtime_mut() {
            let components = gxtb.pre_scf_components.as_deref().ok_or_else(|| {
                Error::InvalidInput(
                    "normal g-xTB derivative runtime is missing prepared components".to_string(),
                )
            })?;
            let charge_shell_charges = wfn.qsh.first().ok_or_else(|| {
                Error::InvalidInput(
                    "normal g-xTB derivative runtime is missing accepted charge-channel qsh"
                        .to_string(),
                )
            })?;
            let dense_fock = gxtb.dense_fock.as_deref_mut().ok_or_else(|| {
                Error::InvalidInput(
                    "normal g-xTB derivative runtime is missing its live dense-exchange owner"
                        .to_string(),
                )
            })?;
            let live_exchange = dense_fock
                .as_any_mut()
                .downcast_mut::<ExchangeFock>()
                .ok_or_else(|| {
                    Error::InvalidInput(
                        "normal g-xTB derivative runtime dense-exchange owner has the wrong type"
                            .to_string(),
                    )
                })?;
            let exchange = gxtb_exchange_runtime_derivative_split_with_shell_charges(
                mol,
                components,
                live_exchange,
                &wfn.density,
                charge_shell_charges,
            )?;
            // Gamma/MFX and BO now have image-complete bulk owners as well.
            // Their direct response is additive; the overlap adjoint enters
            // wdensity and the H0/Pulay traversal exactly once below.
            gradient += &exchange.explicit_mulliken_bocorr.gradient;
            sigma += &exchange.explicit_mulliken_bocorr.sigma;
            // Preserve the previously accumulated physical strain response.
            // The historical 3D gradient-to-sigma copy is isolated in audits.
            gxtb_exchange_overlap_handoff_adjoint = Some(exchange.overlap_handoff_adjoint);
            // The released H0/q-vSZP derivative writers consume the shell
            // source committed by the final Fock-producing call.  Rebuilding
            // it from the accepted post-solve density is a different state.
            // Normal runtime therefore requires the dense-Fock owner's cache;
            // fixed-state replay injects the captured value explicitly.
            let shell_potential_handoff = if let Some(handoff) = exchange_shell_potential_handoff {
                handoff.to_owned()
            } else {
                live_exchange
                    .last_shell_potential_handoff()
                    .ok_or_else(|| {
                        Error::InvalidInput(
                            "normal g-xTB derivative runtime is missing the final-Fock exchange shell-potential handoff"
                                .to_string(),
                        )
                    })?
                    .to_owned()
            };
            gxtb_exchange_shell_potential_handoff = Some(shell_potential_handoff);
            if mol.periodic != PeriodicBoundary::None {
                gxtb_periodic_writer_ledger.record(
                    GxtbPeriodicDerivativeWriter::DenseExchange,
                    &gradient,
                    &sigma,
                    &d_edcn,
                );
            }
        }
        if let (Some(stats), Some(started)) = (timing.as_mut(), dense_exchange_started) {
            stats.interactions_time += started.elapsed();
            stats.dense_exchange_time += started.elapsed();
        }
        debug_print_gradient_snapshot("after_dense_exchange", &gradient);
        debug_print_sigma_snapshot("after_dense_exchange", &sigma);
    }

    if xtb_calc.h0.is_gxtb() && gradient_components.route_b_repulsion {
        let route_b_started = timing.as_ref().map(|_| Instant::now());
        if let (Some(gxtb), Some(charges)) = (
            runtime.scf.gxtb_runtime_mut(),
            wfn.qat.first().and_then(|qat| qat.as_slice()),
        ) {
            let components = gxtb.pre_scf_components.as_deref().ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB repulsion response is missing prepared components".to_string(),
                )
            })?;
            let model = &gxtb.model;
            let cache = &mut gxtb.model_cache;
            let internal_coordination = components
                .internal_coordination_derivatives
                .as_ref()
                .ok_or_else(|| {
                    Error::InvalidInput(
                        "g-xTB repulsion response is missing the prepared internal-CN derivative bundle"
                            .to_string(),
                    )
                })?;
            let route_b_energy = model.repulsion_gradient_sigma_from_pre_scf_state_fixed_charges(
                &components.state,
                internal_coordination.cartesian_derivatives(),
                internal_coordination.lattice_derivatives(),
                charges,
                cache,
                &mut gradient,
                &mut sigma,
            )?;
            if diagnostic_env_var_os!("TB_DEBUG_GRADIENT").is_some() {
                eprintln!(
                    "DBG_GXTB_REPULSION_ROUTE_B_FIXED_CHARGE_GRAD energy={route_b_energy:.16e}"
                );
            }
            if mol.periodic != PeriodicBoundary::None {
                gxtb_periodic_writer_ledger.record(
                    GxtbPeriodicDerivativeWriter::ChargeDependentRepulsion,
                    &gradient,
                    &sigma,
                    &d_edcn,
                );
            }
        }
        if let (Some(stats), Some(started)) = (timing.as_mut(), route_b_started) {
            stats.interactions_time += started.elapsed();
            stats.route_b_repulsion_time += started.elapsed();
        }
        debug_print_gradient_snapshot("after_gxtb_repulsion_route_b", &gradient);
        debug_print_sigma_snapshot("after_gxtb_repulsion_route_b", &sigma);
    }

    // Keep the established D4 -> exchange -> interaction-list ordering, but
    // each physical derivative contribution is additive. Historical binary
    // exchange sigma assignment is confined to the explicit audit helper.
    if gradient_components.interactions {
        let interactions_started = timing.as_ref().map(|_| Instant::now());
        xtb_calc.interactions.get_gradient_for_scf(
            &ctx,
            mol,
            &mut runtime.interaction_cache,
            wfn,
            &mut gradient,
            &mut sigma,
            accuracy.include_stabilizers,
        )?;
        if let (Some(stats), Some(started)) = (timing.as_mut(), interactions_started) {
            stats.interactions_time += started.elapsed();
            stats.interaction_list_time += started.elapsed();
        }
        debug_print_gradient_snapshot("after_interactions", &gradient);
        debug_print_sigma_snapshot("after_interactions", &sigma);
        if xtb_calc.h0.is_gxtb() && mol.periodic != PeriodicBoundary::None {
            gxtb_periodic_writer_ledger.record(
                GxtbPeriodicDerivativeWriter::InteractionList,
                &gradient,
                &sigma,
                &d_edcn,
            );
        }
    }

    let has_proper_wfn = wfn
        .density
        .iter()
        .any(|d| d.iter().any(|&x| x.abs() > 1e-10))
        || wfn.xmat.iter().any(|x| x.iter().any(|&v| v.abs() > 1e-10));

    let needs_h0_derivative_ladder = has_proper_wfn
        && (gradient_components.hamiltonian
            || gradient_components.qvszp_response
            || gradient_components.cn_chain);

    if needs_h0_derivative_ladder {
        // Finite ACP Cartesian motion and q-vSZP coefficient response consume
        // the same final charge density, projector source, and AO--auxiliary
        // primitive recurrence.  Keep their fused handoff alive until the
        // released coefficient callback below consumes it.
        let mut prepared_finite_acp_basis_response = None;
        let mut prepared_finite_normal_derivative_cgtos = None;
        let mut prepared_h0_derivative_cgtos = None;
        let mut prepared_h0_qeff_adjoint = None;
        let hamiltonian_started = timing.as_ref().map(|_| Instant::now());
        let h0_inputs = build_h0_derivative_inputs(
            &xtb_calc.basis,
            wfn,
            final_potential,
            &mut runtime.final_derivative_scratch,
        );
        let mut adjusted_h0_vsh = None;
        let mut adjusted_h0_vao = None;
        if let Some(shell_handoff) = gxtb_exchange_shell_potential_handoff.as_ref() {
            if shell_handoff.len() != xtb_calc.basis.nsh {
                return Err(Error::InvalidInput(format!(
                    "g-xTB H0 exchange shell-potential handoff has length {}, expected {}",
                    shell_handoff.len(),
                    xtb_calc.basis.nsh
                )));
            }
            let mut vsh = h0_inputs.potential.vsh.to_owned();
            let mut vao = h0_inputs.potential.vao.to_owned();
            for ish in 0..xtb_calc.basis.nsh {
                vsh[[ish, 0]] += shell_handoff[ish];
                let first_ao = xtb_calc.basis.iao_sh[ish];
                let shell_nao = xtb_calc.basis.nao_sh[ish];
                for local_ao in 0..shell_nao {
                    vao[[first_ao + local_ao, 0]] += shell_handoff[ish];
                }
            }
            adjusted_h0_vsh = Some(vsh);
            adjusted_h0_vao = Some(vao);
        }
        let h0_potential = FinalizedScfPotential {
            nspin: h0_inputs.potential.nspin,
            nat: h0_inputs.potential.nat,
            nsh: h0_inputs.potential.nsh,
            nao: h0_inputs.potential.nao,
            vat: h0_inputs.potential.vat,
            vsh: adjusted_h0_vsh.as_ref().unwrap_or(h0_inputs.potential.vsh),
            vao: adjusted_h0_vao.as_ref().unwrap_or(h0_inputs.potential.vao),
            vdp: h0_inputs.potential.vdp,
            vqp: h0_inputs.potential.vqp,
        };
        // The released H0 argument-9 static anisotropy field is another
        // atom-local dipole potential.  Its Cartesian integral response is
        // exactly linear in the same multipole-gradient recurrence as `vdp`;
        // the non-vacuous water test above pins that adding the field here is
        // identical to the former second full AO-pair traversal.  Keep the
        // unmodified potential for the q-vSZP callback, which owns its own
        // explicitly recovered coefficient-space field term.
        let adjusted_h0_vdp = if xtb_calc.h0.is_gxtb() && gradient_components.hamiltonian {
            let field = gxtb_h0_anisotropy_field(mol)?;
            let mut vdp = h0_potential.vdp.to_owned();
            for atom in 0..mol.natoms {
                for dir in 0..3 {
                    vdp[[dir, atom, 0]] += field[[atom, dir]];
                }
            }
            Some(vdp)
        } else {
            None
        };
        let fused_h0_potential = FinalizedScfPotential {
            nspin: h0_potential.nspin,
            nat: h0_potential.nat,
            nsh: h0_potential.nsh,
            nao: h0_potential.nao,
            vat: h0_potential.vat,
            vsh: h0_potential.vsh,
            vao: h0_potential.vao,
            vdp: adjusted_h0_vdp.as_ref().unwrap_or(h0_potential.vdp),
            vqp: h0_potential.vqp,
        };
        debug_print_h0_density_inputs_if_requested(&h0_inputs.spin_inputs, &h0_inputs.potential);
        let mut gxtb_h0_effective_charges = None;
        let gxtb_h0_derivative_basis = if xtb_calc.h0.is_gxtb() {
            let components = runtime
                .scf
                .gxtb_runtime()
                .and_then(|gxtb| gxtb.pre_scf_components.as_deref())
                .ok_or_else(|| {
                    Error::InvalidInput(
                        "g-xTB H0 derivative is missing its prepared dual-basis state".to_string(),
                    )
                })?;
            gxtb_h0_effective_charges =
                Some(components.state.h0_qvszp_effective_charges().to_vec());
            Some(components.h0_basis.clone())
        } else {
            None
        };
        let context_started = timing.as_ref().map(|_| Instant::now());
        if runtime.derivative_context.is_none() {
            let derivative_basis = gxtb_h0_derivative_basis.as_ref().unwrap_or(&xtb_calc.basis);
            runtime.derivative_context = Some(build_hamiltonian_derivative_context(
                mol,
                derivative_basis,
                accuracy.integral_cutoff,
            )?);
        }
        let deriv_context = runtime
            .derivative_context
            .as_ref()
            .expect("Hamiltonian derivative context must be initialized");
        // g-xTB traverses the descriptor-adapted H0 basis. The ordinary-basis
        // context was previously built first and never consumed, followed by a
        // second full context build for this actual traversal.
        let gxtb_h0_derivative_context = xtb_calc.h0.is_gxtb().then_some(deriv_context);
        if let (Some(stats), Some(started)) = (timing.as_mut(), context_started) {
            stats.hamiltonian_context_time += started.elapsed();
        }
        // The released exchange writer seeds the wdensity destination before
        // the orbital energy-weighted density is formed. Both the H0 writer
        // and its q-vSZP coefficient callbacks consume that same adjusted X;
        // using the orbital-only X in the callback replay breaks ownership
        // even when the H0 Cartesian writer itself is exact.
        let h0_spin_inputs = if let Some(adjoint) = gxtb_exchange_overlap_handoff_adjoint.as_ref() {
            HamiltonianSpinInputs {
                charge_density: h0_inputs.spin_inputs.charge_density,
                magnet_density: h0_inputs.spin_inputs.magnet_density,
                charge_xmat: h0_inputs.spin_inputs.charge_xmat.plus(adjoint),
            }
        } else {
            h0_inputs.spin_inputs
        };

        if gradient_components.hamiltonian {
            if xtb_calc.h0.is_gxtb() {
                let components = runtime
                    .scf
                    .gxtb_runtime()
                    .and_then(|gxtb| gxtb.pre_scf_components.as_deref())
                    .ok_or_else(|| {
                        Error::InvalidInput(
                            "g-xTB ACP derivative owner is missing its prepared pre-SCF state"
                                .to_string(),
                        )
                    })?;
                // The released 3D H0 call receives an anisotropy descriptor,
                // but the NaCl mutation capture proves it is inactive: zeroing
                // that argument leaves the complete writer unchanged.  The
                // finite static-field response therefore remains a finite-only
                // owner; the periodic fixed-field integral is already fused
                // into `get_gxtb_hamiltonian_gradient_into_dual_basis` above.
                {
                    let acp_started = timing.as_ref().map(|_| Instant::now());
                    let charge_density =
                        grad_stage("acp.borrow_or_materialize_charge_density", || {
                            borrow_or_materialize_hamiltonian_matrix_input(
                                h0_spin_inputs.charge_density,
                            )
                        });
                    let internal_coordination = components
                        .internal_coordination_derivatives
                        .as_ref()
                        .ok_or_else(|| {
                            Error::InvalidInput(
                                "g-xTB ACP response is missing the prepared internal-CN derivative bundle"
                                    .to_string(),
                            )
                        })?;
                    let acp = if gradient_components.qvszp_response {
                        let normal_derivative_cgtos = grad_stage("acp.qvszp_cgtos", || {
                            qvszp_descriptor_derivative_cgtos(
                                mol,
                                components.state.qvszp_effective_charges(),
                                false,
                            )
                        })?;
                        let (acp, basis_response) = grad_stage("acp.fused_response", || {
                            gxtb_acp_fixed_density_and_qvszp_basis_response_from_charge_density(
                                mol,
                                components,
                                charge_density.view(),
                                internal_coordination.cartesian_derivatives(),
                                &normal_derivative_cgtos,
                            )
                        })?;
                        prepared_finite_acp_basis_response = Some(basis_response);
                        prepared_finite_normal_derivative_cgtos = Some(normal_derivative_cgtos);
                        acp
                    } else {
                        gxtb_acp_fixed_density_response_from_charge_density(
                            mol,
                            components,
                            charge_density.view(),
                            internal_coordination.cartesian_derivatives(),
                        )?
                    };
                    gradient += &acp.auxiliary_overlap.gradient;
                    gradient += &acp.cn_coefficient.gradient;
                    sigma += &acp.auxiliary_overlap.sigma;
                    sigma += &acp.cn_coefficient.sigma;
                    if let (Some(stats), Some(started)) = (timing.as_mut(), acp_started) {
                        stats.acp_time += started.elapsed();
                    }
                }
                debug_print_gradient_snapshot("after_acp", &gradient);
                debug_print_sigma_snapshot("after_acp", &sigma);
            }
            let shell_selfenergy = runtime.scf.shell_selfenergy().ok_or_else(|| {
                Error::InvalidInput("missing cached shell selfenergy runtime".to_string())
            })?;
            let dsedcn = runtime.scf.dsedcn().ok_or_else(|| {
                Error::InvalidInput(
                    "missing cached shell selfenergy derivative runtime".to_string(),
                )
            })?;
            if xtb_calc.h0.is_gxtb() {
                let h0_basis = gxtb_h0_derivative_basis.as_ref().expect("g-xTB H0 basis");
                if h0_basis.nao != xtb_calc.basis.nao || h0_basis.nsh != xtb_calc.basis.nsh {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB H0 derivative dual bases must share AO/shell dimensions, normal=({},{}) h0=({},{})",
                        xtb_calc.basis.nao, xtb_calc.basis.nsh, h0_basis.nao, h0_basis.nsh
                    )));
                }
                if gradient_components.qvszp_response {
                    prepared_h0_derivative_cgtos = Some(qvszp_descriptor_derivative_cgtos(
                        mol,
                        gxtb_h0_effective_charges.as_deref().ok_or_else(|| {
                            Error::InvalidInput(
                                "g-xTB fused H0 q-vSZP response is missing its effective charges"
                                    .to_string(),
                            )
                        })?,
                        true,
                    )?);
                    prepared_h0_qeff_adjoint = Some(Array1::zeros(mol.natoms));
                }
                let fused_h0_started = timing.as_ref().map(|_| Instant::now());
                if let (Some(derivative_cgtos), Some(adjoint)) = (
                    prepared_h0_derivative_cgtos.as_deref(),
                    prepared_h0_qeff_adjoint.as_mut(),
                ) {
                    xtb_calc
                        .h0
                        .get_gxtb_hamiltonian_gradient_and_qvszp_adjoint_into_dual_basis(
                            mol,
                            gxtb_h0_derivative_context.expect("g-xTB H0 derivative context"),
                            h0_basis,
                            &xtb_calc.basis,
                            &h0_spin_inputs,
                            &fused_h0_potential,
                            shell_selfenergy,
                            dsedcn,
                            derivative_cgtos,
                            adjoint,
                            &mut d_edcn,
                            &mut gradient,
                            &mut sigma,
                            &mut runtime.hamiltonian_workspace,
                        )?;
                } else {
                    xtb_calc.h0.get_gxtb_hamiltonian_gradient_into_dual_basis(
                        mol,
                        gxtb_h0_derivative_context.expect("g-xTB H0 derivative context"),
                        h0_basis,
                        &xtb_calc.basis,
                        &h0_spin_inputs,
                        &fused_h0_potential,
                        shell_selfenergy,
                        dsedcn,
                        &mut d_edcn,
                        &mut gradient,
                        &mut sigma,
                        &mut runtime.hamiltonian_workspace,
                    )?;
                }
                if let (Some(stats), Some(started)) = (timing.as_mut(), fused_h0_started) {
                    stats.fused_h0_time += started.elapsed();
                }
            } else {
                xtb_calc.h0.get_hamiltonian_gradient_into(
                    mol,
                    deriv_context,
                    &xtb_calc.basis,
                    &h0_spin_inputs,
                    &h0_potential,
                    shell_selfenergy,
                    dsedcn,
                    &mut d_edcn,
                    &mut gradient,
                    &mut sigma,
                    &mut runtime.hamiltonian_workspace,
                )?;
            }
            // The fixed-field AO-integral owner is already present in the
            // fused `vdp` above.  The separate public replay remains the
            // diagnostic oracle for its released call boundary.
            debug_print_gradient_snapshot("after_h0_final_potential", &gradient);
            debug_print_sigma_snapshot("after_h0_final_potential", &sigma);
            if xtb_calc.h0.is_gxtb() {
                let components = runtime
                    .scf
                    .gxtb_runtime()
                    .and_then(|gxtb| gxtb.pre_scf_components.as_deref())
                    .ok_or_else(|| {
                        Error::InvalidInput(
                        "g-xTB anisotropy derivative owner is missing its prepared pre-SCF state"
                            .to_string(),
                    )
                    })?;
                if mol.periodic == PeriodicBoundary::None {
                    let anisotropy_started = timing.as_ref().map(|_| Instant::now());
                    let anisotropy = gxtb_h0_anisotropy_fixed_density_field_response(
                        mol,
                        components,
                        &wfn.density,
                    )?;
                    gradient += &anisotropy.gradient;
                    sigma += &anisotropy.sigma;
                    if let (Some(stats), Some(started)) = (timing.as_mut(), anisotropy_started) {
                        stats.anisotropy_time += started.elapsed();
                    }
                }
                debug_print_gradient_snapshot("after_gxtb_anisotropy", &gradient);
                debug_print_sigma_snapshot("after_gxtb_anisotropy", &sigma);
                if mol.periodic == PeriodicBoundary::None {
                    let tb_writer_started = timing.as_ref().map(|_| Instant::now());
                    let tb_aes = gxtb_finite_tb_aes_response.as_ref().ok_or_else(|| {
                        Error::InvalidInput(
                            "finite g-xTB derivative runtime lost its accepted TB/AES response"
                                .to_string(),
                        )
                    })?;
                    for owner in [&tb_aes.tb1, &tb_aes.tb2, &tb_aes.tb3, &tb_aes.tb4] {
                        gradient += &owner.gradient;
                        sigma += &owner.sigma;
                    }
                    if let (Some(stats), Some(started)) = (timing.as_mut(), tb_writer_started) {
                        stats.tb_writer_time += started.elapsed();
                    }
                }
                debug_print_gradient_snapshot("after_gxtb_tb1_tb4", &gradient);
                debug_print_sigma_snapshot("after_gxtb_tb1_tb4", &sigma);
                debug_print_gradient_snapshot("after_h0_anisotropy", &gradient);
                debug_print_sigma_snapshot("after_h0_anisotropy", &sigma);
            }
            debug_print_gradient_snapshot("after_hamiltonian", &gradient);
            debug_print_sigma_snapshot("after_hamiltonian", &sigma);
            if xtb_calc.h0.is_gxtb() && mol.periodic != PeriodicBoundary::None {
                gxtb_periodic_writer_ledger.record(
                    GxtbPeriodicDerivativeWriter::FusedH0,
                    &gradient,
                    &sigma,
                    &d_edcn,
                );
            }
        }
        if let (Some(stats), Some(started)) = (timing.as_mut(), hamiltonian_started) {
            stats.hamiltonian_time += started.elapsed();
        }

        // `get_coeff_derivs` is called inside the released H0 multipole/overlap
        // kernels and returns the effective-charge adjoints. The outer
        // singlepoint then contracts those adjoints through EEQBC and q-vSZP
        // charge/CN derivatives. On symmetric NaCl the Cartesian delta is
        // zero, but the lattice delta is not; omitting it made the H0-return
        // sigma look like the public result when it is only an intermediate.
        if xtb_calc.h0.is_gxtb() && gradient_components.qvszp_response {
            let qvszp_response_started = timing.as_ref().map(|_| Instant::now());
            if let Some(gxtb) = runtime.scf.gxtb_runtime() {
                let components = gxtb.pre_scf_components.as_deref().ok_or_else(|| {
                    Error::InvalidInput(
                        "g-xTB q-vSZP response is missing prepared components".to_string(),
                    )
                })?;
                let model = &gxtb.model;
                add_gxtb_qvszp_basis_response_gradient_sigma(
                    mol,
                    model,
                    components,
                    &h0_spin_inputs,
                    GxtbQvszpNormalAdjointSource::RuntimeFinalPotential {
                        potential: &h0_potential,
                        derivative_context: gxtb_h0_derivative_context
                            .expect("g-xTB q-vSZP H0 derivative context"),
                        exchange_shell_potential: gxtb_exchange_shell_potential_handoff
                            .as_ref()
                            .ok_or_else(|| {
                                Error::InvalidInput(
                                    "normal g-xTB q-vSZP response is missing the recovered KFOCK shell-potential handoff"
                                        .to_string(),
                                    )
                            })?,
                        shell_charges: wfn.qsh.first().ok_or_else(|| {
                            Error::InvalidInput(
                                "normal g-xTB q-vSZP response is missing accepted charge-channel qsh"
                                    .to_string(),
                            )
                        })?.view(),
                        prepared_finite_acp_basis_response: prepared_finite_acp_basis_response
                            .as_ref(),
                        prepared_normal_derivative_cgtos:
                            prepared_finite_normal_derivative_cgtos.as_deref(),
                        prepared_h0_basis_response: prepared_h0_qeff_adjoint.as_ref(),
                    },
                    &mut gradient,
                    &mut sigma,
                )?;
            }
            if let (Some(stats), Some(started)) = (timing.as_mut(), qvszp_response_started) {
                let elapsed = started.elapsed();
                stats.hamiltonian_time += elapsed;
                stats.qvszp_time += elapsed;
            }
            debug_print_gradient_snapshot("after_qvszp_basis_response", &gradient);
            debug_print_sigma_snapshot("after_qvszp_basis_response", &sigma);
            if mol.periodic != PeriodicBoundary::None {
                gxtb_periodic_writer_ledger.record(
                    GxtbPeriodicDerivativeWriter::QvszpEeqbcResponse,
                    &gradient,
                    &sigma,
                    &d_edcn,
                );
            }
        }

        // The released H0 worker returns its own CN adjoint in `d_edcn`; the
        // outer singlepoint then contracts that tail with both dcndr and
        // dcndL.  This is separate from the TB/AES CN adjoints already
        // contracted by their component writers.  NaCl makes the distinction
        // easy to miss: its Cartesian contraction is symmetry-zero, while the
        // lattice contraction changes the post-H0 sigma before `$gradlatt`.
        if gradient_components.cn_chain {
            let cn_chain_started = timing.as_ref().map(|_| Instant::now());
            if final_derivative_full_debug_enabled() {
                eprintln!(
                    "DBG_FINAL_DEDCN values={:?}",
                    d_edcn.as_slice().unwrap_or(&[])
                );
            }
            if xtb_calc.h0.is_gxtb() {
                let internal = runtime
                    .scf
                    .gxtb_runtime()
                    .and_then(|gxtb| gxtb.pre_scf_components.as_deref())
                    .and_then(|components| components.internal_coordination_derivatives.as_ref())
                    .ok_or_else(|| {
                        Error::InvalidInput(
                            "g-xTB H0 CN chain is missing the shared internal-CN derivative bundle"
                                .to_string(),
                        )
                    })?;
                apply_cn_chain_rule_views(
                    &mut gradient,
                    &mut sigma,
                    internal.cartesian_derivatives(),
                    internal.lattice_derivatives(),
                    &d_edcn,
                );
            } else if let Some(coord_data) = coord.as_ref() {
                apply_cn_chain_rule(&mut gradient, &mut sigma, coord_data, &d_edcn);
            }
            if let (Some(stats), Some(started)) = (timing.as_mut(), cn_chain_started) {
                stats.cn_chain_time += started.elapsed();
            }
            debug_print_gradient_snapshot("after_cn_chain", &gradient);
            debug_print_sigma_snapshot("after_cn_chain", &sigma);
            if xtb_calc.h0.is_gxtb() && mol.periodic != PeriodicBoundary::None {
                gxtb_periodic_writer_ledger.record(
                    GxtbPeriodicDerivativeWriter::H0CnChain,
                    &gradient,
                    &sigma,
                    &d_edcn,
                );
            }
        }

        // The released singlepoint calls `get_anisotropy_gradient` after the
        // four post-H0 q-vSZP/CN contractions.  Its third argument is the
        // local-dipole adjoint returned by the H0 derivative traversal, not
        // the accepted Mulliken `dpat`: x86 worker `FUN_01391b30` excludes
        // nonzero same-atom periodic images but retains a distinct central
        // onsite shell pass.  The provenance-bound NaCoO2 callback capture
        // pins both that `(3,nat)` handoff and this final gradient-only delta.
        if xtb_calc.h0.is_gxtb()
            && mol.periodic != PeriodicBoundary::None
            && gradient_components.hamiltonian
        {
            let components = runtime
                .scf
                .gxtb_runtime()
                .and_then(|gxtb| gxtb.pre_scf_components.as_deref())
                .ok_or_else(|| {
                    Error::InvalidInput(
                        "g-xTB post-H0 anisotropy writer is missing its prepared pre-SCF state"
                            .to_string(),
                    )
                })?;
            let anisotropy =
                gxtb_h0_anisotropy_fixed_density_field_response(mol, components, &wfn.density)?;
            gradient += &anisotropy.gradient;
            // The normal H0 boundary accumulates the covector for symmetric
            // strain: ref/tblite/src/tblite/xtb/h0.f90:450-452 stores
            // 0.5 * (dG outer vec + vec outer dG). The field API instead
            // returns the full affine covector G = dE/dA. For symmetric
            // epsilon, G:epsilon = sym(G):epsilon, so convert this owner
            // here before adding it to the shared strain tensor. Keeping
            // the raw field API unchanged preserves its independent affine
            // scalar derivative, including the nonzero rotational component.
            // Mixing the two conventions otherwise adds a spurious torque;
            // the frozen graphite rotation/shear regression pins this boundary.
            for row in 0..3 {
                for col in 0..3 {
                    sigma[[row, col]] += 0.5
                        * (anisotropy.sigma[[row, col]] + anisotropy.sigma[[col, row]]);
                }
            }
            debug_print_gradient_snapshot("after_post_h0_anisotropy", &gradient);
            debug_print_sigma_snapshot("after_post_h0_anisotropy", &sigma);
            gxtb_periodic_writer_ledger.record(
                GxtbPeriodicDerivativeWriter::PostH0AnisotropyGradient,
                &gradient,
                &sigma,
                &d_edcn,
            );
        }
    }

    if xtb_calc.h0.is_gxtb()
        && mol.periodic != PeriodicBoundary::None
        && gradient_components.is_all()
    {
        gxtb_periodic_writer_ledger.validate()?;
    }

    debug_print_gradient_snapshot("final_total", &gradient);
    debug_print_sigma_snapshot("final_total", &sigma);

    if let (Some(stats), Some(started)) = (timing.as_mut(), total_started) {
        stats.total_time = started.elapsed();
        stats.emit();
    }

    runtime
        .final_derivative_scratch
        .cache_gradient_sigma(&gradient, &sigma);
    runtime.final_derivative_scratch.cache_d_edcn(&d_edcn);

    Ok(FinalDerivativeOutput {
        gradient,
        sigma,
        #[cfg(feature = "gxtb-audit")]
        periodic_trace: gxtb_periodic_writer_ledger.into_boundaries(),
    })
}
