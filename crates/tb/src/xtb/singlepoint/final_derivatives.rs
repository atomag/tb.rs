// Final post-SCF derivative writer sequence. Do not reorder physical owners.

pub(crate) fn resident_periodic_response_requested(
    mol: &Structure, calc: &impl PreparedXtbSystem, accuracy: &ScfOptions,
) -> Result<bool> {
    // Finite molecules use the molecular derivative context, including after resident SCF.
    if mol.periodic == PeriodicBoundary::None {
        return Ok(false);
    }
    let resident = calc.h0.is_gxtb() && accuracy.gxtb_execution.scf.uses_resident_scf();
    if resident && (!cfg!(feature = "webgpu") || mol.periodic != PeriodicBoundary::Bulk
        || calc.is_spin_polarized() || mol.num_unpaired != 0
        || accuracy.initial_magnetic_moments.is_some())
    {
        return Err(Error::InvalidInput(
            "resident g-xTB nuclear response requires WebGPU and a restricted bulk Gamma-point state".into(),
        ));
    }
    Ok(resident)
}

/// Finish the derivative calculation with the accepted potential and SCF runtime.
pub(crate) fn retained_gxtb_derivatives(
    mol: &Structure, calc: &impl PreparedXtbSystem, state: &mut ElectronicState,
    runtime: &mut SinglepointExecutionRuntime,
) -> Result<(Array2<Real>, Array2<Real>)> {
    let (potential, accuracy) = runtime.retained_potential.take().ok_or_else(||
        Error::InvalidInput("no accepted potential for deferred derivatives".into()))?;
    let result = (|| {
        #[allow(unused_mut)]
        let mut handoff = None::<Array1<Real>>;
        if !resident_periodic_response_requested(mol, calc, &accuracy)? {
            state.ensure_derivative_buffers();
            #[cfg(feature = "webgpu")]
            if accuracy.gxtb_execution.scf.uses_resident_scf() {
                let context = runtime.gxtb_preparation_context().ok_or_else(||
                    Error::InvalidInput("missing resident force context".into()))?;
                handoff = Some(context.read_force_sources(&mut state.xmat, calc.basis.nsh)?);
            }
        }
        let derivatives = compute_final_derivatives(mol, calc, state,
            H0FinalPotentialRef::Scratch(&potential), &accuracy, runtime, false,
            handoff.as_ref().map(|v| v.view()))?;
        let stress = crate::xtb::result::normalized_stress(&derivatives.sigma, mol)?;
        Ok((derivatives.gradient, stress))
    })();
    runtime.retained_potential = Some((potential, accuracy));
    result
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
    if resident_periodic_response_requested(mol, calc, accuracy)? {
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
            &owner.model, prepared, mol, accuracy.integral_cutoff, d4.bulk()?,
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
                    coulomb.gradient(charges.as_slice().unwrap_or(&[]), &mol.positions)?;
                for (iat, g) in coulomb_grad.iter().enumerate().take(mol.natoms) {
                    gradient[[iat, 0]] += g[0];
                    gradient[[iat, 1]] += g[1];
                    gradient[[iat, 2]] += g[2];
                }
                sigma +=
                    &coulomb.calculate_sigma(charges.as_slice().unwrap_or(&[]), &mol.positions)?;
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
                internal_coordination.cartesian(),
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
        let mut prepared_normal_offsite_qeff_adjoint = None;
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
                let charge_density =
                    grad_stage("acp.borrow_or_materialize_charge_density", || {
                        borrow_or_materialize_hamiltonian_matrix_input(
                            h0_spin_inputs.charge_density,
                        )
                    });
                {
                    let acp_started = timing.as_ref().map(|_| Instant::now());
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
                                internal_coordination.cartesian(),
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
                            internal_coordination.cartesian(),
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
                let shell_selfenergy = runtime.scf.shell_selfenergy().ok_or_else(|| {
                    Error::InvalidInput("missing cached shell selfenergy runtime".to_string())
                })?;
                let dsedcn = runtime.scf.dsedcn().ok_or_else(|| {
                    Error::InvalidInput(
                        "missing cached shell selfenergy derivative runtime".to_string(),
                    )
                })?;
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
                    if prepared_finite_normal_derivative_cgtos.is_some() {
                        prepared_normal_offsite_qeff_adjoint = Some(Array1::zeros(mol.natoms));
                    }
                }
                let fused_h0_started = timing.as_ref().map(|_| Instant::now());
                if let (Some(derivative_cgtos), Some(adjoint)) = (
                    prepared_h0_derivative_cgtos.as_deref(),
                    prepared_h0_qeff_adjoint.as_mut(),
                ) {
                    // The fused `vdp` carries the static anisotropy field, as
                    // the normal q-vSZP coefficient callback requires.
                    let normal_offsite = prepared_finite_normal_derivative_cgtos
                        .as_deref()
                        .zip(prepared_normal_offsite_qeff_adjoint.as_mut());
                    xtb_calc
                        .h0
                        .get_gxtb_hamiltonian_gradient_and_qvszp_adjoints_into_dual_basis(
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
                            normal_offsite,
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
                // The fixed-field AO-integral owner is already present in the
                // fused `vdp` above.  The separate public replay remains the
                // diagnostic oracle for its released call boundary.
                debug_print_gradient_snapshot("after_h0_final_potential", &gradient);
                debug_print_sigma_snapshot("after_h0_final_potential", &sigma);
                if mol.periodic == PeriodicBoundary::None {
                    let anisotropy_started = timing.as_ref().map(|_| Instant::now());
                    let anisotropy =
                        gxtb_h0_anisotropy_fixed_density_field_response_from_charge_density(
                            mol,
                            components,
                            charge_density.view(),
                        )?;
                    gradient += &anisotropy.gradient;
                    sigma += &anisotropy.sigma;
                    if let (Some(stats), Some(started)) = (timing.as_mut(), anisotropy_started) {
                        stats.anisotropy_time += started.elapsed();
                    }
                }
                drop(charge_density);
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
            } else {
                let shell_selfenergy = runtime.scf.shell_selfenergy().ok_or_else(|| {
                    Error::InvalidInput("missing cached shell selfenergy runtime".to_string())
                })?;
                let dsedcn = runtime.scf.dsedcn().ok_or_else(|| {
                    Error::InvalidInput(
                        "missing cached shell selfenergy derivative runtime".to_string(),
                    )
                })?;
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
                debug_print_gradient_snapshot("after_h0_final_potential", &gradient);
                debug_print_sigma_snapshot("after_h0_final_potential", &sigma);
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
                        exchange_shell_potential: Some(
                            gxtb_exchange_shell_potential_handoff
                                .as_ref()
                                .ok_or_else(|| {
                                    Error::InvalidInput(
                                        "normal g-xTB q-vSZP response is missing the recovered KFOCK shell-potential handoff"
                                            .to_string(),
                                    )
                                })?
                                .view(),
                        ),
                        shell_charges: Some(
                            wfn.qsh
                                .first()
                                .ok_or_else(|| {
                                    Error::InvalidInput(
                                        "normal g-xTB q-vSZP response is missing accepted charge-channel qsh"
                                            .to_string(),
                                    )
                                })?
                                .view(),
                        ),
                        prepared_finite_acp_basis_response: prepared_finite_acp_basis_response
                            .as_ref(),
                        prepared_normal_derivative_cgtos:
                            prepared_finite_normal_derivative_cgtos.as_deref(),
                        prepared_h0_basis_response: prepared_h0_qeff_adjoint.as_ref(),
                        prepared_normal_offsite_basis_response:
                            prepared_normal_offsite_qeff_adjoint.as_ref(),
                        include_core_hamiltonian: true,
                        h0: Some(&xtb_calc.h0),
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
                    internal.cartesian(),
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

/// Evaluate the g-xTB H0 + ACP + H1 anisotropy + overlap/multipole AO-lowering +
/// q-vSZP basis response + CN-chain derivative ladder for arbitrary supplied
/// `(charge_density, charge_xmat, finalized_potential, exchange_shell_potential_handoff,
/// shell_charges_for_qvszp, extra_d_edcn)`.
///
/// Sign convention for `charge_xmat`:
/// The overlap/Pulay contraction inside the H0/q-vSZP kernels evaluates
/// `d/dR (-Tr[charge_xmat . S(R)])`. Therefore, to evaluate `+Tr[D_S . dS(R)/dR]`,
/// callers must pass `charge_xmat = -D_S` (plus any exchange overlap handoff
/// adjoint when applicable).
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_gxtb_hamiltonian_ladder_response_gradient(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    accuracy: &ScfOptions,
    runtime: &mut SinglepointExecutionRuntime,
    charge_density: &Array2<Real>,
    charge_xmat: &Array2<Real>,
    finalized_potential: &FinalizedScfPotential<'_>,
    exchange_shell_potential_handoff: Option<ArrayView1<'_, Real>>,
    shell_charges_for_qvszp: Option<ArrayView1<'_, Real>>,
    extra_d_edcn: Option<ArrayView1<'_, Real>>,
) -> Result<GxtbCartesianDerivativeComponent> {
    compute_gxtb_hamiltonian_ladder_response_gradient_with_core_flag(
        mol,
        calc,
        accuracy,
        runtime,
        charge_density,
        charge_xmat,
        finalized_potential,
        exchange_shell_potential_handoff,
        shell_charges_for_qvszp,
        extra_d_edcn,
        true,
    )
}

/// Evaluate only the overlap/multipole AO-lowering + Pulay + normal-basis q-vSZP
/// basis response + extra CN-chain part of the g-xTB ladder
/// (`Tr[D . (dL/dR)[V]] - Tr[X . dS/dR]`), omitting the density-independent
/// `H0 + H_ACP + H_aniso` core Hamiltonian terms.
///
/// This is used both for `Tr[P_0 . (dL/dR)[dV]]` in coupled-perturbed / Z-vector
/// nuclear derivatives and for isolated verification of the AO-lowering
/// derivative at a fixed external potential `V_fixed`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_gxtb_ao_lowering_response_gradient(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    accuracy: &ScfOptions,
    runtime: &mut SinglepointExecutionRuntime,
    charge_density: &Array2<Real>,
    charge_xmat: &Array2<Real>,
    finalized_potential: &FinalizedScfPotential<'_>,
    exchange_shell_potential_handoff: Option<ArrayView1<'_, Real>>,
    shell_charges_for_qvszp: Option<ArrayView1<'_, Real>>,
    extra_d_edcn: Option<ArrayView1<'_, Real>>,
) -> Result<GxtbCartesianDerivativeComponent> {
    compute_gxtb_hamiltonian_ladder_response_gradient_with_core_flag(
        mol,
        calc,
        accuracy,
        runtime,
        charge_density,
        charge_xmat,
        finalized_potential,
        exchange_shell_potential_handoff,
        shell_charges_for_qvszp,
        extra_d_edcn,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_gxtb_hamiltonian_ladder_response_gradient_with_core_flag(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    accuracy: &ScfOptions,
    runtime: &mut SinglepointExecutionRuntime,
    charge_density: &Array2<Real>,
    charge_xmat: &Array2<Real>,
    finalized_potential: &FinalizedScfPotential<'_>,
    exchange_shell_potential_handoff: Option<ArrayView1<'_, Real>>,
    shell_charges_for_qvszp: Option<ArrayView1<'_, Real>>,
    extra_d_edcn: Option<ArrayView1<'_, Real>>,
    include_core_hamiltonian: bool,
) -> Result<GxtbCartesianDerivativeComponent> {
    compute_gxtb_hamiltonian_ladder_response_gradient_with_spin_and_core_flag(
        mol,
        calc,
        accuracy,
        runtime,
        charge_density,
        None,
        charge_xmat,
        finalized_potential,
        exchange_shell_potential_handoff,
        shell_charges_for_qvszp,
        extra_d_edcn,
        include_core_hamiltonian,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_gxtb_hamiltonian_ladder_response_gradient_with_spin_and_core_flag(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
    accuracy: &ScfOptions,
    runtime: &mut SinglepointExecutionRuntime,
    charge_density: &Array2<Real>,
    magnet_density: Option<&Array2<Real>>,
    charge_xmat: &Array2<Real>,
    finalized_potential: &FinalizedScfPotential<'_>,
    exchange_shell_potential_handoff: Option<ArrayView1<'_, Real>>,
    shell_charges_for_qvszp: Option<ArrayView1<'_, Real>>,
    extra_d_edcn: Option<ArrayView1<'_, Real>>,
    include_core_hamiltonian: bool,
) -> Result<GxtbCartesianDerivativeComponent> {
    if !calc.h0.is_gxtb() {
        return Err(Error::InvalidInput(
            "g-xTB Hamiltonian ladder response requires a native g-xTB system".to_string(),
        ));
    }
    let nat = mol.natoms;
    let nsh = calc.basis.nsh;
    let nao = calc.basis.nao;
    if charge_density.dim() != (nao, nao)
        || !charge_density.iter().all(|value| value.is_finite())
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB Hamiltonian ladder charge_density must be finite with shape ({nao}, {nao}), got {:?}",
            charge_density.dim()
        )));
    }
    if let Some(md) = magnet_density {
        if md.dim() != (nao, nao) || !md.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(format!(
                "g-xTB Hamiltonian ladder magnet_density must be finite with shape ({nao}, {nao}), got {:?}",
                md.dim()
            )));
        }
    }
    if charge_xmat.dim() != (nao, nao) || !charge_xmat.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "g-xTB Hamiltonian ladder charge_xmat must be finite with shape ({nao}, {nao}), got {:?}",
            charge_xmat.dim()
        )));
    }
    let nspin = finalized_potential.nspin;
    if nspin == 0
        || (magnet_density.is_some() && nspin < 2)
        || finalized_potential.nat != nat
        || finalized_potential.nsh != nsh
        || finalized_potential.nao != nao
        || finalized_potential.vat.dim() != (nat, nspin)
        || finalized_potential.vsh.dim() != (nsh, nspin)
        || finalized_potential.vao.dim() != (nao, nspin)
        || finalized_potential.vdp.dim() != (3, nat, nspin)
        || finalized_potential.vqp.dim() != (6, nat, nspin)
        || !finalized_potential
            .vat
            .iter()
            .chain(finalized_potential.vsh.iter())
            .chain(finalized_potential.vao.iter())
            .chain(finalized_potential.vdp.iter())
            .chain(finalized_potential.vqp.iter())
            .all(|value| value.is_finite())
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB Hamiltonian ladder potential shape/finiteness mismatch for nat={nat}, nsh={nsh}, nao={nao}, nspin={nspin}"
        )));
    }
    if let Some(shell_handoff) = exchange_shell_potential_handoff {
        if shell_handoff.len() != nsh || !shell_handoff.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(format!(
                "g-xTB Hamiltonian ladder exchange shell-potential handoff must be finite with length {nsh}, got {}",
                shell_handoff.len()
            )));
        }
    }
    if let Some(shell_charges) = shell_charges_for_qvszp {
        if shell_charges.len() != nsh || !shell_charges.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(format!(
                "g-xTB Hamiltonian ladder shell_charges_for_qvszp must be finite with length {nsh}, got {}",
                shell_charges.len()
            )));
        }
    }
    if let Some(extra) = extra_d_edcn {
        if extra.len() != nat || !extra.iter().all(|value| value.is_finite()) {
            return Err(Error::InvalidInput(format!(
                "g-xTB Hamiltonian ladder extra_d_edcn must be finite with length {nat}, got {}",
                extra.len()
            )));
        }
    }

    let runtime_ready = runtime
        .scf
        .gxtb_runtime()
        .and_then(|gxtb| gxtb.pre_scf_components.as_deref())
        .is_some_and(|components| {
            components.internal_coordination_derivatives.is_some()
                && components.acp_basis.nao == nao
                && components.acp_basis.nsh == nsh
                && components.state.atomic_numbers().len() == nat
                && components.state.positions().dim() == (nat, 3)
                && mol.positions.iter().enumerate().all(|(iat, pos)| {
                    components.state.positions()[[iat, 0]] == pos.x
                        && components.state.positions()[[iat, 1]] == pos.y
                        && components.state.positions()[[iat, 2]] == pos.z
                })
        })
        && runtime.scf.shell_selfenergy().is_some()
        && runtime.scf.dsedcn().is_some();
    if !runtime_ready {
        runtime.derivative_context = None;
        prepare_singlepoint_runtime(
            runtime,
            mol,
            calc,
            true,
            accuracy.integral_cutoff,
            &accuracy.gxtb_execution,
            &accuracy.gxtb_adapter,
        )?;
    }

    let mut adjusted_h0_vsh = None;
    let mut adjusted_h0_vao = None;
    let vao_needs_materialization = finalized_potential.vao.iter().all(|&x| x == 0.0)
        && (finalized_potential.vsh.iter().any(|&x| x != 0.0)
            || finalized_potential.vat.iter().any(|&x| x != 0.0));
    if vao_needs_materialization || exchange_shell_potential_handoff.is_some() {
        let mut vsh = finalized_potential.vsh.to_owned();
        let mut vao = finalized_potential.vao.to_owned();
        if vao_needs_materialization {
            let vsh_was_zero = vsh.iter().all(|&x| x == 0.0);
            for ispin in 0..nspin {
                for ish in 0..nsh {
                    if vsh_was_zero {
                        let iat = calc.basis.sh2at[ish];
                        vsh[[ish, ispin]] += finalized_potential.vat[[iat, ispin]];
                    }
                    let first_ao = calc.basis.iao_sh[ish];
                    let shell_nao = calc.basis.nao_sh[ish];
                    for local_ao in 0..shell_nao {
                        vao[[first_ao + local_ao, ispin]] = vsh[[ish, ispin]];
                    }
                }
            }
        }
        if let Some(shell_handoff) = exchange_shell_potential_handoff {
            for ish in 0..nsh {
                vsh[[ish, 0]] += shell_handoff[ish];
                let first_ao = calc.basis.iao_sh[ish];
                let shell_nao = calc.basis.nao_sh[ish];
                for local_ao in 0..shell_nao {
                    vao[[first_ao + local_ao, 0]] += shell_handoff[ish];
                }
            }
        }
        adjusted_h0_vsh = Some(vsh);
        adjusted_h0_vao = Some(vao);
    }
    let h0_potential = FinalizedScfPotential {
        nspin: finalized_potential.nspin,
        nat: finalized_potential.nat,
        nsh: finalized_potential.nsh,
        nao: finalized_potential.nao,
        vat: finalized_potential.vat,
        vsh: adjusted_h0_vsh.as_ref().unwrap_or(finalized_potential.vsh),
        vao: adjusted_h0_vao.as_ref().unwrap_or(finalized_potential.vao),
        vdp: finalized_potential.vdp,
        vqp: finalized_potential.vqp,
    };

    let adjusted_h0_vdp = if include_core_hamiltonian {
        let field = gxtb_h0_anisotropy_field(mol)?;
        let mut vdp = h0_potential.vdp.to_owned();
        for atom in 0..nat {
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

    let h0_spin_inputs = if let Some(md) = magnet_density {
        HamiltonianSpinInputs::unrestricted(charge_density, md, charge_xmat)
    } else {
        HamiltonianSpinInputs::restricted(charge_density, charge_xmat)
    };

    let (gxtb_h0_effective_charges, h0_basis) = {
        let components = runtime
            .scf
            .gxtb_runtime()
            .and_then(|gxtb| gxtb.pre_scf_components.as_deref())
            .ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB H0 derivative is missing its prepared dual-basis state".to_string(),
                )
            })?;
        (
            components.state.h0_qvszp_effective_charges().to_vec(),
            components.h0_basis.clone(),
        )
    };
    if h0_basis.nao != nao || h0_basis.nsh != nsh {
        return Err(Error::InvalidInput(format!(
            "g-xTB H0 derivative dual bases must share AO/shell dimensions, normal=({nao},{nsh}) h0=({},{})",
            h0_basis.nao, h0_basis.nsh
        )));
    }
    if runtime.derivative_context.is_none() {
        runtime.derivative_context = Some(build_hamiltonian_derivative_context(
            mol,
            &h0_basis,
            accuracy.integral_cutoff,
        )?);
    }
    let deriv_context = runtime
        .derivative_context
        .as_ref()
        .expect("Hamiltonian derivative context must be initialized");

    let mut gradient = Array2::<Real>::zeros((nat, 3));
    let mut sigma = Array2::<Real>::zeros((3, 3));
    let mut d_edcn = Array1::<Real>::zeros(nat);
    let mut prepared_finite_acp_basis_response = None;
    let mut prepared_finite_normal_derivative_cgtos = None;

    if include_core_hamiltonian {
        let components = runtime
            .scf
            .gxtb_runtime()
            .and_then(|gxtb| gxtb.pre_scf_components.as_deref())
            .ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB ACP derivative owner is missing its prepared pre-SCF state".to_string(),
                )
            })?;
        let internal_coordination = components
            .internal_coordination_derivatives
            .as_ref()
            .ok_or_else(|| {
                Error::InvalidInput(
                    "g-xTB ACP response is missing the prepared internal-CN derivative bundle"
                        .to_string(),
                )
            })?;
        let normal_derivative_cgtos = qvszp_descriptor_derivative_cgtos(
            mol,
            components.state.qvszp_effective_charges(),
            false,
        )?;
        let (acp, basis_response) =
            gxtb_acp_fixed_density_and_qvszp_basis_response_from_charge_density(
                mol,
                components,
                charge_density.view(),
                internal_coordination.cartesian_derivatives(),
                &normal_derivative_cgtos,
            )?;
        gradient += &acp.auxiliary_overlap.gradient;
        gradient += &acp.cn_coefficient.gradient;
        sigma += &acp.auxiliary_overlap.sigma;
        sigma += &acp.cn_coefficient.sigma;
        prepared_finite_acp_basis_response = Some(basis_response);
        prepared_finite_normal_derivative_cgtos = Some(normal_derivative_cgtos);
    }

    let zero_shell_vec;
    let (shell_selfenergy, dsedcn): (&[Real], &[Real]) = if include_core_hamiltonian {
        let se = runtime.scf.shell_selfenergy().ok_or_else(|| {
            Error::InvalidInput("missing cached shell selfenergy runtime".to_string())
        })?;
        let ds = runtime.scf.dsedcn().ok_or_else(|| {
            Error::InvalidInput(
                "missing cached shell selfenergy derivative runtime".to_string(),
            )
        })?;
        (se, ds)
    } else {
        zero_shell_vec = vec![0.0; nsh];
        (&zero_shell_vec, &zero_shell_vec)
    };
    let mut prepared_h0_qeff_adjoint = Array1::<Real>::zeros(nat);
    if include_core_hamiltonian {
        let h0_derivative_cgtos =
            qvszp_descriptor_derivative_cgtos(mol, &gxtb_h0_effective_charges, true)?;
        calc.h0
            .get_gxtb_hamiltonian_gradient_and_qvszp_adjoint_into_dual_basis(
                mol,
                deriv_context,
                &h0_basis,
                &calc.basis,
                &h0_spin_inputs,
                &fused_h0_potential,
                shell_selfenergy,
                dsedcn,
                &h0_derivative_cgtos,
                &mut prepared_h0_qeff_adjoint,
                &mut d_edcn,
                &mut gradient,
                &mut sigma,
                &mut runtime.hamiltonian_workspace,
            )?;
    } else {
        calc.h0.get_gxtb_hamiltonian_gradient_into_dual_basis(
            mol,
            deriv_context,
            &h0_basis,
            &calc.basis,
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

    if include_core_hamiltonian && mol.periodic == PeriodicBoundary::None {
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
        let anisotropy = gxtb_h0_anisotropy_fixed_density_field_response_from_charge_density(
            mol,
            components,
            charge_density.view(),
        )?;
        gradient += &anisotropy.gradient;
        sigma += &anisotropy.sigma;
    }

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
                derivative_context: deriv_context,
                exchange_shell_potential: exchange_shell_potential_handoff,
                shell_charges: shell_charges_for_qvszp,
                prepared_finite_acp_basis_response: prepared_finite_acp_basis_response.as_ref(),
                prepared_normal_derivative_cgtos: prepared_finite_normal_derivative_cgtos
                    .as_deref(),
                prepared_h0_basis_response: Some(&prepared_h0_qeff_adjoint),
                prepared_normal_offsite_basis_response: None,
                include_core_hamiltonian,
                h0: Some(&calc.h0),
            },
            &mut gradient,
            &mut sigma,
        )?;
    }

    if let Some(extra) = extra_d_edcn {
        d_edcn += &extra;
    }
    let internal = runtime
        .scf
        .gxtb_runtime()
        .and_then(|gxtb| gxtb.pre_scf_components.as_deref())
        .and_then(|components| components.internal_coordination_derivatives.as_ref())
        .ok_or_else(|| {
            Error::InvalidInput(
                "g-xTB H0 CN chain is missing the shared internal-CN derivative bundle".to_string(),
            )
        })?;
    apply_cn_chain_rule_views(
        &mut gradient,
        &mut sigma,
        internal.cartesian_derivatives(),
        internal.lattice_derivatives(),
        &d_edcn,
    );

    if include_core_hamiltonian && mol.periodic != PeriodicBoundary::None {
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
        let anisotropy = gxtb_h0_anisotropy_fixed_density_field_response_from_charge_density(
            mol,
            components,
            charge_density.view(),
        )?;
        gradient += &anisotropy.gradient;
        for row in 0..3 {
            for col in 0..3 {
                sigma[[row, col]] +=
                    0.5 * (anisotropy.sigma[[row, col]] + anisotropy.sigma[[col, row]]);
            }
        }
    }

    Ok(GxtbCartesianDerivativeComponent { gradient, sigma })
}

#[cfg(test)]
mod hamiltonian_ladder_response_tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;

    fn test_molecule(name: &str) -> Structure {
        let (elements, coords, charge): (Vec<Element>, Vec<[f64; 3]>, f64) = match name {
            "H2" => (
                vec![Element::Hydrogen, Element::Hydrogen],
                vec![[0.0, 0.0, 0.0], [0.0, 0.0, 1.45]],
                0.0,
            ),
            "LiH" => (
                vec![Element::Lithium, Element::Hydrogen],
                vec![[0.0, 0.0, 0.0], [0.1, 0.0, 3.05]],
                0.0,
            ),
            "H2O" => (
                vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
                vec![[0.1, 0.2, 0.3], [1.5, 0.1, 0.9], [-0.4, 1.6, -0.1]],
                0.0,
            ),
            "NH3" => (
                vec![
                    Element::Nitrogen,
                    Element::Hydrogen,
                    Element::Hydrogen,
                    Element::Hydrogen,
                ],
                vec![
                    [0.0, 0.05, 0.1],
                    [1.95, 0.2, -0.4],
                    [-0.9, 1.5, -0.55],
                    [-0.5, -1.3, -0.95],
                ],
                0.0,
            ),
            "OH-" => (
                vec![Element::Oxygen, Element::Hydrogen],
                vec![[0.0, 0.0, 0.0], [0.1, 0.0, 1.85]],
                -1.0,
            ),
            other => panic!("unknown test molecule {other}"),
        };
        let mut s = Structure::new(
            elements,
            coords
                .iter()
                .map(|c| Point3::new(c[0], c[1], c[2]))
                .collect(),
        )
        .unwrap();
        s.total_charge = charge;
        s
    }

    fn random_symmetric_matrix(n: usize, seed: u64, scale: Real) -> Array2<Real> {
        let mut x = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mut next = move || {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((x >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let mut mat = Array2::<Real>::zeros((n, n));
        for i in 0..n {
            for j in 0..=i {
                let v = next();
                mat[[i, j]] = v;
                mat[[j, i]] = v;
            }
        }
        let norm = mat.iter().map(|v| v * v).sum::<Real>().sqrt().max(1.0e-12);
        mat * (scale / norm)
    }

    fn random_fixed_potential_scratch(
        mol: &Structure,
        basis: &BasisSet,
        seed: u64,
    ) -> ScfPotentialScratch {
        let mut x = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mut next = move || {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            0.35 * (((x >> 11) as f64 / (1u64 << 53) as f64) - 0.5)
        };
        let mut scratch = ScfPotentialScratch::new(mol, basis, 1);
        for iat in 0..mol.natoms {
            scratch.vat[[iat, 0]] = next();
            for dir in 0..3 {
                scratch.vdp[[dir, iat, 0]] = next();
            }
            for comp in 0..6 {
                scratch.vqp[[comp, iat, 0]] = next();
            }
        }
        for ish in 0..basis.nsh {
            scratch.vsh[[ish, 0]] = next();
        }
        crate::scf::fock::prepare_shell_potential_for_fock(&mut scratch, basis, mol);
        scratch
    }

    fn richardson_fd_gradient(
        mol: &Structure,
        h: Real,
         mut eval_scalar: impl FnMut(&Structure) -> Result<Real>,
    ) -> Result<Array2<Real>> {
        let mut grad = Array2::<Real>::zeros((mol.natoms, 3));
        let mut central = |atom: usize, dir: usize, step: Real| -> Result<Real> {
            let mut plus = mol.clone();
            let mut minus = mol.clone();
            plus.positions[atom][dir] += step;
            minus.positions[atom][dir] -= step;
            let ep = eval_scalar(&plus)?;
            let em = eval_scalar(&minus)?;
            Ok((ep - em) / (2.0 * step))
        };
        for atom in 0..mol.natoms {
            for dir in 0..3 {
                let g1 = central(atom, dir, h)?;
                let g2 = central(atom, dir, 0.5 * h)?;
                grad[[atom, dir]] = (4.0 * g2 - g1) / 3.0;
            }
        }
        Ok(grad)
    }

    fn max_abs_diff(a: &Array2<Real>, b: &Array2<Real>) -> Real {
        (a - b)
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, Real::max)
    }

    #[test]
    fn hamiltonian_ladder_pure_overlap_pulay_matches_richardson_fd() {
        let _env_lock = crate::scf::test_env::gxtb_env_guard();
        let accuracy = ScfOptions::default();
        for (idx, name) in ["H2", "LiH", "H2O", "NH3", "OH-"].iter().enumerate() {
            let mol = test_molecule(name);
            let calc = crate::xtb::gxtb::GxtbSystem::new(
                &mol,
                crate::xtb::gxtb::ResponseLevel::Gradient,
            )
            .unwrap();
            let nao = calc.basis.nao;
            let zero_df = Array2::<Real>::zeros((nao, nao));
            let d_s = random_symmetric_matrix(nao, 101 + idx as u64, 0.8);
            let charge_xmat = d_s.mapv(|v| -v);
            let scratch_zero = ScfPotentialScratch::new(&mol, &calc.basis, 1);
            let mut vao_zero = Array2::<Real>::zeros((nao, 1));
            let v_zero =
                finalize_scf_potential_from_scratch(&scratch_zero, &calc.basis, &mut vao_zero);
            let mut runtime =
                build_singlepoint_runtime(&mol, &calc, true, accuracy.integral_cutoff).unwrap();

            let analytic = compute_gxtb_hamiltonian_ladder_response_gradient(
                &mol,
                &calc,
                &accuracy,
                &mut runtime,
                &zero_df,
                &charge_xmat,
                &v_zero,
                None,
                None,
                None,
            )
            .unwrap();
            let analytic_lowering_only = compute_gxtb_ao_lowering_response_gradient(
                &mol,
                &calc,
                &accuracy,
                &mut runtime,
                &zero_df,
                &charge_xmat,
                &v_zero,
                None,
                None,
                None,
            )
            .unwrap();
            assert!(
                max_abs_diff(&analytic.gradient, &analytic_lowering_only.gradient) <= 1.0e-15,
                "{name}: zero-D_F core flag should not change pure Pulay gradient"
            );

            let fd_grad = richardson_fd_gradient(&mol, 1.0e-4, |disp_mol| {
                let disp_calc = crate::xtb::gxtb::GxtbSystem::new(
                    disp_mol,
                    crate::xtb::gxtb::ResponseLevel::Energy,
                )?;
                let disp_runtime = build_singlepoint_runtime(
                    disp_mol,
                    &disp_calc,
                    false,
                    accuracy.integral_cutoff,
                )?;
                let s = &disp_runtime
                    .scf
                    .geometry()
                    .expect("prepared displaced geometry")
                    .integrals
                    .overlap;
                Ok((&d_s * s).sum())
            })
            .unwrap();

            let err = max_abs_diff(&analytic.gradient, &fd_grad);
            println!("LADDER_PULAY {name} max_err={err:.3e}");
            assert!(
                err < 1.0e-10,
                "{name}: pure overlap/Pulay gradient error {err:.3e} >= 1e-10 Ha/Bohr"
            );
        }
    }

    #[test]
    fn hamiltonian_ladder_core_hamiltonian_matches_richardson_fd() {
        let _env_lock = crate::scf::test_env::gxtb_env_guard();
        let accuracy = ScfOptions::default();
        for (idx, name) in ["H2", "LiH", "H2O", "NH3", "OH-"].iter().enumerate() {
            let mol = test_molecule(name);
            let calc = crate::xtb::gxtb::GxtbSystem::new(
                &mol,
                crate::xtb::gxtb::ResponseLevel::Gradient,
            )
            .unwrap();
            let nao = calc.basis.nao;
            let d_f = random_symmetric_matrix(nao, 202 + idx as u64, 0.75);
            let zero_xmat = Array2::<Real>::zeros((nao, nao));
            let scratch_zero = ScfPotentialScratch::new(&mol, &calc.basis, 1);
            let mut vao_zero = Array2::<Real>::zeros((nao, 1));
            let v_zero =
                finalize_scf_potential_from_scratch(&scratch_zero, &calc.basis, &mut vao_zero);
            let mut runtime =
                build_singlepoint_runtime(&mol, &calc, true, accuracy.integral_cutoff).unwrap();

            let analytic = compute_gxtb_hamiltonian_ladder_response_gradient(
                &mol,
                &calc,
                &accuracy,
                &mut runtime,
                &d_f,
                &zero_xmat,
                &v_zero,
                None,
                None,
                None,
            )
            .unwrap();

            let fd_grad = richardson_fd_gradient(&mol, 1.0e-4, |disp_mol| {
                let disp_calc = crate::xtb::gxtb::GxtbSystem::new(
                    disp_mol,
                    crate::xtb::gxtb::ResponseLevel::Energy,
                )?;
                let disp_runtime = build_singlepoint_runtime(
                    disp_mol,
                    &disp_calc,
                    false,
                    accuracy.integral_cutoff,
                )?;
                let h_core = &disp_runtime
                    .scf
                    .geometry()
                    .expect("prepared displaced geometry")
                    .h0_matrix;
                Ok((&d_f * &**h_core).sum())
            })
            .unwrap();

            let err = max_abs_diff(&analytic.gradient, &fd_grad);
            println!("LADDER_HCORE {name} max_err={err:.3e}");
            assert!(
                err < 1.0e-8,
                "{name}: core Hamiltonian (H0 + H_ACP + H_aniso) gradient error {err:.3e} >= 1e-8 Ha/Bohr"
            );
        }
    }

    #[test]
    fn hamiltonian_ladder_ao_lowering_fixed_potential_matches_richardson_fd() {
        let _env_lock = crate::scf::test_env::gxtb_env_guard();
        let accuracy = ScfOptions::default();
        for (idx, name) in ["H2", "LiH", "H2O", "NH3", "OH-"].iter().enumerate() {
            let mol = test_molecule(name);
            let calc = crate::xtb::gxtb::GxtbSystem::new(
                &mol,
                crate::xtb::gxtb::ResponseLevel::Gradient,
            )
            .unwrap();
            let nao = calc.basis.nao;
            let d_f = random_symmetric_matrix(nao, 303 + idx as u64, 0.7);
            let zero_xmat = Array2::<Real>::zeros((nao, nao));
            let scratch_v_fixed =
                random_fixed_potential_scratch(&mol, &calc.basis, 404 + idx as u64);
            let mut vao_fixed = Array2::<Real>::zeros((nao, 1));
            let v_fixed =
                finalize_scf_potential_from_scratch(&scratch_v_fixed, &calc.basis, &mut vao_fixed);

            let scratch_zero = ScfPotentialScratch::new(&mol, &calc.basis, 1);
            let mut vao_zero = Array2::<Real>::zeros((nao, 1));
            let v_zero =
                finalize_scf_potential_from_scratch(&scratch_zero, &calc.basis, &mut vao_zero);

            let mut runtime =
                build_singlepoint_runtime(&mol, &calc, true, accuracy.integral_cutoff).unwrap();

            let analytic_lowering = compute_gxtb_ao_lowering_response_gradient(
                &mol,
                &calc,
                &accuracy,
                &mut runtime,
                &d_f,
                &zero_xmat,
                &v_fixed,
                None,
                None,
                None,
            )
            .unwrap();

            let full_with_v = compute_gxtb_hamiltonian_ladder_response_gradient(
                &mol,
                &calc,
                &accuracy,
                &mut runtime,
                &d_f,
                &zero_xmat,
                &v_fixed,
                None,
                None,
                None,
            )
            .unwrap();
            let full_zero_v = compute_gxtb_hamiltonian_ladder_response_gradient(
                &mol,
                &calc,
                &accuracy,
                &mut runtime,
                &d_f,
                &zero_xmat,
                &v_zero,
                None,
                None,
                None,
            )
            .unwrap();
            let diff_from_full = &full_with_v.gradient - &full_zero_v.gradient;
            let linearity_err = max_abs_diff(&analytic_lowering.gradient, &diff_from_full);
            assert!(
                linearity_err < 1.0e-13,
                "{name}: AO-lowering direct vs difference mismatch {linearity_err:.3e}"
            );

            let fd_grad = richardson_fd_gradient(&mol, 1.0e-4, |disp_mol| {
                let disp_calc = crate::xtb::gxtb::GxtbSystem::new(
                    disp_mol,
                    crate::xtb::gxtb::ResponseLevel::Energy,
                )?;
                let disp_runtime = build_singlepoint_runtime(
                    disp_mol,
                    &disp_calc,
                    false,
                    accuracy.integral_cutoff,
                )?;
                let geometry = disp_runtime
                    .scf
                    .geometry()
                    .expect("prepared displaced geometry");
                let zero_h0 = Array2::<Real>::zeros((nao, nao));
                let mut fock_lowering = Array2::<Real>::zeros((nao, nao));
                build_restricted_fock_upper_from_scratch_integrals_cached(
                    &mut fock_lowering,
                    &zero_h0,
                    &geometry.integrals.overlap,
                    &scratch_v_fixed,
                    &disp_calc.basis,
                    0,
                    1.0,
                    &geometry.integrals,
                    &geometry.sparse_kernel_cache,
                );
                mirror_upper_to_lower_local(&mut fock_lowering);
                Ok((&d_f * &fock_lowering).sum())
            })
            .unwrap();

            let err = max_abs_diff(&analytic_lowering.gradient, &fd_grad);
            println!("LADDER_LOWERING {name} max_err={err:.3e}");
            assert!(
                err < 1.0e-8,
                "{name}: AO-lowering at fixed potential gradient error {err:.3e} >= 1e-8 Ha/Bohr"
            );
        }
    }

    #[test]
    fn hamiltonian_ladder_combined_and_production_parity() {
        let _env_lock = crate::scf::test_env::gxtb_env_guard();
        let accuracy = ScfOptions::default();
        for (idx, name) in ["H2", "LiH", "H2O", "NH3", "OH-"].iter().enumerate() {
            let mol = test_molecule(name);
            let calc = crate::xtb::gxtb::GxtbSystem::new(
                &mol,
                crate::xtb::gxtb::ResponseLevel::Gradient,
            )
            .unwrap();
            let nao = calc.basis.nao;
            let d_f = random_symmetric_matrix(nao, 505 + idx as u64, 0.65);
            let d_s = random_symmetric_matrix(nao, 606 + idx as u64, 0.55);
            let charge_xmat = d_s.mapv(|v| -v);
            let scratch_v_fixed =
                random_fixed_potential_scratch(&mol, &calc.basis, 707 + idx as u64);
            let mut vao_fixed = Array2::<Real>::zeros((nao, 1));
            let v_fixed =
                finalize_scf_potential_from_scratch(&scratch_v_fixed, &calc.basis, &mut vao_fixed);
            let mut runtime =
                build_singlepoint_runtime(&mol, &calc, true, accuracy.integral_cutoff).unwrap();

            let analytic = compute_gxtb_hamiltonian_ladder_response_gradient(
                &mol,
                &calc,
                &accuracy,
                &mut runtime,
                &d_f,
                &charge_xmat,
                &v_fixed,
                None,
                None,
                None,
            )
            .unwrap();

            let fd_grad = richardson_fd_gradient(&mol, 1.0e-4, |disp_mol| {
                let disp_calc = crate::xtb::gxtb::GxtbSystem::new(
                    disp_mol,
                    crate::xtb::gxtb::ResponseLevel::Energy,
                )?;
                let disp_runtime = build_singlepoint_runtime(
                    disp_mol,
                    &disp_calc,
                    false,
                    accuracy.integral_cutoff,
                )?;
                let geometry = disp_runtime
                    .scf
                    .geometry()
                    .expect("prepared displaced geometry");
                let mut fock = Array2::<Real>::zeros((nao, nao));
                build_restricted_fock_upper_from_scratch_integrals_cached(
                    &mut fock,
                    &geometry.h0_matrix,
                    &geometry.integrals.overlap,
                    &scratch_v_fixed,
                    &disp_calc.basis,
                    0,
                    1.0,
                    &geometry.integrals,
                    &geometry.sparse_kernel_cache,
                );
                mirror_upper_to_lower_local(&mut fock);
                Ok((&d_f * &fock).sum() + (&d_s * &geometry.integrals.overlap).sum())
            })
            .unwrap();

            let err = max_abs_diff(&analytic.gradient, &fd_grad);
            println!("LADDER_COMBINED {name} max_err={err:.3e}");
            assert!(
                err < 1.0e-8,
                "{name}: combined H_core + AO-lowering + Pulay gradient error {err:.3e} >= 1e-8 Ha/Bohr"
            );
        }
    }
}
