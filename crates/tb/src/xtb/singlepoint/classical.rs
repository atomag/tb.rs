use super::*;

pub(super) fn prepare_classical_prescf(
    mol: &Structure,
    calc: &XtbCalculator,
    compute_derivatives: bool,
    runtime: &mut SinglepointExecutionRuntime,
) -> Result<Real> {
    let needs_refresh = runtime
        .classical_prescf
        .as_ref()
        .map(|cached| compute_derivatives && cached.gradient.is_none())
        .unwrap_or(true);
    if needs_refresh {
        let ctx = Context::default();
        if calc.method() == XtbMethod::Gxtb {
            let components = runtime
                .scf
                .shared_gxtb_pre_scf_components()
                .ok_or_else(|| {
                    Error::InvalidInput(
                        "g-xTB classical pre-SCF energy requires prepared g-xTB components"
                            .to_string(),
                    )
                })?;
            let atomic_increment_energy = components.atomic_increment_energy;
            // Released ownership: pre-SCF classical assembly contains the
            // atomic increment and non-self-consistent ATM term. The
            // current-charge repulsion scalar and matching potential are both
            // owned exactly once by the live SCF assembly.
            let mut total_energies = components.atomic_increment_energies.clone();
            let mut total_grad = compute_derivatives.then(|| Array2::zeros((mol.natoms, 3)));
            let mut total_sigma = compute_derivatives.then(|| Array2::zeros((3, 3)));

            // Every D4 non-SCF entry point owns its geometry-cache refresh.
            // Calling `update` here rebuilt CN derivatives and the complete
            // D4S-rev reference tensor immediately before the selected entry
            // point rebuilt the same state again.
            let (dispersion_energy, dispersion_energies) = if compute_derivatives {
                let (energy, energies, gradient, sigma) = calc
                    .dispersion
                    .get_engrad_nonsc_full_atomwise(&ctx, mol, &mut runtime.dispersion_cache)?;
                debug_assert!((energies.sum() - energy).abs() <= 1.0e-8);
                if let Some(total_grad) = total_grad.as_mut() {
                    *total_grad += &gradient;
                }
                if let Some(total_sigma) = total_sigma.as_mut() {
                    *total_sigma += &sigma;
                }
                (energy, energies)
            } else {
                let (energy, energies) = calc.dispersion.get_engrad_nonsc_atomwise(
                    &ctx,
                    mol,
                    &mut runtime.dispersion_cache,
                )?;
                debug_assert!((energies.sum() - energy).abs() <= 1.0e-8);
                (energy, energies)
            };
            total_energies += &dispersion_energies;

            calc.interactions
                .update(mol, &mut runtime.interaction_cache)?;
            let interaction_energy = calc.interactions.get_engrad_nonsc(
                &ctx,
                mol,
                &mut runtime.interaction_cache,
                total_grad.as_mut(),
                total_sigma.as_mut(),
            )?;
            let interaction_energies = calc.interactions.get_engrad_nonsc_energies(
                &ctx,
                mol,
                &mut runtime.interaction_cache,
            )?;
            debug_assert!((interaction_energies.sum() - interaction_energy).abs() <= 1.0e-8);
            total_energies += &interaction_energies;
            let total_energy = total_energies.sum();

            if diagnostic_env_var!("TB_DEBUG_CLASSICAL").is_ok() {
                eprintln!(
                    "DBG_CLASSICAL_GXTB increment={:.12} d4srev_nonsc={:.12} interactions={:.12} total={:.12}",
                    atomic_increment_energy, dispersion_energy, interaction_energy, total_energy
                );
            }

            runtime.classical_prescf = Some(ClassicalPreScfOutput {
                energy: total_energy,
                energies: total_energies,
                gradient: total_grad,
                sigma: total_sigma,
            });
            return Ok(total_energy);
        }

        let gfn2 = calc.gfn2_state().ok_or_else(|| {
            Error::InvalidInput(
                "GFN2 classical preparation requires GFN2 calculator state".to_string(),
            )
        })?;
        let (repulsion_energies, repulsion_grad, repulsion_sigma) = if compute_derivatives {
            gfn2.repulsion.get_engrad_sigma_atomwise(mol)
        } else {
            (
                gfn2.repulsion.get_potential(mol),
                Array2::zeros((mol.natoms, 3)),
                Array2::zeros((3, 3)),
            )
        };
        let (dispersion_energies, dispersion_grad, dispersion_sigma) = if compute_derivatives {
            let (energy, energies, gradient, sigma) = calc
                .dispersion
                .get_engrad_nonsc_full_atomwise(&ctx, mol, &mut runtime.dispersion_cache)?;
            debug_assert!((energies.sum() - energy).abs() <= 1.0e-8);
            (energies, gradient, sigma)
        } else {
            (
                calc.dispersion.get_engrad_nonsc_energies(
                    &ctx,
                    mol,
                    &mut runtime.dispersion_cache,
                )?,
                Array2::zeros((mol.natoms, 3)),
                Array2::zeros((3, 3)),
            )
        };

        let mut total_energies = &repulsion_energies + &dispersion_energies;
        let mut total_grad = compute_derivatives.then(|| repulsion_grad + &dispersion_grad);
        let mut total_sigma = compute_derivatives.then(|| repulsion_sigma + &dispersion_sigma);

        if let Some(halogen) = &gfn2.halogen {
            let mut halogen_energies = vec![0.0; mol.natoms];
            if compute_derivatives {
                let mut halogen_grad = Array2::zeros((mol.natoms, 3));
                let mut halogen_sigma = Array2::zeros((3, 3));
                halogen.get_engrad(
                    mol,
                    &mut ContainerCache::new(),
                    &mut halogen_energies,
                    Some(&mut halogen_grad),
                    Some(&mut halogen_sigma),
                );
                if let Some(total_grad) = total_grad.as_mut() {
                    *total_grad += &halogen_grad;
                }
                if let Some(total_sigma) = total_sigma.as_mut() {
                    *total_sigma += &halogen_sigma;
                }
            } else {
                halogen.get_engrad(
                    mol,
                    &mut ContainerCache::new(),
                    &mut halogen_energies,
                    None,
                    None,
                );
            }
            for (atom, value) in halogen_energies.iter().copied().enumerate() {
                total_energies[atom] += value;
            }
        }

        calc.interactions
            .update(mol, &mut runtime.interaction_cache)?;
        let interaction_energy = calc.interactions.get_engrad_nonsc(
            &ctx,
            mol,
            &mut runtime.interaction_cache,
            total_grad.as_mut(),
            total_sigma.as_mut(),
        )?;
        let interaction_energies = calc.interactions.get_engrad_nonsc_energies(
            &ctx,
            mol,
            &mut runtime.interaction_cache,
        )?;
        debug_assert!((interaction_energies.sum() - interaction_energy).abs() <= 1.0e-8);
        total_energies += &interaction_energies;
        let total_energy = total_energies.sum();

        if diagnostic_env_var!("TB_DEBUG_CLASSICAL").is_ok() {
            eprintln!(
                "DBG_CLASSICAL {:.12} {:.12} {:.12} {:.12} {:.12}",
                repulsion_energies.sum(),
                dispersion_energies.sum(),
                total_energy - repulsion_energies.sum() - dispersion_energies.sum(),
                total_energy,
                0.0
            );
        }

        runtime.classical_prescf = Some(ClassicalPreScfOutput {
            energy: total_energy,
            energies: total_energies,
            gradient: total_grad,
            sigma: total_sigma,
        });
    }

    runtime
        .classical_prescf
        .as_ref()
        .map(|cached| cached.energy)
        .ok_or_else(|| Error::InvalidInput("missing cached pre-SCF classical result".to_string()))
}

pub(super) fn ensure_classical_prescf<'a>(
    mol: &Structure,
    calc: &XtbCalculator,
    compute_derivatives: bool,
    runtime: &'a mut SinglepointExecutionRuntime,
) -> Result<&'a ClassicalPreScfOutput> {
    prepare_classical_prescf(mol, calc, compute_derivatives, runtime)?;
    runtime
        .classical_prescf
        .as_ref()
        .ok_or_else(|| Error::InvalidInput("missing cached pre-SCF classical result".to_string()))
}

pub(super) fn compute_singlepoint_energies_fortran(
    mol: &Structure,
    calc: &XtbCalculator,
    wfn: &Wavefunction,
    kt: Real,
    include_stabilizers: bool,
    runtime: &mut SinglepointExecutionRuntime,
) -> Result<Array1<Real>> {
    let mut energies = runtime
        .classical_prescf
        .as_ref()
        .ok_or_else(|| {
            Error::InvalidInput("missing cached pre-SCF classical atomwise energies".to_string())
        })?
        .energies
        .clone();
    if energies.len() != mol.natoms {
        return Err(Error::InvalidInput(format!(
            "pre-SCF classical energy has {} atom entries, expected {}",
            energies.len(),
            mol.natoms
        )));
    }
    let mut eelec = Array1::zeros(mol.natoms);
    if mol.natoms > 0 {
        eelec.fill(crate::scf::energy::electronic_entropy_correction(wfn, kt) / mol.natoms as Real);
    }

    {
        let geometry = runtime.scf.geometry().ok_or_else(|| {
            Error::InvalidInput("missing prepared SCF geometry for per-atom energies".to_string())
        })?;

        accumulate_electronic_h0_energies(&geometry.h0_matrix, &calc.basis, wfn, &mut eelec)?;

        if calc.h0.is_gfn2() {
            let gfn2 = runtime.scf.gfn2_runtime().ok_or_else(|| {
                Error::InvalidInput(
                    "missing prepared GFN2 SCF runtime for per-atom energies".to_string(),
                )
            })?;
            accumulate_shell_coulomb_energies(
                gfn2.shell_cache.amat(),
                &calc.basis,
                wfn,
                &mut eelec,
            )?;

            let third_order = &gfn2.third_order;
            if let Some(energies) = eelec.as_slice_mut() {
                third_order.energy_slice(wfn, mol, energies);
            } else {
                let mut third_order_energies = eelec.to_vec();
                third_order.energy(wfn, mol, &mut third_order_energies);
                eelec = Array1::from(third_order_energies);
            }

            let multipole = &gfn2.multipole;
            let mut multipole_input = MultipoleInputScratch::default();
            accumulate_gfn2_multipole_energies(
                multipole,
                wfn,
                mol,
                &mut multipole_input,
                &mut eelec,
            )?;
        }

        if let Some(spin) = calc.spin_polarization.as_ref() {
            let spin_energies = spin.get_energy_atomwise(mol, wfn);
            if spin_energies.len() != eelec.len() {
                return Err(Error::InvalidInput(format!(
                    "spin atomwise energy count {} does not match atom count {}",
                    spin_energies.len(),
                    eelec.len()
                )));
            }
            for (iat, value) in spin_energies.into_iter().enumerate() {
                eelec[iat] += value;
            }
        }
    }

    let ctx = Context::default();
    eelec += &calc
        .dispersion
        .get_energy_energies(&ctx, mol, &mut runtime.dispersion_cache, wfn)?;
    eelec += &calc.interactions.get_energy_energies_for_scf(
        &ctx,
        mol,
        &mut runtime.interaction_cache,
        wfn,
        include_stabilizers,
    )?;

    energies += &eelec;
    Ok(energies)
}

pub(super) fn accumulate_electronic_h0_energies(
    h0: &Array2<Real>,
    basis: &BasisSet,
    wfn: &Wavefunction,
    energies: &mut Array1<Real>,
) -> Result<()> {
    let nao = basis.nao;
    if h0.dim() != (nao, nao) {
        return Err(Error::InvalidInput(format!(
            "atomwise H0 matrix has shape {:?}, expected ({nao}, {nao})",
            h0.dim()
        )));
    }
    if basis.ao2at.len() != nao {
        return Err(Error::InvalidInput(format!(
            "AO-to-atom map has length {}, expected {nao}",
            basis.ao2at.len()
        )));
    }
    if let Some(&iat) = basis.ao2at.iter().find(|&&iat| iat >= energies.len()) {
        return Err(Error::InvalidInput(format!(
            "AO-to-atom map contains atom {iat}, but atomwise output has length {}",
            energies.len()
        )));
    }
    for density in &wfn.density {
        if density.dim() != (nao, nao) {
            return Err(Error::InvalidInput(format!(
                "density matrix has shape {:?}, expected ({nao}, {nao})",
                density.dim()
            )));
        }
        for iao in 0..nao {
            let iat = basis.ao2at[iao];
            for jao in 0..nao {
                energies[iat] += h0[[jao, iao]] * density[[jao, iao]];
            }
        }
    }
    Ok(())
}

pub(super) fn accumulate_shell_coulomb_energies(
    amat: &Array2<Real>,
    basis: &BasisSet,
    wfn: &Wavefunction,
    energies: &mut Array1<Real>,
) -> Result<()> {
    let qsh = wfn.qsh.first().ok_or_else(|| {
        Error::InvalidInput("GFN2 atomwise energy needs a shell-charge channel".to_string())
    })?;
    let nsh = basis.nsh;
    if qsh.len() != nsh
        || amat.dim() != (nsh, nsh)
        || basis.sh2at.len() != nsh
        || energies.len() != basis.nsh_at.len()
    {
        return Err(Error::InvalidInput(format!(
            "GFN2 atomwise shell energy has inconsistent dimensions: nsh={nsh}, qsh={}, amat={:?}, sh2at={}, atoms={}",
            qsh.len(),
            amat.dim(),
            basis.sh2at.len(),
            energies.len()
        )));
    }
    for ish in 0..nsh {
        let iat = basis.sh2at[ish];
        if iat >= energies.len() {
            return Err(Error::InvalidInput(format!(
                "GFN2 shell {ish} maps to out-of-range atom {iat}"
            )));
        }
        let mut vsh = 0.0;
        for jsh in 0..nsh {
            vsh += amat[[ish, jsh]] * qsh[jsh];
        }
        energies[iat] += 0.5 * qsh[ish] * vsh;
    }
    Ok(())
}

pub(super) fn accumulate_gfn2_multipole_energies(
    multipole: &crate::coulomb::multipole::Multipole,
    wfn: &Wavefunction,
    mol: &Structure,
    scratch: &mut MultipoleInputScratch,
    energies: &mut Array1<Real>,
) -> Result<()> {
    if energies.len() != mol.natoms {
        return Err(Error::InvalidInput(format!(
            "GFN2 atomwise multipole energy needs {} entries, got {}",
            mol.natoms,
            energies.len()
        )));
    }
    let inputs = scratch.prepare(wfn, mol.natoms, 0)?;

    let values = energies
        .as_slice_mut()
        .expect("atomwise energy storage must be contiguous");
    multipole.accumulate_energy_by_atom(
        inputs.charges.as_ref(),
        inputs.dipoles,
        inputs.quadrupoles_fortran,
        values,
    );
    Ok(())
}
