use super::*;

pub(super) fn prepare_classical_prescf(
    mol: &Structure,
    calc: &impl PreparedXtbSystem,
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
        let dispersion = calc.dispersion.host(mol)?;
        if calc.family() == XtbFamily::Gxtb {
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
                let (energy, energies, gradient, sigma) =
                    match dispersion.scf_d4() {
                        Some(d4) => d4.non_scf_full_atomwise_prepared(mol, &mut runtime.dispersion_cache)?,
                        None => dispersion.non_scf_full_atomwise(mol, &mut runtime.dispersion_cache)?,
                    };
                debug_assert!((energies.sum() - energy).abs() <= 1.0e-8);
                if let Some(total_grad) = total_grad.as_mut() {
                    *total_grad += &gradient;
                }
                if let Some(total_sigma) = total_sigma.as_mut() {
                    *total_sigma += &sigma;
                }
                (energy, energies)
            } else {
                let (energy, energies) =
                    match dispersion.scf_d4() {
                        Some(d4) => d4.non_scf_energy_atomwise_prepared(mol, &mut runtime.dispersion_cache)?,
                        None => dispersion.non_scf_energy_atomwise(mol, &mut runtime.dispersion_cache)?,
                    };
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

        let repulsion = calc.gfn2_repulsion()?;
        let (repulsion_energies, repulsion_derivatives) = if compute_derivatives {
            let (energies, gradient, sigma) = repulsion.get_engrad_sigma_atomwise(mol);
            (energies, Some((gradient, sigma)))
        } else {
            (repulsion.get_potential(mol), None)
        };
        let (dispersion_energies, dispersion_derivatives) = if compute_derivatives {
            let (energy, energies, gradient, sigma) = dispersion
                .non_scf_full_atomwise(mol, &mut runtime.dispersion_cache)?;
            debug_assert!((energies.sum() - energy).abs() <= 1.0e-8);
            (energies, Some((gradient, sigma)))
        } else {
            (
                dispersion
                    .non_scf_energies(mol, &mut runtime.dispersion_cache)?,
                None,
            )
        };

        // Scalar operations allocate no placeholder derivative matrices. Keep the
        // original component addition and atomwise summation order unchanged.
        let mut total_energies = &repulsion_energies + &dispersion_energies;
        let (mut total_grad, mut total_sigma) =
            match (repulsion_derivatives, dispersion_derivatives) {
                (Some((rep_grad, rep_sigma)), Some((disp_grad, disp_sigma))) => {
                    (Some(rep_grad + &disp_grad), Some(rep_sigma + &disp_sigma))
                }
                _ => (None, None),
            };

        if let Some(halogen) = calc.gfn2_halogen() {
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
    calc: &impl PreparedXtbSystem,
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
    calc: &impl PreparedXtbSystem,
    wfn: &ElectronicState,
    kt: Real,
    include_stabilizers: bool,
    runtime: &mut SinglepointExecutionRuntime,
    spin_polarization: Option<&SpinPolarization>,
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
        let view = runtime.scf.runtime_view_mut()?;
        let geometry = view.geometry.ok_or_else(|| {
            Error::InvalidInput("missing prepared SCF geometry for per-atom energies".to_string())
        })?;

        accumulate_electronic_h0_energies(&geometry.h0_matrix, &calc.basis, wfn, &mut eelec)?;

        match view.method {
            PreparedMethodScfRuntimeMut::Gfn2(gfn2) => {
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
                if let Some(spin) = spin_polarization {
                    eelec += &Array1::from(spin.get_energy_atomwise(mol, wfn));
                }
            }
            PreparedMethodScfRuntimeMut::Gxtb(gxtb) => {
                accumulate_gxtb_energies(
                    mol,
                    &calc.basis,
                    wfn,
                    &geometry.integrals.overlap,
                    gxtb,
                    &mut eelec,
                )?;
            }
        }
    }

    let ctx = Context::default();
    eelec += &calc
        .dispersion
        .host(mol)?
        .scf_energies(mol, &mut runtime.dispersion_cache, wfn)?;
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

fn accumulate_gxtb_energies(
    mol: &Structure,
    basis: &BasisSet,
    wfn: &ElectronicState,
    overlap: &Array2<Real>,
    runtime: &mut crate::scf::runtime::GxtbSinglepointScfRuntime,
    energies: &mut Array1<Real>,
) -> Result<()> {
    runtime
        .shell_tb_runtime
        .accumulate_energy_by_atom(basis, wfn, energies)?;
    if wfn.nspin == 2 {
        let magnetization = &wfn.qsh[1];
        let potential = runtime
            .spin_polarization
            .potential_from_shell_magnetizations(magnetization.as_slice().ok_or_else(|| {
                Error::InvalidInput("noncontiguous shell magnetization".into())
            })?)?;
        for (shell, &atom) in basis.sh2at.iter().enumerate() {
            energies[atom] += 0.5 * magnetization[shell] * potential[shell];
        }
    }
    let mut scratch = MultipoleInputScratch::default();
    let moments = scratch.prepare(wfn, mol.natoms, 0)?;
    runtime.aes.accumulate_energy_by_atom(
        mol,
        &moments.charges,
        moments.dipoles,
        moments.quadrupoles_fortran,
        &mut ScfPotentialScratch::new(mol, basis, 1),
        energies,
    )?;
    let prepared = runtime.pre_scf_components.as_ref().ok_or_else(|| {
        Error::InvalidInput("missing g-xTB geometry for atomwise repulsion".into())
    })?;
    runtime.model.repulsion_energy_atomwise(
        crate::xtb::gxtb::repulsion::Input {
            positions: prepared.state.positions(),
            translations: prepared.state.translations(),
            coordination_numbers: prepared.state.coordination_numbers().internal(),
            charges: &moments.charges,
        },
        &mut runtime.model_cache,
        energies
            .as_slice_mut()
            .expect("contiguous atomwise energies"),
    )?;
    if let Some(exchange) = runtime.dense_fock.as_mut() {
        let exchange = exchange
            .as_any_mut()
            .downcast_mut::<crate::xtb::gxtb::exchange::Fock>()
            .ok_or_else(|| {
                Error::UnsupportedProperty(
                    "atomwise energy requires the g-xTB exchange model".into(),
                )
            })?;
        exchange.accumulate_energy_by_atom(
            DenseFockInput {
                structure: mol,
                basis,
                overlap,
                density: &wfn.density,
                nspin: wfn.nspin,
                charge_shell_charges: Some(wfn.qsh[0].view()),
            },
            energies,
        )?;
    }
    Ok(())
}

pub(super) fn accumulate_electronic_h0_energies(
    h0: &Array2<Real>,
    basis: &BasisSet,
    wfn: &ElectronicState,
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
    wfn: &ElectronicState,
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
    wfn: &ElectronicState,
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
