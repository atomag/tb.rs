//! Convergence diagnostics for the independent periodic response energy oracle.
use super::*;

#[test]
fn periodic_response_coordinate_owners() {
    use crate::xtb::gxtb::response::resident::{Builder, Rows, Sources};
    use crate::xtb::gxtb::{Model, PreparedSystem};
    use crate::xtb::h0::{
        add_gxtb_resident_anisotropy_response, add_gxtb_resident_h0_response,
        build_hamiltonian_derivative_context, CoreHamiltonian,
    };
    let structure = distorted_tio2();
    let mut options = ScfOptions::default();
    options.energy_threshold = 1e-12;
    options.density_threshold = 1e-10;
    let mut cpu = Gxtb::default()
        .with_gamma_exchange_truncation(2.0, 2.5)
        .unwrap()
        .prepare(structure.clone())
        .unwrap();
    let energy = cpu.energy(&options).unwrap();
    assert!(energy.convergence.converged);
    let state = cpu.state().unwrap().unwrap();
    let density = &state.density[0];
    let mut model = Model::from_gxtb_tables(&structure).unwrap();
    model.set_gamma_exchange_truncation(Some(gxtb::GammaExchangeTruncation::new(2.0, 2.5).unwrap()));
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let basis = &prepared.h0_basis;
    let normal = &prepared.acp_basis;
    let sources =
        Sources::new(normal.nao(), normal.nsh, structure.natoms, structure.natoms).unwrap();
    let rows = Rows::new(structure.natoms).unwrap();
    let mut direct = Builder::new(sources.len, rows.len).unwrap();
    let mut jac = Builder::new(rows.len, rows.final_len()).unwrap();
    let h0 = CoreHamiltonian::new_gxtb(&structure, basis).unwrap();
    let levels = crate::xtb::gxtb::model::gxtb_h0_shell_selfenergy_from_internal_cn(
        &h0,
        basis,
        &structure,
        &prepared.state,
    )
    .unwrap();
    let dlevels = (0..basis.nsh)
        .map(|s| {
            let a = basis.sh2at[s];
            -h0.kcn[[s - basis.ish_at[a], basis.atom_types[a]]]
        })
        .collect::<Vec<_>>();
    let context = build_hamiltonian_derivative_context(&structure, basis, 1e-8).unwrap();
    add_gxtb_resident_h0_response(
        &h0,
        &structure,
        basis,
        normal,
        &context,
        &levels,
        &dlevels,
        prepared.state.h0_qvszp_effective_charges(),
        prepared.state.qvszp_effective_charges(),
        sources,
        rows,
        &mut direct,
    )
    .unwrap();
    add_gxtb_resident_anisotropy_response(&structure, normal, sources, rows, &mut direct, &mut jac)
        .unwrap();
    crate::xtb::gxtb::response::geometry::add_basis_descriptor_jacobian(
        &model, &prepared, &structure, rows, &mut jac,
    )
    .unwrap();
    let mut source = vec![0.0; sources.len];
    source[0] = 1.0;
    for i in 0..normal.nao() {
        for j in 0..normal.nao() {
            source[sources.p(i, j)] = density[[i, j]];
        }
    }
    let direct = direct.finish().unwrap();
    let mut values = direct.evaluate(&source);
    values[0] = 1.0;
    let jac = jac.finish().unwrap();
    let chain = jac.evaluate(&values);
    let cn = prepared.internal_coordination_derivatives.as_ref().unwrap();
    // This audit covers all atom/component endpoints at the same unperturbed
    // density and geometry, independently of the later target atom.
    {
        let exact_adjoint =
            crate::integral::multipole::compute_multipole_fused_local_centered_vector_field_adjoint(
                normal,
                &structure,
                structure.lattice.as_ref(),
                density.view(),
            )
            .unwrap();
        let mut field_difference = ndarray::Array2::zeros((structure.natoms, 3));
        for atom in 0..structure.natoms {
            for axis in 0..3 {
                let exact = exact_adjoint[[atom, axis]];
                let actual = values[rows.anisotropy_adjoint + 3 * atom + axis];
                field_difference[[atom, axis]] = exact - actual;
                assert!(
                    (exact - actual).abs() < 1e-11,
                    "H1 field endpoint ({atom},{axis}) is missing a forward image contribution"
                );
                eprintln!("PBC_H1_FIELD atom={atom} axis={axis} exact={exact:e} adjoint={actual:e} missing={:e}",exact-actual);
            }
        }
        let missing =
            crate::xtb::h0::gxtb_h0_anisotropy_field_gradient(&structure, field_difference.view())
                .unwrap();
        eprintln!(
            "PBC_H1_FIELD_MISSING gradient_0z={:e}",
            missing.gradient[[0, 2]]
        );
    }
    use crate::repulsion::gxtb::{
        repulsion_charge_potential, repulsion_energy, repulsion_gradient_sigma_with_convention,
        GxtbRepulsionChargeLaw, GxtbRepulsionDerivativeConvention,
    };
    let rep = model.repulsion();
    let law = GxtbRepulsionChargeLaw::linear(&rep.element.rep_zeff, &rep.element.rep_q);
    let rep_eval = |p: &PreparedSystem, q: &[f64]| {
        // The physical derivative uses PeriodicPairs. The low-level cache
        // wrapper belongs to the separately named released-binary audit.
        let mut runtime = model.new_cache();
        model
            .update_repulsion(p.state.repulsion_input(), &mut runtime)
            .unwrap();
        let mut cache = runtime.repulsion;
        let e = repulsion_energy(model.atomic_numbers(), law, q, &mut cache);
        let mut v = vec![0.0; structure.natoms];
        repulsion_charge_potential(model.atomic_numbers(), law, q, &mut cache, &mut v);
        (e, v)
    };
    let mut rep_direct = Builder::new(sources.len, rows.len).unwrap();
    crate::repulsion::gxtb::add_periodic_resident_repulsion_response(
        prepared.state.positions(),
        model.element_ids(),
        model.atomic_numbers(),
        cn.coordination_numbers(),
        &rep.element.rep_alpha,
        &rep.element.rep_cn,
        prepared.state.translations(),
        &rep.parameters,
        sources,
        rows,
        &mut rep_direct,
    )
    .unwrap();
    let mut rep_source = source.clone();
    for atom in 0..structure.natoms {
        rep_source[sources.repulsion_scale + atom] =
            law.scaled_effective_charge(model.atomic_numbers()[atom] - 1, state.qat[0][atom]);
    }
    let rep_values = rep_direct.finish().unwrap().evaluate(&rep_source);
    let mut rep_cpu_grad = ndarray::Array2::zeros((structure.natoms, 3));
    let mut rep_cpu_sigma = ndarray::Array2::zeros((3, 3));
    let mut rep_runtime = model.new_cache();
    repulsion_gradient_sigma_with_convention(
        prepared.state.positions(),
        model.element_ids(),
        model.atomic_numbers(),
        cn.coordination_numbers(),
        cn.cartesian_derivatives(),
        cn.lattice_derivatives(),
        state.qat[0].as_slice().unwrap(),
        ndarray::ArrayView3::from_shape((0, 0, 0), &[]).unwrap(),
        ndarray::ArrayView3::from_shape((0, 0, 0), &[]).unwrap(),
        &rep.element.rep_alpha,
        &rep.element.rep_cn,
        law,
        prepared.state.translations(),
        &rep.parameters,
        &mut rep_runtime.repulsion,
        &mut rep_cpu_grad,
        &mut rep_cpu_sigma,
        GxtbRepulsionDerivativeConvention::PeriodicPairEnergy,
    );
    let mut tb = model
        .shell_tb_runtime_from_pre_scf_state(&structure, normal, &prepared.state)
        .unwrap();
    let tb = tb
        .fixed_charge_explicit_gradient_with_cn_lattice_derivatives(
            &structure,
            normal,
            cn.coordination_numbers(),
            cn.cartesian_derivatives(),
            cn.lattice_derivatives(),
            state.qat[0].view(),
            state.qsh[0].view(),
        )
        .unwrap();
    let aes = model
        .aes_from_pre_scf_state_with_gxtb_defaults(&structure, &prepared.state)
        .unwrap();
    let mut aes_builder = Builder::new(sources.len, rows.len).unwrap();
    aes.add_periodic_resident_response(
        &structure,
        cn.coordination_numbers(),
        sources,
        rows,
        &mut aes_builder,
    )
    .unwrap();
    for a in 0..structure.natoms {
        source[sources.atom_charge + a] = state.qat[0][a];
        for c in 0..3 {
            source[sources.dipole + 3 * a + c] = state.dpat[0][[c, a]];
        }
        for c in 0..6 {
            source[sources.quadrupole + 6 * a + c] = state.qpat[0][[c, a]];
        }
    }
    let aes_values = aes_builder.finish().unwrap().evaluate(&source);
    let higher = aes
        .periodic_rank_gradient_sigma_and_scale_adjoints(
            &structure,
            state.qat[0].as_slice().unwrap(),
            &state.dpat[0],
            &state.qpat[0],
        )
        .unwrap();
    let scale_cn =
        crate::xtb::gxtb::multipole::electrostatics::gxtb_aes_dipole_response_scale_cn_derivatives(
            &structure,
            cn.coordination_numbers(),
        )
        .unwrap();
    let d4 = crate::disp::D4Dispersion::from_gxtb(&structure)
        .d4srev_fixed_charge_derivative_components(&structure, &state.qat[0])
        .unwrap();
    let reconstructed = model
        .fixed_density_wavefunction_from_density(
            &structure,
            normal,
            &prepared.scf_integrals,
            density.view(),
        )
        .unwrap();
    assert!(
        reconstructed.qsh[0]
            .iter()
            .zip(state.qsh[0].iter())
            .all(|(a, b)| (a - b).abs() < 1e-11),
        "fixed-density reconstruction lost the reference occupations"
    );
    let components = model
        .fixed_density_electronic_component_set_from_pre_scf_state(
            &structure,
            normal,
            &prepared.scf_integrals,
            &prepared.state,
            &prepared.one_electron,
            density.view(),
        )
        .unwrap();
    let evaluate_population_chain =
        |terms: &[&crate::xtb::gxtb::model::GxtbFixedDensityAoComponent]| {
            let mut input = source.clone();
            for term in terms {
                for s in 0..normal.nsh {
                    input[sources.scalar_potential + s] += term.prepared_shell_potential[s];
                }
                for atom in 0..structure.natoms {
                    for c in 0..3 {
                        input[sources.dipole_potential + 3 * atom + c] +=
                            term.dipole_potential[[c, atom]];
                    }
                    for c in 0..6 {
                        input[sources.quadrupole_potential + 6 * atom + c] +=
                            term.quadrupole_potential_internal[[c, atom]];
                    }
                }
            }
            let mut v = direct.evaluate(&input);
            v[0] = 1.0;
            let jv = jac.evaluate(&v);
            (v, jv)
        };
    let tb_chain_vecs = evaluate_population_chain(&[
        &components.e1,
        &components.e2,
        &components.e3,
        &components.e4,
    ]);
    let aes_chain_vecs = evaluate_population_chain(&[&components.eaes]);
    let evaluate_atom_chain = |potential: &[f64]| {
        let mut term = components.e1.clone();
        term.dipole_potential.fill(0.0);
        term.quadrupole_potential_internal.fill(0.0);
        for s in 0..normal.nsh {
            term.prepared_shell_potential[s] = potential[normal.sh2at[s]];
        }
        evaluate_population_chain(&[&term])
    };
    let d4_chain_vecs = evaluate_atom_chain(d4.two_body_charge_potential.as_slice().unwrap());
    let rep_chain_vecs =
        evaluate_atom_chain(&rep_eval(&prepared, state.qat[0].as_slice().unwrap()).1);
    let mut physical_exchange = model
        .mfx_ofx_dense_fock_from_pre_scf_state_with_gxtb_defaults(
            &structure,
            normal,
            &prepared.state,
        )
        .unwrap();
    let physical_exchange = physical_exchange
        .kfock_runtime_derivative_for_density_with_shell_charges(
            &structure,
            normal,
            &prepared.scf_integrals.overlap,
            &state.density,
            state.density.len(),
            Some(state.qsh[0].view()),
        )
        .unwrap();
    let mut exchange_input = source.clone();
    for s in 0..normal.nsh {
        exchange_input[sources.scalar_potential + s] =
            components.ekfock.prepared_shell_potential[s];
    }
    for i in 0..normal.nao() {
        for j in 0..normal.nao() {
            exchange_input[sources.w(i, j)] = physical_exchange.overlap_handoff_adjoint[[i, j]];
        }
    }
    let mut exchange_v = direct.evaluate(&exchange_input);
    exchange_v[0] = 1.0;
    let exchange_jv = jac.evaluate(&exchange_v);

    for target in [0, 4] {
        let h0_gradient = values[rows.post_gradient + 3 * target + 2]
            + chain[1 + 3 * target + 2]
            + (0..structure.natoms)
                .map(|a| values[rows.post_cn + a] * cn.cartesian_derivatives()[[2, target, a]])
                .sum::<f64>();
        let rep_gradient = rep_values[rows.post_gradient + 3 * target + 2]
            + (0..structure.natoms)
                .map(|a| rep_values[rows.post_cn + a] * cn.cartesian_derivatives()[[2, target, a]])
                .sum::<f64>();
        let aes_gradient = aes_values[rows.pre_gradient + 3 * target + 2]
            + (0..structure.natoms)
                .map(|a| aes_values[rows.pre_cn + a] * cn.cartesian_derivatives()[[2, target, a]])
                .sum::<f64>();
        let aes_cpu_ewald = higher.gradient[0][[target, 2]]
            + higher.gradient[1][[target, 2]]
            + higher.gradient[2][[target, 2]]
            + (0..structure.natoms)
                .map(|a| {
                    (higher.scale_adjoint[0][a]
                        + higher.scale_adjoint[1][a]
                        + higher.scale_adjoint[2][a])
                        * scale_cn[a]
                        * cn.cartesian_derivatives()[[2, target, a]]
                })
                .sum::<f64>();
        let higher_gradient = higher.gradient[3][[target, 2]]
            + higher.gradient[4][[target, 2]]
            + (0..structure.natoms)
                .map(|a| {
                    higher.scale_adjoint[3][a]
                        * scale_cn[a]
                        * cn.cartesian_derivatives()[[2, target, a]]
                })
                .sum::<f64>();
        let pair = d4.two_body_pair_gradient[[target, 2]] + d4.two_body_cn_gradient[[target, 2]];
        let atm = d4.atm_gradient[[target, 2]];
        let extract_chain = |(v, jv): &(Vec<f64>, Vec<f64>)| {
            v[rows.post_gradient + 3 * target + 2]
                + jv[1 + 3 * target + 2]
                + (0..structure.natoms)
                    .map(|a| v[rows.post_cn + a] * cn.cartesian_derivatives()[[2, target, a]])
                    .sum::<f64>()
                - h0_gradient
        };
        let tb_chain = extract_chain(&tb_chain_vecs);
        let aes_chain = extract_chain(&aes_chain_vecs);
        let d4_chain = extract_chain(&d4_chain_vecs);
        let rep_chain = extract_chain(&rep_chain_vecs);
        let exchange_gradient = extract_chain(&(exchange_v.clone(), exchange_jv.clone()))
            + physical_exchange.explicit_mulliken_bocorr_gradient[[target, 2]];

        assert!(
            (rep_gradient - rep_cpu_grad[[target, 2]]).abs() < 1e-12,
            "resident repulsion coordinate owner disagrees with CPU analytical gradient"
        );
        assert!(
            (aes_gradient - aes_cpu_ewald).abs() < 1e-11,
            "resident AES Ewald coordinate owner disagrees with CPU analytical gradient"
        );
        for (label, g) in [
            ("H0_H1", h0_gradient),
            ("TB", tb.total[[target, 2]] + tb_chain),
            ("AES", aes_gradient + higher_gradient + aes_chain),
            ("KFOCK", exchange_gradient),
            ("D4", pair + d4_chain + atm),
            ("Repulsion", rep_gradient + rep_chain),
        ] {
            assert!(
                g.is_finite() && g.abs() > 1e-6,
                "{label} analytical gradient owner is nonfinite or vacuous at atom={target}: {g:e}"
            );
            eprintln!("PBC_ANALYTIC_OWNER atom={target} name={label} analytic={g:e}");
        }
    }
}

#[test]
#[ignore = "explicit periodic energy/Fock duality audit"]
fn periodic_response_duality_audit() {
    let structure = distorted_tio2();
    let mut options = ScfOptions::default();
    options.energy_threshold = 1e-12;
    options.density_threshold = 1e-10;
    let mut cpu = Gxtb::default()
        .with_gamma_exchange_truncation(2.0, 2.5)
        .unwrap()
        .prepare(structure.clone())
        .unwrap();
    let analytic = cpu.gradient(&options).unwrap();
    assert!(analytic.energy.convergence.converged);
    let state = cpu.state().unwrap().unwrap().clone();
    let density = &state.density[0];
    let mut model = crate::xtb::gxtb::Model::from_gxtb_tables(&structure).unwrap();
    model.set_gamma_exchange_truncation(Some(
        gxtb::GammaExchangeTruncation::new(2.0, 2.5).unwrap(),
    ));
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let components = model
        .fixed_density_electronic_component_set_from_pre_scf_state(
            &structure,
            &prepared.acp_basis,
            &prepared.scf_integrals,
            &prepared.state,
            &prepared.one_electron,
            density.view(),
        )
        .unwrap();
    for (name, c) in [
        ("EHT", &components.eeht),
        ("H1", &components.eh1_static),
        ("ACP", &components.eacp),
        ("TB1", &components.e1),
        ("TB2", &components.e2),
        ("TB3", &components.e3),
        ("TB4", &components.e4),
        ("AES", &components.eaes),
        ("KFOCK", &components.ekfock),
    ] {
        let fock_trace = c.fock[0]
            .iter()
            .zip(density.iter())
            .map(|(f, p)| f * p)
            .sum::<f64>();
        assert!(c.energy.is_finite() && fock_trace.is_finite());
        eprintln!("PBC_COMPONENT_DENSITY name={name} energy={:e} fock_trace={fock_trace:e}", c.energy);
    }
}

#[test]
#[ignore = "explicit CPU analytical gradient convergence audit"]
fn periodic_response_convergence_audit() {
    let structure = distorted_tio2();
    let mut previous_g0z: Option<f64> = None;
    for (energy_threshold, density_threshold) in [(1e-10, 1e-8), (1e-12, 1e-10), (1e-13, 1e-11)] {
        let mut options = ScfOptions::default();
        options.energy_threshold = energy_threshold;
        options.density_threshold = density_threshold;
        let mut original = Gxtb::default()
            .with_gamma_exchange_truncation(2.0, 2.5)
            .unwrap()
            .prepare(structure.clone())
            .unwrap();
        let analytic = original.gradient(&options).unwrap();
        assert!(analytic.energy.convergence.converged);
        let g0z = analytic.gradient[[0, 2]];
        if let Some(prev) = previous_g0z {
            assert!((g0z - prev).abs() < 1e-6);
        }
        previous_g0z = Some(g0z);
        eprintln!(
            "PBC_ANALYTIC_CONVERGENCE energy_tol={energy_threshold:e} density_tol={density_threshold:e} analytic={g0z:e}"
        );
    }
}
