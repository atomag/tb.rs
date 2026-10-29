//! Convergence diagnostics for the independent periodic response energy oracle.
use super::*;

#[test]
fn periodic_response_coordinate_owners_and_image_field_adjoints_match_energy() {
    for target in [0, 4] {
        coordinate_owner_case(target);
    }
}
fn coordinate_owner_case(target: usize) {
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
    let mut cpu = Gxtb::default().prepare(structure.clone()).unwrap();
    let energy = cpu.energy(&options).unwrap();
    assert!(energy.convergence.converged);
    let state = cpu.state().unwrap().unwrap();
    let density = &state.density[0];
    let model = Model::from_gxtb_tables(&structure).unwrap();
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
    let h0_gradient = values[rows.post_gradient + 3 * target + 2]
        + chain[1 + 3 * target + 2]
        + (0..structure.natoms)
            .map(|a| values[rows.post_cn + a] * cn.cartesian_derivatives()[[2, target, a]])
            .sum::<f64>();
    let mut h1_direct = Builder::new(sources.len, rows.len).unwrap();
    let mut unused_jac = Builder::new(rows.len, rows.final_len()).unwrap();
    add_gxtb_resident_h0_response(
        &h0,
        &structure,
        basis,
        normal,
        &context,
        &vec![0.0; basis.nsh],
        &vec![0.0; basis.nsh],
        prepared.state.h0_qvszp_effective_charges(),
        prepared.state.qvszp_effective_charges(),
        sources,
        rows,
        &mut h1_direct,
    )
    .unwrap();
    add_gxtb_resident_anisotropy_response(
        &structure,
        normal,
        sources,
        rows,
        &mut h1_direct,
        &mut unused_jac,
    )
    .unwrap();
    let mut h1_values = h1_direct.finish().unwrap().evaluate(&source);
    h1_values[0] = 1.0;
    let h1_gradient = h1_values[rows.post_gradient + 3 * target + 2]
        + jac.evaluate(&h1_values)[1 + 3 * target + 2];
    // This audit covers all atom/component endpoints at the same unperturbed
    // density and geometry, independently of the later displaced atom. Do it
    // once; both target-specific energy/gradient FD cases below remain intact.
    if target == 0 {
        let mut field_difference = ndarray::Array2::zeros((structure.natoms, 3));
        for atom in 0..structure.natoms {
            for axis in 0..3 {
                let mut unit = ndarray::Array2::zeros((structure.natoms, 3));
                unit[[atom, axis]] = 1.0;
                let (_,matrix)=crate::scf::geometry::build_integral_bundle_and_local_centered_vector_matrix_for_structure(normal,&structure,unit.view()).unwrap();
                let exact = matrix.iter().zip(density).map(|(m, p)| m * p).sum::<f64>();
                let actual = h1_values[rows.anisotropy_adjoint + 3 * atom + axis];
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
        repulsion_charge_potential, repulsion_energy, update_repulsion_cache, GxtbRepulsionCache,
        GxtbRepulsionChargeLaw,
    };
    let rep = model.repulsion();
    let law = GxtbRepulsionChargeLaw::linear(&rep.element.rep_zeff, &rep.element.rep_q);
    let rep_eval = |p: &PreparedSystem, q: &[f64]| {
        let mut cache = GxtbRepulsionCache::new(structure.natoms);
        update_repulsion_cache(
            p.state.positions(),
            model.element_ids(),
            model.atomic_numbers(),
            p.state.coordination_numbers().internal(),
            &rep.element.rep_alpha,
            &rep.element.rep_cn,
            p.state.translations(),
            &rep.parameters,
            &mut cache,
        );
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
    let rep_gradient = rep_values[rows.post_gradient + 3 * target + 2]
        + (0..structure.natoms)
            .map(|a| rep_values[rows.post_cn + a] * cn.cartesian_derivatives()[[2, target, a]])
            .sum::<f64>();
    let fixed_energy = |s: &Structure, p: &PreparedSystem| {
        let one = p
            .one_electron
            .h_eht
            .iter()
            .zip(p.one_electron.h_h1_anisotropy.iter())
            .zip(density)
            .map(|((eht, h1), p)| (eht + h1) * p)
            .sum::<f64>();
        let mut tb = model
            .shell_tb_runtime_from_pre_scf_state(s, normal, &p.state)
            .unwrap();
        let tb_energy = tb.energy(normal, state).unwrap().total;
        let aes = model
            .aes_from_pre_scf_state_with_gxtb_defaults(s, &p.state)
            .unwrap();
        let aes_terms = aes
            .variational_energy_terms(
                s,
                state.qat[0].as_slice().unwrap(),
                &state.dpat[0],
                &state.qpat[0],
            )
            .unwrap();
        // The sparse geometry audit here covers SD/DD/SQ only. The physical
        // DQ/QQ kernel and complete graph have independent derivative tests.
        let aes_energy = aes_terms.charge_dipole + aes_terms.dipole_dipole + aes_terms.charge_quadrupole;
        let h1 = p
            .one_electron
            .h_h1_anisotropy
            .iter()
            .zip(density)
            .map(|(h, p)| h * p)
            .sum::<f64>();
        let d4 = crate::disp::D4Dispersion::from_gxtb(s)
            .d4srev_source_state_from_charge(
                s,
                &mut crate::container::ContainerCache::new(),
                &state.qat[0],
            )
            .unwrap();
        [
            one,
            tb_energy,
            aes_energy,
            h1,
            one - h1,
            d4.two_body_energy,
            d4.atm_energy,
            rep_eval(p, state.qat[0].as_slice().unwrap()).0,
        ]
    };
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
    let aes_gradient = aes_values[rows.pre_gradient + 3 * target + 2]
        + (0..structure.natoms)
            .map(|a| aes_values[rows.pre_cn + a] * cn.cartesian_derivatives()[[2, target, a]])
            .sum::<f64>();
    let higher = aes.periodic_rank_gradient_sigma_and_scale_adjoints(&structure,
        state.qat[0].as_slice().unwrap(), &state.dpat[0], &state.qpat[0]).unwrap();
    let scale_cn = crate::xtb::gxtb::multipole::electrostatics::gxtb_aes_dipole_response_scale_cn_derivatives(
        &structure, cn.coordination_numbers()).unwrap();
    let higher_gradient = higher.gradient[3][[target,2]] + higher.gradient[4][[target,2]]
        + (0..structure.natoms).map(|a| higher.scale_adjoint[3][a]*scale_cn[a]*cn.cartesian_derivatives()[[2,target,a]]).sum::<f64>();
    let d4 = crate::disp::D4Dispersion::from_gxtb(&structure)
        .d4srev_fixed_charge_derivative_components(&structure, &state.qat[0])
        .unwrap();
    let pair = d4.two_body_pair_gradient[[target, 2]] + d4.two_body_cn_gradient[[target, 2]];
    let atm = d4.atm_gradient[[target, 2]];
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
    let population_chain = |terms: &[&crate::xtb::gxtb::model::GxtbFixedDensityAoComponent]| {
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
        v[rows.post_gradient + 3 * target + 2]
            + jac.evaluate(&v)[1 + 3 * target + 2]
            + (0..structure.natoms)
                .map(|a| v[rows.post_cn + a] * cn.cartesian_derivatives()[[2, target, a]])
                .sum::<f64>()
            - h0_gradient
    };
    let tb_chain = population_chain(&[
        &components.e1,
        &components.e2,
        &components.e3,
        &components.e4,
    ]);
    let aes_chain = population_chain(&[&components.eaes]);
    let atom_chain = |potential: &[f64]| {
        let mut term = components.e1.clone();
        term.dipole_potential.fill(0.0);
        term.quadrupole_potential_internal.fill(0.0);
        for s in 0..normal.nsh {
            term.prepared_shell_potential[s] = potential[normal.sh2at[s]];
        }
        population_chain(&[&term])
    };
    let d4_chain = atom_chain(d4.two_body_charge_potential.as_slice().unwrap());
    let rep_chain = atom_chain(&rep_eval(&prepared, state.qat[0].as_slice().unwrap()).1);
    let exchange = crate::xtb::singlepoint::gxtb_exchange_fixed_density_response_split(
        &structure,
        &model,
        &prepared,
        &state.density,
    )
    .unwrap();
    // The split above documents historical get_kgrad destinations. Its bulk
    // explicit worker is the released zero stub; use the physical runtime
    // kernel derivative when checking the current energy functional.
    let mut physical_exchange = model.mfx_ofx_dense_fock_from_pre_scf_state_with_gxtb_defaults(
        &structure, normal, &prepared.state).unwrap();
    let physical_exchange = physical_exchange.kfock_runtime_derivative_for_density_with_shell_charges(
        &structure,normal,&prepared.scf_integrals.overlap,&state.density,state.density.len(),Some(state.qsh[0].view())).unwrap();
    let mut exchange_input = source.clone();
    for s in 0..normal.nsh {
        exchange_input[sources.scalar_potential + s] = exchange.shell_potential_handoff[s];
    }
    for i in 0..normal.nao() {
        for j in 0..normal.nao() {
            exchange_input[sources.w(i, j)] = exchange.overlap_handoff_adjoint[[i, j]];
        }
    }
    let mut v = direct.evaluate(&exchange_input);
    v[0] = 1.0;
    let exchange_gradient = v[rows.post_gradient + 3 * target + 2]
        + jac.evaluate(&v)[1 + 3 * target + 2]
        + (0..structure.natoms)
            .map(|a| v[rows.post_cn + a] * cn.cartesian_derivatives()[[2, target, a]])
            .sum::<f64>()
        - h0_gradient
        + physical_exchange.explicit_mulliken_bocorr_gradient[[target,2]];
    for h in [1e-4, 2e-4] {
        let mut energies = Vec::new();
        let mut moved_components = Vec::with_capacity(2);
        for delta in [-h, h] {
            let mut moved = structure.clone();
            moved.positions[target].z += delta;
            let p = model
                .prepare_pre_scf_components_with_gxtb_defaults(&moved, 0.0)
                .unwrap();
            energies.push(fixed_energy(&moved, &p));
            moved_components.push((moved, p));
        }
        for (i, (label, g)) in [
            ("H0_H1", h0_gradient),
            ("TB", tb.total[[target, 2]]),
            ("AES", aes_gradient),
            ("H1", h1_gradient),
            ("EHT", h0_gradient - h1_gradient),
            ("D4pair", pair),
            ("ATM", atm),
            ("Repulsion", rep_gradient),
        ]
        .into_iter()
        .enumerate()
        {
            let numerical = (energies[1][i] - energies[0][i]) / (2.0 * h);
            eprintln!("PBC_COORDINATE_OWNER atom={target} name={label} h={h:e} analytic={g:e} numerical={numerical:e} difference={:e}",g-numerical);
            assert!(
                (g - numerical).abs() < 2e-8,
                "{label} coordinate derivative disagrees with its energy"
            );
        }
        let mut fixed_density_energies = Vec::new();
        // Both audits use exactly these same +/-h geometries and integral
        // bundles. Reuse preparation, retaining every independent contraction.
        for (moved, p) in &moved_components {
            let c = model
                .fixed_density_electronic_component_set_from_pre_scf_state(
                    &moved,
                    &p.acp_basis,
                    &p.scf_integrals,
                    &p.state,
                    &p.one_electron,
                    density.view(),
                )
                .unwrap();
            let wfn = model
                .fixed_density_wavefunction_from_density(
                    &moved,
                    &p.acp_basis,
                    &p.scf_integrals,
                    density.view(),
                )
                .unwrap();
            let d4 = crate::disp::D4Dispersion::from_gxtb(&moved)
                .d4srev_source_state_from_charge(
                    &moved,
                    &mut crate::container::ContainerCache::new(),
                    &wfn.qat[0],
                )
                .unwrap();
            let rep = rep_eval(&p, wfn.qat[0].as_slice().unwrap()).0;
            fixed_density_energies.push([
                c.e1.energy + c.e2.energy + c.e3.energy + c.e4.energy,
                c.eaes.energy,
                c.ekfock.energy,
                d4.two_body_energy,
                rep,
            ]);
        }
        for (i, (label, g)) in [
            ("TB_population", tb.total[[target, 2]] + tb_chain),
            ("AES_population", aes_gradient + higher_gradient + aes_chain),
            ("KFOCK", exchange_gradient),
            ("D4_population", pair + d4_chain),
            ("Repulsion_population", rep_gradient + rep_chain),
        ]
        .into_iter()
        .enumerate()
        {
            let numerical =
                (fixed_density_energies[1][i] - fixed_density_energies[0][i]) / (2.0 * h);
            eprintln!("PBC_POPULATION_OWNER atom={target} name={label} analytic={g:e} numerical={numerical:e} difference={:e}",g-numerical);
            assert!(
                (g - numerical).abs() < 2e-8,
                "{label} full fixed-density coordinate derivative disagrees with its energy"
            );
        }
    }
}

#[test]
#[ignore = "explicit periodic energy/Fock duality audit"]
fn periodic_response_component_density_duality_audit() {
    let structure = distorted_tio2();
    let mut options = ScfOptions::default();
    options.energy_threshold = 1e-12;
    options.density_threshold = 1e-10;
    let mut cpu = Gxtb::default().prepare(structure.clone()).unwrap();
    let analytic = cpu.gradient(&options).unwrap();
    assert!(analytic.energy.convergence.converged);
    let state = cpu.state().unwrap().unwrap().clone();
    let density = &state.density[0];
    let h = 2e-4;
    let mut densities = Vec::new();
    for delta in [-h, h] {
        let mut moved = structure.clone();
        moved.positions[0].z += delta;
        let mut cpu = Gxtb::default().prepare(moved).unwrap();
        let energy = cpu.energy(&options).unwrap();
        assert!(energy.convergence.converged);
        densities.push(cpu.state().unwrap().unwrap().density[0].clone());
    }
    let direction = (&densities[1] - &densities[0]) / (2.0 * h);
    let model = crate::xtb::gxtb::Model::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let evaluate = |p: ndarray::ArrayView2<'_, f64>| {
        model
            .fixed_density_electronic_component_set_from_pre_scf_state(
                &structure,
                &prepared.acp_basis,
                &prepared.scf_integrals,
                &prepared.state,
                &prepared.one_electron,
                p,
            )
            .unwrap()
    };
    let components = evaluate(density.view());
    let step = 2e-4;
    let minus = evaluate((density - &direction * step).view());
    let plus = evaluate((density + &direction * step).view());
    let mut sum_error = 0.0;
    for (name, c, m, p) in [
        ("EHT", &components.eeht, &minus.eeht, &plus.eeht),
        (
            "H1",
            &components.eh1_static,
            &minus.eh1_static,
            &plus.eh1_static,
        ),
        ("ACP", &components.eacp, &minus.eacp, &plus.eacp),
        ("TB1", &components.e1, &minus.e1, &plus.e1),
        ("TB2", &components.e2, &minus.e2, &plus.e2),
        ("TB3", &components.e3, &minus.e3, &plus.e3),
        ("TB4", &components.e4, &minus.e4, &plus.e4),
        ("AES", &components.eaes, &minus.eaes, &plus.eaes),
        ("KFOCK", &components.ekfock, &minus.ekfock, &plus.ekfock),
    ] {
        let numerical = (p.energy - m.energy) / (2.0 * step);
        let fock = c.fock[0]
            .iter()
            .zip(direction.iter())
            .map(|(f, p)| f * p)
            .sum::<f64>();
        let error = numerical - fock;
        sum_error += error;
        eprintln!("PBC_COMPONENT_DENSITY name={name} numerical={numerical:e} fock={fock:e} difference={error:e}");
    }
    eprintln!("PBC_COMPONENT_DENSITY_TOTAL difference={sum_error:e}");
}

#[test]
#[ignore = "explicit CPU finite-difference convergence audit"]
fn periodic_response_fd_convergence_audit() {
    let structure = distorted_tio2();
    for (energy_threshold, density_threshold) in [(1e-10, 1e-8), (1e-12, 1e-10), (1e-13, 1e-11)] {
        let mut options = ScfOptions::default();
        options.energy_threshold = energy_threshold;
        options.density_threshold = density_threshold;
        let mut original = Gxtb::default().prepare(structure.clone()).unwrap();
        let analytic = original.gradient(&options).unwrap();
        assert!(analytic.energy.convergence.converged);
        for h in [1e-4, 2e-4, 5e-4, 1e-3] {
            let mut energies = [0.0; 2];
            let mut iterations = [0; 2];
            for (side, delta) in [-h, h].into_iter().enumerate() {
                let mut moved = structure.clone();
                moved.positions[0].z += delta;
                let mut cpu = Gxtb::default()
                    .with_response_level(ResponseLevel::Energy)
                    .prepare(moved)
                    .unwrap();
                let energy = cpu.energy(&options).unwrap();
                assert!(energy.convergence.converged);
                energies[side] = energy.total;
                iterations[side] = energy.convergence.iterations;
            }
            let numerical = (energies[1] - energies[0]) / (2.0 * h);
            eprintln!("PBC_FD_CONVERGENCE energy_tol={energy_threshold:e} density_tol={density_threshold:e} h={h:e} analytic={:e} numerical={numerical:e} energies={energies:?} iterations={iterations:?}",analytic.gradient[[0,2]]);
        }
    }
}
