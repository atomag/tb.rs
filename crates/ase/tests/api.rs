use ase::{
    AtomicPolarizabilityMethod, Atoms, Calculator, ExcitationMethod, ExcitationRequest, FixAtoms,
    Method, MolecularDynamics, PolarizabilityMethod, PolarizabilityRequest, TbCalculator,
    TbOptimizer, TransitionResponseMethod, TransitionResponseRequest,
};
use mctc::io::PeriodicBoundary;
use nalgebra::Matrix3;

fn h2_atoms() -> ase::Result<Atoms> {
    Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])
}

#[test]
fn atoms_exposes_ase_like_state_and_structure() -> ase::Result<()> {
    let mut atoms = h2_atoms()?.with_charge(1.0).with_unpaired(1);
    assert_eq!(atoms.len(), 2);
    assert_eq!(atoms.charge(), 1.0);
    assert_eq!(atoms.unpaired(), 1);
    assert_eq!(atoms.symbols(), vec!["H", "H"]);

    atoms.set_cell(Matrix3::identity(), PeriodicBoundary::Bulk);
    assert_eq!(atoms.pbc(), PeriodicBoundary::Bulk);
    assert!(atoms.cell().is_some());
    Ok(())
}

#[test]
fn tb_calculator_computes_energy_and_forces() -> ase::Result<()> {
    let atoms = h2_atoms()?;
    let mut calc = TbCalculator::new(Method::Gfn2, &atoms)?;

    let energy = atoms.get_potential_energy(&mut calc)?;
    assert!(energy.is_finite());

    let forces = atoms.get_forces(&mut calc)?;
    assert_eq!(forces.shape(), &[2, 3]);
    assert!(forces.iter().all(|value| value.is_finite()));
    Ok(())
}

#[test]
fn tb_calculator_reuses_force_singlepoint_for_energy_request() -> ase::Result<()> {
    let atoms = h2_atoms()?;
    let mut calc = TbCalculator::new(Method::Gfn2, &atoms)?;

    let forces = atoms.get_forces(&mut calc)?;
    let evaluations_after_forces = calc.evaluations();
    let energy = atoms.get_potential_energy(&mut calc)?;

    assert!(forces.iter().all(|value| value.is_finite()));
    assert!(energy.is_finite());
    assert_eq!(evaluations_after_forces, 1);
    assert_eq!(calc.evaluations(), 1);
    Ok(())
}

#[test]
fn tb_calculator_computes_molecular_dipole() -> ase::Result<()> {
    let atoms = h2_atoms()?;
    let mut calc = TbCalculator::new(Method::Gfn2, &atoms)?;

    let dipole = calc.get_dipole_moment(&atoms)?;

    assert!(dipole.iter().all(|value| value.is_finite()));
    Ok(())
}

#[test]
fn tb_calculator_exposes_response_property_contract() -> ase::Result<()> {
    let atoms = h2_atoms()?;
    let mut calc = TbCalculator::new(Method::Gfn2, &atoms)?;

    let capabilities = calc.property_capabilities();
    assert!(capabilities.atomic_d4_reference_polarizability);
    assert!(capabilities.finite_field_molecular_polarizability);
    assert!(capabilities.excitations);
    assert!(capabilities.transition_response);

    let atomic =
        atoms.get_atomic_polarizabilities(&mut calc, AtomicPolarizabilityMethod::D4Reference)?;
    assert_eq!(atomic.values_au.len(), atoms.len());
    assert!(atomic.values_au.iter().all(|value| *value > 0.0));

    let polarizability = atoms.get_molecular_polarizability(
        &mut calc,
        PolarizabilityRequest {
            method: PolarizabilityMethod::FiniteFieldDipole { field_au: 1.0e-4 },
        },
    )?;
    assert!(polarizability.isotropic_au > 0.0);
    assert!(polarizability
        .tensor_au
        .iter()
        .flatten()
        .all(|value| value.is_finite()));

    let excitations = atoms.get_excitations(
        &mut calc,
        ExcitationRequest {
            method: ExcitationMethod::StdaXtb,
            nstates: 3,
            include_transition_vectors: false,
        },
    )?;
    assert_eq!(excitations.method, ExcitationMethod::StdaXtb);
    assert!(excitations.states.len() <= 3);
    assert!(excitations
        .states
        .iter()
        .all(|state| state.energy_ev.is_finite()));

    let response = atoms.get_transition_response(
        &mut calc,
        TransitionResponseRequest {
            method: TransitionResponseMethod::StdaXtbSos,
            nstates: 3,
            frequencies_ev: vec![0.0],
        },
    )?;
    assert_eq!(response.method, TransitionResponseMethod::StdaXtbSos);
    assert_eq!(response.tensors_au.len(), 1);
    assert!(response.tensors_au[0].isotropic_au.is_finite());

    let unsupported = atoms
        .get_excitations(
            &mut calc,
            ExcitationRequest {
                method: ExcitationMethod::TdDftb,
                nstates: 3,
                include_transition_vectors: false,
            },
        )
        .unwrap_err();
    assert!(unsupported
        .to_string()
        .contains("dedicated excited-state backend"));

    Ok(())
}

#[test]
fn optimizer_and_md_interfaces_are_runnable() -> ase::Result<()> {
    let mut atoms = h2_atoms()?;
    let mut calc = TbCalculator::new(Method::Gfn2, &atoms)?;

    let opt = TbOptimizer::lbfgs().with_max_steps(1).with_fmax(1.0e-3);
    let opt_result = opt.run(&mut atoms, &mut calc)?;
    assert!(opt_result.steps <= 1);
    assert!(opt_result.final_energy.is_finite());

    let md = MolecularDynamics::velocity_verlet()
        .with_timestep_fs(0.5)
        .with_steps(1);
    let md_result = md.run(&mut atoms, &mut calc)?;
    assert_eq!(md_result.steps, 1);
    assert!(md_result.final_energy.is_finite());
    Ok(())
}

#[test]
fn optimizer_keeps_fixed_atoms_stationary() -> ase::Result<()> {
    let mut atoms = h2_atoms()?;
    let fixed = atoms.positions()[0];
    atoms.set_constraint(FixAtoms::indices([0]))?;
    let mut calc = TbCalculator::new(Method::Gfn2, &atoms)?;

    let result = TbOptimizer::lbfgs_line_search()
        .with_max_steps(2)
        .with_fmax(1.0e-3)
        .run(&mut atoms, &mut calc)?;

    assert!(result.evaluations >= result.steps + 1);
    assert!((atoms.positions()[0] - fixed).norm() < 1.0e-12);
    Ok(())
}
