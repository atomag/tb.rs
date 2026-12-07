use super::*;
use crate::scf::dense_fock::{DenseFockContribution, DenseFockInput};
use crate::scf::fock::{
    apply_prepared_density_dependent_potential_from_scratch_integrals,
    prepare_shell_potential_for_fock,
};
use crate::scf::potential::ScfPotentialScratch;
use crate::xtb::gxtb;
use mctc::io::{Element, Lattice, PeriodicBoundary};
use nalgebra::{Matrix3, Point3};
use ndarray::{Array2, ArrayView2};

#[test]
fn test_hamiltonian_derivative_context_preserves_column_lattice_vectors() {
    let structure = Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.1, 0.0, 0.0)],
    )
    .unwrap()
    .with_lattice(
        Lattice::new(Matrix3::new(2.0, 0.5, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0)),
        PeriodicBoundary::Bulk,
    );

    let basis = BasisSet::new_gfn2(&structure).unwrap();
    let ctx = build_hamiltonian_derivative_context_with_cutoff(&structure, &basis, 2.2).unwrap();
    let mut has_pos_a = false;
    let mut has_neg_a = false;
    let mut has_wrong_a = false;
    for &pair in ctx.atom_pairs_for_atom(1) {
        let (_jat, [vx, vy, vz]) = ctx.atom_pair_vector(&structure, 1, pair);
        has_pos_a |= (vx - 2.1).abs() < 1.0e-12 && vy.abs() < 1.0e-12 && vz.abs() < 1.0e-12;
        has_neg_a |= (vx + 1.9).abs() < 1.0e-12 && vy.abs() < 1.0e-12 && vz.abs() < 1.0e-12;
        has_wrong_a |=
            (vx + 1.9).abs() < 1.0e-12 && (vy + 0.5).abs() < 1.0e-12 && vz.abs() < 1.0e-12;
    }
    assert!(has_pos_a);
    assert!(has_neg_a);
    assert!(!has_wrong_a);
}

#[test]
fn test_factorized_uhf_spin_contraction_combines_density_and_overlap_force() {
    let alpha = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let beta = Array2::from_shape_vec((2, 2), vec![0.25, 0.5, 0.75, 1.0]).unwrap();
    let spin = H0UnrestrictedSpinContraction {
        charge_density: HamiltonianMatrixInput::sum(&alpha, &beta),
        magnet_density: HamiltonianMatrixInput::difference(&alpha, &beta),
        vao_charge: &[0.2, -0.3],
        vao_magnet: &[0.5, 0.7],
    };

    let (charge_density, overlap_force) = spin.density_and_overlap_force_at(1, 0);

    let expected_charge = alpha[[1, 0]] + beta[[1, 0]];
    let expected_magnet = alpha[[1, 0]] - beta[[1, 0]];
    let expected_force = -expected_charge * (0.2 - 0.3) - expected_magnet * (0.5 + 0.7);
    assert!((charge_density - expected_charge).abs() < 1.0e-12);
    assert!((overlap_force - expected_force).abs() < 1.0e-12);
}

fn fe3o4_fieldgen_test_structure() -> Structure {
    let a = 15.8;
    let lattice = Lattice::new(Matrix3::new(a, 0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, a));
    let mut structure = Structure::new(
        vec![
            Element::Iron,
            Element::Iron,
            Element::Iron,
            Element::Oxygen,
            Element::Oxygen,
            Element::Oxygen,
            Element::Oxygen,
        ],
        vec![
            Point3::new(0.000 * a, 0.000 * a, 0.000 * a),
            Point3::new(0.500 * a, 0.500 * a, 0.500 * a),
            Point3::new(0.250 * a, 0.250 * a, 0.250 * a),
            Point3::new(0.125 * a, 0.125 * a, 0.375 * a),
            Point3::new(0.375 * a, 0.875 * a, 0.125 * a),
            Point3::new(0.875 * a, 0.375 * a, 0.875 * a),
            Point3::new(0.625 * a, 0.625 * a, 0.625 * a),
        ],
    )
    .unwrap()
    .with_lattice(lattice, PeriodicBoundary::Bulk);
    structure.num_unpaired = 4;
    structure
}

fn fe3o4_shell_selfenergy_for_state(
    h0: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    state: &crate::xtb::gxtb::environment::AtomicEnvironment,
) -> Vec<Real> {
    let cn = state.coordination_numbers().internal();
    let mut shell_selfenergy = vec![0.0; basis.nsh];
    for iat in 0..structure.natoms {
        let type_idx = basis.atom_types[iat];
        let shell_start = basis.ish_at[iat];
        let shell_count = basis.nsh_at[iat];
        for local_shell in 0..shell_count {
            let shell = shell_start + local_shell;
            shell_selfenergy[shell] =
                h0.selfenergy[[local_shell, type_idx]] - h0.kcn[[local_shell, type_idx]] * cn[iat];
        }
    }
    shell_selfenergy
}

fn trace_of_product(lhs: ArrayView2<'_, Real>, rhs: ArrayView2<'_, Real>) -> Real {
    let (n, m) = lhs.dim();
    assert_eq!((n, m), rhs.dim());
    let mut trace = 0.0;
    for i in 0..n {
        for j in 0..m {
            trace += lhs[[i, j]] * rhs[[j, i]];
        }
    }
    trace
}

fn density_from_coeff_and_occ(coeff: ArrayView2<'_, Real>, occ: &[Real]) -> Array2<Real> {
    let (nrows, ncols) = coeff.dim();
    assert_eq!(ncols, occ.len());
    let mut scratch = Array2::<Real>::zeros((nrows, ncols));
    for col in 0..ncols {
        for row in 0..nrows {
            scratch[[row, col]] = coeff[[row, col]] * occ[col];
        }
    }
    scratch.dot(&coeff.t())
}

fn aufbau_spin_occupation(norb: usize, electrons: Real) -> Vec<Real> {
    let mut occ = vec![0.0; norb];
    let mut remaining = electrons;
    for value in &mut occ {
        if remaining <= 0.0 {
            break;
        }
        let fill = remaining.min(1.0);
        *value = fill;
        remaining -= fill;
    }
    occ
}

fn add_vec(lhs: &[Real], rhs: &[Real]) -> Vec<Real> {
    assert_eq!(lhs.len(), rhs.len());
    lhs.iter().zip(rhs.iter()).map(|(a, b)| a + b).collect()
}

#[derive(Debug, Clone)]
struct Fe3o4FixedDensityFockFixture {
    structure: Structure,
    basis: BasisSet,
    integrals: HamiltonianIntegrals,
    density_total: Array2<Real>,
    density_alpha: Array2<Real>,
    density_beta: Array2<Real>,
    coordination_numbers: Vec<Real>,
    translations: Array2<Real>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChargeFockComponent {
    Tb1Onsite,
    Tb1Offsite,
    Tb2,
    Tb3,
    Tb4,
    AesBinaryActive,
    AesPaperAll,
}

impl ChargeFockComponent {
    fn label(self) -> &'static str {
        match self {
            Self::Tb1Onsite => "E(1) onsite",
            Self::Tb1Offsite => "E(1) offsite",
            Self::Tb2 => "E(2)",
            Self::Tb3 => "E(3)",
            Self::Tb4 => "E(4)",
            Self::AesBinaryActive => "AES binary-active lower multipoles",
            Self::AesPaperAll => "AES all paper multipoles",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DenseExchangeComponent {
    Mfx,
    Ofx,
    MfxPlusOfx,
}

impl DenseExchangeComponent {
    fn label(self) -> &'static str {
        match self {
            Self::Mfx => "MFX",
            Self::Ofx => "OFX",
            Self::MfxPlusOfx => "MFX+OFX",
        }
    }
}

fn fe3o4_fixed_density_fock_fixture() -> Fe3o4FixedDensityFockFixture {
    let structure = fe3o4_fieldgen_test_structure();
    let model = gxtb::Model::from_gxtb_tables(&structure).unwrap();
    let translations = crate::xtb::gxtb::gxtb_lattice_translations(&structure, 30.0).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_explicit_translations(&structure, 0.0, translations.view())
        .unwrap();
    let coordination_numbers = prepared.state.coordination_numbers().internal().to_vec();

    let h0 = CoreHamiltonian::new_gxtb(&structure, &prepared.h0_basis).unwrap();
    let shell_selfenergy =
        fe3o4_shell_selfenergy_for_state(&h0, &prepared.h0_basis, &structure, &prepared.state);
    let mut hamiltonian = h0
        .build_h0_dense_reference(&structure, &prepared.h0_basis, Some(&shell_selfenergy))
        .unwrap()
        .hamiltonian;
    let dipole = prepared
        .integrals
        .materialize_dipole_dense(hamiltonian.nrows());
    let field = gxtb_h0_anisotropy_field(&structure).unwrap();
    apply_gxtb_h0_anisotropy_field(&mut hamiltonian, &prepared.h0_basis, field.view(), &dipole)
        .unwrap();

    let mut solver = crate::scf::solver::GeneralizedEigenSolver::with_algorithm(
        hamiltonian.nrows(),
        crate::scf::solver::ScfEigensolver::Sygvd,
    )
    .unwrap();
    let (eigenvalues, coeff) = solver
        .solve(&hamiltonian, &prepared.integrals.overlap)
        .unwrap();
    assert_eq!(eigenvalues.len(), hamiltonian.nrows());

    let target_electrons = crate::scf::guess::reference_electron_count(
        &CoreHamiltonian::new_gxtb(&structure, &prepared.h0_basis).unwrap(),
        &prepared.h0_basis,
        &structure,
    );
    let [nalpha, nbeta] = crate::electronic::ElectronicState::alpha_beta_electrons(
        target_electrons as Real,
        structure.num_unpaired as Real,
    );
    let occ_alpha = aufbau_spin_occupation(hamiltonian.nrows(), nalpha);
    let occ_beta = aufbau_spin_occupation(hamiltonian.nrows(), nbeta);
    let occ_total = add_vec(&occ_alpha, &occ_beta);

    let density_alpha = density_from_coeff_and_occ(coeff.view(), &occ_alpha);
    let density_beta = density_from_coeff_and_occ(coeff.view(), &occ_beta);
    let density_total = density_from_coeff_and_occ(coeff.view(), &occ_total);
    let electron_count = trace_of_product(density_total.view(), prepared.integrals.overlap.view());
    assert!(
            (electron_count - target_electrons as Real).abs() < 1.0e-10,
            "fixed-density fixture electron count changed: got={electron_count:e} expected={target_electrons}"
        );

    Fe3o4FixedDensityFockFixture {
        structure,
        basis: prepared.h0_basis,
        integrals: prepared.integrals,
        density_total,
        density_alpha,
        density_beta,
        coordination_numbers,
        translations,
    }
}

fn make_wavefunction_for_density(
    fixture: &Fe3o4FixedDensityFockFixture,
    density_channels: &[Array2<Real>],
) -> crate::electronic::ElectronicState {
    let h0 = CoreHamiltonian::new_gxtb(&fixture.structure, &fixture.basis).unwrap();
    let target_electrons =
        crate::scf::guess::reference_electron_count(&h0, &fixture.basis, &fixture.structure);
    let mut wfn =
        crate::electronic::ElectronicState::new(&fixture.basis, &fixture.structure).unwrap();
    if density_channels.len() == 2 {
        wfn.nuhf = fixture.structure.num_unpaired as Real;
        wfn.initialize_occupation(target_electrons, 2);
    } else {
        wfn.initialize_occupation(target_electrons, 1);
    }
    crate::scf::guess::initialize_reference_occupations(
        &mut wfn,
        &h0,
        &fixture.basis,
        &fixture.structure,
    );
    for (ispin, density) in density_channels.iter().enumerate() {
        wfn.density[ispin].assign(density);
    }
    wfn.refresh_mulliken_channels_from_integrals(&fixture.integrals);
    wfn
}

fn fock_from_prepared_potential(
    fixture: &Fe3o4FixedDensityFockFixture,
    mut potential: ScfPotentialScratch,
    ispin: usize,
) -> Array2<Real> {
    prepare_shell_potential_for_fock(&mut potential, &fixture.basis, &fixture.structure);
    let mut fock = Array2::<Real>::zeros(fixture.integrals.overlap.dim());
    apply_prepared_density_dependent_potential_from_scratch_integrals(
        &mut fock,
        &fixture.integrals.overlap,
        &potential,
        &fixture.basis,
        ispin,
        1.0,
        &fixture.integrals,
    );
    fock
}

fn charge_component_energy_and_fock(
    component: ChargeFockComponent,
    fixture: &Fe3o4FixedDensityFockFixture,
    density: &Array2<Real>,
) -> (Real, Array2<Real>) {
    let wfn = make_wavefunction_for_density(fixture, &[density.clone()]);
    let qsh = &wfn.qsh[0];
    let qat = &wfn.qat[0];

    let mut potential = ScfPotentialScratch::new(&fixture.structure, &fixture.basis, 1);
    let energy = match component {
        ChargeFockComponent::Tb1Onsite => {
            let runtime = gxtb::charge::Expansion::from_gxtb_tables_with_translations(
                &fixture.structure,
                &fixture.basis,
                &fixture.coordination_numbers,
                fixture.translations.view(),
            )
            .unwrap();
            runtime
                .first_order()
                .accumulate_onsite_potential_into(
                    &fixture.basis,
                    qat.view(),
                    qsh.view(),
                    potential.vat.column_mut(0),
                    potential.vsh.column_mut(0),
                )
                .unwrap();
            runtime
                .first_order()
                .onsite_energy(&fixture.basis, qat.view(), qsh.view())
                .unwrap()
        }
        ChargeFockComponent::Tb1Offsite => {
            let runtime = gxtb::charge::Expansion::from_gxtb_tables_with_translations(
                &fixture.structure,
                &fixture.basis,
                &fixture.coordination_numbers,
                fixture.translations.view(),
            )
            .unwrap();
            let central = runtime
                .second_order()
                .central_same_atom_kernel(&fixture.basis)
                .unwrap();
            let offsite = runtime
                .first_order()
                .offsite_potential_from_periodic_kernel(
                    &fixture.basis,
                    runtime.second_order_cache().amat(),
                    &central,
                )
                .unwrap();
            for ish in 0..fixture.basis.nsh {
                potential.vsh[[ish, 0]] += offsite[ish];
            }
            runtime
                .first_order()
                .offsite_energy_from_potential(qsh.view(), offsite.view())
                .unwrap()
        }
        ChargeFockComponent::Tb2 => {
            let mut runtime = gxtb::charge::Expansion::from_gxtb_tables_with_translations(
                &fixture.structure,
                &fixture.basis,
                &fixture.coordination_numbers,
                fixture.translations.view(),
            )
            .unwrap();
            runtime
                .second_order_cache_mut()
                .accumulate_potential_into(qsh, potential.vsh.column_mut(0))
                .unwrap();
            runtime.second_order_cache_mut().energy(qsh).unwrap()
        }
        ChargeFockComponent::Tb3 => {
            let runtime = gxtb::charge::Expansion::from_gxtb_tables_with_translations(
                &fixture.structure,
                &fixture.basis,
                &fixture.coordination_numbers,
                fixture.translations.view(),
            )
            .unwrap();
            runtime
                .third_order()
                .accumulate_potential_into(
                    &fixture.basis,
                    qat.view(),
                    qsh.view(),
                    potential.vat.column_mut(0),
                    potential.vsh.column_mut(0),
                )
                .unwrap();
            runtime
                .third_order()
                .energy(&fixture.basis, qat.view(), qsh.view())
                .unwrap()
        }
        ChargeFockComponent::Tb4 => {
            let runtime = gxtb::charge::Expansion::from_gxtb_tables_with_translations(
                &fixture.structure,
                &fixture.basis,
                &fixture.coordination_numbers,
                fixture.translations.view(),
            )
            .unwrap();
            runtime
                .fourth_order()
                .accumulate_shell_resolved_potential_into(
                    &fixture.basis,
                    qsh.view(),
                    potential.vsh.column_mut(0),
                )
                .unwrap();
            runtime
                .fourth_order()
                .shell_resolved_energy(&fixture.basis, qsh.view())
                .unwrap()
        }
        ChargeFockComponent::AesBinaryActive | ChargeFockComponent::AesPaperAll => {
            let weights = match component {
                ChargeFockComponent::AesBinaryActive => {
                    gxtb::multipole::electrostatics::TermWeights::production_fock_defaults()
                }
                ChargeFockComponent::AesPaperAll => {
                    gxtb::multipole::electrostatics::TermWeights::all_multipole_terms()
                }
                _ => unreachable!(),
            };
            let aes = gxtb::multipole::electrostatics::Electrostatics::from_gxtb_tables(
                &fixture.structure,
            )
            .unwrap()
            // The fixed-density derivative oracle validates the paper
            // variable convention. The closed-binary cycle-1 Fock source
            // applies side-wise dipole-response scaling separately and is
            // tested in `gxtb_aes`.
            .with_dipole_response_scales(vec![1.0; fixture.structure.natoms])
            .unwrap()
            .with_term_weights(weights)
            .unwrap()
            .with_fock_term_weights(weights)
            .unwrap();
            aes.accumulate_potential_into(
                &fixture.structure,
                qat.as_slice().unwrap(),
                &wfn.dpat[0],
                &wfn.qpat[0],
                &mut potential,
                0,
            )
            .unwrap();
            aes.energy(
                &fixture.structure,
                qat.as_slice().unwrap(),
                &wfn.dpat[0],
                &wfn.qpat[0],
            )
            .unwrap()
        }
    };
    let fock = fock_from_prepared_potential(fixture, potential, 0);
    (energy, fock)
}

fn dense_exchange_energy_and_fock(
    component: DenseExchangeComponent,
    fixture: &Fe3o4FixedDensityFockFixture,
    density: &Array2<Real>,
) -> (Real, Array2<Real>) {
    let mut fock = vec![Array2::<Real>::zeros(density.dim())];
    let density_channels = vec![density.clone()];
    let wfn = make_wavefunction_for_density(fixture, &density_channels);
    let input = DenseFockInput {
        structure: &fixture.structure,
        basis: &fixture.basis,
        overlap: &fixture.integrals.overlap,
        density: &density_channels,
        nspin: 1,
        charge_shell_charges: wfn.qsh.first().map(|charges| charges.view()),
    };

    let energy = match component {
        DenseExchangeComponent::Mfx => {
            let mut mfx = gxtb::exchange::mulliken::Fock::from_gxtb_tables_with_gxtb_defaults(
                &fixture.structure,
                &fixture.basis,
            )
            .unwrap();
            mfx.add_fock(input, &mut fock).unwrap();
            mfx.energy(input).unwrap()
        }
        DenseExchangeComponent::Ofx => {
            let mut ofx = gxtb::exchange::onsite::Fock::from_gxtb_tables_with_gxtb_defaults(
                &fixture.structure,
                &fixture.basis,
            )
            .unwrap();
            ofx.add_fock(input, &mut fock).unwrap();
            ofx.energy(input).unwrap()
        }
        DenseExchangeComponent::MfxPlusOfx => {
            let mfx = gxtb::exchange::mulliken::Fock::from_gxtb_tables_with_gxtb_defaults(
                &fixture.structure,
                &fixture.basis,
            )
            .unwrap();
            let ofx = gxtb::exchange::onsite::Fock::from_gxtb_tables_with_gxtb_defaults(
                &fixture.structure,
                &fixture.basis,
            )
            .unwrap();
            let mut exchange = gxtb::exchange::Fock::new(mfx, ofx).unwrap();
            exchange.add_fock(input, &mut fock).unwrap();
            exchange.energy(input).unwrap()
        }
    };
    (energy, fock.remove(0))
}

fn spin_energy_and_magnet_fock(
    fixture: &Fe3o4FixedDensityFockFixture,
    density_alpha: &Array2<Real>,
    density_beta: &Array2<Real>,
) -> (Real, Array2<Real>) {
    let wfn =
        make_wavefunction_for_density(fixture, &[density_alpha.clone(), density_beta.clone()]);
    let spin =
        gxtb::spin::Polarization::from_gxtb_tables(&fixture.structure, &fixture.basis).unwrap();
    let mut potential = ScfPotentialScratch::new(&fixture.structure, &fixture.basis, 2);
    spin.add_potential_into(&wfn, &mut potential).unwrap();
    let energy = spin.energy(&wfn).unwrap();
    let magnet_fock = fock_from_prepared_potential(fixture, potential, 1);
    (energy, magnet_fock)
}

#[test]
fn fe3o4_fixed_density_fock_components_are_symmetric() {
    let fixture = fe3o4_fixed_density_fock_fixture();
    let mut focks = Vec::new();
    for component in [
        ChargeFockComponent::Tb1Onsite,
        ChargeFockComponent::Tb1Offsite,
        ChargeFockComponent::Tb2,
        ChargeFockComponent::Tb3,
        ChargeFockComponent::Tb4,
        ChargeFockComponent::AesBinaryActive,
        ChargeFockComponent::AesPaperAll,
    ] {
        let (_, fock) =
            charge_component_energy_and_fock(component, &fixture, &fixture.density_total);
        focks.push((component.label(), fock));
    }
    for component in [
        DenseExchangeComponent::Mfx,
        DenseExchangeComponent::Ofx,
        DenseExchangeComponent::MfxPlusOfx,
    ] {
        let (_, fock) =
            dense_exchange_energy_and_fock(component, &fixture, &fixture.density_total);
        focks.push((component.label(), fock));
    }
    let (_, magnet_fock) =
        spin_energy_and_magnet_fock(&fixture, &fixture.density_alpha, &fixture.density_beta);
    focks.push(("spin magnet", magnet_fock));

    for (label, fock) in &focks {
        let fock_sym = max_matrix_antisymmetry(fock.view());
        assert!(
            fock_sym < 2.0e-11,
            "{label} Fock is not symmetric: {fock_sym:e}"
        );
    }
}

fn max_matrix_antisymmetry(matrix: ndarray::ArrayView2<'_, Real>) -> Real {
    let (n, m) = matrix.dim();
    let mut max_abs: Real = 0.0;
    for i in 0..n {
        for j in 0..m {
            if j < n && i < m {
                max_abs = max_abs.max((matrix[[i, j]] - matrix[[j, i]]).abs());
            }
        }
    }
    max_abs
}
