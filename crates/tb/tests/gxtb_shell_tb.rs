use mctc::env::Real;
use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Point3};
use ndarray::{array, Array1, Array2};
use tb::basis::r#type::Cgto;
use tb::basis::BasisSet;
use tb::coulomb::shell::shell_coulomb_cache;
use tb::scf::build_integral_bundle_for_structure;
use tb::wavefunction::Wavefunction;
use tb::xtb::gxtb::gxtb_internal_coordination_numbers_with_derivatives;
use tb::xtb::gxtb_shell_tb::{
    gxtb_atom_shell_overlap_potential_to_fock, gxtb_tb1_discontinuity_derivative,
    gxtb_tb1_discontinuity_switch, gxtb_tb1_onsite_chemical_potential,
    gxtb_tb1_reference_shell_charge, gxtb_tb2_base_shell_hardness, gxtb_tb2_shell_hardness,
    GxtbFirstOrderShellTb, GxtbFourthOrderAtomTb, GxtbSecondOrderShellTb, GxtbShellTbRuntime,
    GxtbThirdOrderShellTb, GXTB_TB1_CHARGE_OFFSET, GXTB_TB1_CN_SQRT_EPS, GXTB_TB1_CN_SQRT_SHIFT,
    GXTB_TB1_DAMPING_STRENGTH, GXTB_TB1_ERF_SCALE, GXTB_TB2_AVERAGE_MODE, GXTB_TB2_CN_SQRT_EPS,
    GXTB_TB2_CN_SQRT_SHIFT, GXTB_TB2_GEXP, GXTB_TB2_SCREENING_KX, GXTB_TB3_CONSTRUCTOR_RANGE,
    GXTB_TB3_KERNEL_STRENGTH, GXTB_TB3_SCREENING_EXPONENT, GXTB_TB4_GLOBAL_SECOND_DERIVATIVE,
};
use tb::xtb::gxtb_xtb_param_data;

fn assert_close(actual: Real, expected: Real, tolerance: Real, label: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{label}: actual={actual}, expected={expected}, tolerance={tolerance}"
    );
}

fn harmonic_mean(lhs: Real, rhs: Real) -> Real {
    2.0 / (1.0 / lhs + 1.0 / rhs)
}

fn hydrogen_dimer_structure(distance: Real) -> Structure {
    Structure::new(
        vec![Element::Hydrogen, Element::Hydrogen],
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(distance, 0.0, 0.0)],
    )
    .unwrap()
}

fn hydrogen_dimer_qvszp_shell_shape_basis(structure: &Structure) -> BasisSet {
    BasisSet::from_atom_cgtos(
        structure,
        vec![
            vec![Cgto {
                angular: 0,
                nprim: 1,
                exponents: vec![0.9],
                coefficients: vec![1.0],
                gamma: 0.0,
            }],
            vec![Cgto {
                angular: 0,
                nprim: 1,
                exponents: vec![1.1],
                coefficients: vec![1.0],
                gamma: 0.0,
            }],
        ],
    )
    .unwrap()
}

fn water_structure() -> Structure {
    Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 1.4, 1.1),
            Point3::new(0.0, -1.4, 1.1),
        ],
    )
    .unwrap()
}

fn water_qvszp_shell_shape_basis(structure: &Structure) -> BasisSet {
    BasisSet::from_atom_cgtos(
        structure,
        vec![
            vec![
                Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.4],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
                Cgto {
                    angular: 1,
                    nprim: 1,
                    exponents: vec![0.8],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
            ],
            vec![Cgto {
                angular: 0,
                nprim: 1,
                exponents: vec![0.9],
                coefficients: vec![1.0],
                gamma: 0.0,
            }],
            vec![Cgto {
                angular: 0,
                nprim: 1,
                exponents: vec![1.1],
                coefficients: vec![1.0],
                gamma: 0.0,
            }],
        ],
    )
    .unwrap()
}

fn assert_matrix_close(
    actual: &Array2<Real>,
    expected: &Array2<Real>,
    tolerance: Real,
    label: &str,
) {
    assert_eq!(
        actual.dim(),
        expected.dim(),
        "{label}: matrix shape mismatch"
    );
    let max_diff = actual
        .iter()
        .zip(expected.iter())
        .map(|(lhs, rhs)| (*lhs - *rhs).abs())
        .fold(0.0_f64, Real::max);
    assert!(
        max_diff <= tolerance,
        "{label}: max_diff={max_diff}, tolerance={tolerance}"
    );
}

fn oxide_fragment_structure() -> Structure {
    Structure::new(
        vec![Element::Iron, Element::Oxygen, Element::Oxygen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.73, 0.0, 0.0),
            Point3::new(-0.96, 1.42, 0.0),
        ],
    )
    .unwrap()
}

fn oxide_fragment_qvszp_shell_shape_basis(structure: &Structure) -> BasisSet {
    BasisSet::from_atom_cgtos(
        structure,
        vec![
            vec![
                Cgto {
                    angular: 2,
                    nprim: 1,
                    exponents: vec![0.72],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
                Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.35],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
                Cgto {
                    angular: 1,
                    nprim: 1,
                    exponents: vec![0.96],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
            ],
            vec![
                Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.55],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
                Cgto {
                    angular: 1,
                    nprim: 1,
                    exponents: vec![0.88],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
            ],
            vec![
                Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.48],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
                Cgto {
                    angular: 1,
                    nprim: 1,
                    exponents: vec![0.82],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
            ],
        ],
    )
    .unwrap()
}

fn fe3o4_pbc_structure() -> Structure {
    let lattice = Lattice::new(Matrix3::new(5.10, 0.0, 0.0, 0.0, 5.10, 0.0, 0.0, 0.0, 5.10));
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
            Point3::new(0.00, 0.00, 0.00),
            Point3::new(2.55, 2.55, 0.00),
            Point3::new(2.55, 0.00, 2.55),
            Point3::new(1.22, 1.22, 1.22),
            Point3::new(3.88, 3.88, 1.22),
            Point3::new(3.88, 1.22, 3.88),
            Point3::new(1.22, 3.88, 3.88),
        ],
    )
    .unwrap();
    structure.lattice = Some(lattice);
    structure.periodic = PeriodicBoundary::Bulk;
    structure.num_unpaired = 4;
    structure
}

fn fe3o4_qvszp_shell_shape_basis(structure: &Structure) -> BasisSet {
    let mut atom_cgtos = Vec::new();
    for element in &structure.elements {
        match element {
            Element::Iron => atom_cgtos.push(vec![
                Cgto {
                    angular: 2,
                    nprim: 1,
                    exponents: vec![0.70],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
                Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.25],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
                Cgto {
                    angular: 1,
                    nprim: 1,
                    exponents: vec![0.92],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
            ]),
            Element::Oxygen => atom_cgtos.push(vec![
                Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.52],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
                Cgto {
                    angular: 1,
                    nprim: 1,
                    exponents: vec![0.86],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                },
            ]),
            _ => panic!("unexpected element in Fe3O4 fixture"),
        }
    }
    BasisSet::from_atom_cgtos(structure, atom_cgtos).unwrap()
}

fn nearest_lattice_translations() -> Array2<Real> {
    array![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ]
}

fn manual_scalar_overlap_fock(
    basis: &BasisSet,
    overlap: &Array2<Real>,
    ao_potential: &Array1<Real>,
) -> Array2<Real> {
    let mut fock = Array2::zeros((basis.nao, basis.nao));
    for mu in 0..basis.nao {
        for nu in 0..basis.nao {
            fock[[mu, nu]] = -0.5 * overlap[[mu, nu]] * (ao_potential[mu] + ao_potential[nu]);
        }
    }
    fock
}

fn assert_symmetric(matrix: &Array2<Real>, tolerance: Real, label: &str) {
    assert_eq!(
        matrix.nrows(),
        matrix.ncols(),
        "{label}: matrix must be square"
    );
    for row in 0..matrix.nrows() {
        for col in 0..matrix.ncols() {
            assert_close(matrix[[row, col]], matrix[[col, row]], tolerance, label);
        }
    }
}

fn shell_charges_from_density_reference_minus_population(
    structure: &Structure,
    basis: &BasisSet,
    density: &Array2<Real>,
    overlap: &Array2<Real>,
) -> Array1<Real> {
    assert_eq!(density.dim(), (basis.nao, basis.nao));
    assert_eq!(overlap.dim(), (basis.nao, basis.nao));

    let mut charges = Array1::zeros(basis.nsh);
    for ish in 0..basis.nsh {
        let iat = basis.sh2at[ish];
        let z0 = structure.elements[iat].atomic_number() as usize - 1;
        let local_shell = ish - basis.ish_at[iat];
        let mut charge = gxtb_xtb_param_data::H0_REFERENCE_OCC[z0][local_shell];
        let start = basis.iao_sh[ish];
        let end = start + basis.nao_sh[ish];
        for mu in start..end {
            for nu in 0..basis.nao {
                charge -= density[[mu, nu]] * overlap[[mu, nu]];
            }
        }
        charges[ish] = charge;
    }
    charges
}

fn atom_charges_from_shell_charges(basis: &BasisSet, shell_charges: &Array1<Real>) -> Array1<Real> {
    let mut charges = Array1::zeros(basis.nsh_at.len());
    for ish in 0..basis.nsh {
        charges[basis.sh2at[ish]] += shell_charges[ish];
    }
    charges
}

fn tb1_energy_from_density(
    tb1: &GxtbFirstOrderShellTb,
    structure: &Structure,
    basis: &BasisSet,
    density: &Array2<Real>,
    overlap: &Array2<Real>,
    kernel: &Array2<Real>,
) -> Real {
    let shell_charges =
        shell_charges_from_density_reference_minus_population(structure, basis, density, overlap);
    let atomic_charges = atom_charges_from_shell_charges(basis, &shell_charges);
    tb1.energy_from_kernel(basis, atomic_charges.view(), shell_charges.view(), kernel)
        .expect("TB1 density energy from recovered first-order kernel")
}

#[test]
fn gxtb_tb2_shell_hardness_uses_decompiled_tables_and_si_eq_102() {
    assert_close(GXTB_TB2_GEXP, 1.0, 0.0, "g-xTB TB2 gexp");
    assert_eq!(GXTB_TB2_AVERAGE_MODE, "harmonic");
    assert_close(
        GXTB_TB2_SCREENING_KX,
        0.294621155,
        0.0,
        "g-xTB TB2 Eq. 101 screening literal",
    );
    assert_close(
        GXTB_TB2_CN_SQRT_EPS,
        1.0e-12,
        0.0,
        "g-xTB TB2 CN sqrt epsilon",
    );
    assert_close(
        GXTB_TB2_CN_SQRT_SHIFT,
        1.0e-6,
        0.0,
        "g-xTB TB2 CN sqrt shift",
    );

    let oxygen_s = gxtb_tb2_base_shell_hardness(8, 0).unwrap();
    let expected_oxygen_s =
        gxtb_xtb_param_data::HUBBARD_PARAMETER[7] * gxtb_xtb_param_data::TB2_SHELL_HUBBARD[7][0];
    assert_close(
        oxygen_s,
        expected_oxygen_s,
        1.0e-15,
        "oxygen s base TB2 shell hardness",
    );

    let scaled = gxtb_tb2_shell_hardness(8, 1, 1.75).unwrap();
    let cn_factor = (1.75 + GXTB_TB2_CN_SQRT_EPS).sqrt() - GXTB_TB2_CN_SQRT_SHIFT;
    let expected_scaled = gxtb_xtb_param_data::HUBBARD_PARAMETER[7]
        * gxtb_xtb_param_data::TB2_SHELL_HUBBARD[7][1]
        * (1.0 + gxtb_xtb_param_data::TB2_HUBBARD_CN[7] * cn_factor);
    assert_close(
        scaled,
        expected_scaled,
        1.0e-15,
        "oxygen p CN-scaled TB2 shell hardness",
    );

    assert_eq!(gxtb_tb2_base_shell_hardness(8, 2), None);
    assert_eq!(gxtb_tb2_shell_hardness(0, 0, 0.0), None);
}

#[test]
fn gxtb_tb1_discontinuity_gate_matches_binary_half_weighted_constructor() {
    let q = 0.375;
    let minus = (q - GXTB_TB1_CHARGE_OFFSET) * GXTB_TB1_ERF_SCALE;
    let plus = (q + GXTB_TB1_CHARGE_OFFSET) * GXTB_TB1_ERF_SCALE;
    let expected_switch =
        1.0 + 0.5 * GXTB_TB1_DAMPING_STRENGTH * (libm::erf(minus) + libm::erf(plus));
    let expected_derivative = 0.5
        * GXTB_TB1_DAMPING_STRENGTH
        * GXTB_TB1_ERF_SCALE
        * 1.1283791670955126
        * ((-minus * minus).exp() + (-plus * plus).exp());

    assert_close(
        gxtb_tb1_discontinuity_switch(q),
        expected_switch,
        1.0e-15,
        "binary half-weighted TB1 discontinuity switch",
    );
    assert_close(
        gxtb_tb1_discontinuity_derivative(q),
        expected_derivative,
        1.0e-15,
        "binary half-weighted TB1 discontinuity derivative",
    );
}

#[test]
fn gxtb_tb1_onsite_model_uses_paper_eqs_83_89_and_binary_sqrt_cn_scaling() {
    assert_close(GXTB_TB1_ERF_SCALE, 1.0, 0.0, "g-xTB TB1 erf scale literal");
    assert_close(
        GXTB_TB1_DAMPING_STRENGTH,
        0.025,
        0.0,
        "g-xTB TB1 damping literal",
    );
    assert_close(
        GXTB_TB1_CHARGE_OFFSET,
        0.666666666,
        0.0,
        "g-xTB TB1 charge-offset literal",
    );

    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let coordination_numbers = [1.75, 0.55, 0.85];
    let atomic_charges = array![0.2, -0.12, -0.08];
    let shell_charges = array![0.08, 0.12, -0.12, -0.08];

    let tb1 = GxtbFirstOrderShellTb::from_gxtb_tables(&structure, &basis, &coordination_numbers)
        .expect("build g-xTB TB1 shell model");

    let oxygen_p_mu = gxtb_tb1_onsite_chemical_potential(8, 1, coordination_numbers[0]).unwrap();
    let cn_factor =
        (coordination_numbers[0] + GXTB_TB1_CN_SQRT_EPS).sqrt() - GXTB_TB1_CN_SQRT_SHIFT;
    let expected_oxygen_p_mu = gxtb_xtb_param_data::TB1_SHELL_IPEA[7][1]
        * (1.0 + gxtb_xtb_param_data::TB1_IPEA_CN[7] * cn_factor);
    assert_close(
        oxygen_p_mu,
        expected_oxygen_p_mu,
        1.0e-15,
        "oxygen p first-order onsite chemical potential",
    );

    let oxygen_p_reference = gxtb_tb1_reference_shell_charge(8, 1).unwrap();
    let expected_oxygen_p_reference =
        gxtb_xtb_param_data::H0_REFERENCE_OCC[7][1] - gxtb_xtb_param_data::TB1_ZEFFSH[7][1];
    assert_close(
        oxygen_p_reference,
        expected_oxygen_p_reference,
        1.0e-15,
        "oxygen p first-order reference shell charge",
    );
    assert_close(
        tb1.onsite_chemical_potential()[1],
        oxygen_p_mu,
        1.0e-15,
        "oxygen p model chemical potential",
    );
    assert_close(
        tb1.reference_shell_charge()[1],
        oxygen_p_reference,
        1.0e-15,
        "oxygen p model reference shell charge",
    );

    let expected_energy = (0..basis.nsh)
        .map(|ish| {
            let iat = basis.sh2at[ish];
            tb1.onsite_chemical_potential()[ish]
                * gxtb_tb1_discontinuity_switch(atomic_charges[iat])
                * shell_charges[ish]
        })
        .sum::<Real>();
    let actual_energy = tb1
        .onsite_energy(&basis, atomic_charges.view(), shell_charges.view())
        .expect("evaluate TB1 onsite energy");
    assert_close(actual_energy, expected_energy, 1.0e-14, "TB1 onsite energy");

    let mut vat = Array1::zeros(structure.natoms);
    let mut vsh = Array1::zeros(basis.nsh);
    tb1.accumulate_onsite_potential_into(
        &basis,
        atomic_charges.view(),
        shell_charges.view(),
        vat.view_mut(),
        vsh.view_mut(),
    )
    .expect("accumulate TB1 onsite potential");

    let expected_oxygen_atom_derivative = [0, 1]
        .iter()
        .map(|&ish| {
            tb1.onsite_chemical_potential()[ish]
                * shell_charges[ish]
                * gxtb_tb1_discontinuity_derivative(atomic_charges[0])
        })
        .sum::<Real>();
    assert_close(
        vat[0],
        expected_oxygen_atom_derivative,
        1.0e-14,
        "oxygen TB1 onsite atom-potential contribution",
    );
    assert_close(
        vsh[1],
        oxygen_p_mu * gxtb_tb1_discontinuity_switch(atomic_charges[0]),
        1.0e-14,
        "oxygen p TB1 onsite shell-potential contribution",
    );

    let kernel = array![
        [0.0, 0.1, 0.2, 0.3],
        [0.1, 0.0, 0.4, 0.5],
        [0.2, 0.4, 0.0, 0.6],
        [0.3, 0.5, 0.6, 0.0],
    ];
    let offsite_potential = tb1
        .offsite_potential_from_kernel(&basis, &kernel)
        .expect("evaluate TB1 offsite fixed-source potential");
    let expected_o_p_offsite = kernel[[2, 1]] * tb1.reference_shell_charge()[2]
        + kernel[[3, 1]] * tb1.reference_shell_charge()[3];
    assert_close(
        offsite_potential[1],
        expected_o_p_offsite,
        1.0e-14,
        "oxygen p TB1 offsite fixed-source potential",
    );
    assert_close(
        tb1.offsite_energy_from_potential(shell_charges.view(), offsite_potential.view())
            .unwrap(),
        shell_charges.dot(&offsite_potential),
        1.0e-14,
        "TB1 offsite energy",
    );
}

#[test]
fn gxtb_tb1_fock_is_density_derivative_of_recovered_first_order_energy() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let coordination_numbers = [1.42, 0.61, 0.74];
    let tb1 = GxtbFirstOrderShellTb::from_gxtb_tables(&structure, &basis, &coordination_numbers)
        .expect("build recovered g-xTB first-order shell TB object");

    let overlap = array![
        [1.00, 0.04, 0.03, 0.02, 0.12, 0.10],
        [0.04, 1.00, 0.01, 0.00, 0.05, 0.07],
        [0.03, 0.01, 1.00, 0.02, 0.04, 0.03],
        [0.02, 0.00, 0.02, 1.00, 0.06, 0.05],
        [0.12, 0.05, 0.04, 0.06, 1.00, 0.04],
        [0.10, 0.07, 0.03, 0.05, 0.04, 1.00],
    ];
    let density = array![
        [1.18, 0.02, 0.01, 0.00, 0.02, 0.01],
        [0.02, 1.20, 0.03, -0.02, 0.04, -0.01],
        [0.01, 0.03, 1.23, 0.01, 0.02, 0.03],
        [0.00, -0.02, 0.01, 1.24, -0.01, 0.02],
        [0.02, 0.04, 0.02, -0.01, 0.73, 0.03],
        [0.01, -0.01, 0.03, 0.02, 0.03, 0.70],
    ];
    let direction = array![
        [0.07, -0.02, 0.03, 0.01, -0.01, 0.02],
        [-0.02, -0.05, 0.04, -0.03, 0.01, -0.02],
        [0.03, 0.04, 0.02, 0.05, -0.03, 0.01],
        [0.01, -0.03, 0.05, -0.04, 0.02, 0.00],
        [-0.01, 0.01, -0.03, 0.02, 0.03, 0.04],
        [0.02, -0.02, 0.01, 0.00, 0.04, -0.06],
    ];
    let kernel = array![
        [0.0, 0.10, 0.21, 0.19],
        [0.10, 0.0, 0.37, 0.31],
        [0.21, 0.37, 0.0, 0.24],
        [0.19, 0.31, 0.24, 0.0],
    ];

    let shell_charges = shell_charges_from_density_reference_minus_population(
        &structure, &basis, &density, &overlap,
    );
    let atomic_charges = atom_charges_from_shell_charges(&basis, &shell_charges);
    let contribution = tb1
        .fock_contribution_from_kernel(
            &basis,
            &structure,
            overlap.view(),
            atomic_charges.view(),
            shell_charges.view(),
            &kernel,
        )
        .expect("build first-order AO Fock contribution");

    assert_symmetric(&contribution.fock, 1.0e-14, "recovered TB1 Fock matrix");

    let epsilon = 1.0e-6;
    let density_plus = &density + &(direction.mapv(|value| epsilon * value));
    let density_minus = &density - &(direction.mapv(|value| epsilon * value));
    let finite_difference =
        (tb1_energy_from_density(&tb1, &structure, &basis, &density_plus, &overlap, &kernel)
            - tb1_energy_from_density(&tb1, &structure, &basis, &density_minus, &overlap, &kernel))
            / (2.0 * epsilon);

    let analytic = contribution
        .fock
        .iter()
        .zip(direction.iter())
        .map(|(lhs, rhs)| lhs * rhs)
        .sum::<Real>();

    assert_close(
        analytic,
        finite_difference,
        1.0e-8,
        "recovered TB1 AO Fock must be the density derivative of SI Eqs. 83 and 86",
    );
}

#[test]
fn gxtb_tb2_model_builds_cn_scaled_effective_coulomb_matrix() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let coordination_numbers = [1.75, 0.55, 0.85];

    let tb2 = GxtbSecondOrderShellTb::from_gxtb_tables(&structure, &basis, &coordination_numbers)
        .expect("build g-xTB TB2 shell Coulomb model");

    assert_eq!(tb2.atom_types(), &[0, 1, 2]);
    assert_eq!(
        tb2.shell_hardness().dim(),
        (gxtb_xtb_param_data::MAX_SHELL, 3)
    );
    assert_close(
        tb2.effective_coulomb().charge.gexp,
        1.0,
        0.0,
        "g-xTB TB2 effective Coulomb gexp",
    );
    assert_eq!(
        tb2.effective_coulomb().charge.hubbard_screening,
        Some(GXTB_TB2_SCREENING_KX)
    );

    let oxygen_p = gxtb_tb2_shell_hardness(8, 1, coordination_numbers[0]).unwrap();
    let hydrogen_1s = gxtb_tb2_shell_hardness(1, 0, coordination_numbers[1]).unwrap();
    let hydrogen_2s = gxtb_tb2_shell_hardness(1, 0, coordination_numbers[2]).unwrap();
    assert_close(
        tb2.shell_hardness()[[1, 0]],
        oxygen_p,
        1.0e-15,
        "oxygen p hardness in model",
    );
    assert_close(
        tb2.shell_hardness()[[0, 1]],
        hydrogen_1s,
        1.0e-15,
        "first hydrogen s hardness in model",
    );
    assert_close(
        tb2.shell_hardness()[[0, 2]],
        hydrogen_2s,
        1.0e-15,
        "second hydrogen s hardness in model",
    );
    assert!(
        (hydrogen_1s - hydrogen_2s).abs() > 1.0e-12,
        "atom-local CN scaling must keep same-element atoms distinct"
    );

    let hubbard = tb2
        .effective_coulomb()
        .charge
        .hubbard
        .as_ref()
        .expect("g-xTB TB2 Hubbard tensor");
    let expected_pair_hubbard = harmonic_mean(oxygen_p, hydrogen_1s);
    assert_close(
        hubbard[[0, 1, 1, 0]],
        expected_pair_hubbard,
        1.0e-15,
        "O(p)-H(s) harmonic pair Hubbard",
    );

    let mut cache = shell_coulomb_cache(tb2.effective_coulomb(), &structure, &basis)
        .expect("build shell Coulomb cache");
    let r_oh = (structure.positions[1] - structure.positions[0]).norm();
    let expected_oh_kernel =
        1.0 / (r_oh + (-GXTB_TB2_SCREENING_KX * r_oh).exp() / expected_pair_hubbard);
    assert_close(
        cache.amat()[[2, 1]],
        expected_oh_kernel,
        1.0e-14,
        "O(p)-H1(s) TB2 shell Coulomb kernel",
    );

    let qsh = array![0.1, -0.2, 0.04, 0.06];
    let expected_potential: Array1<Real> = cache.amat().dot(&qsh);
    let mut potential = Array1::zeros(cache.dimension());
    cache
        .accumulate_potential_into(&qsh, potential.view_mut())
        .expect("accumulate TB2 potential");
    for ish in 0..cache.dimension() {
        assert_close(
            potential[ish],
            expected_potential[ish],
            1.0e-14,
            "TB2 potential",
        );
    }

    let expected_energy = 0.5 * qsh.dot(&expected_potential);
    let actual_energy = cache.energy(&qsh).expect("evaluate TB2 energy");
    assert_close(actual_energy, expected_energy, 1.0e-14, "TB2 energy");
}

#[test]
fn gxtb_tb2_modes_distinguish_paper_screened_and_binary_effective_kernels() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let coordination_numbers = [1.75, 0.55, 0.85];

    let paper = GxtbSecondOrderShellTb::from_gxtb_paper_screened_tables(
        &structure,
        &basis,
        &coordination_numbers,
    )
    .expect("build paper-screened TB2 object");
    let binary = GxtbSecondOrderShellTb::from_gxtb_binary_wired_tables(
        &structure,
        &basis,
        &coordination_numbers,
    )
    .expect("build closed-binary TB2 object");

    assert_eq!(
        paper.effective_coulomb().charge.hubbard_screening,
        Some(GXTB_TB2_SCREENING_KX)
    );
    assert_eq!(binary.effective_coulomb().charge.hubbard_screening, None);

    let paper_cache = shell_coulomb_cache(paper.effective_coulomb(), &structure, &basis)
        .expect("build paper-screened TB2 shell kernel");
    let binary_cache = shell_coulomb_cache(binary.effective_coulomb(), &structure, &basis)
        .expect("build binary-wired TB2 shell kernel");

    let oxygen_p = gxtb_tb2_shell_hardness(8, 1, coordination_numbers[0]).unwrap();
    let hydrogen_1s = gxtb_tb2_shell_hardness(1, 0, coordination_numbers[1]).unwrap();
    let pair_hubbard = harmonic_mean(oxygen_p, hydrogen_1s);
    let r_oh = (structure.positions[1] - structure.positions[0]).norm();

    let expected_paper = 1.0 / (r_oh + (-GXTB_TB2_SCREENING_KX * r_oh).exp() / pair_hubbard);
    let expected_binary = 1.0 / (r_oh + 1.0 / pair_hubbard);

    assert_close(
        paper_cache.amat()[[2, 1]],
        expected_paper,
        1.0e-14,
        "paper-screened O(p)-H(s) TB2 kernel",
    );
    assert_close(
        binary_cache.amat()[[2, 1]],
        expected_binary,
        1.0e-14,
        "closed-binary O(p)-H(s) TB2 kernel",
    );
    assert!(
        (paper_cache.amat()[[2, 1]] - binary_cache.amat()[[2, 1]]).abs() > 1.0e-3,
        "binary-wired and paper-screened TB2 kernels must be distinguishable"
    );

    let runtime = GxtbShellTbRuntime::from_gxtb_tables(&structure, &basis, &coordination_numbers)
        .expect("build default shell-TB runtime");
    assert_eq!(
        runtime
            .second_order()
            .effective_coulomb()
            .charge
            .hubbard_screening,
        Some(GXTB_TB2_SCREENING_KX),
        "finite default g-xTB runtime must use the recovered paper-screened TB2 mode"
    );
}

#[test]
fn gxtb_tb3_tau_matrix_follows_released_inverse_hubbard_kernel() {
    assert_close(
        GXTB_TB3_KERNEL_STRENGTH,
        1.3,
        0.0,
        "g-xTB TB3 Eq. 132 kernel-strength literal",
    );
    assert_close(
        GXTB_TB3_SCREENING_EXPONENT,
        0.2093327496,
        0.0,
        "g-xTB TB3 Eq. 132 screening-exponent literal",
    );
    assert_close(
        GXTB_TB3_CONSTRUCTOR_RANGE,
        2.3,
        0.0,
        "g-xTB TB3 third constructor literal",
    );

    let distance = 1.7;
    let structure = hydrogen_dimer_structure(distance);
    let basis = hydrogen_dimer_qvszp_shell_shape_basis(&structure);
    let coordination_numbers = [0.0, 0.0];

    let tb3 = GxtbThirdOrderShellTb::from_gxtb_tables(&structure, &basis, &coordination_numbers)
        .expect("build g-xTB third-order shell TB model");

    let hydrogen_hardness = gxtb_tb2_shell_hardness(1, 0, 0.0).unwrap();
    let inverse_uavg = hydrogen_hardness.recip();
    let expected_offsite_tau = (GXTB_TB3_CONSTRUCTOR_RANGE * inverse_uavg * distance
        - 0.5
            * GXTB_TB3_KERNEL_STRENGTH
            * GXTB_TB3_CONSTRUCTOR_RANGE
            * inverse_uavg
            * inverse_uavg
            * distance
            * distance)
        * (-GXTB_TB3_KERNEL_STRENGTH * inverse_uavg * distance).exp();
    let expected_onsite_tau = -GXTB_TB3_SCREENING_EXPONENT * hydrogen_hardness.powi(2);

    assert_close(
        tb3.tau_matrix()[[0, 1]],
        expected_offsite_tau,
        1.0e-14,
        "H-H TB3 offsite tau from released inverse-Hubbard kernel",
    );
    assert_close(
        tb3.tau_matrix()[[1, 0]],
        expected_offsite_tau,
        1.0e-14,
        "H-H TB3 offsite tau symmetry",
    );
    assert_close(
        tb3.tau_matrix()[[0, 0]],
        expected_onsite_tau,
        1.0e-14,
        "H TB3 onsite tau from released negative inverse-Hubbard kernel",
    );
    assert_close(
        tb3.shell_hubbard_derivatives()[0],
        gxtb_xtb_param_data::TB3_HUBBARD_DERIVS[0] * gxtb_xtb_param_data::TB3_KSHELL_GLOBAL[0],
        1.0e-15,
        "H TB3 shell Hubbard derivative from extracted tables",
    );
}

#[test]
fn gxtb_tb3_periodic_tau_zero_image_replays_finite_and_images_add_source_terms() {
    let distance = 1.7;
    let structure = hydrogen_dimer_structure(distance);
    let basis = hydrogen_dimer_qvszp_shell_shape_basis(&structure);
    let coordination_numbers = [0.0, 0.0];

    let finite = GxtbThirdOrderShellTb::from_gxtb_tables(&structure, &basis, &coordination_numbers)
        .expect("build finite g-xTB third-order shell TB model");
    let zero_translations = Array2::from_shape_vec((1, 3), vec![0.0, 0.0, 0.0]).unwrap();
    let explicit_zero = GxtbThirdOrderShellTb::from_gxtb_tables_with_translations(
        &structure,
        &basis,
        &coordination_numbers,
        zero_translations.view(),
    )
    .expect("build explicit-image zero-translation TB3 model");

    for ish in 0..basis.nsh {
        for jsh in 0..basis.nsh {
            assert_close(
                explicit_zero.tau_matrix()[[ish, jsh]],
                finite.tau_matrix()[[ish, jsh]],
                1.0e-14,
                "zero-image TB3 tau must replay finite get_taumat_0d",
            );
        }
    }

    let image_translations =
        Array2::from_shape_vec((3, 3), vec![0.0, 0.0, 0.0, 5.0, 0.0, 0.0, -5.0, 0.0, 0.0]).unwrap();
    let image_tb3 = GxtbThirdOrderShellTb::from_gxtb_tables_with_translations(
        &structure,
        &basis,
        &coordination_numbers,
        image_translations.view(),
    )
    .expect("build explicit-image periodic TB3 model");

    assert!(
        (image_tb3.tau_matrix()[[0, 0]] - finite.tau_matrix()[[0, 0]]).abs() > 1.0e-12,
        "same-atom image tau must add nonzero 3D get_taumat source terms"
    );
    assert!(
        (image_tb3.tau_matrix()[[0, 1]] - finite.tau_matrix()[[0, 1]]).abs() > 1.0e-12,
        "pair image tau must add nonzero 3D get_taumat source terms"
    );
}

#[test]
fn gxtb_tb3_energy_and_potential_follow_si_eqs_129_137_138() {
    let structure = hydrogen_dimer_structure(1.7);
    let basis = hydrogen_dimer_qvszp_shell_shape_basis(&structure);
    let coordination_numbers = [0.0, 0.0];
    let atomic_charges: Array1<Real> = array![0.17, -0.23];
    let shell_charges = array![0.17, -0.23];
    let tb3 = GxtbThirdOrderShellTb::from_gxtb_tables(&structure, &basis, &coordination_numbers)
        .expect("build g-xTB third-order shell TB model");

    let expected_energy = (0..basis.nsh)
        .flat_map(|ish| (0..basis.nsh).map(move |jsh| (ish, jsh)))
        .map(|(ish, jsh)| {
            let iat = basis.sh2at[ish];
            let jat = basis.sh2at[jsh];
            shell_charges[ish]
                * shell_charges[jsh]
                * (atomic_charges[iat]
                    * tb3.tau_matrix()[[ish, jsh]]
                    * tb3.shell_hubbard_derivatives()[ish]
                    + atomic_charges[jat]
                        * tb3.tau_matrix()[[jsh, ish]]
                        * tb3.shell_hubbard_derivatives()[jsh])
                / 6.0
        })
        .sum::<Real>();
    let actual_energy = tb3
        .energy_paper_si(&basis, atomic_charges.view(), shell_charges.view())
        .expect("evaluate paper SI TB3 energy");
    assert_close(
        actual_energy,
        expected_energy,
        1.0e-14,
        "TB3 energy from SI Eq. 129b",
    );

    let mut vat = Array1::zeros(structure.natoms);
    let mut vsh = Array1::zeros(basis.nsh);
    tb3.accumulate_potential_paper_si_into(
        &basis,
        atomic_charges.view(),
        shell_charges.view(),
        vat.view_mut(),
        vsh.view_mut(),
    )
    .expect("accumulate paper SI TB3 potentials");

    for ish in 0..basis.nsh {
        let iat = basis.sh2at[ish];
        let expected_shell = (0..basis.nsh)
            .map(|jsh| {
                let jat = basis.sh2at[jsh];
                shell_charges[jsh]
                    * (atomic_charges[iat]
                        * tb3.tau_matrix()[[ish, jsh]]
                        * tb3.shell_hubbard_derivatives()[ish]
                        + atomic_charges[jat]
                            * tb3.tau_matrix()[[jsh, ish]]
                            * tb3.shell_hubbard_derivatives()[jsh])
                    / 3.0
            })
            .sum::<Real>();
        assert_close(
            vsh[ish],
            expected_shell,
            1.0e-14,
            "TB3 shell potential from SI Eq. 137",
        );
    }

    for iat in 0..structure.natoms {
        let expected_atom = (0..basis.nsh)
            .filter(|&ish| basis.sh2at[ish] == iat)
            .flat_map(|ish| (0..basis.nsh).map(move |jsh| (ish, jsh)))
            .map(|(ish, jsh)| {
                shell_charges[ish]
                    * shell_charges[jsh]
                    * tb3.tau_matrix()[[ish, jsh]]
                    * tb3.shell_hubbard_derivatives()[ish]
                    / 3.0
            })
            .sum::<Real>();
        assert_close(
            vat[iat],
            expected_atom,
            1.0e-14,
            "TB3 atom potential from SI Eq. 138",
        );
    }
}

#[test]
fn gxtb_tb3_released_finite_shell_only_cubic_matches_binary_primitive() {
    // Released finite cubic (binary thirdorder_get_{energy,potential}):
    //   E = 1/3 Σ_ij Γ_i τ_ij q_i² q_j
    //   V_i = (2/3) q_i Γ_i Σ_j τ_ij q_j + (1/3) Σ_j τ_ji Γ_j q_j²
    //   V_A = 0
    let structure = hydrogen_dimer_structure(1.7);
    let basis = hydrogen_dimer_qvszp_shell_shape_basis(&structure);
    let coordination_numbers = [0.0, 0.0];
    let shell_charges = array![0.17, -0.23];
    let tb3 = GxtbThirdOrderShellTb::from_gxtb_tables(&structure, &basis, &coordination_numbers)
        .expect("build g-xTB third-order shell TB model");

    let expected_energy = (0..basis.nsh)
        .flat_map(|ish| (0..basis.nsh).map(move |jsh| (ish, jsh)))
        .map(|(ish, jsh)| {
            let qi = shell_charges[ish];
            tb3.shell_hubbard_derivatives()[ish]
                * tb3.tau_matrix()[[ish, jsh]]
                * qi
                * qi
                * shell_charges[jsh]
                / 3.0
        })
        .sum::<Real>();
    let actual_energy = tb3
        .energy_released_finite(&basis, shell_charges.view())
        .expect("evaluate released TB3 energy");
    assert_close(
        actual_energy,
        expected_energy,
        1.0e-14,
        "released TB3 shell-only energy",
    );

    let mut vsh = Array1::zeros(basis.nsh);
    tb3.accumulate_potential_released_finite_into(&basis, shell_charges.view(), vsh.view_mut())
        .expect("accumulate released TB3 shell potential");

    for ish in 0..basis.nsh {
        let tau_q: Real = (0..basis.nsh)
            .map(|jsh| tb3.tau_matrix()[[ish, jsh]] * shell_charges[jsh])
            .sum();
        let tau_w: Real = (0..basis.nsh)
            .map(|jsh| {
                let qj = shell_charges[jsh];
                tb3.tau_matrix()[[jsh, ish]] * tb3.shell_hubbard_derivatives()[jsh] * qj * qj
            })
            .sum();
        let expected =
            (2.0 / 3.0) * shell_charges[ish] * tb3.shell_hubbard_derivatives()[ish] * tau_q
                + tau_w / 3.0;
        assert_close(
            vsh[ish],
            expected,
            1.0e-14,
            "released TB3 shell potential at shell index",
        );
    }

    // Default production energy selector uses released mode.
    let production = tb3
        .energy(&basis, array![0.17, -0.23].view(), shell_charges.view())
        .expect("production TB3 energy");
    assert_close(
        production,
        expected_energy,
        1.0e-14,
        "default TB3 energy ownership is released shell-only",
    );
}

#[test]
fn gxtb_tb4_energy_and_atom_potential_follow_si_eqs_140_143() {
    let structure = hydrogen_dimer_structure(1.7);
    let basis = hydrogen_dimer_qvszp_shell_shape_basis(&structure);
    let atomic_charges: Array1<Real> = array![0.17, -0.23];
    let tb4 = GxtbFourthOrderAtomTb::from_gxtb_tables(&structure, &basis)
        .expect("build g-xTB fourth-order atom TB model");

    let expected_hydrogen_parameter =
        GXTB_TB4_GLOBAL_SECOND_DERIVATIVE * gxtb_xtb_param_data::TB4_KSHELL_GLOBAL[0];
    assert_close(
        tb4.atom_hubbard_derivatives()[0],
        expected_hydrogen_parameter,
        1.0e-15,
        "H TB4 atom Hubbard second derivative from binary get_hubbard_second_derivs_",
    );

    let expected_energy = atomic_charges
        .iter()
        .enumerate()
        .map(|(iat, &charge)| charge.powi(4) * tb4.atom_hubbard_derivatives()[iat] / 24.0)
        .sum::<Real>();
    let actual_energy = tb4
        .energy(atomic_charges.view())
        .expect("evaluate TB4 energy");
    assert_close(
        actual_energy,
        expected_energy,
        1.0e-14,
        "TB4 energy from SI Eq. 140b",
    );

    let mut vat = Array1::zeros(structure.natoms);
    tb4.accumulate_potential_into(atomic_charges.view(), vat.view_mut())
        .expect("accumulate TB4 atom potential");
    for iat in 0..structure.natoms {
        assert_close(
            vat[iat],
            atomic_charges[iat].powi(3) * tb4.atom_hubbard_derivatives()[iat] / 6.0,
            1.0e-14,
            "TB4 atom potential from SI Eq. 143",
        );
    }
}

#[test]
fn gxtb_tb4_binary_shell_resolved_path_uses_pg_tb4_kshell_scales() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let shell_charges: Array1<Real> = array![0.09, 0.12, -0.11, -0.10];
    let atomic_charges = atom_charges_from_shell_charges(&basis, &shell_charges);
    let tb4 = GxtbFourthOrderAtomTb::from_gxtb_tables(&structure, &basis)
        .expect("build g-xTB fourth-order object");

    let expected_energy = (0..basis.nsh)
        .map(|ish| {
            let iat = basis.sh2at[ish];
            let local_shell = ish - basis.ish_at[iat];
            let derivative = GXTB_TB4_GLOBAL_SECOND_DERIVATIVE
                * gxtb_xtb_param_data::TB4_KSHELL_GLOBAL[local_shell];
            shell_charges[ish].powi(4) * derivative / 24.0
        })
        .sum::<Real>();
    let actual_energy = tb4
        .binary_shell_resolved_energy(&basis, shell_charges.view())
        .expect("evaluate binary shell-resolved TB4 energy");
    assert_close(
        actual_energy,
        expected_energy,
        1.0e-14,
        "binary shell-resolved TB4 energy",
    );

    let mut vsh = Array1::zeros(basis.nsh);
    tb4.accumulate_binary_shell_resolved_potential_into(
        &basis,
        shell_charges.view(),
        vsh.view_mut(),
    )
    .expect("accumulate binary shell-resolved TB4 potential");
    for ish in 0..basis.nsh {
        let iat = basis.sh2at[ish];
        let local_shell = ish - basis.ish_at[iat];
        let derivative =
            GXTB_TB4_GLOBAL_SECOND_DERIVATIVE * gxtb_xtb_param_data::TB4_KSHELL_GLOBAL[local_shell];
        assert_close(
            vsh[ish],
            shell_charges[ish].powi(3) * derivative / 6.0,
            1.0e-14,
            "binary shell-resolved TB4 shell potential",
        );
    }

    let paper_atom_energy = tb4
        .energy(atomic_charges.view())
        .expect("evaluate source-theory atom TB4 energy");
    assert!(
        (paper_atom_energy - actual_energy).abs() > 1.0e-8,
        "binary shell-resolved TB4 must remain distinct from the paper atom-resolved fixture"
    );
}

#[test]
fn gxtb_tb2_tb3_tb4_potentials_are_charge_derivatives_under_shell_to_atom_handoff() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let coordination_numbers = [1.75, 0.55, 0.85];
    let tb2 = GxtbSecondOrderShellTb::from_gxtb_binary_wired_tables(
        &structure,
        &basis,
        &coordination_numbers,
    )
    .expect("build binary-wired TB2 object");
    let mut cache = shell_coulomb_cache(tb2.effective_coulomb(), &structure, &basis)
        .expect("build binary-wired TB2 kernel");
    let tb3 = GxtbThirdOrderShellTb::from_gxtb_tables(&structure, &basis, &coordination_numbers)
        .expect("build TB3 object");
    let tb4 =
        GxtbFourthOrderAtomTb::from_gxtb_tables(&structure, &basis).expect("build TB4 object");

    let shell_charges: Array1<Real> = array![0.09, 0.12, -0.11, -0.10];
    let atomic_charges = atom_charges_from_shell_charges(&basis, &shell_charges);

    let mut prepared_shell_potential = Array1::zeros(basis.nsh);
    cache
        .accumulate_potential_into(&shell_charges, prepared_shell_potential.view_mut())
        .expect("accumulate binary TB2 shell potential");

    let mut tb3_atom = Array1::zeros(structure.natoms);
    let mut tb3_shell = Array1::zeros(basis.nsh);
    tb3.accumulate_potential_into(
        &basis,
        atomic_charges.view(),
        shell_charges.view(),
        tb3_atom.view_mut(),
        tb3_shell.view_mut(),
    )
    .expect("accumulate TB3 atom/shell potentials");
    prepared_shell_potential += &tb3_shell;

    tb4.accumulate_binary_shell_resolved_potential_into(
        &basis,
        shell_charges.view(),
        prepared_shell_potential.view_mut(),
    )
    .expect("accumulate binary TB4 shell potential");

    let mut energy_at = |qsh: &Array1<Real>| -> Real {
        let qat = atom_charges_from_shell_charges(&basis, qsh);
        cache.energy(qsh).expect("evaluate TB2 energy")
            + tb3
                .energy(&basis, qat.view(), qsh.view())
                .expect("evaluate TB3 energy")
            + tb4
                .binary_shell_resolved_energy(&basis, qsh.view())
                .expect("evaluate binary TB4 energy")
    };

    let step = 1.0e-6;
    for ish in 0..basis.nsh {
        let mut plus = shell_charges.clone();
        plus[ish] += step;
        let mut minus = shell_charges.clone();
        minus[ish] -= step;
        let numeric = (energy_at(&plus) - energy_at(&minus)) / (2.0 * step);
        let analytic = prepared_shell_potential[ish] + tb3_atom[basis.sh2at[ish]];
        assert_close(
            analytic,
            numeric,
            2.0e-8,
            "TB2+TB3+binary-TB4 shell-to-atom handoff derivative",
        );
    }
}

#[test]
fn gxtb_shell_tb_fixed_charge_explicit_gradient_matches_central_difference_for_water() {
    let structure = water_structure();
    let basis = water_qvszp_shell_shape_basis(&structure);
    let translations = Array2::<Real>::zeros((1, 3));
    let (coordination_numbers, coordination_number_derivatives, _) =
        gxtb_internal_coordination_numbers_with_derivatives(&structure, translations.view())
            .expect("build g-xTB internal CN derivatives");

    let runtime =
        GxtbShellTbRuntime::from_gxtb_tables(&structure, &basis, coordination_numbers.as_slice())
            .expect("build water g-xTB shell-TB runtime");
    let atomic_charges: Array1<Real> = array![0.21, -0.11, -0.10];
    let shell_charges: Array1<Real> = array![0.09, 0.12, -0.11, -0.10];

    let gradient = runtime
        .fixed_charge_explicit_gradient(
            &structure,
            &basis,
            coordination_numbers.as_slice(),
            coordination_number_derivatives.view(),
            atomic_charges.view(),
            shell_charges.view(),
        )
        .expect("build fixed-charge explicit shell-TB gradient");

    let energy_at =
        |geometry: Structure| -> tb::error::Result<tb::xtb::gxtb_shell_tb::GxtbShellTbEnergy> {
            let basis = water_qvszp_shell_shape_basis(&geometry);
            let (cn, _, _) = gxtb_internal_coordination_numbers_with_derivatives(
                &geometry,
                translations.view(),
            )?;
            let mut runtime =
                GxtbShellTbRuntime::from_gxtb_tables(&geometry, &basis, cn.as_slice())?;
            let mut wfn = Wavefunction::default();
            wfn.qat = vec![atomic_charges.clone()];
            wfn.qsh = vec![shell_charges.clone()];
            runtime.energy(&basis, &wfn)
        };

    let step = 1.0e-5;
    for atom in 0..structure.natoms {
        for dir in 0..3 {
            let mut plus = structure.clone();
            let mut minus = structure.clone();
            match dir {
                0 => {
                    plus.positions[atom].x += step;
                    minus.positions[atom].x -= step;
                }
                1 => {
                    plus.positions[atom].y += step;
                    minus.positions[atom].y -= step;
                }
                _ => {
                    plus.positions[atom].z += step;
                    minus.positions[atom].z -= step;
                }
            }

            let e_plus = energy_at(plus).expect("plus shell-TB energy");
            let e_minus = energy_at(minus).expect("minus shell-TB energy");
            let numeric_e1_on =
                (e_plus.first_order_onsite - e_minus.first_order_onsite) / (2.0 * step);
            let numeric_e1_off =
                (e_plus.first_order_offsite - e_minus.first_order_offsite) / (2.0 * step);
            let numeric_e2 = (e_plus.second_order - e_minus.second_order) / (2.0 * step);
            let numeric_e3 = (e_plus.third_order - e_minus.third_order) / (2.0 * step);
            let numeric_e4 = (e_plus.fourth_order - e_minus.fourth_order) / (2.0 * step);
            let numeric_total = (e_plus.total - e_minus.total) / (2.0 * step);

            assert_close(
                gradient.first_order_onsite[[atom, dir]],
                numeric_e1_on,
                5.0e-6,
                "TB1 onsite fixed-charge gradient",
            );
            assert_close(
                gradient.first_order_offsite[[atom, dir]],
                numeric_e1_off,
                5.0e-6,
                "TB1 offsite fixed-charge gradient",
            );
            assert_close(
                gradient.second_order[[atom, dir]],
                numeric_e2,
                5.0e-6,
                "TB2 fixed-charge gradient",
            );
            assert_close(
                gradient.third_order[[atom, dir]],
                numeric_e3,
                5.0e-6,
                "TB3 fixed-charge gradient",
            );
            assert_close(
                gradient.fourth_order[[atom, dir]],
                numeric_e4,
                1.0e-12,
                "TB4 fixed-charge gradient",
            );
            assert_close(
                gradient.total[[atom, dir]],
                numeric_total,
                1.5e-5,
                "total shell-TB fixed-charge gradient",
            );
        }
    }
}

#[test]
fn gxtb_tb1_fock_contribution_matches_overlap_potential_oracle_for_charged_water() {
    let mut structure = water_structure();
    structure.total_charge = 1.0;
    let basis = water_qvszp_shell_shape_basis(&structure);
    let coordination_numbers = [1.75, 0.55, 0.55];
    let atomic_charges: Array1<Real> = array![0.64, 0.18, 0.18];
    let shell_charges: Array1<Real> = array![0.25, 0.39, 0.18, 0.18];

    let tb1 = GxtbFirstOrderShellTb::from_gxtb_tables(&structure, &basis, &coordination_numbers)
        .expect("build charged-water TB1 model");
    let tb2 = GxtbSecondOrderShellTb::from_gxtb_tables(&structure, &basis, &coordination_numbers)
        .expect("build charged-water TB2 model");
    let cache = shell_coulomb_cache(tb2.effective_coulomb(), &structure, &basis)
        .expect("build charged-water TB2 shell kernel");
    let integrals = build_integral_bundle_for_structure(&basis, &structure)
        .expect("build charged-water overlap");

    let contribution = tb1
        .fock_contribution_from_kernel(
            &basis,
            &structure,
            integrals.overlap.view(),
            atomic_charges.view(),
            shell_charges.view(),
            cache.amat(),
        )
        .expect("build charged-water TB1 Fock contribution");

    assert!(
        contribution.total_energy.abs() > 1.0e-12,
        "charged water TB1 energy should be finite and nonzero"
    );
    assert!(
        contribution
            .fock
            .iter()
            .map(|value| value * value)
            .sum::<Real>()
            .sqrt()
            > 1.0e-12,
        "charged water TB1 Fock should be finite and nonzero"
    );

    let offsite = tb1
        .offsite_potential_from_kernel(&basis, cache.amat())
        .expect("build charged-water offsite TB1 potential");
    let mut atom_potential = Array1::zeros(structure.natoms);
    let mut shell_potential = Array1::zeros(basis.nsh);
    tb1.accumulate_onsite_potential_into(
        &basis,
        atomic_charges.view(),
        shell_charges.view(),
        atom_potential.view_mut(),
        shell_potential.view_mut(),
    )
    .expect("accumulate charged-water onsite TB1 potential");
    for ish in 0..basis.nsh {
        shell_potential[ish] += offsite[ish];
    }

    let mut prepared_shell = shell_potential.clone();
    for ish in 0..basis.nsh {
        prepared_shell[ish] += atom_potential[basis.sh2at[ish]];
    }
    let mut ao_potential = Array1::zeros(basis.nao);
    for ish in 0..basis.nsh {
        let start = basis.iao_sh[ish];
        let nbf = basis.nao_sh[ish];
        for local in 0..nbf {
            ao_potential[start + local] = prepared_shell[ish];
        }
    }
    let expected_fock = manual_scalar_overlap_fock(&basis, &integrals.overlap, &ao_potential);

    for ish in 0..basis.nsh {
        assert_close(
            contribution.shell_potential[ish],
            shell_potential[ish],
            1.0e-12,
            "charged-water TB1 shell potential",
        );
        assert_close(
            contribution.prepared_shell_potential[ish],
            prepared_shell[ish],
            1.0e-12,
            "charged-water TB1 prepared shell potential",
        );
    }
    for iao in 0..basis.nao {
        assert_close(
            contribution.ao_potential[iao],
            ao_potential[iao],
            1.0e-12,
            "charged-water TB1 AO potential",
        );
    }
    assert_matrix_close(
        &contribution.fock,
        &expected_fock,
        1.0e-12,
        "charged-water TB1 scalar-overlap Fock",
    );
    assert_symmetric(
        &contribution.fock,
        1.0e-12,
        "charged-water TB1 Fock symmetry",
    );

    let (helper_shell, helper_ao, helper_fock) = gxtb_atom_shell_overlap_potential_to_fock(
        &structure,
        &basis,
        integrals.overlap.view(),
        contribution.atom_potential.view(),
        contribution.shell_potential.view(),
    )
    .expect("apply helper scalar potential to overlap");
    for ish in 0..basis.nsh {
        assert_close(
            helper_shell[ish],
            contribution.prepared_shell_potential[ish],
            1.0e-12,
            "helper shell potential",
        );
    }
    for iao in 0..basis.nao {
        assert_close(
            helper_ao[iao],
            contribution.ao_potential[iao],
            1.0e-12,
            "helper AO potential",
        );
    }
    assert_matrix_close(&helper_fock, &contribution.fock, 1.0e-12, "helper TB1 Fock");
}

#[test]
fn gxtb_tb1_prepared_shell_potential_is_numeric_derivative_for_oxide_fragment() {
    let structure = oxide_fragment_structure();
    let basis = oxide_fragment_qvszp_shell_shape_basis(&structure);
    let coordination_numbers = [1.40, 1.00, 1.05];
    let atomic_charges: Array1<Real> = array![0.75, -0.55, -0.50];
    let shell_charges: Array1<Real> = array![0.34, 0.19, 0.22, -0.34, -0.21, -0.30, -0.20];

    let tb1 = GxtbFirstOrderShellTb::from_gxtb_tables(&structure, &basis, &coordination_numbers)
        .expect("build FeO2 TB1 model");
    let tb2 = GxtbSecondOrderShellTb::from_gxtb_tables(&structure, &basis, &coordination_numbers)
        .expect("build FeO2 TB2 model");
    let cache = shell_coulomb_cache(tb2.effective_coulomb(), &structure, &basis)
        .expect("build FeO2 TB2 shell kernel");
    let integrals =
        build_integral_bundle_for_structure(&basis, &structure).expect("build FeO2 overlap");

    let contribution = tb1
        .fock_contribution_from_kernel(
            &basis,
            &structure,
            integrals.overlap.view(),
            atomic_charges.view(),
            shell_charges.view(),
            cache.amat(),
        )
        .expect("build FeO2 TB1 Fock contribution");

    assert_symmetric(&contribution.fock, 1.0e-12, "FeO2 TB1 Fock symmetry");
    let offsite = tb1
        .offsite_potential_from_kernel(&basis, cache.amat())
        .expect("build FeO2 TB1 offsite potential");

    let energy_at = |q_at: &Array1<Real>, q_sh: &Array1<Real>| -> Real {
        tb1.onsite_energy(&basis, q_at.view(), q_sh.view())
            .expect("evaluate FeO2 onsite TB1 energy")
            + tb1
                .offsite_energy_from_potential(q_sh.view(), offsite.view())
                .expect("evaluate FeO2 offsite TB1 energy")
    };

    let step = 1.0e-6;
    for ish in 0..basis.nsh {
        let iat = basis.sh2at[ish];

        let mut plus_atom = atomic_charges.clone();
        let mut plus_shell = shell_charges.clone();
        plus_atom[iat] += step;
        plus_shell[ish] += step;

        let mut minus_atom = atomic_charges.clone();
        let mut minus_shell = shell_charges.clone();
        minus_atom[iat] -= step;
        minus_shell[ish] -= step;

        let numeric = (energy_at(&plus_atom, &plus_shell) - energy_at(&minus_atom, &minus_shell))
            / (2.0 * step);
        assert_close(
            contribution.prepared_shell_potential[ish],
            numeric,
            2.0e-6,
            "FeO2 TB1 prepared shell potential finite-difference derivative",
        );
    }
}

#[test]
fn gxtb_tb1_pbc_fe3o4_fock_uses_periodic_offsite_source() {
    let structure = fe3o4_pbc_structure();
    let basis = fe3o4_qvszp_shell_shape_basis(&structure);
    let coordination_numbers = [1.80, 1.70, 1.60, 1.20, 1.25, 1.15, 1.30];
    let translations = nearest_lattice_translations();
    let runtime = GxtbShellTbRuntime::from_gxtb_tables_with_translations(
        &structure,
        &basis,
        &coordination_numbers,
        translations.view(),
    )
    .expect("build Fe3O4 PBC shell-TB runtime");
    let integrals =
        build_integral_bundle_for_structure(&basis, &structure).expect("build Fe3O4 overlap");

    let shell_charges: Array1<Real> = array![
        0.24, 0.14, 0.12, // Fe
        0.22, 0.12, 0.10, // Fe
        0.20, 0.11, 0.09, // Fe
        -0.20, -0.14, // O
        -0.21, -0.13, // O
        -0.18, -0.12, // O
        -0.19, -0.13, // O
    ];
    assert_eq!(shell_charges.len(), basis.nsh);
    let mut atomic_charges = Array1::zeros(structure.natoms);
    for ish in 0..basis.nsh {
        atomic_charges[basis.sh2at[ish]] += shell_charges[ish];
    }

    let central_onsite = runtime
        .second_order()
        .central_same_atom_kernel(&basis)
        .expect("build Fe3O4 central same-atom shell kernel");
    let periodic = runtime
        .first_order()
        .fock_contribution_from_periodic_kernel(
            &basis,
            &structure,
            integrals.overlap.view(),
            atomic_charges.view(),
            shell_charges.view(),
            runtime.second_order_cache().amat(),
            &central_onsite,
        )
        .expect("build Fe3O4 PBC TB1 Fock contribution");

    assert!(
        periodic
            .fock
            .iter()
            .map(|value| value * value)
            .sum::<Real>()
            .sqrt()
            > 1.0e-12,
        "Fe3O4 PBC TB1 Fock should be finite and nonzero"
    );
    assert_symmetric(&periodic.fock, 1.0e-12, "Fe3O4 PBC TB1 Fock symmetry");

    let central_skip = runtime
        .first_order()
        .offsite_potential_from_kernel(&basis, runtime.second_order_cache().amat())
        .expect("build central-skip offsite potential");
    let periodic_offsite = runtime
        .first_order()
        .offsite_potential_from_periodic_kernel(
            &basis,
            runtime.second_order_cache().amat(),
            &central_onsite,
        )
        .expect("build periodic offsite potential");
    let diff_norm = periodic_offsite
        .iter()
        .zip(central_skip.iter())
        .map(|(lhs, rhs)| (lhs - rhs).powi(2))
        .sum::<Real>()
        .sqrt();
    assert!(
        diff_norm > 1.0e-10,
        "PBC TB1 offsite source must retain same-atom image coupling; diff_norm={diff_norm}"
    );

    for ish in 0..basis.nsh {
        assert_close(
            periodic.shell_potential[ish],
            periodic_offsite[ish] + {
                let mut atom_potential = Array1::zeros(structure.natoms);
                let mut shell_potential = Array1::zeros(basis.nsh);
                runtime
                    .first_order()
                    .accumulate_onsite_potential_into(
                        &basis,
                        atomic_charges.view(),
                        shell_charges.view(),
                        atom_potential.view_mut(),
                        shell_potential.view_mut(),
                    )
                    .expect("accumulate Fe3O4 onsite TB1 potential");
                shell_potential[ish]
            },
            1.0e-12,
            "Fe3O4 PBC TB1 shell potential uses periodic offsite source",
        );
    }
}
