use super::*;
use mctc::io::{Element, Lattice, PeriodicBoundary};
use nalgebra::{Matrix3, Point3, Vector3};

fn probe() -> Structure {
    Structure::new(
        vec![
            Element::Carbon,
            Element::Oxygen,
            Element::Nitrogen,
            Element::Hydrogen,
        ],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(3.2, 0.1, 0.0),
            Point3::new(-1.1, 3.0, 0.4),
            Point3::new(0.7, -2.5, 1.3),
        ],
    )
    .unwrap()
}

fn mb16_43_39() -> Structure {
    // mstore MB16-43 record 39, used by simple-dftd3 v1.6.0's Z-damping test.
    let elements = vec![
        Element::Lithium,
        Element::Chlorine,
        Element::Fluorine,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Sodium,
        Element::Boron,
        Element::Hydrogen,
        Element::Carbon,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Fluorine,
        Element::Carbon,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
    ];
    let positions = [
        [2.06521084486823, 0.08218432748393, -3.31794862285397],
        [-2.32042477766402, -5.46684392277772, -4.04262137940086],
        [2.26054697581965, -3.03018226193694, -4.64150015772052],
        [-0.14839777550969, -0.43671669092912, 5.46349590128611],
        [1.25506764958846, 3.72255296450239, 3.12461655723367],
        [-3.70871338035337, -1.70938913801338, -1.44451499871032],
        [-0.50789889989427, -0.08663524018430, 3.25334078665520],
        [1.95889668026174, -0.69562876271128, 1.49780663184774],
        [-0.13609934796341, 2.63877103476555, 2.01392332556491],
        [-2.03651637484513, -1.53932035918944, 2.35235290216748],
        [1.01732693290435, 4.50598465234050, -1.41360090365614],
        [-1.21371363315079, 1.45147299379122, -2.46002878669847],
        [0.99959759042027, 2.58862220349908, -0.61148816085282],
        [1.82755250562899, -1.68931361321449, 2.62013289657120],
        [-1.90490242357524, 3.74722938063725, 2.11670736907658],
        [0.59246743346417, -4.08278756806328, -4.51067336050986],
    ];
    Structure::new(elements, positions.into_iter().map(Point3::from).collect()).unwrap()
}

#[test]
fn pbe_bj_and_cutoff_defaults_match_tblite_source() {
    assert_eq!(D3Parameters::default(), D3Parameters::PBE_BJ);
    assert_eq!(D3Parameters::PBE_BJ.alp, 14.0);
    assert_eq!(D3Cutoff::default(), D3Cutoff::new(25.0, 50.0, 25.0));
}

#[test]
fn named_parameter_constructors_are_public_and_preserve_pbe() {
    let structure = probe();
    let named = D3Dispersion::for_method("PBE", &structure).unwrap();
    let explicit = D3Dispersion::pbe_bj(&structure).unwrap();
    assert_eq!(named.parameters(), D3Parameters::PBE_BJ);
    assert_eq!(
        named.energy(&structure).unwrap().to_bits(),
        explicit.energy(&structure).unwrap().to_bits()
    );

    let modified = D3Parameters::from_method_variant("PBE", D3RationalVariant::ModifiedBj).unwrap();
    assert_eq!(
        modified,
        D3Parameters::new(1.0, 0.358_940, 1.0, 0.012_092, 5.938_951)
    );
    assert!(D3Dispersion::for_method("unknown-functional", &structure).is_err());
}

#[test]
fn pbe_non_rational_damping_matches_simple_dftd3_and_finite_difference() {
    // Fresh references generated with the pinned simple-dftd3 v1.2.1 executable
    // from the exact `probe()` geometry converted Bohr -> Angstrom, using
    // `--zero/--zerom/--op pbe --atm --json --grad`.
    let references = [
        (
            D3DampingScheme::Zero,
            -5.777_547_264_863_206e-4,
            [
                6.459_757_422_079_975e-5,
                -9.152_848_025_910_382e-5,
                5.812_041_884_685_229e-5,
                -2.509_940_879_802_457_5e-4,
                -1.106_216_911_596_092_2e-4,
                8.232_460_341_390_575e-5,
                5.380_223_504_607_87e-5,
                -9.614_384_041_357_57e-6,
                -1.598_124_500_213_398_6e-5,
                1.325_942_787_133_672_6e-4,
                2.117_645_554_600_706e-4,
                -1.244_637_772_586_240_6e-4,
            ],
            [
                -7.695_475_449_859_455e-4,
                -1.951_784_004_426_561_7e-4,
                1.938_934_563_452_620_8e-4,
                -1.951_784_004_426_562_8e-4,
                -5.693_167_098_886_045e-4,
                2.714_481_684_807_832_3e-4,
                1.938_934_563_452_621_4e-4,
                2.714_481_684_807_832_3e-4,
                -1.681_954_084_365_905_4e-4,
            ],
        ),
        (
            D3DampingScheme::ModifiedZero,
            -3.183_346_723_932_364e-3,
            [
                3.908_308_999_617_756e-5,
                -8.668_036_594_663_526e-4,
                -5.448_374_769_943_367e-5,
                3.603_900_221_319_635e-4,
                -4.059_005_661_188_035e-5,
                -1.199_273_434_049_855_5e-5,
                -3.860_990_661_272_082_5e-4,
                8.856_169_451_460_234e-4,
                9.999_037_432_802_955e-5,
                -1.337_404_600_093_281e-5,
                2.177_677_093_220_966e-5,
                -3.351_389_228_809_729_4e-5,
            ],
            [
                1.568_595_211_357_135_4e-3,
                -1.088_823_081_163_025_6e-3,
                -1.718_258_862_516_114e-4,
                -1.088_823_081_163_025_1e-3,
                2.598_349_902_439_029_6e-3,
                3.825_565_802_692_029_6e-4,
                -1.718_258_862_516_113_7e-4,
                3.825_565_802_692_030_6e-4,
                -3.571_910_243_304_515e-6,
            ],
        ),
        (
            D3DampingScheme::OptimizedPower,
            -4.530_651_117_122_996e-4,
            [
                5.286_255_181_941_183e-5,
                -4.323_829_677_416_685e-5,
                4.876_234_848_280_184_5e-5,
                -1.667_364_310_383_477_4e-4,
                2.984_910_300_721_596_5e-5,
                2.431_960_431_612_682e-5,
                9.035_823_137_521_825e-5,
                -5.040_131_452_920_501e-5,
                -2.224_903_771_920_248_7e-5,
                2.351_564_784_371_766e-5,
                6.379_050_829_615_59e-5,
                -5.083_291_507_972_618e-5,
            ],
            [
                -6.164_896_803_431_118e-4,
                1.956_119_314_119_741_5e-4,
                6.671_363_474_673_21e-5,
                1.956_119_314_119_740_5e-4,
                -3.076_953_040_264_154_5e-4,
                6.276_713_497_314_364e-5,
                6.671_363_474_673_21e-5,
                6.276_713_497_314_367e-5,
                -7.498_240_469_111_357e-5,
            ],
        ),
    ];

    let structure = probe();
    let step = 1.0e-5;
    for (scheme, reference_energy, reference_gradient, reference_sigma) in references {
        let d3 = D3Dispersion::for_method_with_damping("PBE", scheme, &structure).unwrap();
        assert_eq!(d3.damping_parameters().scheme(), scheme);
        assert!(d3.rational_parameters().is_none());
        let (energy, gradient, sigma) = d3.energy_gradient_sigma(&structure).unwrap();
        assert!(
            (energy - reference_energy).abs() < 5.0e-14,
            "{} energy {energy:.16e} vs {reference_energy:.16e}",
            scheme.name()
        );
        for (index, (&actual, &reference)) in gradient
            .as_slice()
            .unwrap()
            .iter()
            .zip(&reference_gradient)
            .enumerate()
        {
            assert!(
                (actual - reference).abs() < 3.0e-13,
                "{} gradient[{index}] {actual:.16e} vs {reference:.16e}",
                scheme.name()
            );
        }
        for (index, (&actual, &reference)) in sigma
            .as_slice()
            .unwrap()
            .iter()
            .zip(&reference_sigma)
            .enumerate()
        {
            assert!(
                (actual - reference).abs() < 3.0e-13,
                "{} sigma[{index}] {actual:.16e} vs {reference:.16e}",
                scheme.name()
            );
        }

        let pairwise = d3.pairwise_energies(&structure).unwrap();
        assert!((pairwise.0.sum() + pairwise.1.sum() - energy).abs() < 2.0e-14);

        for atom in 0..structure.natoms {
            for cartesian in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                plus.positions[atom][cartesian] += step;
                minus.positions[atom][cartesian] -= step;
                let numerical =
                    (d3.energy(&plus).unwrap() - d3.energy(&minus).unwrap()) / (2.0 * step);
                assert!(
                    (gradient[[atom, cartesian]] - numerical).abs() < 3.0e-9,
                    "{} finite-difference gradient {atom}:{cartesian}",
                    scheme.name()
                );
            }
        }
        for row in 0..3 {
            for column in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                for atom in 0..structure.natoms {
                    plus.positions[atom][row] += step * structure.positions[atom][column];
                    minus.positions[atom][row] -= step * structure.positions[atom][column];
                }
                let numerical =
                    (d3.energy(&plus).unwrap() - d3.energy(&minus).unwrap()) / (2.0 * step);
                assert!(
                    (sigma[[row, column]] - numerical).abs() < 3.0e-8,
                    "{} finite-difference sigma {row}:{column}",
                    scheme.name()
                );
            }
        }
    }
}

#[test]
fn cso_matches_tagged_v1_6_0_and_finite_difference() {
    const REFERENCE_ENERGY: Real = -1.779_477_784_438_790_8e-3;
    const REFERENCE_GRADIENT: [Real; 12] = [
        1.412_831_855_494_895_3e-4,
        -2.140_414_942_740_609_6e-4,
        1.237_201_629_923_448_4e-4,
        -1.202_157_536_684_257_5e-5,
        -3.641_839_340_352_834_4e-5,
        -9.859_498_464_035_298e-6,
        -7.476_101_618_387_069e-5,
        8.223_154_643_020_969e-5,
        -5.832_045_323_762_36e-6,
        -5.450_059_399_877_626e-5,
        1.682_283_412_473_796e-4,
        -1.080_286_192_045_471_8e-4,
    ];
    const REFERENCE_SIGMA: [Real; 9] = [
        5.617_660_829_218_085e-6,
        -8.923_372_109_135_568e-5,
        -1.007_551_786_719_574_2e-4,
        -8.923_372_109_135_566e-5,
        -1.775_180_531_681_727_6e-4,
        2.515_894_621_936_774e-4,
        -1.007_551_786_719_574e-4,
        2.515_894_621_936_774e-4,
        -1.427_700_230_954_163e-4,
    ];

    let structure = probe();
    let d3 = D3Dispersion::for_method_with_damping("PBE", D3DampingScheme::Cso, &structure)
        .unwrap()
        .with_cutoff(D3Cutoff::new(40.0, 60.0, 40.0))
        .unwrap();
    let (energy, gradient, sigma) = d3.energy_gradient_sigma(&structure).unwrap();
    assert!((energy - REFERENCE_ENERGY).abs() < 5.0e-14);
    for (&actual, &reference) in gradient.iter().zip(&REFERENCE_GRADIENT) {
        assert!((actual - reference).abs() < 3.0e-13);
    }
    for (&actual, &reference) in sigma.iter().zip(&REFERENCE_SIGMA) {
        assert!((actual - reference).abs() < 3.0e-13);
    }
    let pairwise = d3.pairwise_energies(&structure).unwrap();
    assert!((pairwise.0.sum() + pairwise.1.sum() - energy).abs() < 2.0e-14);

    let step = 1.0e-5;
    for atom in 0..structure.natoms {
        for cartesian in 0..3 {
            let mut plus = structure.clone();
            let mut minus = structure.clone();
            plus.positions[atom][cartesian] += step;
            minus.positions[atom][cartesian] -= step;
            let numerical = (d3.energy(&plus).unwrap() - d3.energy(&minus).unwrap()) / (2.0 * step);
            assert!((gradient[[atom, cartesian]] - numerical).abs() < 3.0e-9);
        }
    }
    for row in 0..3 {
        for column in 0..3 {
            let mut plus = structure.clone();
            let mut minus = structure.clone();
            for atom in 0..structure.natoms {
                plus.positions[atom][row] += step * structure.positions[atom][column];
                minus.positions[atom][row] -= step * structure.positions[atom][column];
            }
            let numerical = (d3.energy(&plus).unwrap() - d3.energy(&minus).unwrap()) / (2.0 * step);
            assert!((sigma[[row, column]] - numerical).abs() < 3.0e-8);
        }
    }
}

#[test]
fn z_matches_tagged_v1_6_0_energy_and_finite_difference() {
    // simple-dftd3 v1.6.0 test_pbed3z_mb39 source oracle.
    const REFERENCE_ENERGY: Real = -6.765_913_258_465_948e-3;
    let structure = mb16_43_39();
    let damping = D3DampingParameters::Z(D3ZParameters::new(1.0, 1.0, 0.0, 200770.0));
    let d3 = D3Dispersion::new_with_damping(damping, &structure)
        .unwrap()
        .with_cutoff(D3Cutoff::new(40.0, 60.0, 40.0))
        .unwrap();
    let (energy, gradient, sigma) = d3.energy_gradient_sigma(&structure).unwrap();
    assert!(
        (energy - REFERENCE_ENERGY).abs() < 5.0e-13,
        "Z energy {energy:.16e} vs {REFERENCE_ENERGY:.16e}"
    );
    let pairwise = d3.pairwise_energies(&structure).unwrap();
    assert!((pairwise.0.sum() + pairwise.1.sum() - energy).abs() < 5.0e-13);

    let step = 1.0e-5;
    for atom in 0..structure.natoms {
        for cartesian in 0..3 {
            let mut plus = structure.clone();
            let mut minus = structure.clone();
            plus.positions[atom][cartesian] += step;
            minus.positions[atom][cartesian] -= step;
            let numerical = (d3.energy(&plus).unwrap() - d3.energy(&minus).unwrap()) / (2.0 * step);
            assert!(
                (gradient[[atom, cartesian]] - numerical).abs() < 3.0e-9,
                "Z gradient {atom}:{cartesian} {} vs {numerical}",
                gradient[[atom, cartesian]]
            );
        }
    }
    for row in 0..3 {
        for column in 0..3 {
            let mut plus = structure.clone();
            let mut minus = structure.clone();
            for atom in 0..structure.natoms {
                plus.positions[atom][row] += step * structure.positions[atom][column];
                minus.positions[atom][row] -= step * structure.positions[atom][column];
            }
            let numerical = (d3.energy(&plus).unwrap() - d3.energy(&minus).unwrap()) / (2.0 * step);
            assert!((sigma[[row, column]] - numerical).abs() < 3.0e-8);
        }
    }
}

#[test]
fn periodic_z_gradient_and_virial_match_finite_difference() {
    const ANGSTROM_TO_BOHR: Real = 1.889_726_124_625_770_2;
    let lattice_length = 12.0 * ANGSTROM_TO_BOHR;
    let structure = Structure::new(
        vec![Element::Carbon, Element::Oxygen],
        vec![
            Point3::origin(),
            Point3::new(1.4, 0.2, 0.1) * ANGSTROM_TO_BOHR,
        ],
    )
    .unwrap()
    .with_lattice(
        Lattice::new(Matrix3::identity() * lattice_length),
        PeriodicBoundary::Bulk,
    );
    let damping = D3DampingParameters::Z(D3ZParameters::new(1.0, 1.0, 0.0, 200770.0));
    let d3 = D3Dispersion::new_with_damping(damping, &structure)
        .unwrap()
        .with_cutoff(D3Cutoff::new(40.0, 60.0, 40.0))
        .unwrap();
    let (_, gradient, sigma) = d3.energy_gradient_sigma(&structure).unwrap();
    let step = 1.0e-5;
    for atom in 0..structure.natoms {
        for cartesian in 0..3 {
            let mut plus = structure.clone();
            let mut minus = structure.clone();
            plus.positions[atom][cartesian] += step;
            minus.positions[atom][cartesian] -= step;
            let numerical = (d3.energy(&plus).unwrap() - d3.energy(&minus).unwrap()) / (2.0 * step);
            assert!(
                (gradient[[atom, cartesian]] - numerical).abs() < 3.0e-9,
                "periodic Z gradient {atom}:{cartesian} {} vs {numerical}",
                gradient[[atom, cartesian]]
            );
        }
    }
    for row in 0..3 {
        for column in 0..3 {
            let mut energies = [0.0; 2];
            for (slot, sign) in energies.iter_mut().zip([-1.0, 1.0]) {
                let mut deformation = Matrix3::identity();
                deformation[(row, column)] += sign * step;
                let mut changed = structure.clone();
                changed.lattice = Some(Lattice::new(
                    deformation * structure.lattice.as_ref().unwrap().vectors,
                ));
                for position in &mut changed.positions {
                    *position = (deformation * position.coords).into();
                }
                *slot = d3.energy(&changed).unwrap();
            }
            let numerical = (energies[1] - energies[0]) / (2.0 * step);
            assert!(
                (sigma[[row, column]] - numerical).abs() < 3.0e-8,
                "periodic Z sigma {row}:{column} {} vs {numerical}",
                sigma[[row, column]]
            );
        }
    }
}

#[test]
fn every_named_damping_parameterization_executes_finitely() {
    let structure = probe();
    let mut count = 0;
    for set in damping_parameter_sets() {
        let d3 = D3Dispersion::new_with_damping(set.parameters, &structure).unwrap();
        let (energy, gradient, sigma) = d3.energy_gradient_sigma(&structure).unwrap();
        assert!(
            energy.is_finite()
                && gradient.iter().all(|value| value.is_finite())
                && sigma.iter().all(|value| value.is_finite()),
            "{} {} produced a nonfinite result",
            set.method,
            set.scheme.name()
        );
        let (pair, atm) = d3.pairwise_energies(&structure).unwrap();
        assert!(
            (pair.sum() + atm.sum() - energy).abs() < 5.0e-13,
            "{} {} pairwise ledger mismatch",
            set.method,
            set.scheme.name()
        );
        count += 1;
    }
    assert_eq!(count, 272);
}

#[test]
fn reference_tables_cover_hydrogen_through_lawrencium() {
    assert_eq!(reference_data::reference_count(1), 2);
    assert_eq!(reference_data::reference_count(103), 7);
    assert_eq!(reference_data::reference_cn(1, 0), 0.9118);
    assert_eq!(reference_data::reference_cn(1, 1), 0.0);
    assert!(reference_data::reference_c6(1, 1, 0, 0) > 0.0);
    assert!(reference_data::reference_c6(103, 103, 6, 6) > 0.0);
}

#[test]
fn atomwise_and_pairwise_ledgers_sum_to_total_energy() {
    let structure = probe();
    let d3 = D3Dispersion::pbe_bj(&structure).unwrap();
    let atomwise = d3.energy_atomwise(&structure).unwrap();
    let total = d3.energy(&structure).unwrap();
    let (two_body, three_body) = d3.pairwise_energies(&structure).unwrap();
    assert!((atomwise.sum() - total).abs() < 1.0e-15);
    assert!((two_body.sum() + three_body.sum() - total).abs() < 2.0e-14);
}

#[test]
fn energy_is_translation_invariant() {
    let structure = probe();
    let displacement = Vector3::new(17.0, -3.5, 8.25);
    let shifted = Structure::new(
        structure.elements.clone(),
        structure
            .positions
            .iter()
            .map(|position| Point3::from(position.coords + displacement))
            .collect(),
    )
    .unwrap();
    let d3 = D3Dispersion::pbe_bj(&structure).unwrap();
    let reference = d3.energy(&structure).unwrap();
    let actual = d3.energy(&shifted).unwrap();
    assert!((actual - reference).abs() < 2.0e-15);
}

#[test]
fn complete_gradient_matches_finite_difference() {
    let structure = probe();
    let d3 = D3Dispersion::pbe_bj(&structure).unwrap();
    let (_, gradient, _) = d3.energy_gradient_sigma(&structure).unwrap();
    let step = 1.0e-5;
    let mut maximum_error = 0.0_f64;
    for atom in 0..structure.natoms {
        for cartesian in 0..3 {
            let mut plus = structure.clone();
            let mut minus = structure.clone();
            plus.positions[atom][cartesian] += step;
            minus.positions[atom][cartesian] -= step;
            let numerical = (d3.energy(&plus).unwrap() - d3.energy(&minus).unwrap()) / (2.0 * step);
            maximum_error = maximum_error.max((gradient[[atom, cartesian]] - numerical).abs());
        }
    }
    assert!(
        maximum_error < 3.0e-9,
        "complete D3 gradient max error {maximum_error:.16e}"
    );
}

#[test]
fn energy_and_derivatives_are_independent_of_charge_and_spin_state() {
    let structure = probe();
    let mut charged = structure.clone();
    charged.total_charge = -2.0;
    charged.num_unpaired = 2;
    let d3 = D3Dispersion::pbe_bj(&structure).unwrap();
    let (reference_energy, reference_gradient, reference_sigma) =
        d3.energy_gradient_sigma(&structure).unwrap();
    let (charged_energy, charged_gradient, charged_sigma) =
        d3.energy_gradient_sigma(&charged).unwrap();

    assert_eq!(reference_energy.to_bits(), charged_energy.to_bits());
    assert_eq!(reference_gradient, charged_gradient);
    assert_eq!(reference_sigma, charged_sigma);
}

#[test]
fn d3_exposes_only_charge_independent_evaluation() {
    let structure = probe();
    let d3 = D3Dispersion::pbe_bj(&structure).unwrap();
    d3.validate_structure(&structure).unwrap();
    assert!(d3.energy(&structure).unwrap().is_finite());
}

fn main_group_oracle_structure() -> Structure {
    const ANGSTROM_TO_BOHR: Real = 1.889_726_124_625_770_2;
    let positions_angstrom = [
        [0.0, 0.0, 0.0],
        [1.4, 0.1, 0.0],
        [-0.7, 1.3, 0.2],
        [0.3, -1.1, 0.6],
    ];
    Structure::new(
        vec![
            Element::Carbon,
            Element::Oxygen,
            Element::Nitrogen,
            Element::Hydrogen,
        ],
        positions_angstrom
            .into_iter()
            .map(|position| {
                Point3::new(
                    position[0] * ANGSTROM_TO_BOHR,
                    position[1] * ANGSTROM_TO_BOHR,
                    position[2] * ANGSTROM_TO_BOHR,
                )
            })
            .collect(),
    )
    .unwrap()
}

fn assert_slice_parity(label: &str, actual: &[Real], expected: &[Real], tolerance: Real) {
    assert_eq!(actual.len(), expected.len(), "{label} length mismatch");
    let maximum = actual
        .iter()
        .zip(expected)
        .map(|(&lhs, &rhs)| (lhs - rhs).abs())
        .fold(0.0_f64, Real::max);
    assert!(
        maximum <= tolerance,
        "{label} max abs error {maximum:.16e} exceeds {tolerance:.1e}"
    );
}

#[test]
fn main_group_matches_simple_dftd3_v1_2_1() {
    // Oracle: simple-dftd3 v1.2.1, commit
    // 3425201769e7c56e98e3831f9bdb7be71cfaec0d, rational PBE-BJ + ATM.
    const EXPECTED_ENERGY: Real = -1.561_655_532_967_652_3e-3;
    const EXPECTED_GRADIENT: [Real; 12] = [
        2.946_066_180_493_797_5e-5,
        -1.036_919_010_236_493_8e-4,
        5.576_595_679_158_873_3e-5,
        3.496_227_691_112_611_1e-5,
        -2.062_126_028_549_930_1e-5,
        -3.384_710_425_039_531_4e-6,
        -5.211_331_137_460_849_8e-5,
        5.913_467_101_332_288_2e-5,
        -2.644_529_825_225_053_6e-6,
        -1.230_962_734_145_558_3e-5,
        6.517_849_029_582_580_8e-5,
        -4.973_671_654_132_415_2e-5,
    ];
    const EXPECTED_VIRIAL: [Real; 9] = [
        1.544_541_521_273_435_1e-4,
        -9.582_893_211_444_379_5e-5,
        -3.365_307_181_190_985_1e-5,
        -9.582_893_211_444_379_5e-5,
        5.889_533_598_838_041_9e-6,
        9.625_136_406_214_738_3e-5,
        -3.365_307_181_190_985_1e-5,
        9.625_136_406_214_738_3e-5,
        -5.739_275_098_020_224_1e-5,
    ];
    const EXPECTED_ADDITIVE: [Real; 16] = [
        0.0,
        -1.625_031_807_971_159_3e-4,
        -2.104_295_696_032_128_1e-4,
        -9.998_265_390_816_878_9e-5,
        -1.625_031_807_971_159_3e-4,
        0.0,
        -1.512_543_485_155_222_7e-4,
        -7.570_342_416_387_144_3e-5,
        -2.104_295_696_032_128_1e-4,
        -1.512_543_485_155_222_7e-4,
        0.0,
        -8.098_753_727_839_129_4e-5,
        -9.998_265_390_816_878_9e-5,
        -7.570_342_416_387_144_3e-5,
        -8.098_753_727_839_129_4e-5,
        0.0,
    ];
    const EXPECTED_NONADDITIVE: [Real; 16] = [
        0.0,
        5.557_404_930_034_118_4e-10,
        -6.794_519_129_628_587_9e-10,
        -3.663_166_368_248_197_1e-10,
        5.557_404_930_034_118_4e-10,
        0.0,
        1.134_891_078_895_315_8e-8,
        1.166_204_606_509_119_7e-8,
        -6.794_519_129_628_587_9e-10,
        1.134_891_078_895_315_8e-8,
        0.0,
        1.042_685_365_912_492_6e-8,
        -3.663_166_368_248_197_1e-10,
        1.166_204_606_509_119_7e-8,
        1.042_685_365_912_492_6e-8,
        0.0,
    ];

    let structure = main_group_oracle_structure();
    let d3 = D3Dispersion::pbe_bj(&structure).unwrap();
    let (energy, gradient, virial) = d3.energy_gradient_sigma(&structure).unwrap();
    let (additive, nonadditive) = d3.pairwise_energies(&structure).unwrap();

    assert!((energy - EXPECTED_ENERGY).abs() <= 2.0e-15);
    assert_slice_parity(
        "main-group gradient",
        gradient.as_slice().unwrap(),
        &EXPECTED_GRADIENT,
        2.0e-13,
    );
    assert_slice_parity(
        "main-group virial",
        virial.as_slice().unwrap(),
        &EXPECTED_VIRIAL,
        2.0e-13,
    );
    assert_slice_parity(
        "main-group additive pairwise",
        additive.as_slice().unwrap(),
        &EXPECTED_ADDITIVE,
        2.0e-15,
    );
    assert_slice_parity(
        "main-group nonadditive pairwise",
        nonadditive.as_slice().unwrap(),
        &EXPECTED_NONADDITIVE,
        2.0e-15,
    );
}

#[cfg(not(target_arch = "wasm32"))]
mod acceptance;
mod oracle;
#[cfg(not(target_arch = "wasm32"))]
mod parallel;
#[cfg(not(target_arch = "wasm32"))]
mod periodic_parallel;
