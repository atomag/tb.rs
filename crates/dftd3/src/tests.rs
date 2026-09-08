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

#[test]
fn pbe_bj_and_cutoff_defaults_match_tblite_source() {
    assert_eq!(D3Parameters::default(), D3Parameters::PBE_BJ);
    assert_eq!(D3Parameters::PBE_BJ.alp, 14.0);
    assert_eq!(D3Cutoff::default(), D3Cutoff::new(25.0, 50.0, 25.0));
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
