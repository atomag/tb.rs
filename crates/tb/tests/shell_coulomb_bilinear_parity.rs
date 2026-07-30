//! Numerical regression net for the shell Coulomb fixed-charge and bilinear
//! gradient/sigma kernels.
//!
//! The expected values in this file were captured from the implementation at
//! commit `b0dcdb42`, which evaluated the bilinear form through the
//! polarization identity `L A' R = (L+R)A'(L+R) - L A' L - R A' R` and removed
//! the atom-diagonal blocks with one full sweep per atom.  Any later
//! reorganization of that kernel must reproduce these numbers.
//!
//! Coverage:
//!   * molecular (0d) direct-space kernel, `gexp = 2` without Hubbard screening
//!     (GFN2 semantics) and `gexp = 1` with screening (g-xTB TB1/TB2 semantics),
//!   * periodic (3d) Ewald kernel for both parameter sets,
//!   * `fixed_charge_gradient_sigma` and both settings of
//!     `exclude_same_atom_blocks`.

use mctc::io::{read_structure, CoordinateUnit, Element, Structure};
use nalgebra::Point3;
use ndarray::Array1;
use std::path::PathBuf;
use tb::coulomb::{EffectiveCoulomb, ShellCoulombCache};
use tb::xtb::calculator::XtbCalculator;

/// g-xTB TB2 Hubbard screening constant (`GXTB_TB2_SCREENING_KX`).
const SCREENING_KX: f64 = 0.294621155;

/// Deterministic, binary-exact pseudo random shell charges.
///
/// The generator only uses integer arithmetic and a power-of-two division, so
/// the produced values are bit-identical on every platform.
fn pseudo_charges(n: usize, seed: u64, scale: f64, shift: f64) -> Array1<f64> {
    let mut state = seed;
    let mut out = Array1::zeros(n);
    for value in out.iter_mut() {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = (state >> 11) & ((1u64 << 26) - 1);
        let unit = bits as f64 / (1u64 << 26) as f64;
        *value = scale * (unit - 0.5) + shift;
    }
    out
}

fn molecular_fixture() -> Structure {
    // A deliberately asymmetric multi-element molecule (Bohr coordinates) so
    // that every atom pair carries a distinct distance and a distinct
    // shell-block shape (H: 1 shell, heavy: 2-3 shells).
    Structure::new(
        vec![
            Element::Carbon,
            Element::Nitrogen,
            Element::Oxygen,
            Element::Hydrogen,
            Element::Hydrogen,
            Element::Fluorine,
        ],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(2.61, 0.13, -0.24),
            Point3::new(-1.07, 2.35, 0.41),
            Point3::new(-1.31, -1.02, 1.63),
            Point3::new(3.42, 1.87, 1.05),
            Point3::new(4.11, -1.93, -2.02),
        ],
    )
    .expect("molecular fixture")
}

fn periodic_fixture() -> Structure {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("../../tests/parity_systems/TiO2_rutile.poscar");
    read_structure(&path, None, CoordinateUnit::Angstrom).expect("TiO2 rutile fixture")
}

/// Rewrite a GFN2-derived model into the g-xTB Coulomb parameterization
/// (`gexp = 1`, exponential Hubbard screening) while keeping the same Hubbard
/// tensor, so the screened branch of the kernel is exercised as well.
fn screened_model(model: &EffectiveCoulomb) -> EffectiveCoulomb {
    let mut screened = model.clone();
    screened.charge.gexp = 1.0;
    screened.charge.hubbard_screening = Some(SCREENING_KX);
    screened
}

/// Flatten every observable of the three public entry points into one vector.
fn case_values(
    structure: &Structure,
    model: &EffectiveCoulomb,
    basis: &tb::basis::BasisSet,
) -> Vec<f64> {
    let nsh = basis.nsh;
    let q = pseudo_charges(nsh, 0x5eed_0001, 0.6, -0.05);
    let left = pseudo_charges(nsh, 0x5eed_0002, 0.5, 0.03);
    let right = pseudo_charges(nsh, 0x5eed_0003, 0.4, -0.02);

    let mut cache = ShellCoulombCache::new(model, structure, basis).expect("cache");
    let mut out = Vec::new();

    let (grad, sigma) = cache
        .fixed_charge_gradient_sigma(model, structure, basis, &q)
        .expect("fixed charge gradient");
    out.extend(grad.iter().copied());
    out.extend(sigma.iter().copied());

    for exclude in [false, true] {
        let (grad, sigma) = cache
            .bilinear_fixed_charge_gradient_sigma(model, structure, basis, &left, &right, exclude)
            .expect("bilinear gradient");
        out.extend(grad.iter().copied());
        out.extend(sigma.iter().copied());
    }

    out
}

fn all_cases() -> Vec<(&'static str, Vec<f64>)> {
    let molecule = molecular_fixture();
    let mol_calc = XtbCalculator::new_gfn2(&molecule).expect("gfn2 molecular calculator");
    let mol_basis = mol_calc.basis.clone();

    let crystal = periodic_fixture();
    let pbc_calc = XtbCalculator::new_gfn2(&crystal).expect("gfn2 periodic calculator");
    let pbc_basis = pbc_calc.basis.clone();

    vec![
        (
            "molecular_gexp2",
            case_values(&molecule, &mol_calc.coulomb, &mol_basis),
        ),
        (
            "molecular_gexp1_screened",
            case_values(&molecule, &screened_model(&mol_calc.coulomb), &mol_basis),
        ),
        (
            "periodic_gexp2",
            case_values(&crystal, &pbc_calc.coulomb, &pbc_basis),
        ),
        (
            "periodic_gexp1_screened",
            case_values(&crystal, &screened_model(&pbc_calc.coulomb), &pbc_basis),
        ),
    ]
}

/// Helper used once to produce the hardcoded tables below.
/// `cargo test -p tb --test shell_coulomb_bilinear_parity -- --ignored --nocapture`
#[test]
#[ignore = "reference capture helper"]
fn dump_reference_values() {
    for (name, values) in all_cases() {
        println!("// {name} ({} values)", values.len());
        println!("const {}: &[f64] = &[", name.to_uppercase());
        for value in &values {
            println!("    {value:.17e},");
        }
        println!("];");
    }
}

fn expected_for(name: &str) -> &'static [f64] {
    match name {
        "molecular_gexp2" => MOLECULAR_GEXP2,
        "molecular_gexp1_screened" => MOLECULAR_GEXP1_SCREENED,
        "periodic_gexp2" => PERIODIC_GEXP2,
        "periodic_gexp1_screened" => PERIODIC_GEXP1_SCREENED,
        other => panic!("unknown case {other}"),
    }
}

#[test]
fn shell_coulomb_gradient_kernels_match_captured_reference() {
    for (name, values) in all_cases() {
        let expected = expected_for(name);
        assert_eq!(
            values.len(),
            expected.len(),
            "{name}: value count changed ({} vs {})",
            values.len(),
            expected.len()
        );
        let scale = expected
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()))
            .max(1.0e-8);
        for (idx, (actual, want)) in values.iter().zip(expected.iter()).enumerate() {
            let deviation = (actual - want).abs();
            assert!(
                deviation <= 1.0e-12 * scale,
                "{name}[{idx}]: got {actual:.17e}, want {want:.17e}, \
                 absolute deviation {deviation:.3e} exceeds {:.3e}",
                1.0e-12 * scale
            );
        }
    }
}

/// In a molecular (non-periodic) system the atom-diagonal shell block of the
/// Coulomb matrix is the bare Hubbard average, which does not depend on the
/// nuclear positions.  Its Cartesian derivative therefore vanishes identically
/// and `exclude_same_atom_blocks` must be a no-op.
#[test]
fn molecular_same_atom_exclusion_is_a_no_op() {
    let molecule = molecular_fixture();
    let calc = XtbCalculator::new_gfn2(&molecule).expect("calculator");
    let basis = calc.basis.clone();
    for model in [calc.coulomb.clone(), screened_model(&calc.coulomb)] {
        let left = pseudo_charges(basis.nsh, 0x5eed_0002, 0.5, 0.03);
        let right = pseudo_charges(basis.nsh, 0x5eed_0003, 0.4, -0.02);
        let mut cache = ShellCoulombCache::new(&model, &molecule, &basis).expect("cache");
        let (grad_keep, sigma_keep) = cache
            .bilinear_fixed_charge_gradient_sigma(&model, &molecule, &basis, &left, &right, false)
            .expect("bilinear");
        let (grad_drop, sigma_drop) = cache
            .bilinear_fixed_charge_gradient_sigma(&model, &molecule, &basis, &left, &right, true)
            .expect("bilinear");
        for (lhs, rhs) in grad_keep.iter().zip(grad_drop.iter()) {
            assert!(
                (lhs - rhs).abs() <= 1.0e-14 * (1.0 + lhs.abs()),
                "0d gradient changed by same-atom exclusion: {lhs:.17e} vs {rhs:.17e}"
            );
        }
        for (lhs, rhs) in sigma_keep.iter().zip(sigma_drop.iter()) {
            assert!(
                (lhs - rhs).abs() <= 1.0e-14 * (1.0 + lhs.abs()),
                "0d sigma changed by same-atom exclusion: {lhs:.17e} vs {rhs:.17e}"
            );
        }
    }
}

/// The bilinear derivative must equal the symmetrized polarization of the
/// quadratic derivative: `D(l, r) = D(l+r) - D(l) - D(r)`.  This is the
/// defining property of the entry point and is checked independently of the
/// captured tables.
#[test]
fn bilinear_form_matches_polarization_of_the_quadratic_form() {
    let molecule = molecular_fixture();
    let calc = XtbCalculator::new_gfn2(&molecule).expect("calculator");
    let basis = calc.basis.clone();
    for model in [calc.coulomb.clone(), screened_model(&calc.coulomb)] {
        let left = pseudo_charges(basis.nsh, 0x5eed_0011, 0.5, 0.03);
        let right = pseudo_charges(basis.nsh, 0x5eed_0012, 0.4, -0.02);
        let mut sum = left.clone();
        sum += &right;

        let mut cache = ShellCoulombCache::new(&model, &molecule, &basis).expect("cache");
        let (g_sum, s_sum) = cache
            .fixed_charge_gradient_sigma(&model, &molecule, &basis, &sum)
            .expect("quadratic");
        let (g_left, s_left) = cache
            .fixed_charge_gradient_sigma(&model, &molecule, &basis, &left)
            .expect("quadratic");
        let (g_right, s_right) = cache
            .fixed_charge_gradient_sigma(&model, &molecule, &basis, &right)
            .expect("quadratic");
        let (g_bil, s_bil) = cache
            .bilinear_fixed_charge_gradient_sigma(&model, &molecule, &basis, &left, &right, false)
            .expect("bilinear");

        let scale = g_sum
            .iter()
            .fold(0.0_f64, |acc, v| acc.max(v.abs()))
            .max(1.0e-8);
        for idx in 0..g_bil.len() {
            let want = g_sum.as_slice().unwrap()[idx]
                - g_left.as_slice().unwrap()[idx]
                - g_right.as_slice().unwrap()[idx];
            let got = g_bil.as_slice().unwrap()[idx];
            assert!(
                (got - want).abs() <= 1.0e-12 * scale,
                "gradient polarization mismatch at {idx}: {got:.17e} vs {want:.17e}"
            );
        }
        let sscale = s_sum
            .iter()
            .fold(0.0_f64, |acc, v| acc.max(v.abs()))
            .max(1.0e-8);
        for idx in 0..s_bil.len() {
            let want = s_sum.as_slice().unwrap()[idx]
                - s_left.as_slice().unwrap()[idx]
                - s_right.as_slice().unwrap()[idx];
            let got = s_bil.as_slice().unwrap()[idx];
            assert!(
                (got - want).abs() <= 1.0e-12 * sscale,
                "sigma polarization mismatch at {idx}: {got:.17e} vs {want:.17e}"
            );
        }
    }
}

// molecular_gexp2 (81 values)
const MOLECULAR_GEXP2: &[f64] = &[
    -1.468_899_182_634_461e-3,
    1.652_020_479_493_188_1e-3,
    6.196_107_607_143_588e-3,
    -7.166_102_204_148_21e-3,
    5.525_964_111_206_091e-3,
    6.136_906_026_838_093_5e-3,
    1.421_249_775_966_496_6e-3,
    -2.879_236_628_716_266_4e-3,
    4.495_059_409_734_309e-4,
    4.669_568_048_145_053e-3,
    5.966_876_558_122_227e-3,
    -4.118_791_735_135_577e-3,
    -6.313_962_180_906_882e-3,
    -1.806_998_927_928_954_8e-3,
    -9.682_469_429_466_16e-5,
    8.858_145_743_578_003e-3,
    -8.458_625_592_176_285e-3,
    -8.566_903_145_524_874e-3,
    -1.152_816_980_877_694e-2,
    -3.125_794_628_552_737_4e-2,
    -1.460_914_183_636_152e-2,
    -3.125_794_628_552_737_4e-2,
    8.120_145_653_619_758e-4,
    2.240_836_520_714_679_2e-2,
    -1.460_914_183_636_152e-2,
    2.240_836_520_714_679_2e-2,
    9.201_287_886_037_829e-3,
    3.411_451_357_234_605e-3,
    -3.913_160_126_817_219e-3,
    -3.893_912_948_465_597e-4,
    -3.423_195_889_918_934_5e-3,
    -1.593_198_300_764_420_8e-3,
    -1.795_330_960_659_132e-3,
    -1.633_774_760_539_547_3e-3,
    4.167_596_410_546_95e-3,
    7.810_651_808_319_127e-4,
    2.554_804_670_006_007e-4,
    4.440_746_796_786_677_6e-4,
    1.380_248_945_894_482_5e-4,
    2.777_602_239_693_642_6e-4,
    9.421_937_894_190_825e-4,
    1.284_614_660_635_802_5e-3,
    1.112_278_602_253_913e-3,
    -4.750_645_206_306_087e-5,
    -1.898_248_055_147_157e-5,
    -1.999_676_669_443_080_5e-3,
    -6.172_262_312_825_351e-3,
    -1.387_002_018_414_760_6e-3,
    -6.172_262_312_825_352e-3,
    1.098_736_945_110_910_7e-2,
    3.900_190_360_441_359_5e-3,
    -1.387_002_018_414_762e-3,
    3.900_190_360_441_361e-3,
    2.363_286_737_261_641_5e-3,
    3.411_451_357_234_605e-3,
    -3.913_160_126_817_219e-3,
    -3.893_912_948_465_597e-4,
    -3.423_195_889_918_934_5e-3,
    -1.593_198_300_764_420_8e-3,
    -1.795_330_960_659_132e-3,
    -1.633_774_760_539_547_3e-3,
    4.167_596_410_546_95e-3,
    7.810_651_808_319_127e-4,
    2.554_804_670_006_007e-4,
    4.440_746_796_786_677_6e-4,
    1.380_248_945_894_482_5e-4,
    2.777_602_239_693_642_6e-4,
    9.421_937_894_190_825e-4,
    1.284_614_660_635_802_5e-3,
    1.112_278_602_253_913e-3,
    -4.750_645_206_306_087e-5,
    -1.898_248_055_147_157e-5,
    -1.999_676_669_443_080_5e-3,
    -6.172_262_312_825_351e-3,
    -1.387_002_018_414_760_6e-3,
    -6.172_262_312_825_352e-3,
    1.098_736_945_110_910_7e-2,
    3.900_190_360_441_359_5e-3,
    -1.387_002_018_414_762e-3,
    3.900_190_360_441_361e-3,
    2.363_286_737_261_641_5e-3,
];
// molecular_gexp1_screened (81 values)
const MOLECULAR_GEXP1_SCREENED: &[f64] = &[
    -1.312_193_610_020_014_4e-3,
    1.485_642_864_432_796_3e-3,
    5.126_481_921_388_55e-3,
    -5.929_783_043_635_61e-3,
    4.448_649_873_261_309_5e-3,
    5.053_256_955_887_185e-3,
    1.123_711_505_729_865_4e-3,
    -2.240_377_581_291_094_7e-3,
    4.151_070_042_818_294e-4,
    3.798_360_530_890_911e-3,
    5.080_545_459_029_098e-3,
    -3.155_762_245_408_075e-3,
    -5.591_159_125_425_757e-3,
    -1.423_289_004_854_036_1e-3,
    1.161_151_963_589_348_3e-4,
    7.911_063_742_460_608e-3,
    -7.351_171_610_578_073e-3,
    -7.555_198_832_508_425e-3,
    -8.262_249_577_929_98e-3,
    -2.772_829_808_621_131e-2,
    -1.377_586_852_829_35e-2,
    -2.772_829_808_621_131e-2,
    1.657_491_568_618_849_6e-3,
    1.964_997_151_857_633_3e-2,
    -1.377_586_852_829_35e-2,
    1.964_997_151_857_633_3e-2,
    9.196_942_340_171_366e-3,
    2.486_403_644_799_397_8e-3,
    -3.016_006_582_835_307_7e-3,
    -2.155_130_186_439_360_8e-4,
    -2.799_973_225_743_403e-3,
    -1.173_901_026_872_991_9e-3,
    -1.432_976_030_742_659_4e-3,
    -1.332_801_754_601_134_4e-3,
    3.311_318_259_676_005e-3,
    6.416_493_095_275_449e-4,
    2.731_710_682_249_558_5e-4,
    4.223_771_712_528_088_5e-4,
    1.190_408_911_231_466_8e-4,
    1.654_966_432_498_928e-4,
    7.403_335_453_301_434e-4,
    1.103_266_157_552_752_2e-3,
    1.207_703_624_070_29e-3,
    -2.841_213_665_506_569e-4,
    -2.154_673_088_168_475_8e-4,
    -7.100_259_262_982_338e-4,
    -5.796_104_403_827_125e-3,
    -1.694_976_149_210_969e-3,
    -5.796_104_403_827_123_5e-3,
    9.130_944_029_277_391e-3,
    3.679_126_905_087_736_5e-3,
    -1.694_976_149_210_969_3e-3,
    3.679_126_905_087_735_7e-3,
    2.394_700_546_055_681e-3,
    2.486_403_644_799_397_8e-3,
    -3.016_006_582_835_307_7e-3,
    -2.155_130_186_439_360_8e-4,
    -2.799_973_225_743_403e-3,
    -1.173_901_026_872_991_9e-3,
    -1.432_976_030_742_659_4e-3,
    -1.332_801_754_601_134_4e-3,
    3.311_318_259_676_005e-3,
    6.416_493_095_275_449e-4,
    2.731_710_682_249_558_5e-4,
    4.223_771_712_528_088_5e-4,
    1.190_408_911_231_466_8e-4,
    1.654_966_432_498_928e-4,
    7.403_335_453_301_434e-4,
    1.103_266_157_552_752_2e-3,
    1.207_703_624_070_29e-3,
    -2.841_213_665_506_569e-4,
    -2.154_673_088_168_475_8e-4,
    -7.100_259_262_982_338e-4,
    -5.796_104_403_827_125e-3,
    -1.694_976_149_210_969e-3,
    -5.796_104_403_827_123_5e-3,
    9.130_944_029_277_391e-3,
    3.679_126_905_087_736_5e-3,
    -1.694_976_149_210_969_3e-3,
    3.679_126_905_087_735_7e-3,
    2.394_700_546_055_681e-3,
];
// periodic_gexp2 (81 values)
const PERIODIC_GEXP2: &[f64] = &[
    -7.137_961_745_616_153e-20,
    1.251_680_813_925_921e-2,
    3.464_347_470_727_445_7e-3,
    1.853_401_030_162_060_5e-19,
    -1.688_925_306_928_587_3e-3,
    -6.826_354_523_927_766e-4,
    5.090_062_895_647_918_4e-21,
    -1.473_708_687_889_762_5e-2,
    -9.176_776_508_129_916e-3,
    -3.439_161_061_321_239_4e-20,
    6.422_196_599_203_654e-4,
    -3.557_272_676_263_668e-3,
    -5.406_659_083_856_964e-20,
    9.241_521_041_753_258e-4,
    1.056_541_002_565_334_1e-2,
    -3.059_234_700_376_907e-20,
    2.342_832_282_471_309e-3,
    -6.130_728_595_944_24e-4,
    2.917_414_731_537_81e-2,
    3.278_222_827_666_19e-19,
    -2.830_934_166_707_607_4e-19,
    7.488_146_229_362_019e-19,
    1.815_048_811_922_351_8e-1,
    7.370_104_868_633_587_5e-3,
    -3.222_321_983_351_151_7e-19,
    7.370_104_868_633_589e-3,
    6.005_869_625_861_316e-2,
    6.256_304_842_634_292e-20,
    7.483_703_013_346_779e-4,
    1.347_374_499_461_984_7e-4,
    4.079_453_107_957_881e-20,
    1.388_818_710_189_258e-3,
    -1.498_856_717_026_518_5e-4,
    1.093_563_573_103_544_7e-21,
    -3.281_888_384_121_435e-3,
    -9.871_478_501_335_216e-4,
    -9.847_406_976_515_825e-21,
    1.061_345_928_296_960_3e-3,
    9.776_327_068_767_628e-4,
    -4.425_730_221_450_574e-20,
    -4.509_636_358_341_002e-5,
    1.288_331_645_944_346_4e-3,
    -5.034_643_388_774_871e-20,
    1.284_498_078_839_512_4e-4,
    -1.263_668_280_931_136_1e-3,
    -5.600_587_299_876_877e-2,
    -1.357_393_462_211_632_7e-19,
    -1.346_033_069_296_346_1e-19,
    -2.795_088_050_499_886_2e-19,
    -1.736_232_279_921_961_4e-2,
    1.443_875_666_245_749_4e-3,
    -1.020_134_636_912_821_5e-19,
    1.443_875_666_245_745_5e-3,
    -5.074_669_455_554_331_5e-2,
    6.256_304_842_634_292e-20,
    7.483_703_013_346_779e-4,
    1.347_374_499_461_984_7e-4,
    4.079_453_107_957_881e-20,
    1.388_818_710_189_258e-3,
    -1.498_856_717_026_518_5e-4,
    1.093_563_573_103_544_7e-21,
    -3.281_888_384_121_435e-3,
    -9.871_478_501_335_216e-4,
    -9.847_406_976_515_825e-21,
    1.061_345_928_296_960_3e-3,
    9.776_327_068_767_628e-4,
    -4.425_730_221_450_574e-20,
    -4.509_636_358_341_002e-5,
    1.288_331_645_944_346_4e-3,
    -5.034_643_388_774_871e-20,
    1.284_498_078_839_512_4e-4,
    -1.263_668_280_931_136_1e-3,
    -5.516_671_689_292_014_5e-2,
    -1.357_393_462_211_632_7e-19,
    -1.346_033_069_296_346_1e-19,
    -2.795_088_050_499_886_2e-19,
    -1.996_807_506_350_029e-2,
    1.443_875_666_245_749_4e-3,
    -1.020_134_636_912_821_5e-19,
    1.443_875_666_245_745_5e-3,
    -5.335_244_681_982_399e-2,
];
// periodic_gexp1_screened (81 values)
const PERIODIC_GEXP1_SCREENED: &[f64] = &[
    -1.181_198_101_147_784e-19,
    1.030_853_681_730_577e-2,
    2.885_741_560_276_240_6e-3,
    1.770_794_454_879_800_8e-19,
    -1.631_384_168_420_957_1e-3,
    -6.801_269_994_688_528e-4,
    -2.550_654_799_405_667e-20,
    -1.114_359_020_126_810_3e-2,
    -7.100_581_456_260_014e-3,
    -3.941_733_118_803_379e-20,
    3.677_612_957_504_525_3e-4,
    -2.688_938_589_652_073e-3,
    2.142_827_816_740_306_8e-21,
    2.902_405_387_571_642e-4,
    8.100_904_647_316_923e-3,
    3.821_415_992_177_64e-21,
    1.808_435_717_875_669e-3,
    -5.169_991_622_122_221e-4,
    3.483_061_693_722_099e-2,
    -1.078_522_249_815_684_9e-20,
    -1.394_506_341_209_805e-19,
    -6.891_060_349_789_195e-20,
    1.652_041_160_780_279_3e-1,
    7.329_085_414_054_342e-3,
    -1.154_129_465_077_697_1e-20,
    7.329_085_414_054_344e-3,
    6.369_130_494_118_488e-2,
    -1.292_359_373_365_884_6e-19,
    7.003_906_549_136_046e-4,
    1.270_659_087_802_395_8e-4,
    1.477_040_636_963_188_4e-20,
    1.085_116_085_836_859_2e-3,
    -1.299_315_465_921_965e-4,
    3.341_013_377_770_677e-20,
    -2.683_759_746_621_955e-3,
    -9.501_595_841_372_955e-4,
    1.601_460_404_641_162_8e-19,
    9.421_776_983_982_411e-4,
    8.298_403_377_096_934e-4,
    -9.178_769_072_581_932e-20,
    -3.372_075_704_178_711e-5,
    9.963_196_144_847_995e-4,
    1.269_704_745_121_348_3e-20,
    -1.020_393_548_496_442_6e-5,
    -8.731_347_302_452_414e-4,
    -4.767_844_766_440_471e-2,
    4.590_369_089_710_607e-20,
    5.623_650_425_280_8e-20,
    -2.077_767_043_346_780_3e-20,
    -1.860_977_465_651_594_5e-2,
    9.720_756_313_974_215e-4,
    3.648_054_662_894_26e-20,
    9.720_756_313_974_198e-4,
    -4.660_679_493_403_834e-2,
    -1.292_359_373_365_884_6e-19,
    7.003_906_549_136_046e-4,
    1.270_659_087_802_395_8e-4,
    1.477_040_636_963_188_4e-20,
    1.085_116_085_836_859_2e-3,
    -1.299_315_465_921_965e-4,
    3.341_013_377_770_677e-20,
    -2.683_759_746_621_955e-3,
    -9.501_595_841_372_955e-4,
    1.601_460_404_641_162_8e-19,
    9.421_776_983_982_411e-4,
    8.298_403_377_096_934e-4,
    -9.178_769_072_581_932e-20,
    -3.372_075_704_178_711e-5,
    9.963_196_144_847_995e-4,
    1.269_704_745_121_348_3e-20,
    -1.020_393_548_496_442_6e-5,
    -8.731_347_302_452_414e-4,
    -4.749_491_395_981_736_4e-2,
    4.590_369_089_710_607e-20,
    5.623_650_425_280_8e-20,
    -2.077_767_043_346_780_3e-20,
    -2.133_391_630_320_171e-2,
    9.720_756_313_974_215e-4,
    3.648_054_662_894_26e-20,
    9.720_756_313_974_198e-4,
    -4.933_093_658_072_411_3e-2,
];
