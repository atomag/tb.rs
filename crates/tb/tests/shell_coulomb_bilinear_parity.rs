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
    -1.46889918263446101e-3,
    1.65202047949318813e-3,
    6.19610760714358819e-3,
    -7.16610220414821020e-3,
    5.52596411120609074e-3,
    6.13690602683809351e-3,
    1.42124977596649665e-3,
    -2.87923662871626641e-3,
    4.49505940973430902e-4,
    4.66956804814505286e-3,
    5.96687655812222668e-3,
    -4.11879173513557666e-3,
    -6.31396218090688171e-3,
    -1.80699892792895479e-3,
    -9.68246942946616052e-5,
    8.85814574357800255e-3,
    -8.45862559217628457e-3,
    -8.56690314552487411e-3,
    -1.15281698087769408e-2,
    -3.12579462855273743e-2,
    -1.46091418363615208e-2,
    -3.12579462855273743e-2,
    8.12014565361975776e-4,
    2.24083652071467923e-2,
    -1.46091418363615208e-2,
    2.24083652071467923e-2,
    9.20128788603782888e-3,
    3.41145135723460498e-3,
    -3.91316012681721878e-3,
    -3.89391294846559710e-4,
    -3.42319588991893452e-3,
    -1.59319830076442084e-3,
    -1.79533096065913203e-3,
    -1.63377476053954730e-3,
    4.16759641054694971e-3,
    7.81065180831912653e-4,
    2.55480467000600720e-4,
    4.44074679678667763e-4,
    1.38024894589448247e-4,
    2.77760223969364265e-4,
    9.42193789419082535e-4,
    1.28461466063580247e-3,
    1.11227860225391294e-3,
    -4.75064520630608697e-5,
    -1.89824805514715697e-5,
    -1.99967666944308054e-3,
    -6.17226231282535110e-3,
    -1.38700201841476063e-3,
    -6.17226231282535197e-3,
    1.09873694511091070e-2,
    3.90019036044135948e-3,
    -1.38700201841476193e-3,
    3.90019036044136121e-3,
    2.36328673726164153e-3,
    3.41145135723460498e-3,
    -3.91316012681721878e-3,
    -3.89391294846559710e-4,
    -3.42319588991893452e-3,
    -1.59319830076442084e-3,
    -1.79533096065913203e-3,
    -1.63377476053954730e-3,
    4.16759641054694971e-3,
    7.81065180831912653e-4,
    2.55480467000600720e-4,
    4.44074679678667763e-4,
    1.38024894589448247e-4,
    2.77760223969364265e-4,
    9.42193789419082535e-4,
    1.28461466063580247e-3,
    1.11227860225391294e-3,
    -4.75064520630608697e-5,
    -1.89824805514715697e-5,
    -1.99967666944308054e-3,
    -6.17226231282535110e-3,
    -1.38700201841476063e-3,
    -6.17226231282535197e-3,
    1.09873694511091070e-2,
    3.90019036044135948e-3,
    -1.38700201841476193e-3,
    3.90019036044136121e-3,
    2.36328673726164153e-3,
];
// molecular_gexp1_screened (81 values)
const MOLECULAR_GEXP1_SCREENED: &[f64] = &[
    -1.31219361002001445e-3,
    1.48564286443279630e-3,
    5.12648192138855010e-3,
    -5.92978304363560998e-3,
    4.44864987326130945e-3,
    5.05325695588718527e-3,
    1.12371150572986543e-3,
    -2.24037758129109468e-3,
    4.15107004281829403e-4,
    3.79836053089091085e-3,
    5.08054545902909827e-3,
    -3.15576224540807483e-3,
    -5.59115912542575665e-3,
    -1.42328900485403612e-3,
    1.16115196358934831e-4,
    7.91106374246060805e-3,
    -7.35117161057807257e-3,
    -7.55519883250842499e-3,
    -8.26224957792997920e-3,
    -2.77282980862113108e-2,
    -1.37758685282934994e-2,
    -2.77282980862113108e-2,
    1.65749156861884957e-3,
    1.96499715185763334e-2,
    -1.37758685282934994e-2,
    1.96499715185763334e-2,
    9.19694234017136639e-3,
    2.48640364479939778e-3,
    -3.01600658283530769e-3,
    -2.15513018643936080e-4,
    -2.79997322574340301e-3,
    -1.17390102687299188e-3,
    -1.43297603074265937e-3,
    -1.33280175460113439e-3,
    3.31131825967600482e-3,
    6.41649309527544866e-4,
    2.73171068224955854e-4,
    4.22377171252808848e-4,
    1.19040891123146681e-4,
    1.65496643249892807e-4,
    7.40333545330143375e-4,
    1.10326615755275219e-3,
    1.20770362407029009e-3,
    -2.84121366550656878e-4,
    -2.15467308816847585e-4,
    -7.10025926298233842e-4,
    -5.79610440382712522e-3,
    -1.69497614921096905e-3,
    -5.79610440382712349e-3,
    9.13094402927739149e-3,
    3.67912690508773654e-3,
    -1.69497614921096927e-3,
    3.67912690508773567e-3,
    2.39470054605568118e-3,
    2.48640364479939778e-3,
    -3.01600658283530769e-3,
    -2.15513018643936080e-4,
    -2.79997322574340301e-3,
    -1.17390102687299188e-3,
    -1.43297603074265937e-3,
    -1.33280175460113439e-3,
    3.31131825967600482e-3,
    6.41649309527544866e-4,
    2.73171068224955854e-4,
    4.22377171252808848e-4,
    1.19040891123146681e-4,
    1.65496643249892807e-4,
    7.40333545330143375e-4,
    1.10326615755275219e-3,
    1.20770362407029009e-3,
    -2.84121366550656878e-4,
    -2.15467308816847585e-4,
    -7.10025926298233842e-4,
    -5.79610440382712522e-3,
    -1.69497614921096905e-3,
    -5.79610440382712349e-3,
    9.13094402927739149e-3,
    3.67912690508773654e-3,
    -1.69497614921096927e-3,
    3.67912690508773567e-3,
    2.39470054605568118e-3,
];
// periodic_gexp2 (81 values)
const PERIODIC_GEXP2: &[f64] = &[
    -7.13796174561615288e-20,
    1.25168081392592109e-2,
    3.46434747072744574e-3,
    1.85340103016206049e-19,
    -1.68892530692858734e-3,
    -6.82635452392776573e-4,
    5.09006289564791843e-21,
    -1.47370868788976248e-2,
    -9.17677650812991595e-3,
    -3.43916106132123940e-20,
    6.42219659920365395e-4,
    -3.55727267626366811e-3,
    -5.40665908385696396e-20,
    9.24152104175325834e-4,
    1.05654100256533413e-2,
    -3.05923470037690722e-20,
    2.34283228247130892e-3,
    -6.13072859594423949e-4,
    2.91741473153780996e-2,
    3.27822282766618991e-19,
    -2.83093416670760742e-19,
    7.48814622936201879e-19,
    1.81504881192235179e-1,
    7.37010486863358752e-3,
    -3.22232198335115168e-19,
    7.37010486863358925e-3,
    6.00586962586131604e-2,
    6.25630484263429181e-20,
    7.48370301334677851e-4,
    1.34737449946198472e-4,
    4.07945310795788085e-20,
    1.38881871018925809e-3,
    -1.49885671702651853e-4,
    1.09356357310354466e-21,
    -3.28188838412143491e-3,
    -9.87147850133521590e-4,
    -9.84740697651582485e-21,
    1.06134592829696035e-3,
    9.77632706876762833e-4,
    -4.42573022145057402e-20,
    -4.50963635834100186e-5,
    1.28833164594434639e-3,
    -5.03464338877487070e-20,
    1.28449807883951241e-4,
    -1.26366828093113612e-3,
    -5.60058729987687673e-2,
    -1.35739346221163270e-19,
    -1.34603306929634614e-19,
    -2.79508805049988625e-19,
    -1.73623227992196136e-2,
    1.44387566624574939e-3,
    -1.02013463691282148e-19,
    1.44387566624574549e-3,
    -5.07466945555433147e-2,
    6.25630484263429181e-20,
    7.48370301334677851e-4,
    1.34737449946198472e-4,
    4.07945310795788085e-20,
    1.38881871018925809e-3,
    -1.49885671702651853e-4,
    1.09356357310354466e-21,
    -3.28188838412143491e-3,
    -9.87147850133521590e-4,
    -9.84740697651582485e-21,
    1.06134592829696035e-3,
    9.77632706876762833e-4,
    -4.42573022145057402e-20,
    -4.50963635834100186e-5,
    1.28833164594434639e-3,
    -5.03464338877487070e-20,
    1.28449807883951241e-4,
    -1.26366828093113612e-3,
    -5.51667168929201451e-2,
    -1.35739346221163270e-19,
    -1.34603306929634614e-19,
    -2.79508805049988625e-19,
    -1.99680750635002902e-2,
    1.44387566624574939e-3,
    -1.02013463691282148e-19,
    1.44387566624574549e-3,
    -5.33524468198239912e-2,
];
// periodic_gexp1_screened (81 values)
const PERIODIC_GEXP1_SCREENED: &[f64] = &[
    -1.18119810114778401e-19,
    1.03085368173057700e-2,
    2.88574156027624059e-3,
    1.77079445487980085e-19,
    -1.63138416842095713e-3,
    -6.80126999468852814e-4,
    -2.55065479940566687e-20,
    -1.11435902012681030e-2,
    -7.10058145626001405e-3,
    -3.94173311880337873e-20,
    3.67761295750452535e-4,
    -2.68893858965207292e-3,
    2.14282781674030679e-21,
    2.90240538757164193e-4,
    8.10090464731692307e-3,
    3.82141599217763987e-21,
    1.80843571787566901e-3,
    -5.16999162212222144e-4,
    3.48306169372209901e-2,
    -1.07852224981568491e-20,
    -1.39450634120980511e-19,
    -6.89106034978919546e-20,
    1.65204116078027929e-1,
    7.32908541405434197e-3,
    -1.15412946507769712e-20,
    7.32908541405434370e-3,
    6.36913049411848842e-2,
    -1.29235937336588465e-19,
    7.00390654913604638e-4,
    1.27065908780239583e-4,
    1.47704063696318836e-20,
    1.08511608583685922e-3,
    -1.29931546592196512e-4,
    3.34101337777067686e-20,
    -2.68375974662195520e-3,
    -9.50159584137295508e-4,
    1.60146040464116285e-19,
    9.42177698398241137e-4,
    8.29840337709693418e-4,
    -9.17876907258193224e-20,
    -3.37207570417871099e-5,
    9.96319614484799483e-4,
    1.26970474512134827e-20,
    -1.02039354849644260e-5,
    -8.73134730245241357e-4,
    -4.76784476644047106e-2,
    4.59036908971060728e-20,
    5.62365042528079972e-20,
    -2.07776704334678030e-20,
    -1.86097746565159448e-2,
    9.72075631397421522e-4,
    3.64805466289426021e-20,
    9.72075631397419787e-4,
    -4.66067949340383397e-2,
    -1.29235937336588465e-19,
    7.00390654913604638e-4,
    1.27065908780239583e-4,
    1.47704063696318836e-20,
    1.08511608583685922e-3,
    -1.29931546592196512e-4,
    3.34101337777067686e-20,
    -2.68375974662195520e-3,
    -9.50159584137295508e-4,
    1.60146040464116285e-19,
    9.42177698398241137e-4,
    8.29840337709693418e-4,
    -9.17876907258193224e-20,
    -3.37207570417871099e-5,
    9.96319614484799483e-4,
    1.26970474512134827e-20,
    -1.02039354849644260e-5,
    -8.73134730245241357e-4,
    -4.74949139598173642e-2,
    4.59036908971060728e-20,
    5.62365042528079972e-20,
    -2.07776704334678030e-20,
    -2.13339163032017116e-2,
    9.72075631397421522e-4,
    3.64805466289426021e-20,
    9.72075631397419787e-4,
    -4.93309365807241135e-2,
];
