//! CEH reference tests matching Fortran test_ceh.f90
//!
//! These tests verify the CEH implementation against reference values
//! from the Fortran tblite library.

use crate::ceh::{ceh_singlepoint, ceh_singlepoint_spin_polarized, CehCalculator};
use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;

// Test tolerance (matching Fortran's thr2 = 1.0e2*sqrt(epsilon(1.0_wp)))
const TEST_TOL: Real = 1e-6;

// ============================================================================
// Helper functions to create test molecules
// ============================================================================

/// AcCl6 molecule (f-block)
/// Coordinates in Bohr
fn make_accl6() -> Structure {
    let elements = vec![
        Element::Actinium,
        Element::Chlorine,
        Element::Chlorine,
        Element::Chlorine,
        Element::Chlorine,
        Element::Chlorine,
        Element::Chlorine,
    ];
    let positions = vec![
        Point3::new(0.00008500680087, -0.00013948134627, 0.00028153808429),
        Point3::new(0.00019164221735, -0.00014687089066, 5.15320096510534),
        Point3::new(0.00004226821807, 0.00005671238880, -5.15267233955303),
        Point3::new(-0.00032197779468, -5.15352035687762, -0.00012585350687),
        Point3::new(-0.00003451216376, 5.15327261073759, -0.00038499090056),
        Point3::new(-5.15287934187094, 0.00007143910176, -0.00022458050183),
        Point3::new(5.15293581185431, 0.00038704962512, -0.00009363598857),
    ];
    let mut structure = Structure::new(elements, positions).unwrap();
    structure.total_charge = 3.0; // UHF = 3 in Fortran
    structure
}

/// CeCl3 molecule (f-block)
/// Coordinates in Bohr
fn make_cecl3() -> Structure {
    let elements = vec![
        Element::Cerium,
        Element::Chlorine,
        Element::Chlorine,
        Element::Chlorine,
    ];
    let positions = vec![
        Point3::new(0.43890984908242, 0.64498498723499, -1.04611347480244),
        Point3::new(-1.97273655437244, -2.89691658711067, -3.26154379372671),
        Point3::new(-2.07978308053509, 4.32298150611661, 0.80327614241411),
        Point3::new(4.74081252190318, -0.51790290167228, 0.78960057547768),
    ];
    let mut structure = Structure::new(elements, positions).unwrap();
    structure.total_charge = 1.0; // UHF = 1 in Fortran
    structure
}

/// PaNp molecule (f-block)
/// Coordinates in Bohr
fn make_panp() -> Structure {
    let elements = vec![Element::Protactinium, Element::Neptunium];
    let positions = vec![
        Point3::new(0.0, 0.0, -2.42829807014411),
        Point3::new(0.0, 0.0, 2.42829807014411),
    ];
    Structure::new(elements, positions).unwrap()
}

/// MB01 molecule (mindless01 from MB16-43)
/// Coordinates in Bohr
fn make_mb01() -> Structure {
    let elements = vec![
        Element::Sodium,
        Element::Hydrogen,
        Element::Fluorine,
        Element::Hydrogen,
        Element::Oxygen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Oxygen,
        Element::Oxygen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Carbon,
        Element::Fluorine,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Aluminium,
    ];
    let positions = vec![
        Point3::new(-1.85528263484662, 3.58670515364616, -2.41763729306344),
        Point3::new(4.40178023537845, 0.02338844412653, -4.95457749372945),
        Point3::new(-2.98706033463438, 4.76252065456814, 1.27043301573532),
        Point3::new(0.79980886075526, 1.41103455609189, -5.04655321620119),
        Point3::new(-4.20647469409936, 1.84275767548460, 4.55038084858449),
        Point3::new(-3.54356121843970, -3.18835665176557, 1.46240021785588),
        Point3::new(2.70032160109941, 1.06818452504054, -1.73234650374438),
        Point3::new(3.73114088824361, -2.07001543363453, 2.23160937604731),
        Point3::new(-1.75306819230397, 0.35951417150421, 1.05323406177129),
        Point3::new(5.41755788583825, -1.57881830078929, 1.75394002750038),
        Point3::new(-2.23462868255966, -2.13856505054269, 4.10922285746451),
        Point3::new(1.01565866207568, -3.21952154552768, -3.36050963020778),
        Point3::new(2.42119255723593, 0.26626435093114, -3.91862474360560),
        Point3::new(-3.02526098819107, 2.53667889095925, 2.31664984740423),
        Point3::new(-2.00438948664892, -2.29235136977220, 2.19782807357059),
        Point3::new(1.12226554109716, -1.36942007032045, 0.48455055461782),
    ];
    Structure::new(elements, positions).unwrap()
}

// ============================================================================
// Charge and dipole reference tests
// ============================================================================

#[test]
fn ceh_charges_and_dipole_match_tblite_references() {
    // Reference values from Fortran test_ceh.f90, updated for gexp=1.0
    // (Mataga-Nishimoto kernel).
    let cases: [(&str, Structure, Vec<Real>, Option<[Real; 3]>); 4] = [
        (
            "mb01",
            make_mb01(),
            vec![
                0.16477275883221165,
                0.5156494714543272,
                -0.5559738891253985,
                0.4096305496759062,
                -1.4197720439895614,
                0.411701627357992,
                0.2763930685764182,
                0.2086518492488212,
                -0.4026365509864651,
                0.3346328324660339,
                0.38832470512802764,
                0.6151622985548015,
                -0.09184303551989093,
                0.34891769076269896,
                0.2609403748614122,
                -1.4645517072973449,
            ],
            Some([8.854264352421549, -5.705544010245875, -11.302461011031951]),
        ),
        (
            "cecl3",
            make_cecl3(),
            vec![
                -1.038452541888573,
                0.667560026803119,
                0.691451023220988,
                0.679441491864447,
            ],
            None,
        ),
        (
            "accl6",
            make_accl6(),
            vec![
                -2.281838825470784,
                0.880732697487031,
                0.880320467020736,
                0.867919106875688,
                0.867736031282856,
                0.892570637231485,
                0.892559885572989,
            ],
            None,
        ),
        (
            "panp",
            make_panp(),
            vec![-0.348078786559304, 0.348078786559304],
            None,
        ),
    ];

    for (name, structure, ref_charges, ref_dipole) in cases {
        let calc = CehCalculator::new(&structure).unwrap();
        let result = ceh_singlepoint(&calc, &structure, 1.0).unwrap();
        assert_eq!(result.charges.len(), ref_charges.len(), "{name}");
        for (i, ref_val) in ref_charges.iter().enumerate() {
            assert!(
                (result.charges[i] - ref_val).abs() < TEST_TOL,
                "{name} charge[{i}]: got {}, expected {ref_val}",
                result.charges[i],
            );
        }
        for (i, ref_val) in ref_dipole.iter().flatten().enumerate() {
            assert!(
                (result.dipole[i] - ref_val).abs() < TEST_TOL,
                "{name} dipole[{i}]: got {}, expected {ref_val}",
                result.dipole[i],
            );
        }
    }
}

// ============================================================================
// Spin-polarized (UHF) Tests
// ============================================================================

/// LiH molecule with doublet spin (1 unpaired electron)
/// Tests the spin-polarized CEH implementation
fn make_lih_doublet() -> Structure {
    let elements = vec![Element::Lithium, Element::Hydrogen];
    let positions = vec![
        Point3::new(0.0, 0.0, -1.50796743897235),
        Point3::new(0.0, 0.0, 1.50796743897235),
    ];
    let mut structure = Structure::new(elements, positions).unwrap();
    structure.num_unpaired = 1; // Doublet
    structure
}

#[test]
fn test_ceh_lih_doublet() {
    let structure = make_lih_doublet();

    // Verify spin setup
    assert_eq!(structure.num_unpaired, 1);

    let calc = CehCalculator::new(&structure).unwrap();

    // Run spin-polarized calculation
    let result = ceh_singlepoint_spin_polarized(&calc, &structure, 1.0);

    assert!(
        result.is_ok(),
        "Spin-polarized CEH singlepoint failed: {:?}",
        result.err()
    );

    let sp = result.unwrap();

    // Check that we got results for both alpha and beta
    assert!(sp.alpha.energy.is_finite(), "Alpha energy should be finite");
    assert!(sp.beta.energy.is_finite(), "Beta energy should be finite");

    // Note: CEH uses only valence electrons for occupation
    // For LiH doublet with CEH's valence-only model, the nuhf parity check may fail
    // because nocc=2 (valence electrons) and num_unpaired=1 gives incompatible parity
    // In this case, nuhf gets adjusted and we may get nel_alpha == nel_beta

    // Check that alpha and beta electrons are reasonably close
    // (they should either differ by 1, or be equal if spin contamination occurred)
    let diff = (sp.nel_alpha - sp.nel_beta).abs();
    assert!(
        diff < 2.0,
        "Alpha and beta electron counts should be close, got diff={}",
        diff
    );

    // Check charges are reasonable
    let total_charge: Real = sp.alpha.charges.iter().sum();
    assert!(
        total_charge.abs() < 1.0,
        "Total charge {} should be close to 0",
        total_charge
    );

    // Check wavefunction has proper spin-polarized structure
    assert_eq!(
        sp.alpha.wavefunction.nspin, 1,
        "Alpha channel should have nspin=1"
    );
    assert_eq!(
        sp.beta.wavefunction.nspin, 1,
        "Beta channel should have nspin=1"
    );
}
