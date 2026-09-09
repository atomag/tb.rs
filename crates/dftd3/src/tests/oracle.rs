use super::*;

const ANGSTROM_TO_BOHR: Real = 1.889_726_124_625_770_2;

fn structure_from_angstrom(elements: Vec<Element>, positions_angstrom: &[[Real; 3]]) -> Structure {
    Structure::new(
        elements,
        positions_angstrom
            .iter()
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

#[test]
fn lawrencium_matches_simple_dftd3_v1_2_1() {
    // Oracle: simple-dftd3 v1.2.1, commit
    // 3425201769e7c56e98e3831f9bdb7be71cfaec0d, rational PBE-BJ + ATM.
    const EXPECTED_ENERGY: Real = -1.902_966_828_882_043_2e-3;
    const EXPECTED_GRADIENT: [Real; 12] = [
        -6.829_644_770_284_161_1e-6,
        -2.982_922_786_327_440_2e-6,
        -1.615_814_710_612_713_9e-5,
        9.737_574_851_927_531_2e-5,
        -3.356_840_164_381_784_2e-6,
        -2.768_539_720_939_120_9e-5,
        -9.365_256_002_936_706_8e-5,
        7.979_609_818_162_471_6e-5,
        7.266_485_052_143_439_3e-6,
        3.106_456_280_375_932_3e-6,
        -7.345_633_523_091_547_8e-5,
        3.657_705_926_337_490_7e-5,
    ];
    const EXPECTED_VIRIAL: [Real; 9] = [
        6.732_314_007_205_858_8e-4,
        -3.095_510_537_378_360_4e-4,
        -1.011_363_881_594_811_8e-4,
        -3.095_510_537_378_360_4e-4,
        4.928_924_067_499_686_5e-4,
        -9.110_778_101_361_263_6e-5,
        -1.011_363_881_594_811_8e-4,
        -9.110_778_101_361_262_3e-5,
        9.198_891_722_726_445_2e-5,
    ];
    const EXPECTED_ADDITIVE: [Real; 16] = [
        0.0,
        -2.498_579_964_668_964_4e-4,
        -3.967_403_243_411_430_5e-4,
        -1.680_565_500_627_347_6e-4,
        -2.498_579_964_668_964_4e-4,
        0.0,
        -5.022_582_718_294_153_6e-5,
        -5.749_917_534_711_328_0e-5,
        -3.967_403_243_411_430_5e-4,
        -5.022_582_718_294_153_6e-5,
        0.0,
        -2.949_726_859_887_952_3e-5,
        -1.680_565_500_627_347_6e-4,
        -5.749_917_534_711_328_0e-5,
        -2.949_726_859_887_952_3e-5,
        0.0,
    ];
    const EXPECTED_NONADDITIVE: [Real; 16] = [
        0.0,
        4.272_487_016_566_697_1e-9,
        -3.010_681_504_100_633_1e-8,
        -3.420_743_048_539_566_0e-9,
        4.272_487_016_566_697_1e-9,
        0.0,
        1.346_632_626_109_131_3e-7,
        1.613_493_346_033_799_1e-7,
        -3.010_681_504_100_633_1e-8,
        1.346_632_626_109_131_3e-7,
        0.0,
        1.269_700_325_458_069_0e-7,
        -3.420_743_048_539_566_0e-9,
        1.613_493_346_033_799_1e-7,
        1.269_700_325_458_069_0e-7,
        0.0,
    ];

    let structure = structure_from_angstrom(
        vec![
            Element::Lawrencium,
            Element::Oxygen,
            Element::Carbon,
            Element::Hydrogen,
        ],
        &[
            [0.0, 0.0, 0.0],
            [2.2, 0.1, -0.2],
            [-1.5, 1.8, 0.4],
            [0.5, -1.6, 1.1],
        ],
    );
    let d3 = D3Dispersion::pbe_bj(&structure).unwrap();
    let (energy, gradient, virial) = d3.energy_gradient_sigma(&structure).unwrap();
    let (additive, nonadditive) = d3.pairwise_energies(&structure).unwrap();

    let energy_error = (energy - EXPECTED_ENERGY).abs();
    assert!(
        energy_error <= 4.0e-15,
        "Lawrencium energy actual={energy:.17e} expected={EXPECTED_ENERGY:.17e} error={energy_error:.17e}"
    );
    assert_slice_parity(
        "Lawrencium gradient",
        gradient.as_slice().unwrap(),
        &EXPECTED_GRADIENT,
        3.0e-13,
    );
    assert_slice_parity(
        "Lawrencium virial",
        virial.as_slice().unwrap(),
        &EXPECTED_VIRIAL,
        3.0e-13,
    );
    assert_slice_parity(
        "Lawrencium additive pairwise",
        additive.as_slice().unwrap(),
        &EXPECTED_ADDITIVE,
        3.0e-15,
    );
    assert_slice_parity(
        "Lawrencium nonadditive pairwise",
        nonadditive.as_slice().unwrap(),
        &EXPECTED_NONADDITIVE,
        3.0e-15,
    );
}

#[test]
fn periodic_cell_matches_simple_dftd3_v1_2_1() {
    // Oracle: simple-dftd3 v1.2.1, commit
    // 3425201769e7c56e98e3831f9bdb7be71cfaec0d, rational PBE-BJ + ATM.
    const EXPECTED_ENERGY: Real = -4.133_011_458_205_098_9e-4;
    const EXPECTED_GRADIENT: [Real; 6] = [
        -1.453_109_027_385_302_1e-6,
        -2.464_018_272_222_743_6e-7,
        -1.234_701_903_169_893_0e-7,
        1.453_109_027_385_302_1e-6,
        2.464_018_272_222_743_6e-7,
        1.234_701_903_169_893_6e-7,
    ];
    const EXPECTED_VIRIAL: [Real; 9] = [
        1.328_086_897_142_323_1e-5,
        4.381_075_415_494_991_0e-7,
        2.193_808_336_613_422_0e-7,
        4.381_075_415_494_993_1e-7,
        5.392_711_380_042_849_1e-6,
        3.500_779_176_243_208_5e-8,
        2.193_808_336_613_424_1e-7,
        3.500_779_176_243_205_9e-8,
        5.274_963_189_786_872_9e-6,
    ];
    const EXPECTED_ADDITIVE: [Real; 4] = [
        -1.346_189_221_077_526_1e-6,
        -2.057_662_405_538_939_1e-4,
        -2.057_662_405_538_939_1e-4,
        -3.960_477_178_050_169_7e-7,
    ];
    const EXPECTED_NONADDITIVE: [Real; 4] = [
        -4.831_393_169_804_956_2e-9,
        -9.248_936_302_116_219_4e-9,
        -9.248_936_302_116_219_4e-9,
        -3.098_508_067_826_482_6e-9,
    ];

    let lattice_length = 12.0 * ANGSTROM_TO_BOHR;
    let structure = structure_from_angstrom(
        vec![Element::Carbon, Element::Oxygen],
        &[[0.0, 0.0, 0.0], [1.4, 0.2, 0.1]],
    )
    .with_lattice(
        Lattice::new(Matrix3::identity() * lattice_length),
        PeriodicBoundary::Bulk,
    );
    // The standalone v1.2.1 CLI defaults to CN/two-body/ATM cutoffs 40/60/40 bohr.
    // `D3Cutoff::default()` intentionally remains tblite's 25/50/25-bohr override.
    let d3 = D3Dispersion::pbe_bj(&structure)
        .unwrap()
        .with_cutoff(D3Cutoff::new(40.0, 60.0, 40.0))
        .unwrap();
    let (energy, gradient, virial) = d3.energy_gradient_sigma(&structure).unwrap();
    let (additive, nonadditive) = d3.pairwise_energies(&structure).unwrap();

    let energy_error = (energy - EXPECTED_ENERGY).abs();
    assert!(
        energy_error <= 3.0e-15,
        "periodic energy actual={energy:.17e} expected={EXPECTED_ENERGY:.17e} error={energy_error:.17e}"
    );
    assert_slice_parity(
        "periodic gradient",
        gradient.as_slice().unwrap(),
        &EXPECTED_GRADIENT,
        3.0e-13,
    );
    assert_slice_parity(
        "periodic virial",
        virial.as_slice().unwrap(),
        &EXPECTED_VIRIAL,
        3.0e-13,
    );
    assert_slice_parity(
        "periodic additive pairwise",
        additive.as_slice().unwrap(),
        &EXPECTED_ADDITIVE,
        3.0e-15,
    );
    assert_slice_parity(
        "periodic nonadditive pairwise",
        nonadditive.as_slice().unwrap(),
        &EXPECTED_NONADDITIVE,
        3.0e-15,
    );
}

#[test]
fn periodic_non_rational_damping_matches_simple_dftd3_v1_2_1() {
    // Fresh standalone simple-dftd3 v1.2.1 CLI references on this exact POSCAR,
    // with the CLI's 40/60/40-bohr cutoffs and ATM enabled.
    let references = [
        (
            D3DampingScheme::Zero,
            -5.223_767_496_460_136e-6,
            [
                5.899_016_840_664_705e-6,
                8.039_077_887_657_049e-7,
                4.016_846_686_194_024_5e-7,
                -5.899_016_840_664_705e-6,
                -8.039_077_887_657_05e-7,
                -4.016_846_686_194_024e-7,
            ],
            [
                -6.188_205_870_532_352e-6,
                -2.340_524_682_651_559e-6,
                -1.169_935_390_704_477e-6,
                -2.340_524_682_651_559e-6,
                4.979_882_123_935_178e-6,
                -1.634_669_318_879_134e-7,
                -1.169_935_390_704_477e-6,
                -1.634_669_318_879_133_8e-7,
                5.159_889_028_500_745e-6,
            ],
        ),
        (
            D3DampingScheme::ModifiedZero,
            -1.290_422_184_036_939_2e-3,
            [
                -1.067_881_798_976_981_7e-3,
                -1.525_930_823_673_386_6e-4,
                -7.629_680_868_134_253e-5,
                1.067_881_798_976_981_7e-3,
                1.525_930_823_673_386_6e-4,
                7.629_680_868_134_253e-5,
            ],
            [
                2.834_309_583_546_978_2e-3,
                4.034_911_642_383_888e-4,
                2.017_459_048_305_753_8e-4,
                4.034_911_642_383_888e-4,
                6.271_011_235_693_433e-5,
                2.882_446_210_765_081e-5,
                2.017_459_048_305_753_8e-4,
                2.882_446_210_765_081e-5,
                1.940_923_877_190_119_7e-5,
            ],
        ),
        (
            D3DampingScheme::OptimizedPower,
            -8.953_879_395_334_639e-6,
            [
                1.347_912_442_828_174_6e-5,
                1.887_313_116_510_606_8e-6,
                9.433_908_402_124_555e-7,
                -1.347_912_442_828_174_6e-5,
                -1.887_313_116_510_606_8e-6,
                -9.433_908_402_124_555e-7,
            ],
            [
                -2.712_212_698_252_395e-5,
                -5.202_272_780_972_454e-6,
                -2.600_817_837_303_324e-6,
                -5.202_272_780_972_455e-6,
                3.835_613_157_159_708e-6,
                -3.679_723_338_276_267_6e-7,
                -2.600_817_837_303_325e-6,
                -3.679_723_338_276_267_6e-7,
                4.324_596_945_009_586e-6,
            ],
        ),
    ];

    let lattice_length = 12.0 * ANGSTROM_TO_BOHR;
    let structure = structure_from_angstrom(
        vec![Element::Carbon, Element::Oxygen],
        &[[0.0, 0.0, 0.0], [1.4, 0.2, 0.1]],
    )
    .with_lattice(
        Lattice::new(Matrix3::identity() * lattice_length),
        PeriodicBoundary::Bulk,
    );

    for (scheme, expected_energy, expected_gradient, expected_virial) in references {
        let d3 = D3Dispersion::for_method_with_damping("PBE", scheme, &structure)
            .unwrap()
            .with_cutoff(D3Cutoff::new(40.0, 60.0, 40.0))
            .unwrap();
        let (energy, gradient, virial) = d3.energy_gradient_sigma(&structure).unwrap();
        let energy_error = (energy - expected_energy).abs();
        assert!(
            energy_error <= 5.0e-14,
            "periodic {} energy actual={energy:.17e} expected={expected_energy:.17e} error={energy_error:.17e}",
            scheme.name()
        );
        assert_slice_parity(
            scheme.name(),
            gradient.as_slice().unwrap(),
            &expected_gradient,
            3.0e-13,
        );
        assert_slice_parity(
            scheme.name(),
            virial.as_slice().unwrap(),
            &expected_virial,
            3.0e-13,
        );
        let pairwise = d3.pairwise_energies(&structure).unwrap();
        assert!((pairwise.0.sum() + pairwise.1.sum() - energy).abs() < 5.0e-14);
    }
}

#[test]
fn periodic_cso_matches_tagged_simple_dftd3_v1_6_0() {
    const EXPECTED_ENERGY: Real = -4.680_071_499_510_178_5e-4;
    const EXPECTED_GRADIENT: [Real; 6] = [
        -4.351_328_549_719_301e-6,
        -6.425_035_731_901_618e-7,
        -3.213_964_082_545_901_5e-7,
        4.351_328_549_719_301e-6,
        6.425_035_731_901_618e-7,
        3.213_964_082_545_901_5e-7,
    ];
    const EXPECTED_VIRIAL: [Real; 9] = [
        2.062_943_968_854_133_6e-5,
        1.537_449_824_663_571_3e-6,
        7.690_474_942_014_552e-7,
        1.537_449_824_663_570_5e-6,
        5.285_956_580_354_137e-6,
        1.134_813_156_365_615_5e-7,
        7.690_474_942_014_548e-7,
        1.134_813_156_365_616e-7,
        5.051_581_797_461_209e-6,
    ];

    let lattice_length = 12.0 * ANGSTROM_TO_BOHR;
    let structure = structure_from_angstrom(
        vec![Element::Carbon, Element::Oxygen],
        &[[0.0, 0.0, 0.0], [1.4, 0.2, 0.1]],
    )
    .with_lattice(
        Lattice::new(Matrix3::identity() * lattice_length),
        PeriodicBoundary::Bulk,
    );
    let d3 = D3Dispersion::for_method_with_damping("PBE", D3DampingScheme::Cso, &structure)
        .unwrap()
        .with_cutoff(D3Cutoff::new(40.0, 60.0, 40.0))
        .unwrap();
    let (energy, gradient, virial) = d3.energy_gradient_sigma(&structure).unwrap();
    assert!((energy - EXPECTED_ENERGY).abs() < 5.0e-14);
    assert_slice_parity(
        "periodic CSO gradient",
        gradient.as_slice().unwrap(),
        &EXPECTED_GRADIENT,
        3.0e-13,
    );
    assert_slice_parity(
        "periodic CSO virial",
        virial.as_slice().unwrap(),
        &EXPECTED_VIRIAL,
        3.0e-13,
    );
    let pairwise = d3.pairwise_energies(&structure).unwrap();
    assert!((pairwise.0.sum() + pairwise.1.sum() - energy).abs() < 5.0e-14);
}

#[test]
fn tblite_default_cutoffs_match_simple_dftd3_v1_2_1() {
    // Oracle: direct simple-dftd3 v1.2.1 module call with
    // realspace_cutoff(cn=25, disp2=50, disp3=25), matching tblite exactly.
    const EXPECTED_ENERGY: Real = -4.130_861_880_838_156_7e-4;
    const EXPECTED_GRADIENT: [Real; 6] = [
        -1.166_357_233_563_177_1e-6,
        -1.757_421_988_137_270_2e-7,
        -8.814_806_185_366_421e-8,
        1.166_357_233_563_177_1e-6,
        1.757_421_988_137_270_2e-7,
        8.814_806_185_366_421e-8,
    ];
    const EXPECTED_VIRIAL: [Real; 9] = [
        1.206_947_392_732_181_6e-5,
        3.409_701_327_567_299_4e-7,
        1.708_754_744_411_815_6e-7,
        3.409_701_327_567_300_4e-7,
        5.176_649_683_766_678e-6,
        2.551_116_568_941_658_2e-8,
        1.708_754_744_411_816e-7,
        2.551_116_568_941_661e-8,
        5.069_258_958_250_665e-6,
    ];
    const EXPECTED_ADDITIVE: [Real; 4] = [
        -1.297_762_711_619_373_4e-6,
        -2.057_475_626_530_160_5e-4,
        -2.057_475_626_530_160_5e-4,
        -3.816_813_201_759_471_5e-7,
    ];
    const EXPECTED_NONADDITIVE: [Real; 4] = [
        1.907_676_433_088_795_2e-8,
        2.946_041_800_394_954_7e-8,
        2.946_041_800_394_954_7e-8,
        1.038_365_367_306_159_9e-8,
    ];

    let lattice_length = 12.0 * ANGSTROM_TO_BOHR;
    let structure = structure_from_angstrom(
        vec![Element::Carbon, Element::Oxygen],
        &[[0.0, 0.0, 0.0], [1.4, 0.2, 0.1]],
    )
    .with_lattice(
        Lattice::new(Matrix3::identity() * lattice_length),
        PeriodicBoundary::Bulk,
    );
    let d3 = D3Dispersion::pbe_bj(&structure).unwrap();
    assert_eq!(d3.cutoff(), D3Cutoff::new(25.0, 50.0, 25.0));
    let (energy, gradient, virial) = d3.energy_gradient_sigma(&structure).unwrap();
    let (additive, nonadditive) = d3.pairwise_energies(&structure).unwrap();

    let energy_error = (energy - EXPECTED_ENERGY).abs();
    assert!(
        energy_error <= 3.0e-15,
        "tblite-cutoff energy actual={energy:.17e} expected={EXPECTED_ENERGY:.17e} error={energy_error:.17e}"
    );
    assert_slice_parity(
        "tblite-cutoff gradient",
        gradient.as_slice().unwrap(),
        &EXPECTED_GRADIENT,
        3.0e-13,
    );
    assert_slice_parity(
        "tblite-cutoff virial",
        virial.as_slice().unwrap(),
        &EXPECTED_VIRIAL,
        3.0e-13,
    );
    assert_slice_parity(
        "tblite-cutoff additive pairwise",
        additive.as_slice().unwrap(),
        &EXPECTED_ADDITIVE,
        3.0e-15,
    );
    assert_slice_parity(
        "tblite-cutoff nonadditive pairwise",
        nonadditive.as_slice().unwrap(),
        &EXPECTED_NONADDITIVE,
        3.0e-15,
    );
}
