//! Mirror of `ref/tblite/test/unit/test_dispersion.f90`.

use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::Array1;
use tb::container::ContainerCache;
use tb::disp::d4::{
    gxtb_d4srev_runtime_terms, D4Dispersion, D4DispersionModel, D4QMod, RationalDampingParameters,
    GXTB_BINARY_D4_A1, GXTB_BINARY_D4_A2, GXTB_BINARY_D4_ALP, GXTB_BINARY_D4_CUTOFF_CN,
    GXTB_BINARY_D4_CUTOFF_DISP2, GXTB_BINARY_D4_CUTOFF_DISP3, GXTB_BINARY_D4_S6, GXTB_BINARY_D4_S8,
    GXTB_BINARY_D4_S9, GXTB_PAPER_D4_ATM_SCALE, GXTB_PAPER_D4_DAMPING, GXTB_PAPER_D4_PAIR_SCALE,
};
use tb::electronic::ElectronicState;

const THR: Real = 128.0 * Real::EPSILON;
const THR2: Real = 1.4901161193847656e-8;

fn test_e(mol: &Structure, disp: &D4Dispersion, qat: &[Real], r#ref: Real) {
    let mut wfn = ElectronicState::default();
    let mut cache = ContainerCache::new();

    wfn.qat = vec![Array1::from_vec(qat.to_vec())];
    disp.update(mol, &mut cache).unwrap();

    let energy = disp.non_scf_energy(mol, &mut cache).unwrap()
        + disp.scf_energy(mol, &mut cache, &wfn).unwrap();
    assert!(
        (energy - r#ref).abs() <= THR,
        "Energy does not match reference: got {energy:.16e}, ref {reference:.16e}",
        reference = r#ref
    );
}

fn test_p(mol: &Structure, disp: &D4Dispersion, qat: &[Real]) {
    let mut wfn = ElectronicState::default();
    let mut cache = ContainerCache::new();
    let step = 1.0e-4;

    wfn.qat = vec![Array1::from_vec(qat.to_vec())];
    disp.update(mol, &mut cache).unwrap();

    let mut finite_difference = Array1::zeros(mol.natoms);
    for atom in 0..mol.natoms {
        wfn.qat[0][atom] += step;
        let right = disp.scf_energy(mol, &mut cache, &wfn).unwrap();
        wfn.qat[0][atom] -= 2.0 * step;
        let left = disp.scf_energy(mol, &mut cache, &wfn).unwrap();
        wfn.qat[0][atom] += step;
        finite_difference[atom] = 0.5 * (right - left) / step;
    }

    let potential = disp.scf_potential(mol, &mut cache, &wfn).unwrap();
    for atom in 0..mol.natoms {
        assert!(
            (potential[atom] - finite_difference[atom]).abs() <= THR2,
            "Potential does not match at atom {atom}: got {:.16e}, finite-diff {:.16e}, delta {:.16e}",
            potential[atom],
            finite_difference[atom],
            potential[atom] - finite_difference[atom]
        );
    }
}

fn new_structure(sym: &[&str], xyz: &[[Real; 3]]) -> Structure {
    let elements = sym
        .iter()
        .map(|symbol| Element::from_symbol(symbol).unwrap())
        .collect();
    let positions = xyz
        .iter()
        .map(|coord| Point3::new(coord[0], coord[1], coord[2]))
        .collect();
    Structure::new(elements, positions).unwrap()
}

fn get_structure(collection: &str, name: &str) -> Structure {
    assert_eq!(collection, "MB16-43");
    match name {
        "01" => mindless01(),
        "02" => mindless02(),
        "03" => mindless03(),
        "04" => mindless04(),
        _ => panic!("unknown MB16-43 structure {name}"),
    }
}

#[test]
fn revised_smooth_constructor_preserves_explicit_damping_and_cutoffs() {
    let mol = new_structure(&["H", "O"], &[[0.0, 0.0, 0.0], [1.8, 0.0, 0.0]]);
    let requested = RationalDampingParameters {
        s6: 1.0,
        s8: 2.0,
        s9: 0.0,
        a1: 0.4,
        a2: 0.0,
        alp: 16.0,
    };
    let d4srev = D4Dispersion::revised_smooth(&mol, requested);

    assert_eq!(d4srev.damping(), requested);
    assert_eq!(d4srev.cutoff().cn, 30.0);
    match d4srev.model() {
        D4DispersionModel::D4SRev(model) => {
            assert_eq!(model.ncoup, mol.natoms);
            assert_eq!(model.unique_vec, vec![1, 8]);
            assert_eq!(model.ref_count, vec![2, 4]);
        }
        other => panic!("expected D4S-rev model, got {other:?}"),
    }
}

#[test]
fn equation_level_gxtb_constructor_uses_published_damping() {
    let mol = new_structure(&["H", "O"], &[[0.0, 0.0, 0.0], [1.8, 0.0, 0.0]]);
    let d4srev = D4Dispersion::revised_smooth(&mol, GXTB_PAPER_D4_DAMPING);

    assert_eq!(d4srev.damping(), GXTB_PAPER_D4_DAMPING);
    assert_eq!(d4srev.cutoff().cn, 30.0);
    assert_eq!(d4srev.cutoff().disp2, 50.0);
    assert_eq!(d4srev.cutoff().disp3, 25.0);
    match d4srev.model() {
        D4DispersionModel::D4SRev(model) => {
            assert_eq!(model.ncoup, mol.natoms);
            assert_eq!(model.unique_vec, vec![1, 8]);
            assert_eq!(model.ref_count, vec![2, 4]);
        }
        other => panic!("expected g-xTB D4S-rev model, got {other:?}"),
    }
}

#[test]
fn released_gxtb_constructor_uses_observed_model_and_parameters() {
    let mol = new_structure(&["H", "O"], &[[0.0, 0.0, 0.0], [1.8, 0.0, 0.0]]);
    let d4 = D4Dispersion::from_released_gxtb(&mol);
    let damping = d4.damping();
    let cutoff = d4.cutoff();

    assert_eq!(damping.s6, GXTB_BINARY_D4_S6);
    assert_eq!(damping.s8, GXTB_BINARY_D4_S8);
    assert_eq!(damping.s9, GXTB_BINARY_D4_S9);
    assert_eq!(damping.a1, GXTB_BINARY_D4_A1);
    assert_eq!(damping.a2, GXTB_BINARY_D4_A2);
    assert_eq!(damping.alp, GXTB_BINARY_D4_ALP);
    assert_eq!(cutoff.cn, GXTB_BINARY_D4_CUTOFF_CN);
    assert_eq!(cutoff.disp2, GXTB_BINARY_D4_CUTOFF_DISP2);
    assert_eq!(cutoff.disp3, GXTB_BINARY_D4_CUTOFF_DISP3);
    match d4.model() {
        D4DispersionModel::D4SRev(model) => {
            assert_eq!(model.ref_count.len(), mol.natoms);
            assert_eq!(model.ncoup, mol.natoms);
        }
        other => panic!("expected released g-xTB D4S-rev model, got {other:?}"),
    }
}

#[test]
fn equation_level_runtime_terms_are_all_active() {
    let runtime_terms = gxtb_d4srev_runtime_terms();

    assert_eq!(runtime_terms.len(), 2);
    assert_eq!(runtime_terms[0].name, "d4srev_eq161_two_body");
    assert_eq!(runtime_terms[0].equation, "g-xTB SI Eq. 161");
    assert_eq!(runtime_terms[0].scale, GXTB_PAPER_D4_PAIR_SCALE);
    assert!(runtime_terms[0].reason.contains("equation-level"));
    assert_eq!(runtime_terms[1].name, "d4srev_eq161_atm");
    assert_eq!(runtime_terms[1].equation, "g-xTB SI Eq. 161");
    assert_eq!(runtime_terms[1].scale, GXTB_PAPER_D4_ATM_SCALE);
    assert!(runtime_terms[1].reason.contains("equation-level"));
}

fn mindless01() -> Structure {
    let sym = [
        "Na", "H", "O", "H", "F", "H", "H", "O", "N", "H", "H", "Cl", "B", "B", "N", "Al",
    ];
    let xyz = [
        [-1.85528263484662, 3.58670515364616, -2.41763729306344],
        [4.40178023537845, 0.02338844412653, -4.95457749372945],
        [-2.98706033463438, 4.76252065456814, 1.27043301573532],
        [0.79980886075526, 1.41103455609189, -5.04655321620119],
        [-4.20647469409936, 1.84275767548460, 4.55038084858449],
        [-3.54356121843970, -3.18835665176557, 1.46240021785588],
        [2.70032160109941, 1.06818452504054, -1.73234650374438],
        [3.73114088824361, -2.07001543363453, 2.23160937604731],
        [-1.75306819230397, 0.35951417150421, 1.05323406177129],
        [5.41755788583825, -1.57881830078929, 1.75394002750038],
        [-2.23462868255966, -2.13856505054269, 4.10922285746451],
        [1.01565866207568, -3.21952154552768, -3.36050963020778],
        [2.42119255723593, 0.26626435093114, -3.91862474360560],
        [-3.02526098819107, 2.53667889095925, 2.31664984740423],
        [-2.00438948664892, -2.29235136977220, 2.19782807357059],
        [1.12226554109716, -1.36942007032045, 0.48455055461782],
    ];
    new_structure(&sym, &xyz)
}

fn mindless02() -> Structure {
    let sym = [
        "H", "S", "B", "O", "Mg", "H", "H", "H", "Si", "H", "B", "Li", "F", "H", "H", "S",
    ];
    let xyz = [
        [-1.79537625851198, -3.77866422935275, -1.07883558363403],
        [-2.68278833302782, 0.38892666265890, 1.66214865238427],
        [0.11484649791305, 1.48857933226955, 3.65660396510375],
        [-1.07998879593946, -0.16259121615748, -4.55703065871422],
        [0.60302832999383, 4.08816149622342, -0.02589373148029],
        [-1.22534089315880, -1.79981382478068, -3.70773173318592],
        [-1.33460982049866, -4.24819082475503, 2.72791902701083],
        [-0.16278082578516, 2.41267994179303, 5.69030695190570],
        [2.87802444057103, -0.33120525058830, 1.88311373530297],
        [0.68489327931487, 0.32790204044961, -4.20547693710673],
        [-1.20919773588330, -2.87253762561437, 0.94064204223101],
        [-3.25572604597922, 2.21241092990940, -2.86715549314771],
        [-1.83147468262373, 5.20527293771933, -2.26976270603341],
        [4.90885865772880, -1.92576561961811, 2.99069919443735],
        [1.26806242248758, -2.60409341782411, 0.55162805282247],
        [4.11956976339902, 1.59892866766766, -1.39117477789609],
    ];
    let mut mol = new_structure(&sym, &xyz);
    mol.num_unpaired = 1;
    mol
}

fn mindless03() -> Structure {
    let sym = [
        "C", "O", "H", "Li", "Mg", "Al", "C", "H", "H", "H", "F", "S", "C", "H", "Na", "H",
    ];
    let xyz = [
        [-0.02148551327524, -0.67161751504297, -4.75078512817560],
        [1.37792545875526, -3.24818416423144, 3.83896600631495],
        [-2.23986953822894, 1.64550402751694, 3.42773272178522],
        [-0.87622711432790, -2.74068400827752, 1.43723692979592],
        [1.29492470653815, 1.86470311043681, -1.04536500695239],
        [-3.65768365013010, 0.45437052179208, -1.41566056087159],
        [-0.23245910487384, -1.83274112101585, -2.43395808606122],
        [0.30373451850419, -3.84228931776777, -2.44882782867802],
        [-3.36159503902161, 4.20056392581975, 1.63352684198071],
        [0.49372989648081, -1.56245253044952, -6.53610501083288],
        [4.38566058812996, 1.86127331114460, 0.56178822055152],
        [-1.17545963764009, 2.49456345795141, -4.90195191215762],
        [-1.86623614216854, 2.76329843590746, 1.71572598870213],
        [1.02361259176985, -4.24377370348987, 5.32418288889440],
        [4.71194535010347, -1.03648125005561, 3.35573062118779],
        [-0.16051737061546, 3.89394681976155, 2.23776331451663],
    ];
    new_structure(&sym, &xyz)
}

fn mindless04() -> Structure {
    let sym = [
        "H", "B", "H", "F", "B", "H", "H", "Si", "H", "H", "C", "Al", "Si", "O", "H", "B",
    ];
    let xyz = [
        [-1.34544890768411, 2.85946545334720, 3.11183388215396],
        [-0.36293929605305, 4.15983774640545, 1.36413101934678],
        [-3.36268280924844, 4.92951597114402, -3.59085684882314],
        [3.78143178536443, -4.97181356229699, 1.59003443639387],
        [3.44227417874042, -3.46504338606415, 3.62082644591507],
        [1.88917586252014, 3.42088101960529, 1.28872629783483],
        [-0.32747529934233, -4.29711514977711, -3.55330460209973],
        [-3.58768360829779, -1.39509759062952, -1.10396714572410],
        [-0.39440896193088, 6.31837673143592, 1.99105318714945],
        [4.34376903295874, -4.12502353873667, 5.57829602371555],
        [-1.39570266622309, -2.60410756418652, -4.03149806979915],
        [0.21788515354592, 0.28610741675369, 1.29731097788136],
        [-2.00000183598828, 3.04473467156937, -2.00578147078785],
        [2.12833842504876, -1.30141517432227, 3.38069910888504],
        [-2.48411958079522, -2.81581487156584, -5.76829803496286],
        [-0.54241147261516, -0.04348817268188, -3.16920520707912],
    ];
    new_structure(&sym, &xyz)
}

#[test]
fn test_e_d4_mb01() {
    let qat = [
        4.07331798531438,
        2.56451650429167,
        2.97676954448882,
        2.88833112759592,
        2.59127476011008,
        2.63750279425510,
        3.56149571036025,
        2.89090958281373,
        4.53815592283277,
        2.46342847720303,
        2.72707461251522,
        3.52933932564532,
        3.66934919146868,
        3.66697827876019,
        3.37809284756764,
        4.57932013403544,
    ];

    let mol = get_structure("MB16-43", "01");
    let disp = D4Dispersion::standard(
        &mol,
        RationalDampingParameters {
            s6: 1.0,
            s8: 0.95948085,
            s9: 1.0,
            a1: 0.38574991,
            a2: 4.80688534,
            alp: 16.0,
        },
        D4QMod::Gfn2,
    );

    test_e(&mol, &disp, &qat, -2.1345348473924487E-03);
}

#[test]
fn test_e_d4s_mb01() {
    let qat = [
        4.07331798531438,
        2.56451650429167,
        2.97676954448882,
        2.88833112759592,
        2.59127476011008,
        2.63750279425510,
        3.56149571036025,
        2.89090958281373,
        4.53815592283277,
        2.46342847720303,
        2.72707461251522,
        3.52933932564532,
        3.66934919146868,
        3.66697827876019,
        3.37809284756764,
        4.57932013403544,
    ];

    let mol = get_structure("MB16-43", "01");
    let disp = D4Dispersion::smooth(
        &mol,
        RationalDampingParameters {
            s6: 1.0,
            s8: 0.95948085,
            s9: 1.0,
            a1: 0.38574991,
            a2: 4.80688534,
            alp: 16.0,
        },
        D4QMod::Gfn2,
    );

    test_e(&mol, &disp, &qat, -2.503_571_012_698_579E-3);
}

#[test]
fn test_e_d4_mb02() {
    let qat = [
        3.43501192886252,
        5.02404916999371,
        4.72253865039692,
        3.52096661104217,
        4.76023330956437,
        3.46119195863261,
        3.17361370475619,
        2.90775065608382,
        4.94595287355805,
        3.32592657749444,
        4.54348353409109,
        4.30924297002105,
        3.47420343563851,
        2.82302349370343,
        6.67552064739394,
        4.23898159491675,
    ];

    let mol = get_structure("MB16-43", "02");
    let disp = D4Dispersion::standard(
        &mol,
        RationalDampingParameters {
            s6: 1.0,
            s8: 0.95948085,
            s9: 1.0,
            a1: 0.38574991,
            a2: 4.80688534,
            alp: 16.0,
        },
        D4QMod::Gfn2,
    );

    test_e(&mol, &disp, &qat, -3.2658253557002496E-03);
}

#[test]
fn test_e_d4s_mb02() {
    let qat = [
        3.43501192886252,
        5.02404916999371,
        4.72253865039692,
        3.52096661104217,
        4.76023330956437,
        3.46119195863261,
        3.17361370475619,
        2.90775065608382,
        4.94595287355805,
        3.32592657749444,
        4.54348353409109,
        4.30924297002105,
        3.47420343563851,
        2.82302349370343,
        6.67552064739394,
        4.23898159491675,
    ];

    let mol = get_structure("MB16-43", "02");
    let disp = D4Dispersion::smooth(
        &mol,
        RationalDampingParameters {
            s6: 1.0,
            s8: 0.95948085,
            s9: 1.0,
            a1: 0.38574991,
            a2: 4.80688534,
            alp: 16.0,
        },
        D4QMod::Gfn2,
    );

    test_e(&mol, &disp, &qat, -4.0744895782408065E-03);
}

#[test]
fn test_p_d4_mb03() {
    let qat = [
        4.94764986698701,
        3.95122747438791,
        4.57075556245289,
        5.46368225070994,
        8.24269261139398,
        5.68405471762112,
        5.51002325309604,
        4.75597020148093,
        4.21190195089894,
        4.32836770082885,
        4.12684869499911,
        5.15171226623248,
        4.83223856996055,
        3.02638025720185,
        4.05683426506167,
        4.63569783992096,
    ];

    let mol = get_structure("MB16-43", "03");
    let disp = D4Dispersion::standard(
        &mol,
        RationalDampingParameters {
            s6: 1.0,
            s8: 0.95948085,
            s9: 1.0,
            a1: 0.38574991,
            a2: 4.80688534,
            alp: 16.0,
        },
        D4QMod::Gfn2,
    );

    test_p(&mol, &disp, &qat);
}

#[test]
fn test_p_d4s_mb03() {
    let qat = [
        4.94764986698701,
        3.95122747438791,
        4.57075556245289,
        5.46368225070994,
        8.24269261139398,
        5.68405471762112,
        5.51002325309604,
        4.75597020148093,
        4.21190195089894,
        4.32836770082885,
        4.12684869499911,
        5.15171226623248,
        4.83223856996055,
        3.02638025720185,
        4.05683426506167,
        4.63569783992096,
    ];

    let mol = get_structure("MB16-43", "03");
    let disp = D4Dispersion::smooth(
        &mol,
        RationalDampingParameters {
            s6: 1.0,
            s8: 0.95948085,
            s9: 1.0,
            a1: 0.38574991,
            a2: 4.80688534,
            alp: 16.0,
        },
        D4QMod::Gfn2,
    );

    test_p(&mol, &disp, &qat);
}

#[test]
fn test_p_d4_mb04() {
    let qat = [
        -8.99890404486076E-2,
        9.42168087556583E-2,
        -1.49387631509499E-1,
        -2.99114121895542E-1,
        4.85527734875224E-1,
        -6.83156326406137E-2,
        1.50011293889337E-2,
        2.79368544459465E-1,
        -1.24072452878322E-1,
        -9.36760994051244E-2,
        -2.19062123031622E-1,
        2.14538817685587E-1,
        3.06156726072831E-1,
        -3.86105514712244E-1,
        -1.51265171389388E-3,
        3.64255069977693E-2,
    ];

    let mol = get_structure("MB16-43", "04");
    let disp = D4Dispersion::standard(
        &mol,
        RationalDampingParameters {
            s6: 1.0,
            s8: 0.95948085,
            s9: 1.0,
            a1: 0.38574991,
            a2: 4.80688534,
            alp: 16.0,
        },
        D4QMod::Gfn2,
    );

    test_p(&mol, &disp, &qat);
}

#[test]
fn test_p_d4s_mb04() {
    let qat = [
        -8.99890404486076E-2,
        9.42168087556583E-2,
        -1.49387631509499E-1,
        -2.99114121895542E-1,
        4.85527734875224E-1,
        -6.83156326406137E-2,
        1.50011293889337E-2,
        2.79368544459465E-1,
        -1.24072452878322E-1,
        -9.36760994051244E-2,
        -2.19062123031622E-1,
        2.14538817685587E-1,
        3.06156726072831E-1,
        -3.86105514712244E-1,
        -1.51265171389388E-3,
        3.64255069977693E-2,
    ];

    let mol = get_structure("MB16-43", "04");
    let disp = D4Dispersion::smooth(
        &mol,
        RationalDampingParameters {
            s6: 1.0,
            s8: 0.95948085,
            s9: 1.0,
            a1: 0.38574991,
            a2: 4.80688534,
            alp: 16.0,
        },
        D4QMod::Gfn2,
    );

    test_p(&mol, &disp, &qat);
}
