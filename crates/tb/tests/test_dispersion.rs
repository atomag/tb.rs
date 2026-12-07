//! Mirror of `ref/tblite/test/unit/test_dispersion.f90`.

use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::Array1;
use tb::container::ContainerCache;
use tb::disp::d4::{D4Dispersion, D4QMod, RationalDampingParameters};
use tb::electronic::ElectronicState;

const THR: Real = 128.0 * Real::EPSILON;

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
        _ => panic!("unknown MB16-43 structure {name}"),
    }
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

#[test]
fn d4_and_d4s_energies_match_tblite() {
    let qat_mb01 = [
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
    let qat_mb02 = [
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
    let damping = RationalDampingParameters {
        s6: 1.0,
        s8: 0.95948085,
        s9: 1.0,
        a1: 0.38574991,
        a2: 4.80688534,
        alp: 16.0,
    };
    for (name, qat, smooth, reference) in [
        ("01", &qat_mb01, false, -2.1345348473924487E-03),
        ("01", &qat_mb01, true, -2.503_571_012_698_579E-3),
        ("02", &qat_mb02, false, -3.2658253557002496E-03),
        ("02", &qat_mb02, true, -4.0744895782408065E-03),
    ] {
        let mol = get_structure("MB16-43", name);
        let disp = if smooth {
            D4Dispersion::smooth(&mol, damping, D4QMod::Gfn2)
        } else {
            D4Dispersion::standard(&mol, damping, D4QMod::Gfn2)
        };
        test_e(&mol, &disp, qat, reference);
    }
}
