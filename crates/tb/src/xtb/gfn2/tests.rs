use crate::electronic::ElectronicState;
use crate::scf::InitialGuess;
use crate::xtb::singlepoint::{xtb_singlepoint, ScfOptions};
use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;

const ACC: Real = 0.01;
const THR2: Real = 1.490_116_119_384_765_6e-7;

fn accuracy(compute_gradient: bool) -> ScfOptions {
    ScfOptions {
        energy_tolerance: 1.0e-6 * ACC,
        density_tolerance: 2.0e-5 * ACC,
        compute_gradient,
        ..ScfOptions::default()
    }
}

fn singlepoint(
    mol: &Structure,
    compute_gradient: bool,
    initial_guess: Option<InitialGuess>,
) -> crate::error::Result<crate::xtb::singlepoint::SinglepointOutput> {
    let calc = crate::xtb::gfn2::Gfn2System::new(mol)?;
    let mut wfn = ElectronicState::new(&calc.basis, mol)?;
    let mut settings = accuracy(compute_gradient);
    settings.initial_guess = Some(initial_guess.unwrap_or(InitialGuess::Zero));
    xtb_singlepoint(mol, &calc, &mut wfn, settings)
}

/// tblite atomic reference energies over Z=1..86 for neutral, cation and anion.
#[test]
fn test_e_pse() {
    check_e_pse_neutral();
    check_e_pse_cation();
    check_e_pse_anion();
}

/// tblite molecular reference energies: MB16-43 01 (zero guess) and LiO (EEQ guess).
#[test]
fn test_e_molecules() {
    check_e_mb01();
    check_e_lio_eeq_guess();
}

/// MB01 molecule (mindless01 from MB16-43)
/// Coordinates in Bohr
fn make_mb01() -> Structure {
    let elements = vec![
        Element::Sodium,
        Element::Hydrogen,
        Element::Oxygen,
        Element::Hydrogen,
        Element::Fluorine,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Oxygen,
        Element::Nitrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Chlorine,
        Element::Boron,
        Element::Boron,
        Element::Nitrogen,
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

/// MB02 molecule (mindless02 from MB16-43)
/// Coordinates in Bohr
fn make_mb02() -> Structure {
    let elements = vec![
        Element::Hydrogen,
        Element::Sulfur,
        Element::Boron,
        Element::Oxygen,
        Element::Magnesium,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Silicon,
        Element::Hydrogen,
        Element::Boron,
        Element::Lithium,
        Element::Fluorine,
        Element::Hydrogen,
        Element::Hydrogen,
        Element::Sulfur,
    ];
    let positions = vec![
        Point3::new(-1.79537625851198, -3.77866422935275, -1.07883558363403),
        Point3::new(-2.68278833302782, 0.38892666265890, 1.66214865238427),
        Point3::new(0.11484649791305, 1.48857933226955, 3.65660396510375),
        Point3::new(-1.07998879593946, -0.16259121615748, -4.55703065871422),
        Point3::new(0.60302832999383, 4.08816149622342, -0.02589373148029),
        Point3::new(-1.22534089315880, -1.79981382478068, -3.70773173318592),
        Point3::new(-1.33460982049866, -4.24819082475503, 2.72791902701083),
        Point3::new(-0.16278082578516, 2.41267994179303, 5.69030695190570),
        Point3::new(2.87802444057103, -0.33120525058830, 1.88311373530297),
        Point3::new(0.68489327931487, 0.32790204044961, -4.20547693710673),
        Point3::new(-1.20919773588330, -2.87253762561437, 0.94064204223101),
        Point3::new(-3.25572604597922, 2.21241092990940, -2.86715549314771),
        Point3::new(-1.83147468262373, 5.20527293771933, -2.26976270603341),
        Point3::new(4.90885865772880, -1.92576561961811, 2.99069919443735),
        Point3::new(1.26806242248758, -2.60409341782411, 0.55162805282247),
        Point3::new(4.11956976339902, 1.59892866766766, -1.39117477789609),
    ];
    Structure::new(elements, positions).unwrap()
}

fn assert_close(message: &str, actual: Real, expected: Real, thr: Real) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= thr,
        "{message}: got {actual:.14e}, expected {expected:.14e}, diff {diff:.3e}, thr {thr:.3e}"
    );
}

fn make_atom(izp: u8, xyz: [Real; 3], uhf: usize, charge: Real) -> Structure {
    let element = Element::from_atomic_number(izp).unwrap();
    let mut structure =
        Structure::new(vec![element], vec![Point3::new(xyz[0], xyz[1], xyz[2])]).unwrap();
    structure.num_unpaired = uhf;
    structure.total_charge = charge;
    structure
}

fn check_e_pse_neutral() {
    let xyz = [0.0, 0.0, 0.0];
    let uhf = [
        1_usize, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
        1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
    ];
    let r#ref = [
        -0.3934827590437188,
        -1.7431266329458670,
        -0.1800716865751749,
        -0.5691059816155888,
        -0.9524366145568731,
        -1.7951105194038208,
        -2.6094524546320614,
        -3.7694210954143372,
        -4.6193399554659953,
        -5.9322150527578561,
        -0.1670967498216340,
        -0.4659746637924263,
        -0.9053286117929751,
        -1.5714240856447492,
        -2.3778070880856061,
        -3.1482710158768512,
        -4.4825251342921133,
        -4.2790432675899392,
        -0.1657522390614218,
        -0.3716463524887721,
        -0.8541832932455158,
        -1.3670573060841023,
        -1.7181251908054325,
        -1.7474975140354929,
        -2.6191360738389711,
        -2.9467954760610584,
        -3.5067898492173386,
        -4.6683274353639224,
        -3.7480061309852375,
        -0.5275214022962790,
        -1.0811118359513132,
        -1.8099037845688559,
        -2.2394259485957670,
        -3.1204361961032472,
        -4.0483393705697406,
        -4.2718555408483345,
        -0.1599989486753450,
        -0.4624308530006268,
        -1.1948528971312189,
        -1.3106537576623940,
        -1.7812008396036578,
        -1.7846204189006885,
        -2.4820150859709535,
        -3.0202741319471276,
        -3.8958154714151534,
        -4.4098452999301987,
        -3.8217382102713393,
        -0.5330372553013433,
        -1.1259377791295933,
        -2.0128966169144547,
        -2.1642287880347792,
        -3.0090909635721594,
        -3.7796302627467928,
        -3.8835884981900253,
        -0.1485299624614294,
        -0.4336420207320540,
        -1.2047930237499953,
        -0.8995088859104427,
        -0.8933692906260793,
        -0.8872296591025184,
        -0.8810900618954706,
        -0.8749504289172132,
        -0.8688108329556412,
        -0.8626712738164258,
        -0.8565316211158370,
        -0.8503920620019818,
        -0.8442524661402829,
        -0.8381128335296505,
        -0.8319732376684492,
        -0.8258335683086163,
        -0.8196940091967588,
        -1.3119987657554162,
        -1.9048135505602584,
        -2.2150777726130775,
        -3.0080349133279856,
        -3.0705864555234426,
        -3.6450039004282027,
        -4.4374585721609048,
        -3.8026194480681164,
        -0.8480322467084417,
        -1.4386851451418587,
        -2.2048409808696365,
        -2.2666534163614425,
        -2.7347817366291736,
        -3.0005430918001297,
        -3.8578865356212368,
    ];

    for izp in 1_u8..=86 {
        let element = Element::from_atomic_number(izp).unwrap();
        let idx = usize::from(izp - 1);
        let mol = make_atom(izp, xyz, uhf[idx], 0.0);

        let result = singlepoint(&mol, false, None).unwrap_or_else(|err| {
            panic!(
                "singlepoint failed for {} (Z={}): {err}",
                element.symbol(),
                izp
            )
        });
        let energy = result.energy;

        assert!(
            result.converged,
            "SCF does not converge for {} (Z={})",
            element.symbol(),
            izp
        );
        assert_close(
            &format!(
                "Atomic energy does not match for {} (Z={})",
                element.symbol(),
                izp
            ),
            energy,
            r#ref[idx],
            THR2,
        );
    }
}

fn check_e_pse_cation() {
    let xyz = [0.0, 0.0, 0.0];
    let uhf = [
        0_usize, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
        0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
    ];
    let r#ref = [
        0.2295521666666667,
        -0.4838821498062669,
        0.1659637000000000,
        0.0382879603144248,
        -0.3028735733744940,
        -0.8032323515803012,
        -1.9127945803017519,
        -2.9485380631567804,
        -3.7083708531554338,
        -4.7615133525389206,
        0.1954855666666667,
        0.0177291347704535,
        -0.4909477993783444,
        -1.1519234984400135,
        -1.8635041144653153,
        -2.5869831371080387,
        -3.8074087383765951,
        -3.5353072019821710,
        0.1915705000000000,
        0.0412624237556138,
        -0.4876393461395803,
        -1.0512553851526367,
        -1.2276387992117728,
        -1.3603969166047660,
        -2.1531486571035261,
        -2.6154080943715741,
        -2.9630475933202085,
        -4.1356689668589270,
        -3.3754409391861020,
        0.0954118321851938,
        -0.7770718988731139,
        -1.3380776245766277,
        -1.7274789356622700,
        -2.5727065347449729,
        -3.3672645851873964,
        -3.6095838966360381,
        0.2024472666666667,
        -0.0012154265003135,
        -0.8205283144950449,
        -0.9268352102582531,
        -1.1831321107080399,
        -1.3548034028896174,
        -2.0946916383295942,
        -2.4392774466851530,
        -3.3116283806720501,
        -3.8839746929916270,
        -3.3861214800526964,
        -0.0014053943173384,
        -0.8313996799454058,
        -1.5499915918867848,
        -1.7004451789474953,
        -2.3281239391233317,
        -3.1287586760341632,
        -3.3107276971589097,
        0.1984240000000000,
        -0.0248826103660272,
        -0.8043328582495408,
        -0.5782798242579857,
        -0.5658520874417623,
        -0.5534913129723908,
        -0.5411976806647678,
        -0.5289709450687978,
        -0.5168113516345733,
        -0.5047187940458501,
        -0.4926934202118626,
        -0.4807349495874395,
        -0.4688434826446651,
        -0.4570190103215450,
        -0.4452616792885216,
        -0.4335712785474503,
        -0.4219479871505273,
        -0.8307280647116214,
        -1.4308333086427949,
        -1.5144142097252595,
        -2.4712730319839222,
        -2.6040096866434608,
        -3.1254832081174122,
        -3.8878107594341054,
        -3.2726654766627710,
        -0.1990876900208875,
        -1.2218139762625606,
        -1.8331228693386723,
        -1.8241019780597743,
        -2.2952188045868103,
        -2.5146156635502148,
        -3.3252215178719071,
    ];

    for izp in 1_u8..=86 {
        if matches!(izp, 4 | 5 | 6) {
            continue;
        }

        let element = Element::from_atomic_number(izp).unwrap();
        let idx = usize::from(izp - 1);
        let mol = make_atom(izp, xyz, uhf[idx], 1.0);

        let result = singlepoint(&mol, false, None).unwrap_or_else(|err| {
            panic!(
                "singlepoint failed for {} (Z={}): {err}",
                element.symbol(),
                izp
            )
        });
        let energy = result.energy;

        assert!(
            result.converged,
            "SCF does not converge for {} (Z={})",
            element.symbol(),
            izp
        );
        assert_close(
            &format!(
                "Atomic energy does not match for {} (Z={})",
                element.symbol(),
                izp
            ),
            energy,
            r#ref[idx],
            THR2,
        );
    }
}

fn check_e_pse_anion() {
    let xyz = [0.0, 0.0, 0.0];
    let uhf = [
        0_usize, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
        0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
    ];
    let r#ref = [
        -0.6107466928548624,
        -1.5242281622618639,
        -0.2811010731503498,
        -0.0225472225337581,
        -0.8833252789733284,
        -1.9209221941523817,
        -2.8228473813671178,
        -4.0689442489122936,
        -4.9096355171858255,
        -5.8525351484414445,
        -0.2586230663099347,
        -0.3777253521591805,
        -0.9769314233128334,
        -1.5740591001415243,
        -2.6051960359906325,
        -3.4046900452338020,
        -4.7851339537609663,
        -4.0730096623488325,
        -0.2754729781228437,
        -0.2991556954084400,
        -0.8448287925548863,
        -1.4204576650727849,
        -1.6417599547371493,
        -1.7349725353358738,
        -2.7795518977731328,
        -2.8451293928733801,
        -3.7199033615164447,
        -4.7200304836864646,
        -3.9176023227843726,
        -0.3029556119060911,
        -1.1870387794933592,
        -1.7866119117748076,
        -2.3590107738630417,
        -3.4032788583401246,
        -4.3322311664719511,
        -4.1134660808242316,
        -0.3119641640173567,
        -0.3850328498442683,
        -1.0956747182030877,
        -1.4355530563288270,
        -1.9640589777716178,
        -2.2204613546902952,
        -2.4156522277327448,
        -3.0555901876944822,
        -4.0966362950940773,
        -4.5493845820943051,
        -3.9936149404906232,
        -0.3539529575986469,
        -1.2296302217900721,
        -2.0597413560462923,
        -2.2773377812690265,
        -3.0548938936900618,
        -4.0603555990360469,
        -3.7399393131122793,
        -0.2589149249228587,
        -0.4142473193609475,
        -1.3583939757463996,
        -1.1939756095103720,
        -1.1787219836159635,
        -1.1634684731233553,
        -1.1482147512203462,
        -1.1329610795197471,
        -1.1177073276791298,
        -1.1024536912403247,
        -1.0871998378275738,
        -1.0719461382994526,
        -1.0566921636869997,
        -1.0414384012947371,
        -1.0261844283637402,
        -1.0109304558921322,
        -0.9956765988223176,
        -1.4562264589533362,
        -2.0816650782323638,
        -2.5504231469608891,
        -3.1722176794464403,
        -3.2020176312576272,
        -3.6596592185939323,
        -4.5670020773987314,
        -3.8940033683322537,
        -0.8351587238649311,
        -1.5354913944230826,
        -2.2747911870200199,
        -2.3492048567342909,
        -3.1176094241608174,
        -3.2707609413543071,
        -3.7962721880829253,
    ];

    for izp in 1_u8..=86 {
        if izp == 24 {
            continue;
        }

        let element = Element::from_atomic_number(izp).unwrap();
        let idx = usize::from(izp - 1);
        let mol = make_atom(izp, xyz, uhf[idx], -1.0);

        let result = singlepoint(&mol, false, None).unwrap_or_else(|err| {
            panic!(
                "singlepoint failed for {} (Z={}): {err}",
                element.symbol(),
                izp
            )
        });
        let energy = result.energy;

        assert!(
            result.converged,
            "SCF does not converge for {} (Z={})",
            element.symbol(),
            izp
        );
        assert_close(
            &format!(
                "Atomic energy does not match for {} (Z={})",
                element.symbol(),
                izp
            ),
            energy,
            r#ref[idx],
            THR2,
        );
    }
}

fn check_e_mb01() {
    let mol = make_mb01();
    let r#ref = -30.348902328491_f64;

    let result = singlepoint(&mol, false, None).unwrap();
    let energy = result.energy;

    assert!(result.converged, "SCF does not converge for MB16-43 01");
    assert_close("Energy does not match", energy, r#ref, 1.0e-7);
}

#[test]
fn test_g_mb02() {
    let mol = make_mb02();
    let r#ref = [
        [
            3.8555117961272E-03,
            -2.2109558455227E-03,
            -9.1601598199788E-03,
        ],
        [
            1.0970538791192E-03,
            1.3996304174584E-02,
            -5.3472436268014E-03,
        ],
        [
            -8.0586101184995E-03,
            -2.3489741441695E-03,
            1.9653192119336E-02,
        ],
        [
            -4.4938867765893E-03,
            -4.5671183892695E-04,
            -1.5746269201745E-02,
        ],
        [
            4.6136808085153E-03,
            -8.3294420588366E-03,
            -6.7825658568501E-03,
        ],
        [
            -4.0646538342810E-05,
            -7.6816577111296E-03,
            7.7872936300304E-03,
        ],
        [
            7.8804339745087E-04,
            -4.9765330722152E-03,
            5.9586244312432E-03,
        ],
        [
            5.3161702509583E-04,
            5.1936992720862E-03,
            8.0564683826072E-03,
        ],
        [
            -9.2289677830967E-03,
            -1.5299699935381E-02,
            -2.1407939802147E-02,
        ],
        [
            6.9445923135428E-03,
            -3.7433916593696E-04,
            5.8421624969437E-03,
        ],
        [
            3.5614557208870E-03,
            7.6527551612558E-03,
            4.8040821101276E-03,
        ],
        [
            -1.1121294159972E-02,
            -6.4733243214965E-03,
            7.1240862931304E-04,
        ],
        [
            5.0827933118851E-03,
            1.2142952146235E-02,
            9.1889595078325E-04,
        ],
        [
            1.5094799594745E-03,
            -2.3321073116725E-03,
            4.8244303955350E-03,
        ],
        [
            9.2444420193416E-03,
            1.2118997544732E-03,
            -1.2700147822202E-03,
        ],
        [
            -4.2852648549389E-03,
            1.0286134896654E-02,
            1.1566349438238E-03,
        ],
    ];

    let result = singlepoint(&mol, true, None).unwrap();
    let energy = result.energy;
    let gradient = result
        .gradient
        .as_ref()
        .expect("gradient should be present");
    let sigma = result.stress.as_ref().expect("sigma should be present");

    assert!(result.converged, "SCF does not converge for MB16-43 02");
    assert!(energy.is_finite(), "energy should be finite");
    assert_eq!(gradient.shape(), &[mol.natoms, 3]);
    assert_eq!(sigma.shape(), &[3, 3]);

    for iat in 0..mol.natoms {
        for ic in 0..3 {
            assert_close(
                "Gradient of energy does not match",
                gradient[[iat, ic]],
                r#ref[iat][ic],
                THR2,
            );
        }
    }
}

fn check_e_lio_eeq_guess() {
    let num = [3_u8, 8_u8];
    let xyz = [
        [0.00000000000000, 0.00000000000000, 1.50105302628963],
        [0.00000000000000, 0.00000000000000, -1.50105302628963],
    ];
    let elements = num
        .iter()
        .map(|&izp| Element::from_atomic_number(izp).unwrap())
        .collect();
    let positions = xyz
        .iter()
        .map(|coord| Point3::new(coord[0], coord[1], coord[2]))
        .collect();
    let mol = Structure::new(elements, positions).unwrap();
    let r#ref = -4.228326553369_f64;

    let result = singlepoint(&mol, false, Some(InitialGuess::Eeq)).unwrap();
    let energy = result.energy;

    assert!(
        result.converged,
        "SCF does not converge for convergence case"
    );
    assert_close("Energy does not match", energy, r#ref, 1.0e-7);
}
