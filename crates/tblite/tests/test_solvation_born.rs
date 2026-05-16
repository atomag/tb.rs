//! Mirror of `ref/tblite/test/unit/test_solvation_born.f90`.

mod common;

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2};
use tblite::solvation::alpb::{AlpbFlavor, AlpbModel, AlpbReferenceMethod};
use tblite::solvation::{get_solvent_data, SolvationModel};

use common::mstore::get_structure;

const THR: Real = 100.0 * Real::EPSILON;
const THR2: Real = 1.490_116_119_384_765_6E-8;

fn test_e(mol: &Structure, solv: AlpbModel, qat: &[Real], r#ref: Real) {
    let state = solv
        .calculate(mol, &Array1::from_vec(qat.to_vec()))
        .unwrap();

    let diff = (state.energy - r#ref).abs();
    assert!(
        diff <= THR,
        "Energy does not match reference: got {:.16e}, reference {:.16e}, diff {:.3e}",
        state.energy,
        r#ref,
        diff
    );
}

fn gfn2_model(solvent_name: &str, flavor: AlpbFlavor) -> AlpbModel {
    let solvent = get_solvent_data(solvent_name).unwrap();
    AlpbModel::from_reference(solvent, AlpbReferenceMethod::Gfn2, flavor).unwrap()
}

fn test_g(mol: &mut Structure, solv: AlpbModel, qat: &[Real]) {
    let step = 1.0e-4;
    let charges = Array1::from_vec(qat.to_vec());

    let mut numg = Array2::zeros((mol.natoms, 3));
    for ii in 0..mol.natoms {
        for ic in 0..3 {
            mol.positions[ii][ic] += step;
            let er = solv.calculate(mol, &charges).unwrap().energy;

            mol.positions[ii][ic] -= 2.0 * step;
            let el = solv.calculate(mol, &charges).unwrap().energy;

            mol.positions[ii][ic] += step;
            numg[[ii, ic]] = 0.5 * (er - el) / step;
        }
    }

    let gradient = solv.gradient(mol, &charges, None).unwrap();
    for ii in 0..mol.natoms {
        for ic in 0..3 {
            let diff = (gradient[[ii, ic]] - numg[[ii, ic]]).abs();
            assert!(
                diff <= THR2,
                "Gradient does not match at atom {ii} axis {ic}: got {:.16e}, finite-diff {:.16e}, diff {:.3e}",
                gradient[[ii, ic]],
                numg[[ii, ic]],
                diff
            );
        }
    }
}

fn test_p(mol: &Structure, solv: AlpbModel, qat: &[Real]) {
    let step = 1.0e-4;
    let mut charges = Array1::from_vec(qat.to_vec());

    let mut vat = Array1::zeros(mol.natoms);
    for ii in 0..mol.natoms {
        charges[ii] += step;
        let er = solv.calculate(mol, &charges).unwrap().energy;

        charges[ii] -= 2.0 * step;
        let el = solv.calculate(mol, &charges).unwrap().energy;

        charges[ii] += step;
        vat[ii] = 0.5 * (er - el) / step;
    }

    let state = solv.calculate(mol, &charges).unwrap();
    let pot = solv
        .atom_potential(mol, &charges, Some(&state))
        .unwrap()
        .unwrap();
    for ii in 0..mol.natoms {
        let diff = (pot[ii] - vat[ii]).abs();
        assert!(
            diff <= THR2,
            "Potential does not match at atom {ii}: got {:.16e}, finite-diff {:.16e}, diff {:.3e}",
            pot[ii],
            vat[ii],
            diff
        );
    }
}

#[test]
fn test_e_alpb_gfn2_all_solvents() {
    #[rustfmt::skip]
    let qat = [
        -8.99890404486076E-2, 9.42168087556583E-2,-1.49387631509499E-1,
        -2.99114121895542E-1, 4.85527734875224E-1,-6.83156326406137E-2,
         1.50011293889337E-2, 2.79368544459465E-1,-1.24072452878322E-1,
        -9.36760994051244E-2,-2.19062123031622E-1, 2.14538817685587E-1,
         3.06156726072831E-1,-3.86105514712244E-1,-1.51265171389388E-3,
         3.64255069977693E-2,
    ];
    #[rustfmt::skip]
    let solvents = [
        "acetone", "acetonitrile", "aniline", "benzaldehyde", "benzene",
        "ch2cl2", "chcl3", "cs2", "dioxane", "dmf", "dmso", "ethanol",
        "ether", "ethylacetate", "furane", "hexadecane", "hexane",
        "nitromethane", "methanol", "octanol", "phenol", "thf", "toluene",
        "water", "woctanol",
    ];
    #[rustfmt::skip]
    let refs = [
        -2.57648699865429E-3,-3.28866717415013E-3,-3.88900453989673E-3,
        -2.04759081304808E-3,-2.69053080068258E-3,-3.95180642311958E-3,
        -5.19631219958033E-3,-3.03037971986796E-3,-4.39796647846814E-3,
        -2.60629751634379E-3,-2.96301910862054E-3,-3.47370352219562E-3,
        -2.48602622170971E-3,-2.56338439803488E-3,-4.22408900629525E-3,
        -3.45855011247743E-3,-4.34096195676291E-3,-2.71441664243754E-3,
        -3.63211525626785E-3,-2.83492998452246E-3,-7.29246427793122E-3,
        -2.59130816165545E-3,-2.22897169805095E-3,-4.70172426317049E-3,
        -2.89954818985142E-3,
    ];

    let mol = get_structure("MB16-43", "04");
    for (solvent, r#ref) in solvents.iter().zip(refs.iter()) {
        test_e(&mol, gfn2_model(solvent, AlpbFlavor::Alpb), &qat, *r#ref);
    }
}

#[test]
fn test_e_gbsa_gfn2_all_solvents() {
    #[rustfmt::skip]
    let qat = [
         2.29208822115185E-1, 4.70816658242009E-2,-3.52834459119718E-2,
         3.09012847396269E-2, 3.28898468854920E-1,-2.01747405019535E-1,
         5.46554362391008E-2,-1.09681283064574E-1,-3.47340505091849E-1,
         1.84567817865267E-1,-2.07552337277185E-1, 4.67140380802351E-1,
        -1.84261319200178E-2,-1.05015595324833E-1, 6.52511545312054E-2,
        -3.82658324740237E-1,
    ];
    #[rustfmt::skip]
    let solvents = [
        "acetone", "acetonitrile", "benzene", "ch2cl2", "chcl3", "cs2",
        "dmf", "dmso", "ether", "hexane", "methanol", "thf", "toluene",
        "water",
    ];
    #[rustfmt::skip]
    let refs = [
        -2.82214546333666E-3,-3.95653118976006E-3,-3.08316535309036E-3,
        -3.93390014572867E-3,-5.40357618800033E-3,-3.69550929789389E-3,
        -4.08719342920095E-3,-3.34945147131324E-3,-3.22980115949444E-3,
        -3.38991798342756E-3,-3.88172249120498E-3,-3.65698696265639E-3,
        -3.08316535309036E-3,-5.08662848390225E-3,
    ];

    let mol = get_structure("MB16-43", "05");
    for (solvent, r#ref) in solvents.iter().zip(refs.iter()) {
        test_e(&mol, gfn2_model(solvent, AlpbFlavor::Gbsa), &qat, *r#ref);
    }
}

fn charged_qat() -> [Real; 59] {
    [
        2.91737167991831E-1,
        -4.44921281646692E-1,
        7.03886898899541E-2,
        4.32458130745259E-2,
        3.90393832017139E-2,
        9.56766032864156E-2,
        6.01866392558221E-2,
        -3.31751380042108E-1,
        1.56707781479786E-1,
        8.89443731456522E-2,
        -6.03526873354187E-2,
        3.83058968439732E-2,
        9.51289165540499E-2,
        -9.20860756307965E-2,
        7.12122392663975E-2,
        2.76742553014572E-1,
        -4.38083248713717E-1,
        -1.76798298145349E-1,
        2.14382387079637E-1,
        3.25215078814299E-1,
        -4.30846325150764E-1,
        1.12908046155543E-1,
        6.61648434849400E-2,
        9.89171412174742E-2,
        5.80323177221752E-2,
        -4.43388471029542E-1,
        3.38493755177292E-1,
        -3.52969753592199E-1,
        4.59552645375000E-1,
        -5.33442813398395E-1,
        -5.23460418980519E-1,
        -3.14158345734236E-1,
        8.63777453496141E-2,
        5.51896920278464E-2,
        5.60421076086023E-2,
        1.02875052304244E-1,
        5.43513415521492E-2,
        -3.13791816210054E-1,
        1.68862983166011E-1,
        8.93759201291419E-2,
        -8.90121909290432E-2,
        4.15150867426933E-2,
        1.22221651251480E-1,
        -8.26447904844349E-2,
        1.00154406589010E-1,
        2.77572579099978E-1,
        -4.29147369583175E-1,
        -1.78581481555413E-1,
        2.09487890121871E-1,
        3.17109649407645E-1,
        -4.62948099575570E-1,
        9.81620738022878E-2,
        5.14984224707990E-2,
        9.63222020737258E-2,
        3.80443799704811E-2,
        -4.41189291092377E-1,
        3.13549746324888E-1,
        -4.41335746902051E-1,
        3.01219329594079E-1,
    ]
}

#[test]
fn test_e_charged_alpb_gfn2() {
    let mol = get_structure("UPU23", "0a");
    let qat = charged_qat();
    test_e(
        &mol,
        gfn2_model("water", AlpbFlavor::Alpb),
        &qat,
        -0.10736560684364888,
    );
}

#[test]
fn test_e_charged_gbsa_gfn2() {
    let mol = get_structure("UPU23", "0a");
    let qat = charged_qat();
    test_e(
        &mol,
        gfn2_model("water", AlpbFlavor::Gbsa),
        &qat,
        -9.5967790364628852E-2,
    );
}

#[test]
fn test_g_alpb() {
    #[rustfmt::skip]
    let qat = [
         2.08159387594211E-1,-3.78010519998818E-1, 3.36498247356244E-2,
        -4.11556158912895E-1, 8.14928196660512E-2,-2.00886649303053E-1,
         2.44756994282684E-1, 2.54580499189089E-2, 2.59835128092562E-1,
         4.21683321877209E-1, 1.37097163086023E-1, 4.06951664942900E-2,
        -1.10955378625897E-1,-6.44033540918074E-2,-1.91525919028143E-1,
        -9.54898757869102E-2,
    ];

    let mut mol = get_structure("MB16-43", "06");
    test_g(&mut mol, gfn2_model("water", AlpbFlavor::Alpb), &qat);
}

#[test]
fn test_g_gbsa() {
    #[rustfmt::skip]
    let qat = [
        -1.57321098180703E-1, 1.65233008998668E-1, 3.22320267782066E-1,
         3.63564544135336E-2, 4.85639267214320E-2,-3.59203277893926E-1,
        -1.93841260011383E-1,-3.86495230324447E-1, 3.10104147485353E-1,
         8.34907519580185E-2,-3.62672063405622E-1, 3.64143595819311E-1,
         3.34640678947868E-1,-4.69881543486815E-1,-1.89222615863620E-1,
         4.53784257040286E-1,
    ];

    let mut mol = get_structure("MB16-43", "07");
    test_g(&mut mol, gfn2_model("water", AlpbFlavor::Gbsa), &qat);
}

#[test]
fn test_p_alpb() {
    #[rustfmt::skip]
    let qat = [
        -2.05668345919710E-1,-3.99553123071811E-1, 3.29242774348191E-1,
        -3.11737933844111E-1, 3.58851882478133E-2, 3.21886835736497E-1,
         4.14743455841314E-2, 2.95727359478547E-2,-5.06347224522431E-1,
         3.43067182413129E-1, 6.88373767679515E-1, 7.03357390141253E-2,
        -9.62424552888750E-2,-1.32209348056625E-1, 9.78998441832186E-2,
        -3.05979982450903E-1,
    ];

    let mol = get_structure("MB16-43", "08");
    test_p(&mol, gfn2_model("water", AlpbFlavor::Alpb), &qat);
}

#[test]
fn test_p_gbsa() {
    #[rustfmt::skip]
    let qat = [
        -5.25247525508526E-2,-1.97060288484673E-2,-1.36432079012167E-1,
        -9.52347486058915E-2, 4.66468767398605E-1, 2.70593750695380E-2,
        -1.82819518140298E-1, 1.59893322865668E-1,-1.04573523319519E-1,
         1.16709722834927E-2, 4.11411958411730E-1, 2.87449331948580E-2,
        -4.12833246638830E-1,-3.57145165960098E-1,-9.54533576632005E-2,
         3.51473091515422E-1,
    ];

    let mol = get_structure("MB16-43", "09");
    test_p(&mol, gfn2_model("water", AlpbFlavor::Gbsa), &qat);
}
