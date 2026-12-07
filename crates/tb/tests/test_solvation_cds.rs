//! Mirror of `ref/tblite/test/unit/test_solvation_cds.f90`.

#[path = "common/mod.rs"]
mod common;

use mctc::env::{Error, Real};
use mctc::io::Structure;
use ndarray::Array1;
use tb::solvation::surface::SurfaceIntegrator;
use tb::solvation::{get_solvent_data, get_vdw_rad_cosmo, CdsModel, MethodFamily, SolvationModel};

use common::mstore::get_structure;

const THR: Real = 100.0 * Real::EPSILON;
const KCALTOAU: Real = 0.001_593_601_437_643_703_9;

#[rustfmt::skip]
const TENSION_WATER: [Real; 20] = [
    -0.08499967E-5, 0.46780225E-5,-2.87013596E-5,-3.95935069E-5,
    -0.29783987E-5,-0.48323273E-5, 0.00133622E-5, 0.20448945E-5,
     0.20150600E-5, 0.36379863E-5,-3.47082133E-5,-0.93451053E-5,
    -1.46342018E-5,-0.32774697E-5,-0.38015204E-5,-0.35311116E-5,
    -0.19972593E-5,-0.12891363E-5,-1.19450558E-5,-1.61289300E-5,
];

#[rustfmt::skip]
const HBOND_WATER_DATA: [Real; 20] = [
     6.70894947, 0.00000000, 0.00000000, 0.00000000, 0.00000000,
     1.26459036, 3.52206160, 2.30440543, 1.98829409, 0.00000000,
     0.00000000, 0.00000000, 0.00000000, 0.00000000, 2.68116653,
     0.38262428, 1.02948365, 0.00000000, 0.00000000, 0.00000000,
];

fn hbond_water() -> [Real; 20] {
    HBOND_WATER_DATA.map(|value| -KCALTOAU * value * value)
}

fn test_e(mol: &Structure, solv: CdsModel, qat: &[Real], r#ref: Real) {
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

fn gfn2_model(solvent_name: &str, alpb: bool) -> CdsModel {
    method_model(solvent_name, MethodFamily::Gfn2, alpb)
}

fn method_model(solvent_name: &str, method: MethodFamily, alpb: bool) -> CdsModel {
    let solvent = get_solvent_data(solvent_name).unwrap();
    CdsModel::from_reference(solvent, method, alpb).unwrap()
}

fn radius_table(mol: &Structure, get_rad: fn(usize) -> Real) -> Vec<Real> {
    let max_z = mol
        .elements
        .iter()
        .map(|element| element.atomic_number() as usize)
        .max()
        .unwrap_or(0);
    let mut rad = vec![0.0; max_z + 1];
    for izp in 1..=max_z {
        rad[izp] = get_rad(izp);
    }
    rad
}

struct GenericCds {
    rad: Vec<Real>,
    probe: Real,
    nang: usize,
    tension: [Real; 20],
    hbond: Option<[Real; 20]>,
}

impl GenericCds {
    fn new(
        rad: Vec<Real>,
        probe: Real,
        nang: usize,
        tension: [Real; 20],
        hbond: Option<[Real; 20]>,
    ) -> Self {
        Self {
            rad,
            probe,
            nang,
            tension,
            hbond,
        }
    }

    fn sasa(&self, mol: &Structure) -> SurfaceIntegrator {
        SurfaceIntegrator::new(mol, &self.rad, self.probe, self.nang, None, None).unwrap()
    }

    fn atom_parameter(table: &[Real; 20], mol: &Structure, atom_idx: usize) -> Real {
        let atomic_number = mol.elements[atom_idx].atomic_number() as usize;
        if atomic_number == 0 || atomic_number > table.len() {
            0.0
        } else {
            table[atomic_number - 1]
        }
    }

    fn hbond_parameter(&self, mol: &Structure, atom_idx: usize) -> Real {
        let Some(hbond) = self.hbond.as_ref() else {
            return 0.0;
        };
        let atomic_number = mol.elements[atom_idx].atomic_number() as usize;
        if atomic_number == 0 || atomic_number > hbond.len() || atomic_number >= self.rad.len() {
            0.0
        } else {
            hbond[atomic_number - 1]
                / (4.0 * std::f64::consts::PI * (self.rad[atomic_number] + self.probe).powi(2))
        }
    }

    fn nonscf_energy(&self, mol: &Structure) -> Real {
        let sasa = self.sasa(mol);
        let surface = sasa.calculate(mol).unwrap();
        (0..mol.natoms)
            .map(|iat| surface[iat] * Self::atom_parameter(&self.tension, mol, iat))
            .sum()
    }

    fn scf_energy(&self, mol: &Structure, qat: &Array1<Real>) -> Real {
        let sasa = self.sasa(mol);
        let surface = sasa.calculate(mol).unwrap();
        (0..mol.natoms)
            .map(|iat| self.hbond_parameter(mol, iat) * surface[iat] * qat[iat] * qat[iat])
            .sum()
    }

    fn total_energy(&self, mol: &Structure, qat: &Array1<Real>) -> Real {
        self.nonscf_energy(mol) + self.scf_energy(mol, qat)
    }
}

fn test_e_sasa_helper(mol: &Structure, input: GenericCds, qat: &[Real], r#ref: Real) {
    let qat = Array1::from_vec(qat.to_vec());
    let energy = input.total_energy(mol, &qat);
    let diff = (energy - r#ref).abs();
    assert!(
        diff <= THR,
        "Energy does not match reference: got {:.16e}, reference {:.16e}, diff {:.3e}",
        energy,
        r#ref,
        diff
    );
}

#[test]
fn test_e_sasa() {
    #[rustfmt::skip]
    let qat = [
        -8.99890404486076E-2, 9.42168087556583E-2,-1.49387631509499E-1,
        -2.99114121895542E-1, 4.85527734875224E-1,-6.83156326406137E-2,
         1.50011293889337E-2, 2.79368544459465E-1,-1.24072452878322E-1,
        -9.36760994051244E-2,-2.19062123031622E-1, 2.14538817685587E-1,
         3.06156726072831E-1,-3.86105514712244E-1,-1.51265171389388E-3,
         3.64255069977693E-2,
    ];

    let mol = get_structure("MB16-43", "04");
    let rad = radius_table(&mol, get_vdw_rad_cosmo);
    let tension = TENSION_WATER;
    let hbond = hbond_water();

    let input = GenericCds::new(rad.clone(), 0.3, 110, tension, None);
    test_e_sasa_helper(&mol, input, &qat, -2.0260929722303264E-3);

    let input = GenericCds::new(rad, 0.3, 110, tension, Some(hbond));
    test_e_sasa_helper(&mol, input, &qat, -3.89595604489100E-3);
}

#[test]
fn test_e_alpb_gfn2_all_solvents() {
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
        "acetone", "acetonitrile", "aniline", "benzaldehyde", "benzene",
        "ch2cl2", "chcl3", "cs2", "dioxane", "dmf", "dmso", "ethanol",
        "ether", "ethylacetate", "furane", "hexadecane", "hexane",
        "nitromethane", "methanol", "octanol", "phenol", "thf", "toluene",
        "water", "woctanol",
    ];
    #[rustfmt::skip]
    let refs = [
        -2.05399633856027E-2,-1.76286670133248E-2,-1.52489808627813E-2,
        -1.61094315706730E-2,-2.00524539538480E-2,-2.04518654284223E-2,
        -1.89495890022200E-2,-1.83634224905815E-2,-1.35338999058532E-2,
        -2.02119670921433E-2,-2.06860521914816E-2,-1.55826272873075E-2,
        -1.91024778367152E-2,-1.64456391051830E-2,-1.51588817057209E-2,
        -7.85038297075149E-3,-1.80332280208901E-2,-1.27398470763579E-2,
        -1.43153922624655E-2, 1.17718049638770E-3,-1.25432724254740E-2,
        -2.00228656875909E-2,-1.75195809653790E-2, 1.88693640907118E-3,
        -1.59803235935055E-2,
    ];

    let mol = get_structure("MB16-43", "05");
    for (solvent, r#ref) in solvents.iter().zip(refs.iter()) {
        test_e(&mol, gfn2_model(solvent, true), &qat, *r#ref);
    }
}

#[test]
fn test_e_gbsa_gfn2_all_solvents() {
    #[rustfmt::skip]
    let qat = [
        -1.57321098180703E-1, 1.65233008998668E-1, 3.22320267782066E-1,
         3.63564544135336E-2, 4.85639267214320E-2,-3.59203277893926E-1,
        -1.93841260011383E-1,-3.86495230324447E-1, 3.10104147485353E-1,
         8.34907519580185E-2,-3.62672063405622E-1, 3.64143595819311E-1,
         3.34640678947868E-1,-4.69881543486815E-1,-1.89222615863620E-1,
         4.53784257040286E-1,
    ];
    #[rustfmt::skip]
    let solvents = [
        "acetone", "acetonitrile", "benzene", "ch2cl2", "chcl3", "cs2",
        "dmf", "dmso", "ether", "hexane", "methanol", "thf", "toluene",
        "water",
    ];
    #[rustfmt::skip]
    let refs = [
        -2.21027923191889E-2,-1.67263825829947E-2,-1.54769936490801E-2,
        -1.61275987597537E-2,-1.46478122238807E-2,-1.64141563713530E-2,
        -2.22619239865685E-2,-2.50545882957244E-2,-1.93615578636444E-2,
        -1.49825471291675E-2,-1.73962890782651E-2,-2.06110330162246E-2,
        -1.54769936490801E-2,-8.02197393839715E-3,
    ];

    let mol = get_structure("MB16-43", "07");
    for (solvent, r#ref) in solvents.iter().zip(refs.iter()) {
        test_e(&mol, gfn2_model(solvent, false), &qat, *r#ref);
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
    test_e(&mol, gfn2_model("water", true), &qat, -7.40555251354138E-3);
}

#[test]
fn test_e_charged_gbsa_gfn2() {
    let mol = get_structure("UPU23", "0a");
    let qat = charged_qat();
    test_e(&mol, gfn2_model("water", false), &qat, -1.68750629525887E-2);
}

#[test]
fn test_unsupported_solvent() {
    let solvent = get_solvent_data("aniline").unwrap();
    assert!(matches!(
        CdsModel::from_reference(solvent, MethodFamily::Gfn2, false),
        Err(Error::InvalidInput(_))
    ));
}
