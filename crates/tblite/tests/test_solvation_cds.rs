//! Mirror of `ref/tblite/test/unit/test_solvation_cds.f90`.

mod common;

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2, Array3};
use tblite::container::{ContainerCache, InteractionType};
use tblite::context::Context;
use tblite::scf::potential::ScfPotentialScratch;
use tblite::solvation::surface::SurfaceIntegrator;
use tblite::solvation::{
    get_solvent_data, get_vdw_rad_bondi, get_vdw_rad_cosmo, get_vdw_rad_d3, CdsModel, MethodFamily,
    SolvationModel,
};
use tblite::wavefunction::Wavefunction;

use common::mstore::get_structure;

const THR: Real = 100.0 * Real::EPSILON;
const THR2: Real = 1.490_116_119_384_765_6E-8;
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

fn wavefunction_with_charges(charges: Array1<Real>) -> Wavefunction {
    let mut wavefunction = Wavefunction::default();
    wavefunction.qat = vec![charges];
    wavefunction
}

fn potential_scratch(nat: usize) -> ScfPotentialScratch {
    ScfPotentialScratch {
        nspin: 1,
        nat,
        nsh: 0,
        nao: 0,
        vat: Array2::zeros((nat, 1)),
        vsh: Array2::zeros((0, 1)),
        vdp: Array3::zeros((3, nat, 1)),
        vqp: Array3::zeros((6, nat, 1)),
    }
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

#[derive(Clone)]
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

    fn potential(&self, mol: &Structure, qat: &Array1<Real>) -> Array1<Real> {
        let sasa = self.sasa(mol);
        let surface = sasa.calculate(mol).unwrap();
        Array1::from_iter(
            (0..mol.natoms)
                .map(|iat| 2.0 * self.hbond_parameter(mol, iat) * surface[iat] * qat[iat]),
        )
    }

    fn scf_gradient(&self, mol: &Structure, qat: &Array1<Real>) -> Array2<Real> {
        let sasa = self.sasa(mol);
        let (_, dsdr) = sasa.calculate_with_derivatives(mol).unwrap();
        let mut gradient = Array2::zeros((mol.natoms, 3));
        for iat in 0..mol.natoms {
            let weight = self.hbond_parameter(mol, iat) * qat[iat] * qat[iat];
            for jat in 0..mol.natoms {
                for ic in 0..3 {
                    gradient[[jat, ic]] += dsdr[[ic, jat, iat]] * weight;
                }
            }
        }
        gradient
    }

    fn nonscf_gradient(&self, mol: &Structure) -> Array2<Real> {
        let sasa = self.sasa(mol);
        let (_, dsdr) = sasa.calculate_with_derivatives(mol).unwrap();
        let mut gradient = Array2::zeros((mol.natoms, 3));
        for iat in 0..mol.natoms {
            let weight = Self::atom_parameter(&self.tension, mol, iat);
            for jat in 0..mol.natoms {
                for ic in 0..3 {
                    gradient[[jat, ic]] += dsdr[[ic, jat, iat]] * weight;
                }
            }
        }
        gradient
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

fn test_g_sasa_helper(mol: &mut Structure, input: GenericCds, qat: &[Real]) {
    let step = 1.0e-4;
    let qat = Array1::from_vec(qat.to_vec());
    let mut numg = Array2::zeros((mol.natoms, 3));
    for ii in 0..mol.natoms {
        for ic in 0..3 {
            mol.positions[ii][ic] += step;
            let er = input.scf_energy(mol, &qat);

            mol.positions[ii][ic] -= 2.0 * step;
            let el = input.scf_energy(mol, &qat);

            mol.positions[ii][ic] += step;
            numg[[ii, ic]] = 0.5 * (er - el) / step;
        }
    }

    let gradient = input.scf_gradient(mol, &qat);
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

fn test_g_nonscf_sasa_helper(mol: &mut Structure, input: GenericCds) {
    let step = 1.0e-4;
    let mut numg = Array2::zeros((mol.natoms, 3));
    for ii in 0..mol.natoms {
        for ic in 0..3 {
            mol.positions[ii][ic] += step;
            let er = input.nonscf_energy(mol);

            mol.positions[ii][ic] -= 2.0 * step;
            let el = input.nonscf_energy(mol);

            mol.positions[ii][ic] += step;
            numg[[ii, ic]] = 0.5 * (er - el) / step;
        }
    }

    let gradient = input.nonscf_gradient(mol);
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

fn test_p_sasa_helper(mol: &Structure, input: GenericCds, qat: &[Real]) {
    let step = 1.0e-4;
    let mut charges = Array1::from_vec(qat.to_vec());
    let mut vat = Array1::zeros(mol.natoms);
    for ii in 0..mol.natoms {
        charges[ii] += step;
        let er = input.scf_energy(mol, &charges);

        charges[ii] -= 2.0 * step;
        let el = input.scf_energy(mol, &charges);

        charges[ii] += step;
        vat[ii] = 0.5 * (er - el) / step;
    }

    let pot = input.potential(mol, &charges);
    for ii in 0..mol.natoms {
        let diff = (pot[ii] - vat[ii]).abs();
        assert!(
            diff <= THR,
            "Potential does not match at atom {ii}: got {:.16e}, finite-diff {:.16e}, diff {:.3e}",
            pot[ii],
            vat[ii],
            diff
        );
    }
}

fn scf_energy(mol: &Structure, solv: &CdsModel, charges: &Array1<Real>) -> Real {
    let ctx = Context::new();
    let wfn = wavefunction_with_charges(charges.clone());
    let mut pot = potential_scratch(mol.natoms);
    let mut cache = ContainerCache::new();
    solv.update(mol, &mut cache).unwrap();
    solv.get_potential(&ctx, mol, &mut cache, &wfn, &mut pot)
        .unwrap();
    solv.get_energy(&ctx, mol, &mut cache, &wfn).unwrap()
}

fn test_g(mol: &mut Structure, solv: CdsModel, qat: &[Real]) {
    let step = 1.0e-4;
    let ctx = Context::new();
    let charges = Array1::from_vec(qat.to_vec());
    let wfn = wavefunction_with_charges(charges.clone());

    let mut numg = Array2::zeros((mol.natoms, 3));
    for ii in 0..mol.natoms {
        for ic in 0..3 {
            mol.positions[ii][ic] += step;
            let er = scf_energy(mol, &solv, &charges);

            mol.positions[ii][ic] -= 2.0 * step;
            let el = scf_energy(mol, &solv, &charges);

            mol.positions[ii][ic] += step;
            numg[[ii, ic]] = 0.5 * (er - el) / step;
        }
    }

    let mut cache = ContainerCache::new();
    let mut pot = potential_scratch(mol.natoms);
    let mut gradient = Array2::zeros((mol.natoms, 3));
    let mut sigma = Array2::zeros((3, 3));
    solv.update(mol, &mut cache).unwrap();
    solv.get_potential(&ctx, mol, &mut cache, &wfn, &mut pot)
        .unwrap();
    solv.get_energy(&ctx, mol, &mut cache, &wfn).unwrap();
    solv.get_gradient(&ctx, mol, &mut cache, &wfn, &mut gradient, &mut sigma)
        .unwrap();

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

fn nonscf_energy(mol: &Structure, solv: &CdsModel) -> Real {
    let ctx = Context::new();
    let mut cache = ContainerCache::new();
    solv.update(mol, &mut cache).unwrap();
    solv.get_engrad_nonsc(&ctx, mol, &mut cache, None, None)
        .unwrap()
}

fn test_g_nonscf(mol: &mut Structure, solv: CdsModel) {
    let step = 1.0e-4;
    let ctx = Context::new();

    let mut numg = Array2::zeros((mol.natoms, 3));
    for ii in 0..mol.natoms {
        for ic in 0..3 {
            mol.positions[ii][ic] += step;
            let er = nonscf_energy(mol, &solv);

            mol.positions[ii][ic] -= 2.0 * step;
            let el = nonscf_energy(mol, &solv);

            mol.positions[ii][ic] += step;
            numg[[ii, ic]] = 0.5 * (er - el) / step;
        }
    }

    let mut cache = ContainerCache::new();
    let mut gradient = Array2::zeros((mol.natoms, 3));
    solv.update(mol, &mut cache).unwrap();
    solv.get_engrad_nonsc(&ctx, mol, &mut cache, Some(&mut gradient), None)
        .unwrap();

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

fn test_p(mol: &Structure, solv: CdsModel, qat: &[Real]) {
    let step = 1.0e-4;
    let ctx = Context::new();
    let mut charges = Array1::from_vec(qat.to_vec());

    let mut vat = Array1::zeros(mol.natoms);
    for ii in 0..mol.natoms {
        charges[ii] += step;
        let er = scf_energy(mol, &solv, &charges);

        charges[ii] -= 2.0 * step;
        let el = scf_energy(mol, &solv, &charges);

        charges[ii] += step;
        vat[ii] = 0.5 * (er - el) / step;
    }

    let wfn = wavefunction_with_charges(charges);
    let mut pot = potential_scratch(mol.natoms);
    let mut cache = ContainerCache::new();
    solv.update(mol, &mut cache).unwrap();
    solv.get_potential(&ctx, mol, &mut cache, &wfn, &mut pot)
        .unwrap();
    solv.get_energy(&ctx, mol, &mut cache, &wfn).unwrap();

    for ii in 0..mol.natoms {
        let diff = (pot.vat[[ii, 0]] - vat[ii]).abs();
        assert!(
            diff <= THR,
            "Potential does not match at atom {ii}: got {:.16e}, finite-diff {:.16e}, diff {:.3e}",
            pot.vat[[ii, 0]],
            vat[ii],
            diff
        );
    }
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
fn test_g_sasa() {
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
    let rad = radius_table(&mol, get_vdw_rad_bondi);
    let input = GenericCds::new(rad, 0.3, 110, TENSION_WATER, Some(hbond_water()));
    test_g_sasa_helper(&mut mol, input.clone(), &qat);
    test_g_nonscf_sasa_helper(&mut mol, input);
}

#[test]
fn test_p_sasa() {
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
    let rad = radius_table(&mol, get_vdw_rad_d3);
    let input = GenericCds::new(rad, 2.2, 110, TENSION_WATER, Some(hbond_water()));
    test_p_sasa_helper(&mol, input, &qat);
}

#[test]
fn test_e_alpb_gfn1_all_solvents() {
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
        -1.87575467176401E-2,-2.19756935070354E-2,-7.59897506913909E-3,
        -1.28403478505020E-2,-1.39686149805164E-2,-1.08664447124936E-2,
        -1.04964421005823E-2,-1.14057753202729E-2,-7.06543816921921E-3,
        -1.44521134955677E-2,-1.44911028376612E-2,-8.97886030389678E-3,
        -1.95763354166587E-2,-1.14400229683406E-2,-8.60633510983436E-3,
        -1.12789113389271E-2,-1.11505748030504E-2,-8.81015006824253E-3,
        -9.43366007096800E-3,-9.76784539429431E-3,-5.54432225159284E-3,
        -1.20189216613106E-2,-1.09141276818639E-2,-4.39565407359322E-3,
        -1.03868393814325E-2,
    ];

    let mol = get_structure("MB16-43", "04");
    for (solvent, r#ref) in solvents.iter().zip(refs.iter()) {
        test_e(
            &mol,
            method_model(solvent, MethodFamily::Gfn1, true),
            &qat,
            *r#ref,
        );
    }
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
fn test_e_gbsa_gfn1_all_solvents() {
    #[rustfmt::skip]
    let qat = [
         2.08159387594211E-1,-3.78010519998818E-1, 3.36498247356244E-2,
        -4.11556158912895E-1, 8.14928196660512E-2,-2.00886649303053E-1,
         2.44756994282684E-1, 2.54580499189089E-2, 2.59835128092562E-1,
         4.21683321877209E-1, 1.37097163086023E-1, 4.06951664942900E-2,
        -1.10955378625897E-1,-6.44033540918074E-2,-1.91525919028143E-1,
        -9.54898757869102E-2,
    ];
    #[rustfmt::skip]
    let solvents = [
        "acetone", "acetonitrile", "benzene", "ch2cl2", "chcl3", "cs2",
        "dmso", "ether", "methanol", "thf", "toluene", "water",
    ];
    #[rustfmt::skip]
    let refs = [
        -2.16720081179071E-3,-3.28426923492598E-2,-2.52277980102607E-2,
        -2.41431963258825E-2,-2.41431963258825E-2,-4.54197252450546E-3,
        -3.28426923492598E-2,-2.62339810005497E-2,-2.55870388212558E-2,
        -2.95720285475705E-2,-2.52277980102607E-2,-1.87472790863901E-2,
    ];

    let mol = get_structure("MB16-43", "06");
    for (solvent, r#ref) in solvents.iter().zip(refs.iter()) {
        test_e(
            &mol,
            method_model(solvent, MethodFamily::Gfn1, false),
            &qat,
            *r#ref,
        );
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
fn test_e_charged_alpb_gfn1() {
    let mol = get_structure("UPU23", "0a");
    let qat = charged_qat();
    test_e(
        &mol,
        method_model("water", MethodFamily::Gfn1, true),
        &qat,
        -1.74474048674407E-2,
    );
}

#[test]
fn test_e_charged_alpb_gfn2() {
    let mol = get_structure("UPU23", "0a");
    let qat = charged_qat();
    test_e(&mol, gfn2_model("water", true), &qat, -7.40555251354138E-3);
}

#[test]
fn test_e_charged_gbsa_gfn1() {
    let mol = get_structure("UPU23", "0a");
    let qat = charged_qat();
    test_e(
        &mol,
        method_model("water", MethodFamily::Gfn1, false),
        &qat,
        8.78720929142896E-3,
    );
}

#[test]
fn test_e_charged_gbsa_gfn2() {
    let mol = get_structure("UPU23", "0a");
    let qat = charged_qat();
    test_e(&mol, gfn2_model("water", false), &qat, -1.68750629525887E-2);
}

#[test]
fn test_g_cds() {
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
    test_g(&mut mol, gfn2_model("water", true), &qat);
}

#[test]
fn test_g_cds_nonscf() {
    let mut mol = get_structure("MB16-43", "07");
    test_g_nonscf(&mut mol, gfn2_model("water", true));
}

#[test]
fn test_p_cds() {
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
    test_p(&mol, gfn2_model("water", true), &qat);
}

#[test]
fn test_unsupported_solvent() {
    let mol = get_structure("MB16-43", "04");
    let solvent = get_solvent_data("aniline").unwrap();
    let err = CdsModel::from_reference(solvent, MethodFamily::Gfn1, false).unwrap_err();
    assert!(
        err.to_string()
            .contains("Unsupported CDS solvent parameters"),
        "unexpected unsupported-solvent error for {} atoms: {err}",
        mol.natoms
    );
}
