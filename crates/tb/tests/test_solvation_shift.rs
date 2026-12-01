//! Mirror of `ref/tblite/test/unit/test_solvation_shift.f90`.

use mctc::env::Real;
use mctc::io::{Element, PeriodicBoundary, Structure};
use nalgebra::Point3;
use ndarray::array;
use tb::solvation::{
    get_solvent_data, MethodFamily, ShiftInput, ShiftModel, SolutionState, SolvationModel, Solvent,
};

const THR: Real = 100.0 * Real::EPSILON;

fn test_mol() -> Structure {
    Structure {
        natoms: 1,
        elements: vec![Element::Hydrogen],
        positions: vec![Point3::new(0.0, 0.0, 0.0)],
        lattice: None,
        periodic: PeriodicBoundary::None,
        charges: None,
        total_charge: 0.0,
        num_unpaired: 0,
    }
}

fn test_e(mol: &Structure, input: ShiftInput, r#ref: Real, method: MethodFamily) {
    let mut scratch_input = input;
    scratch_input.method = method;

    let solv = ShiftModel::new(scratch_input).unwrap();
    let state = solv.calculate(mol, &array![0.0]).unwrap();

    let diff = (state.energy - r#ref).abs();
    assert!(
        diff <= THR,
        "Energy does not match reference: got {:.16e}, reference {:.16e}, diff {:.3e}",
        state.energy,
        r#ref,
        diff
    );
}

fn solvent(name: &str) -> Solvent {
    get_solvent_data(name).unwrap()
}

#[test]
fn test_e_alpb_gfn2_all_solvents() {
    let mol = test_mol();
    #[rustfmt::skip]
    let solvents = [
        "acetone", "acetonitrile", "aniline", "benzaldehyde", "benzene",
        "ch2cl2", "chcl3", "cs2", "dioxane", "dmf", "dmso", "ethanol",
        "ether", "ethylacetate", "furane", "hexadecane", "hexane",
        "nitromethane", "methanol", "octanol", "phenol", "thf", "toluene",
        "water", "woctanol",
    ];
    #[rustfmt::skip]
    let refs_bar1mol = [
        8.95537409262417E-3, 8.22988757996136E-3, 6.00365174170799E-3,
        5.29205499543163E-3, 7.70568145464064E-3, 7.17993018930200E-3,
        6.92225207178554E-3, 8.01170085026346E-3, 5.80234080502634E-3,
        9.03982927966215E-3, 1.02259268778103E-2, 6.44249646259719E-3,
        7.98467040578235E-3, 5.45002953461799E-3, 5.01783774913864E-3,
        7.42815990763873E-3, 7.84458864824169E-3, 5.44750394725157E-3,
        6.97615264444313E-3, 5.37090220339446E-3, 5.45892065137498E-3,
        8.35604827278334E-3, 5.23937596608403E-3, 4.11199252528792E-3,
        5.54333830909911E-3,
    ];
    #[rustfmt::skip]
    let refs_reference = [
        1.14198963630367E-2, 1.10172780028923E-2, 8.26361632731035E-3,
        7.44703210664113E-3, 9.97825973391251E-3, 9.77748363069363E-3,
        9.30558213043000E-3, 1.06613604701332E-2, 8.12383462098212E-3,
        1.14613175326774E-2, 1.27230044326928E-2, 9.12491103460036E-3,
        1.01221123503528E-2, 7.81538877064125E-3, 7.49262077305109E-3,
        9.35033306897792E-3, 9.76676180958088E-3, 8.21137302359659E-3,
        1.00046976200278E-2, 7.11964926329176E-3, 7.75418649336047E-3,
        1.07214075088065E-2, 7.51195424535590E-3, 7.90514525342083E-3,
        7.29208536899641E-3,
    ];

    for ((solvent_name, ref_bar1mol), ref_reference) in solvents
        .iter()
        .zip(refs_bar1mol.iter())
        .zip(refs_reference.iter())
    {
        let input = ShiftInput::new(MethodFamily::Gfn2, solvent(solvent_name))
            .with_state(SolutionState::Bar1Mol)
            .with_alpb(true);
        test_e(&mol, input, *ref_bar1mol, MethodFamily::Gfn2);

        let input = ShiftInput::new(MethodFamily::Gfn2, solvent(solvent_name))
            .with_state(SolutionState::Reference)
            .with_alpb(true);
        test_e(&mol, input, *ref_reference, MethodFamily::Gfn2);
    }
}

#[test]
fn test_e_gbsa_gfn2_all_solvents() {
    let mol = test_mol();
    #[rustfmt::skip]
    let solvents = [
        "acetone", "acetonitrile", "benzene", "ch2cl2", "chcl3", "cs2",
        "dmf", "dmso", "ether", "hexane", "methanol", "thf", "toluene",
        "water",
    ];
    #[rustfmt::skip]
    let refs_bar1mol = [
        7.04678383302601E-3, 5.07850817974356E-3, 7.55511270005529E-3,
        7.47206200177234E-3, 7.13802760282821E-3, 7.51040424359422E-3,
        6.38830191828239E-3, 8.19297097398559E-3, 6.76591459154802E-3,
        7.72252129600845E-3, 6.38816235066849E-3, 6.43059788527107E-3,
        7.55511270005529E-3, 4.88867595421726E-3,
    ];
    #[rustfmt::skip]
    let refs_reference = [
        9.51130610343859E-3, 7.86589860267454E-3, 9.82769097932716E-3,
        1.00696154431639E-2, 9.52135766147267E-3, 1.01600638634640E-2,
        8.80979017129767E-3, 1.06900485288681E-2, 8.90335653611850E-3,
        9.64469445734764E-3, 9.41670732625320E-3, 8.79595712129432E-3,
        9.67172007087124E-3, 8.68182868235016E-3,
    ];

    for ((solvent_name, ref_bar1mol), ref_reference) in solvents
        .iter()
        .zip(refs_bar1mol.iter())
        .zip(refs_reference.iter())
    {
        let input = ShiftInput::new(MethodFamily::Gfn2, solvent(solvent_name))
            .with_state(SolutionState::Bar1Mol)
            .with_alpb(false);
        test_e(&mol, input, *ref_bar1mol, MethodFamily::Gfn2);

        let input = ShiftInput::new(MethodFamily::Gfn2, solvent(solvent_name))
            .with_state(SolutionState::Reference)
            .with_alpb(false);
        test_e(&mol, input, *ref_reference, MethodFamily::Gfn2);
    }
}

#[test]
fn test_unsupported_solvent() {
    let input = ShiftInput::new(MethodFamily::Gfn2, solvent("aniline"))
        .with_state(SolutionState::Bar1Mol)
        .with_alpb(false);
    let err = ShiftModel::new(input).unwrap_err();
    assert!(format!("{err}").contains("Unsupported shift parameters"));
}
