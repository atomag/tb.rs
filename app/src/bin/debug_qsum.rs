use mctc::io::{read_structure, CoordinateUnit};
use nalgebra::{DMatrix, SymmetricEigen};
use tblite::calculator::{Calculator, CalculatorBuilder};
use tblite::scf::iterator::build_integral_bundle_for_structure;
use tblite::scf::shell_coulomb::shell_coulomb_energy;
use tblite::scf::solver::check_orthonormality;
use tblite::xtb::calculator::XtbCalculator;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 2 {
        eprintln!("usage: debug_qsum <geometry>");
        std::process::exit(2);
    }
    let structure = read_structure(
        std::path::Path::new(&args[1]),
        None,
        CoordinateUnit::Angstrom,
    )
    .expect("read");
    let calc = CalculatorBuilder::gfn2(&structure).expect("calc");
    let result = calc.single_point(&structure, None).expect("sp");
    let qsum: f64 = result
        .wfn
        .qat
        .first()
        .map(|q| q.iter().sum())
        .unwrap_or(0.0);
    let n0at_sum: f64 = result.wfn.n0at.iter().sum();
    let focc_sum: f64 = result.wfn.focc.iter().map(|f| f.iter().sum::<f64>()).sum();
    let nel_sum: f64 = result.wfn.nel.iter().sum();
    let mut tr_ps = f64::NAN;
    let mut ortho_err = f64::NAN;
    let mut s_min = f64::NAN;
    let mut s_max = f64::NAN;
    let mut e_shell = f64::NAN;
    let mut e_third = f64::NAN;
    let mut e_effective_atomic = f64::NAN;
    if let Some(xtb) = calc.as_any().downcast_ref::<XtbCalculator>() {
        let ints = build_integral_bundle_for_structure(&xtb.basis, &structure).expect("integrals");
        tr_ps = result.wfn.density[0].dot(&ints.overlap).diag().sum();
        ortho_err = check_orthonormality(&result.wfn.coeff[0], &ints.overlap);
        let (nr, nc) = ints.overlap.dim();
        let mut flat = Vec::with_capacity(nr * nc);
        for i in 0..nr {
            for j in 0..nc {
                flat.push(ints.overlap[[i, j]]);
            }
        }
        let s = DMatrix::from_row_slice(nr, nc, &flat);
        let se = SymmetricEigen::new(s);
        s_min = se.eigenvalues.min();
        s_max = se.eigenvalues.max();

        e_shell = shell_coulomb_energy(&structure, &xtb.basis, &result.wfn);
        e_third = third_order_energy_like_scf(&result.wfn, &xtb.h0, &xtb.basis, &structure);
        e_effective_atomic = xtb.coulomb.energy(&result.wfn, &structure);
    }
    println!(
        "periodic={:?} energy={:.12} scf={:.12} e_shell={:.12} e_3rd={:.12} e_eff_atomic={:.12} qsum={:.12} nocc={:.6} n0at_sum={:.6} focc_sum={:.6} nel={:?} nel_sum={:.6} trPS={:.6} ortho_err={:.3e} s_min={:.3e} s_max={:.3e} nao={} ao2at={} ao2sh={} iters={} conv={}",
        structure.periodic,
        result.energy,
        result.scf_energy,
        e_shell,
        e_third,
        e_effective_atomic,
        qsum,
        result.wfn.nocc,
        n0at_sum,
        focc_sum,
        result.wfn.nel,
        nel_sum,
        tr_ps,
        ortho_err,
        s_min,
        s_max,
        result.wfn.focc.first().map(|f| f.len()).unwrap_or(0),
        result.wfn.ao_to_atom.len(),
        result.wfn.ao_to_shell.len(),
        result.iterations,
        result.converged
    );
}

fn third_order_energy_like_scf(
    wfn: &tblite::wavefunction::Wavefunction,
    hamiltonian: &tblite::xtb::h0::CoreHamiltonian,
    basis: &tblite::basis::BasisSet,
    structure: &mctc::io::Structure,
) -> f64 {
    if wfn.qat.is_empty() || wfn.qat[0].len() < structure.natoms {
        return 0.0;
    }

    let mut energy = 0.0;
    for iat in 0..structure.natoms {
        let element = structure.elements[iat];
        let Some(type_i) = hamiltonian.element_map.iter().position(|&e| e == element) else {
            continue;
        };
        if type_i >= hamiltonian.kq2.ncols() {
            continue;
        }

        let q_atom = wfn.qat[0][iat];
        let is = basis.ish_at[iat];
        let nsh = basis.nsh_at[iat].min(hamiltonian.mshell);
        for ish_local in 0..nsh {
            let ish = is + ish_local;
            if ish >= wfn.qsh[0].len() {
                continue;
            }
            let gamma = hamiltonian.kq2[[ish_local, type_i]];
            let qsh = wfn.qsh[0][ish];
            energy += gamma * qsh.powi(3) / 3.0;
        }
        let _ = q_atom;
    }
    energy
}
