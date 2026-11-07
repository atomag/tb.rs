//! GAMESS / AIMPAC `.wfn` wavefunction serialization for `BasisSet` + `ElectronicState`.

use std::fmt::Write as _;
use std::io::Write;

use crate::basis::BasisSet;
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::integral::overlap::{
    spherical_coefficients_to_cartesian, LMAP, LX, MLAO, MSAO,
};
use mctc::env::Real;
use mctc::io::Structure;

fn format_fortran_d(val: f64, width: usize, prec: usize) -> String {
    let s = format!("{val:width$.prec$E}");
    s.replacen('E', "D", 1)
}

fn it_from_powers(lx: usize, ly: usize, lz: usize) -> Result<usize> {
    let code = match (lx, ly, lz) {
        (0, 0, 0) => 1,
        (1, 0, 0) => 2,
        (0, 1, 0) => 3,
        (0, 0, 1) => 4,
        (2, 0, 0) => 5,
        (0, 2, 0) => 6,
        (0, 0, 2) => 7,
        (1, 1, 0) => 8,
        (1, 0, 1) => 9,
        (0, 1, 1) => 10,
        (3, 0, 0) => 11,
        (0, 3, 0) => 12,
        (0, 0, 3) => 13,
        (2, 1, 0) => 14,
        (2, 0, 1) => 15,
        (0, 2, 1) => 16,
        (1, 2, 0) => 17,
        (1, 0, 2) => 18,
        (0, 1, 2) => 19,
        (1, 1, 1) => 20,
        (4, 0, 0) => 21,
        (0, 4, 0) => 22,
        (0, 0, 4) => 23,
        (3, 1, 0) => 24,
        (3, 0, 1) => 25,
        (1, 3, 0) => 26,
        (0, 3, 1) => 27,
        (1, 0, 3) => 28,
        (0, 1, 3) => 29,
        (2, 2, 0) => 30,
        (2, 0, 2) => 31,
        (0, 2, 2) => 32,
        (2, 1, 1) => 33,
        (1, 2, 1) => 34,
        (1, 1, 2) => 35,
        _ => {
            return Err(Error::InvalidInput(format!(
                "wfn export supports shells up to g (l <= 4), got powers ({lx}, {ly}, {lz})"
            )))
        }
    };
    Ok(code)
}

/// Format a converged [`ElectronicState`] and [`BasisSet`] into a GAMESS `.wfn` string.
pub fn wfn_string(
    structure: &Structure,
    basis: &BasisSet,
    wfn: &ElectronicState,
    title: &str,
    total_energy: Option<f64>,
) -> Result<String> {
    crate::fields::validate_structure_atoms(structure)?;
    let nao = basis.nao();
    if nao == 0 {
        return Err(Error::InvalidInput(
            "cannot export wfn with an empty basis".into(),
        ));
    }
    if wfn.nspin != 1 && wfn.nspin != 2 {
        return Err(Error::InvalidInput(format!(
            "wfn export supports 1 or 2 spin channels, got {}",
            wfn.nspin
        )));
    }
    for spin in 0..wfn.nspin {
        let coeff = wfn.coeff.get(spin).ok_or_else(|| {
            Error::InvalidInput(format!("missing orbital coefficients for spin {spin}"))
        })?;
        let emo = wfn.emo.get(spin).ok_or_else(|| {
            Error::InvalidInput(format!("missing orbital energies for spin {spin}"))
        })?;
        let focc = wfn.focc.get(spin).ok_or_else(|| {
            Error::InvalidInput(format!("missing orbital occupations for spin {spin}"))
        })?;
        if coeff.dim() != (nao, nao) || emo.len() != nao || focc.len() != nao {
            return Err(Error::InvalidInput(format!(
                "inconsistent electronic state dimensions for spin {spin} (nao={nao})"
            )));
        }
    }

    struct ShellPrimMap {
        ao_offset: usize,
        angular: usize,
        n_sph: usize,
        n_cart: usize,
        exponents: Vec<Real>,
        coefficients: Vec<Real>,
        it_codes: Vec<usize>,
        atom_one_based: usize,
    }

    let mut shell_maps = Vec::with_capacity(basis.nsh());
    let mut icent = Vec::new();
    let mut itype = Vec::new();
    let mut exponents = Vec::new();

    for iat in 0..structure.natoms {
        let sh_start = basis.ish_at[iat];
        let nsh_at = basis.nsh_at[iat];
        for local_sh in 0..nsh_at {
            let ish = sh_start + local_sh;
            let cgto = basis.shell_cgto(ish)?;
            let l = cgto.angular;
            if l > 4 {
                return Err(Error::InvalidInput(format!(
                    "wfn export supports shells up to g (l <= 4), shell {ish} has l={l}"
                )));
            }
            let n_sph = MSAO[l];
            let n_cart = MLAO[l];
            let ao_offset = basis.iao_sh[ish];
            let l_offset = LMAP[l];
            let mut it_codes = Vec::with_capacity(n_cart);
            for c_idx in 0..n_cart {
                let idx = l_offset + c_idx;
                it_codes.push(it_from_powers(LX[0][idx], LX[1][idx], LX[2][idx])?);
            }
            for ip in 0..cgto.nprim {
                let exp = cgto.exponents[ip];
                for &it in &it_codes {
                    icent.push(iat + 1);
                    itype.push(it);
                    exponents.push(exp);
                }
            }
            shell_maps.push(ShellPrimMap {
                ao_offset,
                angular: l,
                n_sph,
                n_cart,
                exponents: cgto.exponents[..cgto.nprim].to_vec(),
                coefficients: cgto.coefficients[..cgto.nprim].to_vec(),
                it_codes,
                atom_one_based: iat + 1,
            });
        }
    }
    let _ = shell_maps
        .iter()
        .map(|s| (s.exponents.len(), s.it_codes.len(), s.atom_one_based))
        .count();

    let nprim = exponents.len();
    // Collect occupied orbitals (or all orbitals if none have occupation > 1e-8).
    let mut mo_list: Vec<(usize, usize, f64, f64)> = Vec::new();
    for spin in 0..wfn.nspin {
        let occ = wfn
            .logical_occupation(spin)
            .ok_or_else(|| Error::InvalidInput("missing logical occupation".into()))?;
        let emo = &wfn.emo[spin];
        for mo in 0..nao {
            if occ[mo].abs() > 1e-8 {
                mo_list.push((spin, mo, occ[mo], emo[mo]));
            }
        }
    }
    if mo_list.is_empty() {
        for spin in 0..wfn.nspin {
            let occ = wfn
                .logical_occupation(spin)
                .ok_or_else(|| Error::InvalidInput("missing logical occupation".into()))?;
            let emo = &wfn.emo[spin];
            for mo in 0..nao {
                mo_list.push((spin, mo, occ[mo], emo[mo]));
            }
        }
    }

    let nmo = mo_list.len();
    let natoms = structure.natoms;
    let mut out = String::new();
    let clean_title = title.lines().next().unwrap_or("ctb wavefunction");
    writeln!(out, "{clean_title}").unwrap();
    writeln!(
        out,
        "GAUSSIAN            {nmo:3} MOL ORBITALS    {nprim:4} PRIMITIVES      {natoms:3} NUCLEI"
    )
    .unwrap();

    for (iat, (element, pos)) in structure
        .elements
        .iter()
        .zip(&structure.positions)
        .enumerate()
    {
        let sym = element.symbol();
        let charge = f64::from(element.atomic_number());
        writeln!(
            out,
            " {:<3}{:4}    (CENTRE{:3}) {:12.8}{:12.8}{:12.8}  CHARGE = {:5.1}",
            sym,
            iat + 1,
            iat + 1,
            pos.x,
            pos.y,
            pos.z,
            charge,
        )
        .unwrap();
    }

    for chunk in icent.chunks(20) {
        write!(out, "CENTRE ASSIGNMENTS  ").unwrap();
        for &c in chunk {
            write!(out, "{c:3}").unwrap();
        }
        writeln!(out).unwrap();
    }

    for chunk in itype.chunks(20) {
        write!(out, "TYPE ASSIGNMENTS    ").unwrap();
        for &t in chunk {
            write!(out, "{t:3}").unwrap();
        }
        writeln!(out).unwrap();
    }

    for chunk in exponents.chunks(5) {
        write!(out, "EXPONENTS ").unwrap();
        for &e in chunk {
            write!(out, " {}", format_fortran_d(e, 13, 7)).unwrap();
        }
        writeln!(out).unwrap();
    }

    let mut cart_buf = [0.0; MLAO[4]];
    let mut prim_coeffs = Vec::with_capacity(nprim);
    for (mo_idx, &(spin, mo, occ, energy_eh)) in mo_list.iter().enumerate() {
        writeln!(
            out,
            "MO {:4}     MO 0.0        OCC NO = {:11.7}  ORB. ENERGY ={:12.6}",
            mo_idx + 1,
            occ,
            energy_eh,
        )
        .unwrap();

        prim_coeffs.clear();
        let coeff_mat = &wfn.coeff[spin];
        for sh in &shell_maps {
            let mut sph_slice = [0.0; MSAO[4]];
            for k in 0..sh.n_sph {
                sph_slice[k] = coeff_mat[[sh.ao_offset + k, mo]];
            }
            spherical_coefficients_to_cartesian(
                sh.angular,
                &sph_slice[..sh.n_sph],
                &mut cart_buf[..sh.n_cart],
            )?;
            for &c_prim in &sh.coefficients {
                for &c_cart in &cart_buf[..sh.n_cart] {
                    prim_coeffs.push(c_cart * c_prim);
                }
            }
        }

        for chunk in prim_coeffs.chunks(5) {
            for (idx, &c) in chunk.iter().enumerate() {
                if idx > 0 {
                    write!(out, " ").unwrap();
                }
                write!(out, "{}", format_fortran_d(c, 15, 8)).unwrap();
            }
            writeln!(out).unwrap();
        }
    }

    writeln!(out, "END DATA").unwrap();
    let energy = total_energy.unwrap_or(0.0);
    writeln!(
        out,
        " THE SCF ENERGY = {:20.12} THE VIRIAL(-V/T)=   2.00000000",
        energy
    )
    .unwrap();
    Ok(out)
}

/// Write a converged [`ElectronicState`] and [`BasisSet`] in GAMESS `.wfn` format.
pub fn write_wfn<W: Write>(
    mut writer: W,
    structure: &Structure,
    basis: &BasisSet,
    wfn: &ElectronicState,
    title: &str,
    total_energy: Option<f64>,
) -> Result<()> {
    let text = wfn_string(structure, basis, wfn, title, total_energy)?;
    writer.write_all(text.as_bytes()).map_err(Error::Io)
}
