//! CEH (Charge Extended Hückel) basis set construction
//!
//! Reference: tblite/src/tblite/ceh/ceh.f90 (add_ceh_basis subroutine)
//!
//! This module builds minimal basis sets from CEH parameters.

use crate::basis::r#type::{BasisSet, Cgto};
use crate::basis::slater::slater_to_gaussian;
use crate::ceh::ceh_data;
use mctc::env::{Error, Real, Result};
use mctc::io::Structure;
use std::collections::{HashMap, HashSet};

/// Build a CEH basis set for a structure
///
/// CEH uses a minimal basis with STO-NG contractions derived from Slater exponents.
/// Reference: tblite/src/tblite/ceh/ceh.f90
pub fn build_ceh_basis(structure: &Structure) -> Result<BasisSet> {
    let mut atom_types = Vec::with_capacity(structure.natoms);
    let mut atomic_numbers = Vec::with_capacity(structure.natoms);

    // Collect unique element types
    let mut unique_elements = Vec::new();
    let mut unique_set = HashSet::new();
    for &element in &structure.elements {
        let z = element.atomic_number() as usize;
        if z > ceh_data::CEH_MAX_ELEM {
            return Err(Error::InvalidInput(format!(
                "Element with atomic number {} > {} (Lr) not supported by CEH",
                z,
                ceh_data::CEH_MAX_ELEM
            )));
        }
        if unique_set.insert(z) {
            unique_elements.push(z);
        }
    }

    let ntyp = unique_elements.len();
    let mut z_to_idx = HashMap::new();
    for (idx, &z) in unique_elements.iter().enumerate() {
        z_to_idx.insert(z, idx);
    }

    // Initialize nsh_id and cgtos
    let mshell = ceh_data::CEH_MAX_SHELL;
    let mut nsh_id = vec![0; ntyp];
    let mut cgtos = vec![vec![]; mshell * ntyp];
    let mut maxl = 0;
    let mut min_alpha = Real::INFINITY;
    let intcut = 25.0; // Default integral cutoff for CEH (matches Fortran with acc=1.0)

    for isp in 0..ntyp {
        let z = unique_elements[isp];
        let nshell = ceh_data::CEH_NSHELL[z - 1];
        nsh_id[isp] = nshell;

        for ish in 0..nshell {
            let n = ceh_data::CEH_PRINCIPAL_QN[z - 1][ish];
            let l = ceh_data::CEH_ANG_SHELL[z - 1][ish];
            let nprim = ceh_data::CEH_NGAUSS[z - 1][ish];
            let zeta = ceh_data::CEH_SLATER_ZETA[z - 1][ish];

            if nprim == 0 {
                return Err(Error::InvalidInput(format!(
                    "no primitives provided for shell {} of element {}",
                    ish, z
                )));
            }

            let (exponents, coefficients) = slater_to_gaussian(zeta, n, l, nprim, true)?;
            let min_alpha_shell = exponents.iter().copied().min_by(|a, b| a.total_cmp(b));
            if let Some(alpha) = min_alpha_shell {
                min_alpha = min_alpha.min(alpha);
            }

            let cgto = Cgto {
                angular: l,
                nprim,
                exponents,
                coefficients,
                gamma: ceh_data::CEH_SHPOLY[z - 1][ish],
            };

            if l > maxl {
                maxl = l;
            }

            cgtos[ish * ntyp + isp].push(cgto);
        }
    }

    // Build basis set index arrays
    let mut basis = BasisSet {
        maxl,
        nsh: 0,
        nao: 0,
        intcut,
        min_alpha,
        nsh_id,
        nsh_at: vec![],
        nao_sh: vec![],
        iao_sh: vec![],
        ish_at: vec![],
        atomic_numbers: Vec::new(),
        atom_types: Vec::new(),
        sh2type: vec![],
        ao2at: vec![],
        ao2sh: vec![],
        sh2at: vec![],
        cgtos,
    };

    // Number of shells per atom
    basis.nsh_at.resize(structure.natoms, 0);
    for iat in 0..structure.natoms {
        let z = structure.elements[iat].atomic_number() as usize;
        let isp = *z_to_idx.get(&z).unwrap();
        basis.nsh_at[iat] = basis.nsh_id[isp];
        atom_types.push(isp);
        atomic_numbers.push(z);
    }

    basis.atom_types = atom_types;
    basis.atomic_numbers = atomic_numbers;

    // Total number of shells
    basis.nsh = basis.nsh_at.iter().sum();
    basis.ish_at.resize(structure.natoms, 0);
    basis.sh2at.resize(basis.nsh, 0);
    basis.sh2type.resize(basis.nsh, 0);
    let mut ii = 0;
    for iat in 0..structure.natoms {
        basis.ish_at[iat] = ii;
        let nsh = basis.nsh_at[iat];
        for ish in 0..nsh {
            basis.sh2at[ii + ish] = iat;
            basis.sh2type[ii + ish] = basis.atom_types[iat];
        }
        ii += nsh;
    }

    // Number of AOs per shell (2l + 1)
    basis.nao_sh.resize(basis.nsh, 0);
    for iat in 0..structure.natoms {
        let z = structure.elements[iat].atomic_number() as usize;
        let isp = z_to_idx.get(&z).unwrap();
        let is = basis.ish_at[iat];

        for ish in 0..basis.nsh_id[*isp] {
            let l = ceh_data::CEH_ANG_SHELL[z - 1][ish];
            basis.nao_sh[is + ish] = 2 * l + 1;
        }
    }

    // Total number of AOs
    basis.nao = basis.nao_sh.iter().sum();
    basis.iao_sh.resize(basis.nsh, 0);
    basis.ao2sh.resize(basis.nao, 0);
    basis.ao2at.resize(basis.nao, 0);
    ii = 0;
    for ish in 0..basis.nsh {
        basis.iao_sh[ish] = ii;
        let nao = basis.nao_sh[ish];

        for iao in 0..nao {
            basis.ao2sh[ii + iao] = ish;
            basis.ao2at[ii + iao] = basis.sh2at[ish];
        }
        ii += nao;
    }

    Ok(basis)
}

/// Get shell information for a structure
///
/// Returns the total number of shells, AOs, and per-atom shell counts
pub fn get_shell_info(structure: &Structure) -> Result<(usize, usize, Vec<usize>)> {
    let mut nsh_at = Vec::with_capacity(structure.natoms);
    let mut nsh_total = 0;
    let mut nao_total = 0;

    for &element in &structure.elements {
        let z = element.atomic_number() as usize;
        if z > ceh_data::CEH_MAX_ELEM {
            return Err(Error::InvalidInput(format!(
                "Element with atomic number {} > {} (Lr) not supported by CEH",
                z,
                ceh_data::CEH_MAX_ELEM
            )));
        }

        let nshell = ceh_data::CEH_NSHELL[z - 1];
        nsh_at.push(nshell);
        nsh_total += nshell;

        // Count AOs
        for ish in 0..nshell {
            let l = ceh_data::CEH_ANG_SHELL[z - 1][ish];
            nao_total += 2 * l + 1;
        }
    }

    Ok((nsh_total, nao_total, nsh_at))
}

/// Get reference occupations for a structure
///
/// Returns reference occupations per shell
pub fn get_reference_occupations(structure: &Structure) -> Result<Vec<Vec<Real>>> {
    let mut ref_occ = Vec::with_capacity(structure.natoms);

    for &element in &structure.elements {
        let z = element.atomic_number() as usize;
        if z > ceh_data::CEH_MAX_ELEM {
            return Err(Error::InvalidInput(format!(
                "Element with atomic number {} > {} (Lr) not supported by CEH",
                z,
                ceh_data::CEH_MAX_ELEM
            )));
        }

        let nshell = ceh_data::CEH_NSHELL[z - 1];
        let mut atom_ref_occ = Vec::with_capacity(nshell);

        for ish in 0..nshell {
            let occ = ceh_data::CEH_REFERENCE_OCC[z - 1][ish];
            atom_ref_occ.push(occ);
        }

        ref_occ.push(atom_ref_occ);
    }

    Ok(ref_occ)
}

/// Calculate total number of electrons (for determining occupation)
pub fn count_electrons(structure: &Structure, charge: Real) -> Real {
    let mut nel = 0.0;
    for &element in &structure.elements {
        let z = element.atomic_number() as usize;
        nel += z as Real;
    }
    nel - charge
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;

    #[test]
    fn test_ceh_basis_h2o() {
        let elements = vec![Element::H, Element::H, Element::O];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.75, 0.0, 0.0),
            Point3::new(0.5, 0.5, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let basis = build_ceh_basis(&structure).unwrap();
        // H: 1s (1 AO), O: 2s + 2p (1 + 3 = 4 AOs)
        // Total: 1 + 1 + 4 = 6 AOs
        assert_eq!(basis.nao, 6);
        assert_eq!(basis.nsh, 4); // 1 + 1 + 2 = 4 shells
    }

    #[test]
    fn test_ceh_basis_methane() {
        let elements = vec![Element::C, Element::H, Element::H, Element::H, Element::H];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.63, 0.63, 0.63),
            Point3::new(-0.63, -0.63, 0.63),
            Point3::new(-0.63, 0.63, -0.63),
            Point3::new(0.63, -0.63, -0.63),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let basis = build_ceh_basis(&structure).unwrap();
        // C: 2s + 2p (1 + 3 = 4 AOs), 4x H: 1s (1 AO each)
        // Total: 4 + 4 = 8 AOs
        assert_eq!(basis.nao, 8);
    }

    #[test]
    fn test_shell_info_h2() {
        let elements = vec![Element::H, Element::H];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.74, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();

        let (nsh, nao, nsh_at) = get_shell_info(&structure).unwrap();
        assert_eq!(nsh, 2);
        assert_eq!(nao, 2);
        assert_eq!(nsh_at, vec![1, 1]);
    }

    #[test]
    fn test_reference_occupations() {
        let elements = vec![Element::H, Element::O];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.96, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();

        let ref_occ = get_reference_occupations(&structure).unwrap();
        assert_eq!(ref_occ.len(), 2);
        // H has 1 shell with ref occ 1.0
        assert_eq!(ref_occ[0], vec![1.0]);
        // O has 2 shells (s and p) with ref occ [2.0, 4.0]
        assert_eq!(ref_occ[1], vec![2.0, 4.0]);
    }

    #[test]
    fn test_unsupported_element() {
        // Element with Z=104 is not supported
        let elements = vec![Element::from_atomic_number(104).unwrap()];
        let positions = vec![Point3::new(0.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();

        let result = build_ceh_basis(&structure);
        assert!(result.is_err());
    }
}
