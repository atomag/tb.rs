//! GFN2 basis construction using the built-in shell tables.

use super::parameters::basis;
use crate::basis::r#type::{integral_cutoff, BasisSet, Cgto};
use crate::basis::slater::slater_to_gaussian;
use crate::error::{Error, Result};
use mctc::env::Real;
use mctc::io::Structure;
use std::collections::{HashMap, HashSet};

impl BasisSet {
    /// Create GFN2-xTB basis set
    ///
    /// Reference: tblite/src/tblite/xtb/gfn2.f90
    pub fn new_gfn2(structure: &Structure) -> Result<Self> {
        let mut atom_types = Vec::with_capacity(structure.natoms);
        let mut atomic_numbers = Vec::with_capacity(structure.natoms);

        // Collect unique element types
        let mut unique_elements = Vec::new();
        let mut unique_set = HashSet::new();
        for &element in &structure.elements {
            let z = element.atomic_number() as usize;
            if z > basis::MAX_ELEM {
                return Err(Error::InvalidInput(format!(
                    "Element with atomic number {} > {} (Radon) not supported by GFN2",
                    z,
                    basis::MAX_ELEM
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
        let mshell = basis::MAX_SHELL;
        let mut nsh_id = vec![0; ntyp];
        let mut cgtos = vec![vec![]; mshell * ntyp];
        let mut maxl = 0;
        let mut min_alpha = Real::INFINITY;
        let intcut = integral_cutoff(1.0);

        for isp in 0..ntyp {
            let z = unique_elements[isp];
            let nshell = basis::NSHELL[z];
            nsh_id[isp] = nshell;

            for ish in 0..nshell {
                let n = basis::PRINCIPAL_QN[z][ish];
                let l = basis::ANG_SHELL[z][ish];
                let nprim = basis::NPRIM[z][ish];
                let zeta = basis::ZETA[z][ish];

                if nprim == 0 {
                    return Err(Error::InvalidInput(format!(
                        "no primitives provided for shell {ish} of element {z}"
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
                    gamma: 0.0,
                };

                if l > maxl {
                    maxl = l;
                }

                cgtos[ish * ntyp + isp].push(cgto);
            }
        }

        // Now build all basis set index arrays - following tblite/src/tblite/basis/type.f90
        let mut basis = Self {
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
                let l = basis::ANG_SHELL[z][ish];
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
}
