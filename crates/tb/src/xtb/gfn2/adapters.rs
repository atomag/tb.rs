//! GFN2 parameter binding and method-specific construction adapters.
//!
//! Generic modules own reusable numerical kernels. This module owns selection
//! and projection of GFN2 parameter tables into those kernels.

use std::collections::{HashMap, HashSet};

use crate::basis::r#type::{integral_cutoff, BasisSet, Cgto};
use crate::basis::slater::slater_to_gaussian;
use crate::coulomb::charge::ChargeCoulomb;
use crate::coulomb::effective::EffectiveCoulomb;
use crate::coulomb::multipole::Multipole;
use crate::coulomb::thirdorder::ThirdOrderInteraction;
use crate::error::{Error, Result};
use crate::repulsion::effective::{
    create_repulsion_parameters, get_atomic_numbers, unique_elements, EffectiveRepulsion,
    RepulsionParameters, DEFAULT_CUTOFF, DEFAULT_KEXP, DEFAULT_KEXP_LIGHT, DEFAULT_REXP,
};
use crate::scf::geometry::build_scf_geometry_cache;
use crate::scf::runtime::PreparedGfn2ScfRuntime;
use crate::xtb::gfn2_basis_data as basis_data;
use crate::xtb::gfn2_coulomb_data::{GFN2_HUBBARD_DERIVS, GFN2_SHELL_HUBBARD_DERIVS};
use crate::xtb::h0::CoreHamiltonian;
use crate::xtb::{gfn2_basis_data, gfn2_coulomb_data};
use mctc::env::Real;
use mctc::io::{Element, Structure};
use ndarray::Array4;

use super::Gfn2Parameters;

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
            if z > basis_data::MAX_ELEM {
                return Err(Error::InvalidInput(format!(
                    "Element with atomic number {} > {} (Radon) not supported by GFN2",
                    z,
                    basis_data::MAX_ELEM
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
        let mshell = basis_data::MAX_SHELL;
        let mut nsh_id = vec![0; ntyp];
        let mut cgtos = vec![vec![]; mshell * ntyp];
        let mut maxl = 0;
        let mut min_alpha = Real::INFINITY;
        let intcut = integral_cutoff(1.0);

        for isp in 0..ntyp {
            let z = unique_elements[isp];
            let nshell = basis_data::NSHELL[z];
            nsh_id[isp] = nshell;

            for ish in 0..nshell {
                let n = basis_data::PRINCIPAL_QN[z][ish];
                let l = basis_data::ANG_SHELL[z][ish];
                let nprim = basis_data::NPRIM[z][ish];
                let zeta = basis_data::ZETA[z][ish];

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
                let l = basis_data::ANG_SHELL[z][ish];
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

impl ChargeCoulomb {
    /// Create from GFN2 parameters
    pub fn from_gfn2() -> Self {
        Self {
            cutoff: 40.0, // Bohr
            damp: 2.0,
            qref: 0.0,
            rcut: 10.0, // Long-range cutoff (from Fortran: rcut=10.0_wp)
            gexp: 2.0,  // Coulomb kernel exponent
            hubbard_screening: None,
            hubbard: None, // 4D Hubbard array, populated later
            atom_types: None,
        }
    }

    /// Build a compact GFN2 shell Hubbard tensor for only the elements in `structure`.
    pub fn set_gfn2_hubbard_for_structure(&mut self, structure: &Structure) {
        let mut unique_z = Vec::new();
        let mut atom_types = Vec::with_capacity(structure.natoms);
        for element in &structure.elements {
            let z = element.atomic_number() as usize;
            if z == 0 || z > gfn2_basis_data::MAX_ELEM {
                self.hubbard = None;
                self.atom_types = None;
                return;
            }
            let type_idx = match unique_z.iter().position(|&candidate| candidate == z) {
                Some(type_idx) => type_idx,
                None => {
                    unique_z.push(z);
                    unique_z.len() - 1
                }
            };
            atom_types.push(type_idx);
        }

        let mshell = gfn2_basis_data::MAX_SHELL;
        let ntyp = unique_z.len().max(1);
        let mut shell_hardness = vec![vec![0.0; mshell]; ntyp];
        for (type_idx, &z) in unique_z.iter().enumerate() {
            let nsh = gfn2_basis_data::NSHELL[z].min(mshell);
            for ish in 0..nsh {
                let l = gfn2_basis_data::ANG_SHELL[z][ish].min(mshell - 1);
                shell_hardness[type_idx][ish] = gfn2_coulomb_data::GFN2_HUBBARD_PARAMETER[z]
                    * (1.0 + gfn2_coulomb_data::GFN2_SHELL_HUBBARD_DELTA[z][l]);
            }
        }

        let mut array = Array4::zeros((mshell, mshell, ntyp, ntyp));
        for (type_i, &zi) in unique_z.iter().enumerate() {
            let nsh_i = gfn2_basis_data::NSHELL[zi].min(mshell);
            for (type_j, &zj) in unique_z.iter().enumerate() {
                let nsh_j = gfn2_basis_data::NSHELL[zj].min(mshell);
                for ish in 0..nsh_i {
                    for jsh in 0..nsh_j {
                        array[[jsh, ish, type_j, type_i]] =
                            0.5 * (shell_hardness[type_i][ish] + shell_hardness[type_j][jsh]);
                    }
                }
            }
        }

        self.hubbard = Some(array);
        self.atom_types = Some(atom_types);
    }
}

impl EffectiveCoulomb {
    /// Create from GFN2 defaults using system-specific static tables.
    pub fn from_gfn2(structure: &Structure) -> Self {
        let mut charge = ChargeCoulomb::from_gfn2();
        charge.set_gfn2_hubbard_for_structure(structure);
        Self {
            charge,
            multipole: None,
            uses_multipole_channels: true,
            multipole_cutoff: 15.0, // Bohr
            ewald: None,            // Initialize as None, set later if periodic
            wignerseitz: None,
        }
    }

    /// Create from GFN2 parameters struct with full Hubbard initialization
    pub fn from_gfn2_params(params: &Gfn2Parameters, structure: &Structure) -> Self {
        let mut charge = ChargeCoulomb::from_gfn2();
        charge.gexp = params.gexp;
        charge.set_hubbard_parameters_from_nested(&params.hubbard);
        charge.set_atom_types(
            structure
                .elements
                .iter()
                .map(|element| element.atomic_number() as usize)
                .collect(),
        );
        Self {
            charge,
            multipole: None,
            uses_multipole_channels: true,
            multipole_cutoff: 15.0, // Bohr
            ewald: None,
            wignerseitz: None,
        }
    }
}

pub(crate) fn gfn2_shell_hubbard_derivs(
    structure: &Structure,
    basis: &BasisSet,
    mshell: usize,
) -> Result<(Vec<Vec<f64>>, Vec<usize>)> {
    let max_z = structure
        .elements
        .iter()
        .map(|e| e.atomic_number() as usize)
        .max()
        .ok_or_else(|| Error::InvalidInput("GFN2 needs a non-empty structure".to_string()))?;
    if mshell == 0 {
        return Err(Error::InvalidInput(
            "GFN2 needs at least one shell slot".to_string(),
        ));
    }
    if basis.ish_at.len() != structure.natoms
        || basis.nsh_at.len() != structure.natoms
        || basis.sh2type.len() != basis.nsh
    {
        return Err(Error::InvalidInput(
            "GFN2 basis atom and shell maps are inconsistent".to_string(),
        ));
    }

    let mut hubbard_derivs = vec![vec![0.0_f64; mshell]; max_z];
    let mut nshell_by_z = vec![0usize; max_z];
    let ntypes = basis.nsh_id.len();

    for iat in 0..structure.natoms {
        let z = structure.elements[iat].atomic_number() as usize;
        let base = *GFN2_HUBBARD_DERIVS.get(z).ok_or_else(|| {
            Error::InvalidInput(format!(
                "GFN2 has no Hubbard derivative for atomic number {z}"
            ))
        })?;
        let is = basis.ish_at[iat];
        let nsh_local = basis.nsh_at[iat];
        if nsh_local == 0 || nsh_local > mshell || is + nsh_local > basis.nsh {
            return Err(Error::InvalidInput(format!(
                "GFN2 basis has invalid shell range for atom {iat}: offset {is}, count {nsh_local}, \
                 basis shells {}, parameter slots {mshell}",
                basis.nsh
            )));
        }
        if nsh_local > 0 {
            let species_shells = &mut nshell_by_z[z - 1];
            if *species_shells != 0 && *species_shells != nsh_local {
                return Err(Error::InvalidInput(format!(
                    "GFN2 species {z} has inconsistent shell counts {} and {nsh_local}",
                    *species_shells
                )));
            }
            *species_shells = nsh_local;
        }

        for local_ish in 0..nsh_local {
            let ish = is + local_ish;
            let shell_type = basis.sh2type[ish];
            let idx = local_ish
                .checked_mul(ntypes)
                .and_then(|v| v.checked_add(shell_type))
                .ok_or_else(|| {
                    Error::InvalidInput("GFN2 shell basis index overflow".to_string())
                })?;
            let l = basis
                .cgtos
                .get(idx)
                .and_then(|shells| shells.first())
                .map(|cgto| cgto.angular)
                .ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "GFN2 basis has no contracted shell for atom {iat}, local shell {local_ish}"
                    ))
                })?;
            let shell_factor = *GFN2_SHELL_HUBBARD_DERIVS.get(l).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "GFN2 has no shell Hubbard derivative for angular momentum {l}"
                ))
            })?;
            hubbard_derivs[z - 1][local_ish] = base * shell_factor;
        }
    }

    Ok((hubbard_derivs, nshell_by_z))
}

pub(crate) fn build_gfn2_third_order_interaction(
    structure: &Structure,
    basis: &BasisSet,
    mshell: usize,
) -> Result<ThirdOrderInteraction> {
    let (hubbard_derivs, nshell_by_z) = gfn2_shell_hubbard_derivs(structure, basis, mshell)?;
    let nshell_opt = if nshell_by_z.iter().any(|&n| n > 0) {
        Some(nshell_by_z.as_slice())
    } else {
        None
    };
    Ok(ThirdOrderInteraction::new(
        structure,
        hubbard_derivs,
        nshell_opt,
    ))
}

pub(crate) fn prepare_gfn2_scf_runtime(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CoreHamiltonian,
    cn: Option<&[f64]>,
) -> Result<PreparedGfn2ScfRuntime> {
    debug_assert!(hamiltonian.is_gfn2());
    Ok(PreparedGfn2ScfRuntime {
        geometry: build_scf_geometry_cache(hamiltonian, basis, structure, cn, None, None)?,
        multipole: Multipole::from_gfn2(structure, cn)?,
        third_order: build_gfn2_third_order_interaction(structure, basis, hamiltonian.mshell)?,
    })
}

/// GFN2-xTB repulsion alpha parameters for elements 1-86 (H-Rn)
/// These are the element-specific repulsion exponents.
pub(crate) const GFN2_REP_ALPHA: [Real; 86] = [
    // H - Ne (1-10)
    2.213717, 3.604670, 0.475307, 0.939696, 1.373856, 1.247655, 1.682689, 2.165712, 2.421394,
    3.318479, // Na - Ar (11-18)
    0.572728, 0.917975, 0.876623, 1.187323, 1.143343, 1.214553, 1.577144, 0.896198,
    // K - Kr (19-36)
    0.482206, 0.683051, 0.574299, 0.723104, 0.928532, 0.966993, 1.071100, 1.113422, 1.241717,
    1.077516, 0.998768, 1.160262, 1.122923, 1.222349, 1.249372, 1.230284, 1.296174, 0.908074,
    // Rb - Xe (37-54)
    0.574054, 0.697345, 0.706172, 0.681106, 0.865552, 1.034519, 1.019565, 1.031669, 1.094599,
    1.092745, 0.678344, 0.936236, 1.024007, 1.139959, 1.122937, 1.000712, 1.017946, 1.012036,
    // Cs - Rn (55-86)
    0.585257, 0.716259, 0.737643, 0.729950, 0.734624, 0.739299, 0.743973, 0.748648, 0.753322,
    0.757996, 0.762671, 0.767345, 0.772020, 0.776694, 0.781368, 0.786043, 0.790717, 0.852852,
    0.990234, 1.018805, 1.170412, 1.221937, 1.197148, 1.204081, 0.919210, 1.137360, 1.399312,
    1.179922, 1.130860, 0.957939, 0.963878, 0.965577,
];

/// GFN2-xTB effective nuclear charge parameters for elements 1-86 (H-Rn)
pub(crate) const GFN2_REP_ZEFF: [Real; 86] = [
    // H - Ne (1-10)
    1.105388, 1.094283, 1.289367, 4.221216, 7.192431, 4.231078, 5.242592, 5.784415, 7.021486,
    11.041068, // Na - Ar (11-18)
    5.244917, 18.083164, 17.867328, 40.001111, 19.683502, 14.995090, 17.353134, 7.266606,
    // K - Kr (19-36)
    10.439482, 14.786701, 8.004267, 12.036336, 15.677873, 19.517914, 18.760605, 20.360089,
    27.127744, 10.533269, 9.913846, 22.099503, 31.146750, 42.100144, 39.147587, 27.426779,
    32.845361, 17.363803, // Rb - Xe (37-54)
    44.338211, 34.365525, 17.326237, 24.263093, 30.562732, 48.312796, 44.779882, 28.070247,
    38.035941, 28.674700, 6.493286, 26.226628, 63.854240, 80.053438, 77.057560, 48.614745,
    63.319176, 51.188398, // Cs - Rn (55-86)
    67.249039, 46.984607, 50.927529, 48.676714, 47.669448, 46.662183, 45.654917, 44.647651,
    43.640385, 42.633120, 41.625854, 40.618588, 39.611322, 38.604057, 37.596791, 36.589525,
    35.582259, 40.186772, 54.666156, 55.899801, 80.410086, 62.809871, 56.045639, 53.881425,
    14.711475, 51.577544, 58.801614, 102.368258, 132.896832, 52.301232, 81.771063, 128.133580,
];

/// Get GFN2-xTB repulsion alpha parameters for elements 1-86
pub fn gfn2_rep_alpha() -> &'static [Real; 86] {
    &GFN2_REP_ALPHA
}

/// Get GFN2-xTB repulsion zeff parameters for elements 1-86
pub fn gfn2_rep_zeff() -> &'static [Real; 86] {
    &GFN2_REP_ZEFF
}

/// Create GFN2-xTB repulsion parameters
///
/// # Arguments
///
/// * `elements` - Element atomic numbers for each unique element
/// * `cutoff` - Optional real-space cutoff
///
/// # Returns
///
/// GFN2-xTB repulsion parameters
pub fn gfn2_repulsion_parameters(elements: &[usize], cutoff: Option<Real>) -> RepulsionParameters {
    let n_unique = elements.len();
    let mut alpha = vec![0.0; n_unique];
    let mut zeff = vec![0.0; n_unique];

    for (i, &elem) in elements.iter().enumerate() {
        let idx = elem.saturating_sub(1).min(85);
        alpha[i] = GFN2_REP_ALPHA[idx];
        zeff[i] = GFN2_REP_ZEFF[idx];
    }

    create_repulsion_parameters(
        &alpha,
        &zeff,
        elements,
        DEFAULT_KEXP,
        DEFAULT_KEXP_LIGHT,
        DEFAULT_REXP,
        cutoff.unwrap_or(DEFAULT_CUTOFF),
    )
}

impl EffectiveRepulsion {
    /// Create from GFN2-xTB parameters and full structure
    pub fn from_gfn2_structure(params: &Gfn2Parameters, structure: &Structure) -> Self {
        Self::from_gfn2_params(params, &structure.elements)
    }

    /// Create from default GFN2-xTB parameters and full structure
    pub fn from_gfn2(structure: &Structure) -> Self {
        let params = Gfn2Parameters::default();
        Self::from_gfn2_structure(&params, structure)
    }

    /// Create from GFN2-xTB parameter set and structure elements
    pub fn from_gfn2_params(params: &Gfn2Parameters, elements: &[Element]) -> Self {
        let unique_elements = unique_elements(&get_atomic_numbers(elements));
        let max_param_index = params.rep_alpha.len().saturating_sub(1).max(0);

        let alpha: Vec<Real> = unique_elements
            .iter()
            .map(|&z| params.rep_alpha[z.saturating_sub(1).min(max_param_index)])
            .collect();
        let zeff: Vec<Real> = unique_elements
            .iter()
            .map(|&z| params.rep_zeff[z.saturating_sub(1).min(max_param_index)])
            .collect();

        let repulsion_parameters = create_repulsion_parameters(
            &alpha,
            &zeff,
            &unique_elements,
            params.rep_kexp,
            params.rep_kexp_light,
            params.rep_rexp,
            DEFAULT_CUTOFF,
        );
        Self::new(repulsion_parameters)
    }

    /// Create GFN2-xTB repulsion calculator
    ///
    /// # Arguments
    ///
    /// * `elements` - Element atomic numbers for each unique element
    /// * `cutoff` - Optional real-space cutoff
    ///
    /// # Returns
    ///
    /// GFN2-xTB effective repulsion calculator
    pub fn gfn2(elements: &[usize], cutoff: Option<Real>) -> Self {
        let params = gfn2_repulsion_parameters(elements, cutoff);
        Self::new(params)
    }
}
