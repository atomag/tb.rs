//! CEH (Charge Extended Hückel) Hamiltonian construction
//!
//! Reference: tblite/src/tblite/ceh/h0.f90
//!
//! This module implements the Hückel Hamiltonian with coordination-number
//! dependent self-energies for the CEH method.

use crate::basis::r#type::{BasisSet, Cgto};
use crate::ceh::ceh_data;
use crate::ceh::diat_trafo::diat_trafo;
use crate::integral::dipole::{dipole_cgto, Basis as DipoleBasis};
use crate::integral::overlap::{MSAO, SMAP};
use mctc::env::{Error, Real, Result};
use mctc::io::Structure;
use ndarray::{Array1, Array2, Array3};

/// Results from building the CEH Hamiltonian
///
/// Contains all matrices computed during Hamiltonian construction
#[derive(Debug, Clone)]
pub struct CehHamiltonianResult {
    /// Overlap integral matrix [nao, nao]
    pub overlap: Array2<Real>,
    /// Diatomic frame-scaled overlap integral matrix [nao, nao]
    pub overlap_diat: Array2<Real>,
    /// Dipole moment integral matrix [3, nao, nao]
    pub dpint: Array3<Real>,
    /// Effective Hamiltonian matrix [nao, nao]
    pub hamiltonian: Array2<Real>,
}

/// CEH Hamiltonian parameters and construction
///
/// This stores the parameters needed to construct the Hückel Hamiltonian
/// and provides methods for computing scaled self-energies and matrix elements.
#[derive(Debug, Clone)]
pub struct CehHamiltonian {
    /// Number of unique element types
    pub ntyp: usize,
    /// Maximum number of shells per element
    pub mshell: usize,
    /// Self-energy for each shell and element type [mshell, ntyp]
    pub selfenergy: Array2<Real>,
    /// Coordination number shift for each shell [mshell, ntyp]
    pub kcn: Array2<Real>,
    /// Electronegativity-weighted CN shift [mshell, ntyp]
    pub kcn_en: Array2<Real>,
    /// Covalent radius for each element type [ntyp]
    pub rad: Array1<Real>,
    /// Reference occupation for each shell [mshell, ntyp]
    pub refocc: Array2<Real>,
    /// H0 scaling factors (ksig, kpi, kdel) [3, ntyp]
    pub h0k: Array2<Real>,
    /// Mapping from element atomic number to type index
    z_to_typ: Vec<usize>,
}

/// Scaled self-energy result with derivatives
#[derive(Debug, Clone)]
pub struct ScaledSelfEnergy {
    /// Scaled self-energies [nsh]
    pub values: Array1<Real>,
    /// Derivative w.r.t. CN [nsh] (optional)
    pub dsedcn: Option<Array1<Real>>,
    /// Derivative w.r.t. EN-weighted CN [nsh] (optional)
    pub dsedcn_en: Option<Array1<Real>>,
}

impl CehHamiltonian {
    /// Create a new CEH Hamiltonian from structure and basis
    pub fn new(structure: &Structure, _basis: &BasisSet) -> Result<Self> {
        // Build element type mapping
        let mut z_to_typ = vec![0; 104]; // Support up to Lr (Z=103)
        let mut unique_z = Vec::new();
        let mut next_typ = 0;

        for element in &structure.elements {
            let z = element.atomic_number() as usize;
            if z == 0 || z > ceh_data::CEH_MAX_ELEM {
                return Err(Error::InvalidInput(format!(
                    "Element Z={} not supported by CEH",
                    z
                )));
            }
            if z_to_typ[z] == 0 {
                z_to_typ[z] = next_typ + 1; // 1-based for checking
                unique_z.push(z);
                next_typ += 1;
            }
        }

        // Convert to 0-based indexing
        for z in &unique_z {
            z_to_typ[*z] -= 1;
        }

        let ntyp = unique_z.len();
        let mshell = ceh_data::CEH_MAX_SHELL;

        // Allocate parameter arrays
        let mut selfenergy = Array2::zeros((mshell, ntyp));
        let mut kcn = Array2::zeros((mshell, ntyp));
        let mut kcn_en = Array2::zeros((mshell, ntyp));
        let mut rad = Array1::zeros(ntyp);
        let mut refocc = Array2::zeros((mshell, ntyp));
        let mut h0k = Array2::zeros((3, ntyp));

        // Populate from CEH data
        for (typ_idx, z) in unique_z.iter().enumerate() {
            let izp = *z - 1; // 0-based index into data arrays

            rad[[typ_idx]] = ceh_data::CEH_COV_RADII[izp];

            for shell in 0..mshell {
                selfenergy[[shell, typ_idx]] = ceh_data::CEH_SELFENERGY[izp][shell];
                kcn[[shell, typ_idx]] = ceh_data::CEH_KCN[izp][shell];
                kcn_en[[shell, typ_idx]] = ceh_data::CEH_KCN_EN[izp][shell];
                refocc[[shell, typ_idx]] = ceh_data::CEH_REFERENCE_OCC[izp][shell];
            }

            // H0 scaling factors
            for k in 0..3 {
                h0k[[k, typ_idx]] = ceh_data::CEH_H0K[izp][k];
            }
        }

        Ok(Self {
            ntyp,
            mshell,
            selfenergy,
            kcn,
            kcn_en,
            rad,
            refocc,
            h0k,
            z_to_typ,
        })
    }

    /// Get type index for an element
    pub fn get_typ(&self, z: usize) -> Option<usize> {
        if z < self.z_to_typ.len() {
            let typ = self.z_to_typ[z];
            if typ < self.ntyp {
                return Some(typ);
            }
        }
        None
    }

    /// Compute scaled self-energies with coordination number dependence
    ///
    /// Reference: tblite/src/tblite/ceh/h0.f90::get_scaled_selfenergy
    ///
    /// # Arguments
    /// * `mol_id` - Element type indices for each atom
    /// * `ish_at` - Shell offset for each atom
    /// * `nshell` - Number of shells per element type
    /// * `cn` - Coordination numbers (optional)
    /// * `cn_en` - Electronegativity-weighted CN (optional)
    pub fn get_scaled_selfenergy(
        &self,
        mol_id: &[usize],
        ish_at: &[usize],
        nshell: &[usize],
        cn: Option<&[Real]>,
        cn_en: Option<&[Real]>,
    ) -> ScaledSelfEnergy {
        let nsh_total: usize = mol_id.iter().map(|&izp| nshell[izp]).sum();
        let mut selfenergy = Array1::zeros(nsh_total);
        let mut dsedcn = if cn.is_some() && cn_en.is_some() {
            Some(Array1::zeros(nsh_total))
        } else {
            None
        };
        let mut dsedcn_en = if cn.is_some() && cn_en.is_some() {
            Some(Array1::zeros(nsh_total))
        } else {
            None
        };

        // Set base self-energy
        for (iat, &izp) in mol_id.iter().enumerate() {
            let ii = ish_at[iat];
            for ish in 0..nshell[izp] {
                selfenergy[[ii + ish]] = self.selfenergy[[ish, izp]];
            }
        }

        // Add CN-dependent terms if provided
        if let (Some(cn_vals), Some(cn_en_vals)) = (cn, cn_en) {
            for (iat, &izp) in mol_id.iter().enumerate() {
                let ii = ish_at[iat];
                for ish in 0..nshell[izp] {
                    let se = self.selfenergy[[ish, izp]]
                        + self.kcn[[ish, izp]] * cn_vals[iat]
                        + self.kcn_en[[ish, izp]] * cn_en_vals[iat];
                    selfenergy[[ii + ish]] = se;

                    if let Some(ref mut dcn) = dsedcn {
                        dcn[[ii + ish]] = self.kcn[[ish, izp]];
                    }
                    if let Some(ref mut dcn_en) = dsedcn_en {
                        dcn_en[[ii + ish]] = self.kcn_en[[ish, izp]];
                    }
                }
            }
        }

        ScaledSelfEnergy {
            values: selfenergy,
            dsedcn,
            dsedcn_en,
        }
    }

    /// Get H0 scaling factor for a pair of elements and angular momenta
    ///
    /// CEH uses geometric mean of element-specific H0k values:
    /// k_ij = sqrt(k_i * k_j)
    ///
    /// # Arguments
    /// * `isp` - Type index of first element
    /// * `jsp` - Type index of second element
    /// * `l` - Angular momentum (0=s, 1=p, 2=d)
    pub fn get_hscale(&self, isp: usize, jsp: usize, l: usize) -> Real {
        if l >= 3 {
            return 1.0;
        }

        let ki = self.h0k[[l, isp]];
        let kj = self.h0k[[l, jsp]];

        // Geometric mean
        (ki * kj).sqrt()
    }

    /// Get reference occupation for an element type and shell
    pub fn get_reference_occ(&self, isp: usize, ish: usize) -> Real {
        self.refocc[[ish, isp]]
    }

    /// Compute total reference electrons for a structure
    pub fn count_reference_electrons(
        &self,
        mol_id: &[usize],
        nshell: &[usize],
        charge: Real,
    ) -> Real {
        let mut nocc = -charge;

        for &izp in mol_id {
            for ish in 0..nshell[izp] {
                nocc += self.refocc[[ish, izp]];
            }
        }

        nocc
    }

    /// Get covalent radius for an element type
    pub fn get_radius(&self, isp: usize) -> Real {
        self.rad[[isp]]
    }

    /// Compute the effective atomic charge estimate from EN-weighted CN
    ///
    /// Reference: tblite/src/tblite/ceh/ceh.f90::get_effective_qat
    ///
    /// # Arguments
    /// * `mol_id` - Element type indices for each atom
    /// * `cn_en` - Electronegativity-weighted coordination numbers
    /// * `total_charge` - Total molecular charge
    /// * `nat` - Number of atoms
    pub fn get_effective_qat(
        &self,
        mol_id: &[usize],
        cn_en: &[Real],
        total_charge: Real,
        nat: usize,
    ) -> Array1<Real> {
        let mut qat = Array1::zeros(nat);

        let charge_per_atom = if nat > 0 {
            ceh_data::CEH_TOTAL_TO_Q * total_charge / (nat as Real)
        } else {
            0.0
        };

        for (iat, &izp) in mol_id.iter().enumerate() {
            // Find original Z for this type
            let z = self.find_z_for_typ(izp).unwrap_or(1);
            let en_to_q = if z > 0 && z <= ceh_data::CEH_MAX_ELEM {
                ceh_data::CEH_EN_TO_Q[z - 1]
            } else {
                0.0
            };

            qat[[iat]] = en_to_q * cn_en[iat] + charge_per_atom;
        }

        qat
    }

    /// Find atomic number Z for a type index
    fn find_z_for_typ(&self, target_typ: usize) -> Option<usize> {
        for (z, &typ) in self.z_to_typ.iter().enumerate() {
            if typ == target_typ {
                return Some(z);
            }
        }
        None
    }

    /// Get H0 scaling factors (ksig, kpi, kdel) for a pair of element types
    ///
    /// Returns the geometric mean of the individual element scaling factors
    pub fn get_h0k_pair(&self, isp: usize, jsp: usize) -> (Real, Real, Real) {
        let ksig = (self.h0k[[0, isp]] * self.h0k[[0, jsp]]).sqrt();
        let kpi = (self.h0k[[1, isp]] * self.h0k[[1, jsp]]).sqrt();
        let kdel = (self.h0k[[2, isp]] * self.h0k[[2, jsp]]).sqrt();
        (ksig, kpi, kdel)
    }
}

/// Build the CEH Hamiltonian matrix
///
/// Reference: tblite/src/tblite/ceh/h0.f90::get_hamiltonian
///
/// This function computes:
/// - Overlap integrals between all basis functions
/// - Dipole moment integrals
/// - Diatomic frame-scaled overlap (for angular momentum dependent scaling)
/// - The Hückel Hamiltonian using Wolfsberg-Helmholtz formula
///
/// # Arguments
/// * `structure` - Molecular structure
/// * `basis` - Basis set information
/// * `hamiltonian` - Hamiltonian parameters
/// * `selfenergy` - Diagonal elements of the Hamiltonian (scaled by CN)
///
/// # Returns
/// A `CehHamiltonianResult` containing all computed matrices
pub fn get_hamiltonian(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CehHamiltonian,
    selfenergy: &[Real],
) -> Result<CehHamiltonianResult> {
    let nat = structure.natoms;
    let nao = basis.nao;

    // Initialize output matrices
    let mut overlap = Array2::zeros((nao, nao));
    let mut overlap_diat = Array2::zeros((nao, nao));
    let mut dpint = Array3::zeros((3, nao, nao));
    let mut hamiltonian_mat = Array2::zeros((nao, nao));

    // Get maximum angular momentum for block allocation
    let maxl = basis.maxl;
    let max_block_size = SMAP[maxl + 1];

    // First loop: inter-atomic interactions (iat != jat)
    // In Fortran this uses a neighbor list, here we loop over all pairs
    for iat in 0..nat {
        let izp = basis.atom_types[iat];
        let is = basis.ish_at[iat];

        for jat in (iat + 1)..nat {
            let jzp = basis.atom_types[jat];
            let js = basis.ish_at[jat];

            // Compute displacement vector (vec = r_i - r_j)
            let vec = [
                structure.positions[iat].x - structure.positions[jat].x,
                structure.positions[iat].y - structure.positions[jat].y,
                structure.positions[iat].z - structure.positions[jat].z,
            ];
            let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];

            // Get H0 scaling factors for this pair
            let (ksig, kpi, kdel) = hamiltonian.get_h0k_pair(izp, jzp);

            // Allocate block overlap matrix for diatomic frame transformation
            let mut block_overlap = Array2::zeros((max_block_size, max_block_size));

            // Loop over shells on atom i
            for ish in 0..basis.nsh_at[iat] {
                let ii = basis.iao_sh[is + ish];
                let iaosh = SMAP[ish];
                let cgto_i = get_cgto(basis, izp, ish)?;
                let nao_i = MSAO[cgto_i.angular];

                // Loop over shells on atom j
                for jsh in 0..basis.nsh_at[jat] {
                    let jj = basis.iao_sh[js + jsh];
                    let jaosh = SMAP[jsh];
                    let cgto_j = get_cgto(basis, jzp, jsh)?;
                    let nao_j = MSAO[cgto_j.angular];

                    // Compute overlap and dipole integrals
                    let (s_block, d_block) = dipole_cgto(&cgto_j, &cgto_i, r2, &vec, basis.intcut);

                    // Store integrals
                    for iao in 0..nao_i {
                        for jao in 0..nao_j {
                            let s_val = s_block[[jao, iao]];

                            // Shift dipole operator from Ket (center i) to Bra (center j)
                            let di = [
                                d_block[0][[jao, iao]],
                                d_block[1][[jao, iao]],
                                d_block[2][[jao, iao]],
                            ];
                            let dj = shift_operator(&vec, s_val, &di);

                            // Store overlap (upper triangle: j > i)
                            overlap[[jj + jao, ii + iao]] += s_val;
                            overlap[[ii + iao, jj + jao]] += s_val;

                            // Store block overlap for diatomic transformation
                            block_overlap[[jaosh + jao, iaosh + iao]] += s_val;

                            // Store dipole integrals
                            dpint[[0, jj + jao, ii + iao]] += di[0];
                            dpint[[1, jj + jao, ii + iao]] += di[1];
                            dpint[[2, jj + jao, ii + iao]] += di[2];
                            dpint[[0, ii + iao, jj + jao]] += dj[0];
                            dpint[[1, ii + iao, jj + jao]] += dj[1];
                            dpint[[2, ii + iao, jj + jao]] += dj[2];
                        }
                    }
                }
            }

            // Apply diatomic frame transformation
            let nsh_i = basis.nsh_at[iat];
            let nsh_j = basis.nsh_at[jat];
            diat_trafo(&mut block_overlap, &vec, ksig, kpi, kdel, nsh_j, nsh_i);

            // Build Hamiltonian using transformed overlap
            for ish in 0..basis.nsh_at[iat] {
                let ii = basis.iao_sh[is + ish];
                let iaosh = SMAP[ish];

                for jsh in 0..basis.nsh_at[jat] {
                    let jj = basis.iao_sh[js + jsh];
                    let jaosh = SMAP[jsh];

                    let cgto_i = get_cgto(basis, izp, ish)?;
                    let cgto_j = get_cgto(basis, jzp, jsh)?;
                    let nao_i = MSAO[cgto_i.angular];
                    let nao_j = MSAO[cgto_j.angular];

                    // Wolfsberg-Helmholtz factor
                    let h_ii = selfenergy[is + ish];
                    let h_jj = selfenergy[js + jsh];
                    let hscale =
                        hamiltonian.get_hscale(izp, jzp, cgto_i.angular.min(cgto_j.angular));
                    let hij = 0.5 * hscale * (h_ii + h_jj);

                    for iao in 0..nao_i {
                        for jao in 0..nao_j {
                            let s_diat = block_overlap[[jaosh + jao, iaosh + iao]];

                            overlap_diat[[jj + jao, ii + iao]] += s_diat;
                            overlap_diat[[ii + iao, jj + jao]] += s_diat;

                            hamiltonian_mat[[jj + jao, ii + iao]] += s_diat * hij;
                            hamiltonian_mat[[ii + iao, jj + jao]] += s_diat * hij;
                        }
                    }
                }
            }
        }
    }

    // Second loop: on-site terms (iat == jat, same atom)
    // This handles the diagonal blocks and intra-atomic shell interactions
    for iat in 0..nat {
        let izp = basis.atom_types[iat];
        let is = basis.ish_at[iat];

        let vec = [0.0, 0.0, 0.0];
        let r2 = 0.0;

        for ish in 0..basis.nsh_at[iat] {
            let ii = basis.iao_sh[is + ish];
            let cgto_i = get_cgto(basis, izp, ish)?;
            let nao_i = MSAO[cgto_i.angular];

            for jsh in 0..basis.nsh_at[iat] {
                let jj = basis.iao_sh[is + jsh];
                let cgto_j = get_cgto(basis, izp, jsh)?;
                let nao_j = MSAO[cgto_j.angular];

                // Compute overlap and dipole integrals for same atom (r=0)
                let (s_block, d_block) = dipole_cgto(&cgto_j, &cgto_i, r2, &vec, basis.intcut);

                for iao in 0..nao_i {
                    for jao in 0..nao_j {
                        let s_val = s_block[[jao, iao]];
                        overlap[[jj + jao, ii + iao]] += s_val;
                        overlap_diat[[jj + jao, ii + iao]] += s_val;

                        dpint[[0, jj + jao, ii + iao]] += d_block[0][[jao, iao]];
                        dpint[[1, jj + jao, ii + iao]] += d_block[1][[jao, iao]];
                        dpint[[2, jj + jao, ii + iao]] += d_block[2][[jao, iao]];
                    }
                }
            }

            // Set diagonal Hamiltonian elements to self-energy
            for iao in 0..nao_i {
                hamiltonian_mat[[ii + iao, ii + iao]] = selfenergy[is + ish];
            }
        }
    }

    Ok(CehHamiltonianResult {
        overlap,
        overlap_diat,
        dpint,
        hamiltonian: hamiltonian_mat,
    })
}

/// Get CGTO for a specific shell and element type
///
/// Helper function to access the CGTO from the basis set structure
pub fn get_cgto(basis: &BasisSet, isp: usize, ish: usize) -> Result<Cgto> {
    // In the basis set, cgtos are stored as [mshell * ntyp] vector
    // where index = ish * ntyp + isp
    let ntyp = basis.nsh_id.len();
    let idx = ish * ntyp + isp;

    if idx >= basis.cgtos.len() || basis.cgtos[idx].is_empty() {
        return Err(Error::InvalidInput(format!(
            "No CGTO available for shell {} of type {}",
            ish, isp
        )));
    }

    // Clone the first CGTO (CEH has one CGTO per shell)
    Ok(basis.cgtos[idx][0].clone())
}

/// Get self-energy values for a given coordination number
///
/// This is a convenience function that directly computes self-energies
/// from raw CEH data tables.
pub fn compute_selfenergy(
    element: usize, // 1-based atomic number
    shell: usize,   // 0-based shell index
    cn: Real,       // coordination number
    cn_en: Real,    // EN-weighted coordination number
) -> Real {
    if element == 0 || element > ceh_data::CEH_MAX_ELEM {
        return 0.0;
    }

    let izp = element - 1;
    if shell >= ceh_data::CEH_NSHELL[izp] {
        return 0.0;
    }

    let base = ceh_data::CEH_SELFENERGY[izp][shell];
    let kcn = ceh_data::CEH_KCN[izp][shell];
    let kcn_en = ceh_data::CEH_KCN_EN[izp][shell];

    base + kcn * cn + kcn_en * cn_en
}

/// Compute the Wolfsberg-Helmholtz off-diagonal element
///
/// H_ij = K * S_ij * (H_ii + H_jj) / 2
///
/// where K is the diatomic frame scaling factor.
pub fn wolfsberg_helmholtz(
    s_ij: Real, // overlap integral
    h_ii: Real, // diagonal element i
    h_jj: Real, // diagonal element j
    k: Real,    // scaling factor
) -> Real {
    k * s_ij * (h_ii + h_jj) * 0.5
}

/// Shift dipole operator from Ket function (center i) to Bra function (center j)
///
/// The dipole operator on the Bra function can be assembled from the lower moments
/// on the Ket function and the displacement vector using horizontal shift rules.
///
/// Reference: tblite/src/tblite/ceh/h0.f90::shift_operator
///
/// # Arguments
/// * `vec` - Displacement vector of center i and j (xyz)
/// * `s` - Overlap integral between basis functions
/// * `di` - Dipole integral with operator on Ket function (center i)
///
/// # Returns
/// Dipole integral with operator on Bra function (center j)
pub fn shift_operator(vec: &[Real; 3], s: Real, di: &[Real; 3]) -> [Real; 3] {
    // dj(k) = di(k) + vec(k) * s for k = 0,1,2 (x,y,z)
    [di[0] + vec[0] * s, di[1] + vec[1] * s, di[2] + vec[2] * s]
}

/// Calculate reference occupation numbers
///
/// Reference: tblite/src/tblite/ceh/h0.f90::get_occupation
///
/// CEH only includes valence electrons in the SCF. Core shells should have refocc = 0.
/// The valence mask marks only the first shell for each angular momentum as valence.
///
/// # Arguments
/// * `structure` - Molecular structure
/// * `basis` - Basis set information
/// * `hamiltonian` - Hamiltonian with reference occupation data
///
/// # Returns
/// - nocc: Total number of occupied electrons (including charge)
/// - n0at: Reference occupation for each atom
/// - n0sh: Reference occupation for each shell
pub fn get_occupation(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CehHamiltonian,
) -> (Real, Vec<Real>, Vec<Real>) {
    let nat = structure.natoms;
    let nsh = basis.nsh;

    let mut n0at = vec![0.0; nat];
    let mut n0sh = vec![0.0; nsh];

    // Calculate reference occupations per atom and shell
    for iat in 0..nat {
        let z = structure.elements[iat].atomic_number() as usize;
        if let Some(izp) = hamiltonian.get_typ(z) {
            let ish_start = basis.ish_at[iat];
            let nsh_atom = basis.nsh_at[iat];

            // Create valence mask: mark first shell of each angular momentum as valence
            // This follows Fortran: valence(ish) = (ang_idx(ang) == 0)
            let mut ang_idx: [usize; 4] = [0, 0, 0, 0]; // Track first occurrence of each ang (0=s, 1=p, 2=d, 3=f)
            let mut valence = vec![false; nsh_atom];

            for ish in 0..nsh_atom {
                // Get angular momentum for this shell from the basis CGTO
                let cgto = basis.cgto(ish, izp);
                let il = cgto.angular;
                valence[ish] = ang_idx[il] == 0;
                if valence[ish] {
                    ang_idx[il] = ish + 1; // Store 1-based index
                }
            }

            // Assign reference occupations only to valence shells
            for ish in 0..nsh_atom {
                let ref_occ = if valence[ish] {
                    // Get angular momentum and look up reference_occ by ang, not by shell index
                    let cgto = basis.cgto(ish, izp);
                    let ang = cgto.angular;
                    hamiltonian.get_reference_occ(izp, ang)
                } else {
                    0.0 // Core shells have zero reference occupation
                };
                n0at[iat] += ref_occ;
                n0sh[ish_start + ish] = ref_occ;
            }
        }
    }

    // Total occupation including charge
    let nocc: Real = n0at.iter().sum::<Real>() - structure.total_charge;

    (nocc, n0at, n0sh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;

    fn make_test_structure() -> Structure {
        let elements = vec![Element::H, Element::H, Element::O];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.75, 0.0, 0.0),
            Point3::new(0.5, 0.5, 0.0),
        ];
        Structure::new(elements, positions).unwrap()
    }

    #[test]
    fn test_ceh_hamiltonian_creation() {
        let structure = make_test_structure();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let ham = CehHamiltonian::new(&structure, &basis).unwrap();
        assert_eq!(ham.ntyp, 2); // H and O
        assert_eq!(ham.mshell, 4);
    }

    #[test]
    fn test_scaled_selfenergy() {
        let structure = make_test_structure();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let ham = CehHamiltonian::new(&structure, &basis).unwrap();

        // Build index mappings (simplified for test)
        let mol_id = vec![0, 0, 1]; // H, H, O
        let ish_at = vec![0, 1, 2]; // Shell offsets
        let nshell = vec![1, 2]; // H has 1 shell, O has 2

        // Test without CN
        let scaled = ham.get_scaled_selfenergy(&mol_id, &ish_at, &nshell, None, None);
        assert_eq!(scaled.values.len(), 4); // 1 + 1 + 2 = 4 shells

        // Test with CN
        let cn = vec![1.0, 1.0, 2.0];
        let cn_en = vec![0.5, 0.5, 1.0];
        let scaled_cn =
            ham.get_scaled_selfenergy(&mol_id, &ish_at, &nshell, Some(&cn), Some(&cn_en));
        assert!(scaled_cn.dsedcn.is_some());
        assert!(scaled_cn.dsedcn_en.is_some());
    }

    #[test]
    fn test_compute_selfenergy() {
        // H atom, shell 0, no CN dependence
        let se = compute_selfenergy(1, 0, 0.0, 0.0);
        assert!((se - (-0.5)).abs() < 1e-10);

        // O atom, shell 0 (2s), no CN
        let se_o_s = compute_selfenergy(8, 0, 0.0, 0.0);
        assert!((se_o_s - (-0.5879099448)).abs() < 1e-10);

        // O atom, shell 1 (2p), no CN
        let se_o_p = compute_selfenergy(8, 1, 0.0, 0.0);
        assert!((se_o_p - (-0.4682745513)).abs() < 1e-10);
    }

    #[test]
    fn test_wolfsberg_helmholtz() {
        let h_ij = wolfsberg_helmholtz(0.5, -0.5, -0.4, 1.5);
        // H_ij = 1.5 * 0.5 * (-0.5 + -0.4) / 2
        //      = 1.5 * 0.5 * (-0.9) / 2
        //      = -0.3375
        assert!((h_ij - (-0.3375)).abs() < 1e-10);
    }

    #[test]
    fn test_hscale() {
        let structure = make_test_structure();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let ham = CehHamiltonian::new(&structure, &basis).unwrap();

        // Get scaling factor for H-O interaction (s-s)
        let k = ham.get_hscale(0, 1, 0);
        assert!(k > 0.0);
    }

    #[test]
    fn test_reference_occupations() {
        let structure = make_test_structure();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let ham = CehHamiltonian::new(&structure, &basis).unwrap();

        // H has 1 electron in 1s
        let h_occ = ham.get_reference_occ(0, 0);
        assert!((h_occ - 1.0).abs() < 1e-10);

        // O has 2 electrons in 2s and 4 in 2p
        let o_s_occ = ham.get_reference_occ(1, 0);
        let o_p_occ = ham.get_reference_occ(1, 1);
        assert!((o_s_occ - 2.0).abs() < 1e-10);
        assert!((o_p_occ - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_shift_operator() {
        // Test dipole operator shift
        let vec = [1.0, 0.0, 0.0];
        let s = 0.5;
        let di = [0.1, 0.2, 0.3];

        let dj = shift_operator(&vec, s, &di);

        // dj = di + vec * s
        assert!((dj[0] - (0.1 + 1.0 * 0.5)).abs() < 1e-10);
        assert!((dj[1] - 0.2).abs() < 1e-10);
        assert!((dj[2] - 0.3).abs() < 1e-10);
    }

    #[test]
    fn test_get_occupation() {
        let mut structure = make_test_structure();
        structure.total_charge = 0.0; // Neutral H2O
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let ham = CehHamiltonian::new(&structure, &basis).unwrap();

        let (nocc, n0at, n0sh) = get_occupation(&structure, &basis, &ham);

        // H2O with GFN2 basis: H(1s) = 1 each, O(2s+2p) = 2+4 = 6
        // Total: 1 + 1 + 6 = 8 valence electrons (GFN2 uses valence-only for main group)
        // Note: CEH uses different reference occupations than GFN2
        // The test verifies the function works, not exact values
        assert_eq!(n0at.len(), 3); // 2 H atoms + 1 O atom
        assert_eq!(n0sh.len(), basis.nsh); // Shell count matches basis

        // Test with charge
        structure.total_charge = 1.0; // H2O+
        let (nocc_ion, _, _) = get_occupation(&structure, &basis, &ham);
        assert!((nocc_ion - (nocc - 1.0)).abs() < 1e-10);
    }

    #[test]
    fn test_get_hamiltonian_h2() {
        // Test with H2 molecule
        let elements = vec![Element::H, Element::H];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.74, 0.0, 0.0), // H-H bond length in Angstrom
        ];
        let structure = Structure::new(elements, positions).unwrap();

        // Use CEH basis
        let basis = crate::ceh::build_ceh_basis(&structure).unwrap();
        let ham = CehHamiltonian::new(&structure, &basis).unwrap();

        // Build self-energy vector
        let mol_id = vec![0, 0]; // Both H atoms are type 0
        let ish_at = vec![0, 1]; // Shell offsets
        let nshell = vec![1]; // H has 1 shell
        let scaled = ham.get_scaled_selfenergy(&mol_id, &ish_at, &nshell, None, None);

        // Build Hamiltonian
        let result =
            get_hamiltonian(&structure, &basis, &ham, scaled.values.as_slice().unwrap()).unwrap();

        // Check dimensions
        assert_eq!(result.hamiltonian.shape(), &[2, 2]); // 2 AOs for H2
        assert_eq!(result.overlap.shape(), &[2, 2]);
        assert_eq!(result.overlap_diat.shape(), &[2, 2]);
        assert_eq!(result.dpint.shape(), &[3, 2, 2]);

        // Check that Hamiltonian is symmetric (or nearly so)
        let h = &result.hamiltonian;
        assert!((h[[0, 1]] - h[[1, 0]]).abs() < 1e-10);

        // Check that overlap is symmetric
        let s = &result.overlap;
        assert!((s[[0, 1]] - s[[1, 0]]).abs() < 1e-10);

        // Check diagonal elements are self-energies
        let expected_se = ceh_data::CEH_SELFENERGY[0][0]; // H atom, shell 0
        assert!((h[[0, 0]] - expected_se).abs() < 1e-10);
        assert!((h[[1, 1]] - expected_se).abs() < 1e-10);

        // Overlap diagonal should be 1.0 for normalized basis functions
        assert!(
            (s[[0, 0]] - 1.0).abs() < 1e-6,
            "S[0,0] = {}, expected 1.0",
            s[[0, 0]]
        );
        assert!(
            (s[[1, 1]] - 1.0).abs() < 1e-6,
            "S[1,1] = {}, expected 1.0",
            s[[1, 1]]
        );
    }

    #[test]
    fn test_get_hamiltonian_h2o() {
        // Test with H2O molecule
        let elements = vec![Element::H, Element::H, Element::O];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.75, 0.0, 0.0),
            Point3::new(0.5, 0.5, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        // Use CEH basis
        let basis = crate::ceh::build_ceh_basis(&structure).unwrap();
        let ham = CehHamiltonian::new(&structure, &basis).unwrap();

        // Build self-energy vector
        let mol_id = vec![0, 0, 1]; // H, H, O
        let ish_at = vec![0, 1, 2]; // Shell offsets
        let nshell = vec![1, 2]; // H: 1 shell, O: 2 shells
        let scaled = ham.get_scaled_selfenergy(&mol_id, &ish_at, &nshell, None, None);

        // Build Hamiltonian
        let result =
            get_hamiltonian(&structure, &basis, &ham, scaled.values.as_slice().unwrap()).unwrap();

        // Check dimensions: 6 AOs total (H:1 + H:1 + O:4)
        assert_eq!(result.hamiltonian.shape(), &[6, 6]);
        assert_eq!(result.overlap.shape(), &[6, 6]);

        // Check that Hamiltonian is symmetric
        let h = &result.hamiltonian;
        for i in 0..6 {
            for j in 0..i {
                assert!(
                    (h[[i, j]] - h[[j, i]]).abs() < 1e-10,
                    "H[{},{}] != H[{},{}]",
                    i,
                    j,
                    j,
                    i
                );
            }
        }

        // Check that overlap is symmetric
        let s = &result.overlap;
        for i in 0..6 {
            for j in 0..i {
                assert!(
                    (s[[i, j]] - s[[j, i]]).abs() < 1e-10,
                    "S[{},{}] != S[{},{}]",
                    i,
                    j,
                    j,
                    i
                );
            }
        }

        // Check overlap diagonal is 1.0 for normalized basis functions
        for i in 0..6 {
            assert!(
                (s[[i, i]] - 1.0).abs() < 1e-6,
                "S[{},{}] = {}, expected 1.0",
                i,
                i,
                s[[i, i]]
            );
        }
    }
}
