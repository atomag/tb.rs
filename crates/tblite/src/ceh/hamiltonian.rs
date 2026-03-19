//! CEH (Charge Extended Hückel) Hamiltonian construction
//!
//! Reference: tblite/src/tblite/ceh/h0.f90
//!
//! This module implements the Hückel Hamiltonian with coordination-number
//! dependent self-energies for the CEH method.

use crate::basis::r#type::{BasisSet, Cgto};
use crate::ceh::ceh_data;
use crate::ceh::parameters::CehParameters;
use mctc::env::{Error, Real, Result};
use mctc::io::Structure;
use ndarray::{Array1, Array2};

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
    pub fn new(structure: &Structure, basis: &BasisSet) -> Result<Self> {
        let params = CehParameters::new();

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
            let en_to_q = ceh_data::CEH_EN_TO_Q[z - 1];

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
}
