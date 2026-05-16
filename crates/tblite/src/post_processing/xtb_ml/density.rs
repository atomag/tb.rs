//! Density-based features using Mulliken partitioning
//!
//! Reference: tblite/src/tblite/post_processing/xtb-ml/density.f90

use mctc::env::Real;
use mctc::io::Structure;

use crate::api::double_dictionary::DoubleDictionary;
use crate::container::ContainerCache;
use crate::post_processing::xtb_ml::convolution::XtbmlConvolution;
use crate::post_processing::xtb_ml::features::XtbmlFeature;
use crate::post_processing::xtb_ml::features::XtbmlFeatureType;
use crate::wavefunction::Wavefunction;
use crate::xtb::XtbCalculator;
use ndarray::{Array2, Array3};

/// Density-based features type
#[derive(Default)]
pub struct XtbmlDensityFeatures {
    /// Base feature
    pub base: XtbmlFeature,
    /// Mulliken shell charges
    pub mulliken_shell: Vec<Vec<Real>>,
    /// Dipole shell
    pub dipm_shell: Vec<Vec<Real>>,
    /// Quadrupole shell
    pub qm_shell: Vec<Vec<Real>>,
    /// Partial charge per atom
    pub partial_charge_atom: Vec<Vec<Real>>,
    /// Extended partial charge
    pub ext_partial_charge: Vec<Vec<Real>>,
    /// Dipole per atom
    pub dipm_atom: Vec<Vec<Real>>,
    /// Extended dipole
    pub ext_dipm: Vec<Vec<Real>>,
    /// Quadrupole per atom
    pub qm_atom: Vec<Vec<Real>>,
    /// Extended quadrupole
    pub ext_qm: Vec<Vec<Real>>,
    /// Extended dipole (electronic)
    pub ext_dipm_e: Vec<Vec<Real>>,
    /// Extended quadrupole (electronic)
    pub ext_qm_e: Vec<Vec<Real>>,
    /// Extended dipole (nuclear)
    pub ext_dipm_nuclear: Vec<Vec<Real>>,
    /// Extended quadrupole (nuclear)
    pub ext_qm_nuclear: Vec<Vec<Real>>,
    /// Shell dipole xyz [3, nsh, nspin]
    pub dipm_shell_xyz: Vec<Vec<Vec<Real>>>,
    /// Atom dipole xyz [3, nat, nspin]
    pub dipm_atom_xyz: Vec<Vec<Vec<Real>>>,
    /// Extended dipole xyz [3, nat, n_a]
    pub ext_dipm_xyz: Vec<Vec<Vec<Real>>>,
    /// Shell quadrupole xyz [6, nsh, nspin]
    pub qm_shell_xyz: Vec<Vec<Vec<Real>>>,
    /// Atom quadrupole xyz [6, nat, nspin]
    pub qm_atom_xyz: Vec<Vec<Vec<Real>>>,
    /// Extended quadrupole xyz [6, nat, n_a]
    pub ext_qm_xyz: Vec<Vec<Vec<Real>>>,
    /// Extended dipole xyz (electronic) [3, nat, n_a]
    pub ext_dipm_e_xyz: Vec<Vec<Vec<Real>>>,
    /// Extended quadrupole xyz (electronic) [6, nat, n_a]
    pub ext_qm_e_xyz: Vec<Vec<Vec<Real>>>,
    /// Extended dipole xyz (nuclear) [3, nat, n_a]
    pub ext_dipm_nuclear_xyz: Vec<Vec<Vec<Real>>>,
    /// Extended quadrupole xyz (nuclear) [6, nat, n_a]
    pub ext_qm_nuclear_xyz: Vec<Vec<Vec<Real>>>,
    /// Return xyz components
    pub return_xyz: bool,
}

impl XtbmlDensityFeatures {
    /// Create new density features
    pub fn new() -> Self {
        Self {
            base: XtbmlFeature::new("density-based features"),
            mulliken_shell: Vec::new(),
            dipm_shell: Vec::new(),
            qm_shell: Vec::new(),
            partial_charge_atom: Vec::new(),
            ext_partial_charge: Vec::new(),
            dipm_atom: Vec::new(),
            ext_dipm: Vec::new(),
            qm_atom: Vec::new(),
            ext_qm: Vec::new(),
            ext_dipm_e: Vec::new(),
            ext_qm_e: Vec::new(),
            ext_dipm_nuclear: Vec::new(),
            ext_qm_nuclear: Vec::new(),
            dipm_shell_xyz: Vec::new(),
            dipm_atom_xyz: Vec::new(),
            ext_dipm_xyz: Vec::new(),
            qm_shell_xyz: Vec::new(),
            qm_atom_xyz: Vec::new(),
            ext_qm_xyz: Vec::new(),
            ext_dipm_e_xyz: Vec::new(),
            ext_qm_e_xyz: Vec::new(),
            ext_dipm_nuclear_xyz: Vec::new(),
            ext_qm_nuclear_xyz: Vec::new(),
            return_xyz: false,
        }
    }

    /// Setup the feature container
    pub fn setup(&mut self) {
        self.base.label = "density-based features".to_string();
        self.base.dict = DoubleDictionary::new();
        self.base.dict_ext = DoubleDictionary::new();
    }

    /// Allocate features
    fn allocate(&mut self, nsh: usize, nat: usize, nspin: usize) {
        self.mulliken_shell = vec![vec![0.0; nspin]; nsh];
        self.dipm_shell = vec![vec![0.0; nspin]; nsh];
        self.qm_shell = vec![vec![0.0; nspin]; nsh];
        self.partial_charge_atom = vec![vec![0.0; nspin]; nat];
        self.dipm_atom = vec![vec![0.0; nspin]; nat];
        self.qm_atom = vec![vec![0.0; nspin]; nat];
        self.dipm_shell_xyz = vec![vec![vec![0.0; nspin]; 3]; nsh];
        self.dipm_atom_xyz = vec![vec![vec![0.0; nspin]; 3]; nat];
        self.qm_shell_xyz = vec![vec![vec![0.0; nspin]; 6]; nsh];
        self.qm_atom_xyz = vec![vec![vec![0.0; nspin]; 6]; nat];
    }

    /// Allocate extended features
    fn allocate_extended(&mut self, nat: usize, n_a: usize) {
        self.ext_partial_charge = vec![vec![0.0; n_a]; nat];
        self.ext_dipm = vec![vec![0.0; n_a]; nat];
        self.ext_qm = vec![vec![0.0; n_a]; nat];
        self.ext_dipm_e = vec![vec![0.0; n_a]; nat];
        self.ext_qm_e = vec![vec![0.0; n_a]; nat];
        self.ext_dipm_nuclear = vec![vec![0.0; n_a]; nat];
        self.ext_qm_nuclear = vec![vec![0.0; n_a]; nat];
        self.ext_dipm_xyz = vec![vec![vec![0.0; n_a]; 3]; nat];
        self.ext_qm_xyz = vec![vec![vec![0.0; n_a]; 6]; nat];
        self.ext_dipm_e_xyz = vec![vec![vec![0.0; n_a]; 3]; nat];
        self.ext_qm_e_xyz = vec![vec![vec![0.0; n_a]; 6]; nat];
        self.ext_dipm_nuclear_xyz = vec![vec![vec![0.0; n_a]; 3]; nat];
        self.ext_qm_nuclear_xyz = vec![vec![vec![0.0; n_a]; 6]; nat];
    }
}

impl XtbmlFeatureType for XtbmlDensityFeatures {
    fn label(&self) -> &str {
        self.base.label()
    }

    fn setup(&mut self) {
        self.setup();
    }

    fn get_n_features(&self) -> usize {
        self.base.get_n_features()
    }
}

impl XtbmlDensityFeatures {
    /// Compute density features (stub implementation)
    pub fn compute_features(
        &mut self,
        _mol: &Structure,
        _wfn: &Wavefunction,
        _integrals: &(),
        _calc: &XtbCalculator,
        _cache_list: &mut [ContainerCache],
    ) -> crate::error::Result<()> {
        // Stub implementation - actual computation requires IntegralType and proper type conversions
        Ok(())
    }

    /// Compute extended density features (stub implementation)
    pub fn compute_extended(
        &mut self,
        _mol: &Structure,
        _wfn: &Wavefunction,
        _integrals: &(),
        _calc: &XtbCalculator,
        _cache_list: &mut [ContainerCache],
        _convolution: &XtbmlConvolution,
    ) -> crate::error::Result<()> {
        // Stub implementation - actual computation requires IntegralType and proper type conversions
        Ok(())
    }
}

/// Get screened nuclear charge (nuclear charge minus core charge)
fn mol_set_nuclear_charge(mol: &Structure) -> Vec<Real> {
    let mut z = vec![0.0; mol.natoms];
    for i in 0..mol.natoms {
        let at = mol.elements[i].atomic_number() as usize;
        z[i] = (at as Real) - (ncore(at) as Real);
        // Lanthanide correction
        if at > 57 && at < 72 {
            z[i] = 3.0;
        }
    }
    z
}

/// Get core nuclear charge
fn ncore(at: usize) -> usize {
    match at {
        0..=2 => 0,
        3..=10 => 2,
        11..=18 => 10,
        19..=29 => 18, // Zn
        30..=36 => 28,
        37..=47 => 36,
        48..=54 => 46,
        55..=71 => 54,
        72..=79 => 68,
        80..=86 => 78,
        _ => 0,
    }
}

/// Compute shellwise Mulliken charges
fn mulliken_shellwise(
    ao2shell: &[usize],
    density: &[Vec<Vec<Real>>],
    overlap: &Array2<Real>,
) -> Vec<Vec<Real>> {
    let nao = density[0].len();
    let nspin = density.len();
    let nsh = *ao2shell.iter().max().unwrap_or(&0) + 1;

    let mut charges_shell = vec![vec![0.0; nspin]; nsh];

    for spin in 0..nspin {
        for mu in 0..nao {
            let shell_mu = ao2shell[mu];
            for nu in 0..nao {
                charges_shell[shell_mu][spin] += density[spin][nu][mu] * overlap[[nu, mu]];
            }
        }
    }

    charges_shell
}

/// Sum up shell charges to get atomic charges
fn sum_up_mulliken(ash: &[usize], mull_shell: &[Vec<Real>]) -> Vec<Vec<Real>> {
    let nat = ash.iter().max().unwrap_or(&0) + 1;
    let nspin = mull_shell[0].len();

    let mut mull_at = vec![vec![0.0; nspin]; nat];

    for i in 0..ash.len() {
        let ia = ash[i];
        for spin in 0..nspin {
            mull_at[ia][spin] += mull_shell[i][spin];
        }
    }

    mull_at
}

/// Get Mulliken shell multipoles
fn get_mulliken_shell_multipoles(
    _bas: &crate::basis::BasisSet,
    _integral: &Array3<Real>,
    _density: &[Vec<Vec<Real>>],
) -> Vec<Vec<Vec<Real>>> {
    // Placeholder - actual implementation would compute shell multipoles
    Vec::new()
}

/// Compute norm for dipole and quadrupole moments
fn comp_norm_3(
    dipm: &[Vec<Vec<Real>>],
    qm: &[Vec<Vec<Real>>],
    dipm_norm: &mut Vec<Vec<Real>>,
    qm_norm: &mut Vec<Vec<Real>>,
) {
    let ndim = dipm[0].len();
    let nspin = dipm.len();

    // Compute dipole norm
    for i in 0..ndim {
        for s in 0..nspin {
            let r2 = dipm[0][i][s].powi(2) + dipm[1][i][s].powi(2) + dipm[2][i][s].powi(2);
            dipm_norm[i][s] = r2.sqrt();
        }
    }

    // Compute quadrupole norm
    for i in 0..ndim {
        for s in 0..nspin {
            let r2 = qm[0][i][s].powi(2)
                + 2.0 * qm[1][i][s].powi(2)
                + qm[2][i][s].powi(2)
                + 2.0 * qm[3][i][s].powi(2)
                + 2.0 * qm[4][i][s].powi(2)
                + qm[5][i][s].powi(2);
            qm_norm[i][s] = r2.sqrt();
        }
    }
}

/// Get extended partial charges
fn get_ext_partial_charge(
    atom_partial: &[Real],
    _mol: &Structure,
    conv: &XtbmlConvolution,
    ext_partial: &mut Vec<Vec<Real>>,
) {
    let nat = atom_partial.len();
    let n_a = conv.n_a();

    for k in 0..n_a {
        for a in 0..nat {
            for b in 0..nat {
                ext_partial[a][k] +=
                    atom_partial[b] / (conv.kernel[a][b][k] * (conv.cn[b][k] + 1.0));
            }
        }
    }
}

/// Get extended multipole moments
#[allow(clippy::too_many_arguments)]
fn get_ext_mm(
    q: &[Real],
    dipm: &[Vec<Real>],
    qp: &[Vec<Real>],
    mol: &Structure,
    conv: &XtbmlConvolution,
    ext_dipm: &mut Vec<Vec<Vec<Real>>>,
    ext_qp: &mut Vec<Vec<Vec<Real>>>,
) {
    let nat = mol.natoms;
    let n_a = conv.n_a();
    let one: Real = 1.0;

    // qp_part is local to this function in Fortran, needed for remove_trac_qp
    let mut qp_part = vec![vec![vec![0.0; n_a]; nat]; 6];

    for k in 0..n_a {
        for a in 0..nat {
            for b in 0..nat {
                let result = conv.kernel[a][b][k];
                let dx = mol.positions[a].x - mol.positions[b].x;
                let dy = mol.positions[a].y - mol.positions[b].y;
                let dz = mol.positions[a].z - mol.positions[b].z;
                let denom = result * (conv.cn[b][k] + one);

                // ext_dipm(:, a, k) = ext_dipm(:, a, k) + (dipm(:, b) - r_ab(:) * q(b)) / denom
                ext_dipm[0][a][k] += (dipm[b][0] - dx * q[b]) / denom;
                ext_dipm[1][a][k] += (dipm[b][1] - dy * q[b]) / denom;
                ext_dipm[2][a][k] += (dipm[b][2] - dz * q[b]) / denom;

                // ext_qp(1, a, k) += 1.5 * (-one * (r_ab(1)*dipm(1,b) + r_ab(1)*dipm(1,b)) + r_ab(1)*r_ab(1)*q(b)) / denom
                ext_qp[0][a][k] +=
                    1.5 * (-one * (dx * dipm[b][0] + dx * dipm[b][0]) + dx * dx * q[b]) / denom;
                // ext_qp(2, a, k) += 1.5 * (-one * (r_ab(1)*dipm(2,b) + r_ab(2)*dipm(1,b)) + r_ab(1)*r_ab(2)*q(b)) / denom
                ext_qp[1][a][k] +=
                    1.5 * (-one * (dx * dipm[b][1] + dy * dipm[b][0]) + dx * dy * q[b]) / denom;
                // ext_qp(3, a, k) += 1.5 * (-one * (r_ab(2)*dipm(2,b) + r_ab(2)*dipm(2,b)) + r_ab(2)*r_ab(2)*q(b)) / denom
                ext_qp[2][a][k] +=
                    1.5 * (-one * (dy * dipm[b][1] + dy * dipm[b][1]) + dy * dy * q[b]) / denom;
                // ext_qp(4, a, k) += 1.5 * (-one * (r_ab(3)*dipm(1,b) + r_ab(1)*dipm(3,b)) + r_ab(1)*r_ab(3)*q(b)) / denom
                ext_qp[3][a][k] +=
                    1.5 * (-one * (dz * dipm[b][0] + dx * dipm[b][2]) + dx * dz * q[b]) / denom;
                // ext_qp(5, a, k) += 1.5 * (-one * (r_ab(3)*dipm(2,b) + r_ab(2)*dipm(3,b)) + r_ab(2)*r_ab(3)*q(b)) / denom
                ext_qp[4][a][k] +=
                    1.5 * (-one * (dz * dipm[b][1] + dy * dipm[b][2]) + dy * dz * q[b]) / denom;
                // ext_qp(6, a, k) += 1.5 * (-one * (r_ab(3)*dipm(3,b) + r_ab(3)*dipm(3,b)) + r_ab(3)*r_ab(3)*q(b)) / denom
                ext_qp[5][a][k] +=
                    1.5 * (-one * (dz * dipm[b][2] + dz * dipm[b][2]) + dz * dz * q[b]) / denom;

                // qp_part(:, a, k) = qp_part(:, a, k) + qp(:, b) / denom
                qp_part[0][a][k] += qp[b][0] / denom;
                qp_part[1][a][k] += qp[b][1] / denom;
                qp_part[2][a][k] += qp[b][2] / denom;
                qp_part[3][a][k] += qp[b][3] / denom;
                qp_part[4][a][k] += qp[b][4] / denom;
                qp_part[5][a][k] += qp[b][5] / denom;
            }
        }
    }

    remove_trac_qp(ext_qp, &qp_part);
}

/// Remove the trace of the quadrupole moment
fn remove_trac_qp(qp_matrix: &mut Vec<Vec<Vec<Real>>>, qp_part: &[Vec<Vec<Real>>]) {
    // qp_matrix has shape [6, nat, n_a], qp_part has shape [6, nat, n_a]
    // Fortran indices: qp_matrix(1,i,:) = xx, qp_matrix(3,i,:) = yy, qp_matrix(6,i,:) = zz
    // In Rust: index 0=xx, 2=yy, 5=zz
    let nat = qp_matrix[0].len();
    let n_a = qp_matrix[0][0].len();

    for i in 0..nat {
        let mut tii = vec![0.0; n_a];
        for k in 0..n_a {
            tii[k] = (qp_matrix[0][i][k] + qp_matrix[2][i][k] + qp_matrix[5][i][k]) / 3.0;
        }
        for k in 0..n_a {
            qp_matrix[0][i][k] -= tii[k];
            qp_matrix[2][i][k] -= tii[k];
            qp_matrix[5][i][k] -= tii[k];
            // Add qp_part back
            qp_matrix[0][i][k] += qp_part[0][i][k];
            qp_matrix[1][i][k] += qp_part[1][i][k];
            qp_matrix[2][i][k] += qp_part[2][i][k];
            qp_matrix[3][i][k] += qp_part[3][i][k];
            qp_matrix[4][i][k] += qp_part[4][i][k];
            qp_matrix[5][i][k] += qp_part[5][i][k];
        }
    }
}

/// Get extended multipole moments (nuclear only)
#[allow(clippy::too_many_arguments)]
fn get_ext_mm_nuclear(
    q: &[Real],
    _dipm: &[Vec<Real>],
    _qp: &[Vec<Real>],
    mol: &Structure,
    conv: &XtbmlConvolution,
    ext_dipm: &mut Vec<Vec<Vec<Real>>>,
    ext_qp: &mut Vec<Vec<Vec<Real>>>,
) {
    let nat = mol.natoms;
    let n_a = conv.n_a();
    let one: Real = 1.0;

    // qp_part is local, all zeros since no electronic qp contribution in nuclear only
    let qp_part = vec![vec![vec![0.0; n_a]; nat]; 6];

    for k in 0..n_a {
        for a in 0..nat {
            for b in 0..nat {
                let result = conv.kernel[a][b][k];
                let dx = mol.positions[a].x - mol.positions[b].x;
                let dy = mol.positions[a].y - mol.positions[b].y;
                let dz = mol.positions[a].z - mol.positions[b].z;

                ext_dipm[0][a][k] += (-dx * q[b]) / (result * (conv.cn[b][k] + one));
                ext_dipm[1][a][k] += (-dy * q[b]) / (result * (conv.cn[b][k] + one));
                ext_dipm[2][a][k] += (-dz * q[b]) / (result * (conv.cn[b][k] + one));

                // Quadrupole components
                ext_qp[0][a][k] += 1.5 * dx * dx * q[b] / (result * (conv.cn[b][k] + one));
                ext_qp[1][a][k] += 1.5 * dx * dy * q[b] / (result * (conv.cn[b][k] + one));
                ext_qp[2][a][k] += 1.5 * dy * dy * q[b] / (result * (conv.cn[b][k] + one));
                ext_qp[3][a][k] += 1.5 * dx * dz * q[b] / (result * (conv.cn[b][k] + one));
                ext_qp[4][a][k] += 1.5 * dy * dz * q[b] / (result * (conv.cn[b][k] + one));
                ext_qp[5][a][k] += 1.5 * dz * dz * q[b] / (result * (conv.cn[b][k] + one));
            }
        }
    }

    remove_trac_qp(ext_qp, &qp_part);
}

/// Get extended multipole moments (electronic only)
#[allow(clippy::too_many_arguments)]
fn get_ext_mm_p(
    q: &[Real],
    dipm: &[Vec<Real>],
    qp: &[Vec<Real>],
    mol: &Structure,
    conv: &XtbmlConvolution,
    ext_dipm: &mut Vec<Vec<Vec<Real>>>,
    ext_qp: &mut Vec<Vec<Vec<Real>>>,
) {
    let nat = mol.natoms;
    let n_a = conv.n_a();
    let one: Real = 1.0;

    // qp_part is local to this function in Fortran, needed for remove_trac_qp
    let mut qp_part = vec![vec![vec![0.0; n_a]; nat]; 6];

    for k in 0..n_a {
        for a in 0..nat {
            for b in 0..nat {
                let result = conv.kernel[a][b][k];
                let dx = mol.positions[a].x - mol.positions[b].x;
                let dy = mol.positions[a].y - mol.positions[b].y;
                let dz = mol.positions[a].z - mol.positions[b].z;
                let denom = result * (conv.cn[b][k] + one);

                // ext_dipm(:, a, k) = ext_dipm(:, a, k) + (dipm(:, b) + r_ab(:) * q(b)) / denom
                ext_dipm[0][a][k] += (dipm[b][0] + dx * q[b]) / denom;
                ext_dipm[1][a][k] += (dipm[b][1] + dy * q[b]) / denom;
                ext_dipm[2][a][k] += (dipm[b][2] + dz * q[b]) / denom;

                // ext_qp(1, a, k) += 1.5 * (-one * (r_ab(1)*dipm(1,b) + r_ab(1)*dipm(1,b)) - r_ab(1)*r_ab(1)*q(b)) / denom
                ext_qp[0][a][k] +=
                    1.5 * (-one * (dx * dipm[b][0] + dx * dipm[b][0]) - dx * dx * q[b]) / denom;
                // ext_qp(2, a, k) += 1.5 * (-one * (r_ab(1)*dipm(2,b) + r_ab(2)*dipm(1,b)) - r_ab(1)*r_ab(2)*q(b)) / denom
                ext_qp[1][a][k] +=
                    1.5 * (-one * (dx * dipm[b][1] + dy * dipm[b][0]) - dx * dy * q[b]) / denom;
                // ext_qp(3, a, k) += 1.5 * (-one * (r_ab(2)*dipm(2,b) + r_ab(2)*dipm(2,b)) - r_ab(2)*r_ab(2)*q(b)) / denom
                ext_qp[2][a][k] +=
                    1.5 * (-one * (dy * dipm[b][1] + dy * dipm[b][1]) - dy * dy * q[b]) / denom;
                // ext_qp(4, a, k) += 1.5 * (-one * (r_ab(3)*dipm(1,b) + r_ab(1)*dipm(3,b)) - r_ab(1)*r_ab(3)*q(b)) / denom
                ext_qp[3][a][k] +=
                    1.5 * (-one * (dz * dipm[b][0] + dx * dipm[b][2]) - dx * dz * q[b]) / denom;
                // ext_qp(5, a, k) += 1.5 * (-one * (r_ab(3)*dipm(2,b) + r_ab(2)*dipm(3,b)) - r_ab(2)*r_ab(3)*q(b)) / denom
                ext_qp[4][a][k] +=
                    1.5 * (-one * (dz * dipm[b][1] + dy * dipm[b][2]) - dy * dz * q[b]) / denom;
                // ext_qp(6, a, k) += 1.5 * (-one * (r_ab(3)*dipm(3,b) + r_ab(3)*dipm(3,b)) - r_ab(3)*r_ab(3)*q(b)) / denom
                ext_qp[5][a][k] +=
                    1.5 * (-one * (dz * dipm[b][2] + dz * dipm[b][2]) - dz * dz * q[b]) / denom;

                // qp_part(:, a, k) = qp_part(:, a, k) + qp(:, b) / denom
                qp_part[0][a][k] += qp[b][0] / denom;
                qp_part[1][a][k] += qp[b][1] / denom;
                qp_part[2][a][k] += qp[b][2] / denom;
                qp_part[3][a][k] += qp[b][3] / denom;
                qp_part[4][a][k] += qp[b][4] / denom;
                qp_part[5][a][k] += qp[b][5] / denom;
            }
        }
    }

    remove_trac_qp(ext_qp, &qp_part);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ncore() {
        assert_eq!(ncore(1), 0);
        // ncore returns core electrons: n<=2 -> 0, n<=10 -> 2, n<=18 -> 10, etc.
        assert_eq!(ncore(6), 2);
        assert_eq!(ncore(10), 2);
        assert_eq!(ncore(29), 18);
    }

    #[test]
    fn test_xtbml_density_features_new() {
        let dens = XtbmlDensityFeatures::new();
        assert_eq!(dens.base.label, "density-based features");
    }

    #[test]
    fn test_xtbml_density_features_setup() {
        let mut dens = XtbmlDensityFeatures::new();
        dens.setup();
        assert_eq!(dens.base.label, "density-based features");
    }
}
