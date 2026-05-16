//! Convolution of the density features
//!
//! Reference: tblite/src/tblite/post_processing/xtb-ml/convolution.f90

use mctc::env::Real;
use mctc::io::Structure;

/// Convolution type for CN-based convolution
#[derive(Default)]
pub struct XtbmlConvolution {
    /// Covalent radii
    pub rcov: Vec<Real>,
    /// Scaling factors
    pub a: Vec<Real>,
    /// Coordination numbers
    pub cn: Vec<Vec<Real>>,
    /// Number of convolution kernels
    pub n_a: usize,
    /// Convolution kernel
    pub kernel: Vec<Vec<Vec<Real>>>,
    /// Label
    pub label: String,
}

impl XtbmlConvolution {
    /// Create new convolution
    pub fn new() -> Self {
        Self {
            rcov: Vec::new(),
            a: vec![1.0],
            cn: Vec::new(),
            n_a: 1,
            kernel: Vec::new(),
            label: "CN-based convolution".to_string(),
        }
    }

    /// Setup the convolution
    pub fn setup(&mut self) {
        self.label = "CN-based convolution".to_string();
    }

    /// Get number of kernels
    pub fn n_a(&self) -> usize {
        self.n_a
    }

    /// Compute the convolution kernel
    pub fn compute_kernel(&mut self, mol: &Structure) {
        self.get_rcov(mol);
        self.populate_kernel(mol);
        self.compute_cn(mol);
    }

    /// Get covalent radii
    fn get_rcov(&mut self, mol: &Structure) {
        self.rcov = get_covalent_radii(mol);
    }

    /// Populate the kernel
    fn populate_kernel(&mut self, mol: &Structure) {
        let nat = mol.natoms;
        self.n_a = self.a.len();

        self.kernel = vec![vec![vec![0.0; self.n_a]; nat]; nat];

        for k in 0..self.n_a {
            for i in 0..nat {
                for j in 0..nat {
                    if i != j {
                        let result = self.inv_cn(i, j, mol, self.a[k]);
                        self.kernel[i][j][k] = result;
                    } else {
                        self.kernel[i][j][k] = 1.0;
                    }
                }
            }
        }
    }

    /// Compute coordination numbers
    fn compute_cn(&mut self, mol: &Structure) {
        let nat = mol.natoms;
        self.cn = vec![vec![0.0; self.n_a]; nat];

        // This would use actual CN calculation
        // For now, just initialize to zeros
    }

    /// Compute inverse CN
    fn inv_cn(&self, a: usize, b: usize, mol: &Structure, dampening_fact: Real) -> Real {
        let k1 = 16.0;

        let id_a = mol.elements[a].atomic_number() as usize;
        let id_b = mol.elements[b].atomic_number() as usize;

        let rcov_a = self.rcov[id_a];
        let rcov_b = self.rcov[id_b];

        let rco = dampening_fact * (rcov_a + rcov_b);

        let dx = mol.positions[a].x - mol.positions[b].x;
        let dy = mol.positions[a].y - mol.positions[b].y;
        let dz = mol.positions[a].z - mol.positions[b].z;
        let r = (dx * dx + dy * dy + dz * dz).sqrt();

        inv_exp_count(k1, r, rco)
    }

    /// Get information string
    pub fn info(&self, _verbosity: i32, indent: &str) -> String {
        format!("{}{}", indent, self.label)
    }
}

/// Get covalent radii for all atoms
fn get_covalent_radii(mol: &Structure) -> Vec<Real> {
    use mctc::data::covalent;

    let mut rcov = vec![0.0; 118]; // All elements
    for i in 0..mol.natoms {
        let z = mol.elements[i].atomic_number() as usize;
        if z < rcov.len() {
            rcov[z] = covalent::covalent_radius(z);
        }
    }
    rcov
}

/// Inverse exponential counting function from D3
pub fn inv_exp_count(k: Real, r: Real, r0: Real) -> Real {
    1.0 + (-k * (r0 / r - 1.0)).exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_inv_exp_count() {
        let diff: f64 = 3.0 / 2.0 - 1.0;
        let expected: f64 = 1.0 + (-16.0 * diff).exp();
        assert!((inv_exp_count(16.0, 2.0, 3.0) - expected).abs() < 1e-10);
    }

    #[test]
    fn test_xtbml_convolution_new() {
        let conv = XtbmlConvolution::new();
        assert_eq!(conv.label, "CN-based convolution");
        assert_eq!(conv.n_a(), 1);
    }

    #[test]
    fn test_xtbml_convolution_info() {
        let conv = XtbmlConvolution::new();
        assert_eq!(conv.info(0, "  "), "  CN-based convolution");
    }
}
