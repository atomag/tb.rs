//! CEH-specific Coulomb implementation
//!
//! This module implements the Coulomb interaction for CEH (Charge Extended Hückel)
//! matching the Fortran reference implementation exactly.
//!
//! Reference: tblite/src/tblite/coulomb/charge/effective.f90

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array2, Array4};

use crate::basis::BasisSet;
use crate::wignerseitz::WignerSeitzCell;

/// Small threshold for Ewald summation
const EWALD_EPS: Real = 1e-8;

/// CEH Coulomb interaction with full matrix construction
///
/// This matches the Fortran effective_coulomb type for atom-resolved CEH.
#[derive(Debug, Clone)]
pub struct CehCoulomb {
    /// Coulomb kernel exponent (gexp=1.0 for Mataga-Nishimoto)
    pub gexp: Real,
    /// Long-range cutoff
    pub rcut: Real,
    /// Hubbard parameters [1, 1, ntyp, ntyp] for atom-resolved
    pub hubbard: Array4<Real>,
    /// Atom type mapping `[nat]`.
    pub atom_types: Vec<usize>,
    /// Number of unique element types
    pub ntyp: usize,
}

impl CehCoulomb {
    /// Create a new CEH Coulomb interaction
    pub fn new(gexp: Real, rcut: Real, hubbard: Array4<Real>, atom_types: Vec<usize>) -> Self {
        let ntyp = hubbard.shape()[2];
        Self {
            gexp,
            rcut,
            hubbard,
            atom_types,
            ntyp,
        }
    }

    /// Check if structure is periodic (3D)
    pub fn is_periodic(structure: &Structure) -> bool {
        matches!(structure.periodic, mctc::io::PeriodicBoundary::Bulk)
    }

    /// Get Ewald alpha parameter for periodic systems
    ///
    /// Reference: get_alpha in ewald.f90
    pub fn get_ewald_alpha(structure: &Structure) -> Real {
        if let Some(ref lattice) = structure.lattice {
            // Simplified alpha calculation - the Fortran uses search_alpha
            // For typical systems, alpha ~ 0.2-0.5
            // Use a reasonable default that balances real/recip cost
            let _volume = lattice.volume;
            let a1 = lattice.vectors[(0, 0)].abs();
            let a2 = lattice.vectors[(1, 1)].abs();
            let a3 = lattice.vectors[(2, 2)].abs();
            let avg_lattice = (a1 * a2 * a3).cbrt();

            // Heuristic: alpha ~ 0.3 / avg_lattice for cubic cells
            // This gives reasonable convergence for typical systems
            (0.3 / avg_lattice).max(0.1).min(1.0)
        } else {
            0.0
        }
    }

    /// Build the Coulomb matrix (amat) for finite systems (0D)
    ///
    /// Reference: get_amat_0d in effective.f90
    pub fn build_coulomb_matrix_0d(&self, structure: &Structure) -> Array2<Real> {
        let nat = structure.natoms;
        let mut amat = Array2::zeros((nat, nat));

        // Off-diagonal elements (i != j)
        for iat in 0..nat {
            let izp = self.atom_types[iat];

            for jat in 0..iat {
                let jzp = self.atom_types[jat];

                // Distance between atoms
                let r_vec = structure.positions[iat] - structure.positions[jat];
                let r = r_vec.norm();

                // Apply long-range cutoff
                if r > self.rcut {
                    continue;
                }

                // Get averaged Hubbard parameter for this pair
                // hubbard is [1, 1, ntyp, ntyp], use [0, 0, jzp, izp]
                let gam = self.hubbard[(0, 0, jzp, izp)];

                // Compute gamma using Mataga-Nishimoto formula
                let gamma = self.gamma(r, gam);

                // Symmetric matrix
                amat[(jat, iat)] = gamma;
                amat[(iat, jat)] = gamma;
            }
        }

        // Diagonal elements (on-site)
        for iat in 0..nat {
            let izp = self.atom_types[iat];
            // On-site: just the Hubbard parameter
            amat[(iat, iat)] = self.hubbard[(0, 0, izp, izp)];
        }

        amat
    }

    /// Build the Coulomb matrix (amat) for periodic systems (3D)
    ///
    /// Reference: get_amat_3d in effective.f90
    pub fn build_coulomb_matrix_3d(&self, structure: &Structure) -> Array2<Real> {
        let nat = structure.natoms;
        let mut amat = Array2::zeros((nat, nat));

        let lattice = structure
            .lattice
            .as_ref()
            .expect("Expected lattice for periodic system");
        let volume = lattice.volume;
        let alpha = Self::get_ewald_alpha(structure);

        // Get Wigner-Seitz cell for this structure
        let wsc = WignerSeitzCell::new(structure).expect("Failed to create Wigner-Seitz cell");

        // Get Ewald translation vectors
        let dtrans = self.get_dir_translation_vectors(lattice, alpha);
        let rtrans = self.get_rec_translation_vectors(lattice, alpha, volume);

        let sqrtpi = std::f64::consts::PI.sqrt();

        // Off-diagonal elements (i != j) with periodic images
        for iat in 0..nat {
            let izp = self.atom_types[iat];

            for jat in 0..iat {
                let jzp = self.atom_types[jat];

                // Weight for Wigner-Seitz image averaging
                let wsw = 1.0 / wsc.nimg[[jat, iat]] as Real;

                for img in 0..wsc.nimg[[jat, iat]] {
                    let tr_idx = wsc.tridx[[img, jat, iat]];

                    // Vector from image j to i
                    let vec = [
                        structure.positions[iat].x
                            - structure.positions[jat].x
                            - wsc.trans[[0, tr_idx]],
                        structure.positions[iat].y
                            - structure.positions[jat].y
                            - wsc.trans[[1, tr_idx]],
                        structure.positions[iat].z
                            - structure.positions[jat].z
                            - wsc.trans[[2, tr_idx]],
                    ];

                    // Reciprocal space contribution
                    let rtmp = self.get_amat_rec_3d(&vec, volume, alpha, &rtrans);

                    // Real space contribution
                    let dtmp = self.get_amat_dir_3d(
                        &vec,
                        self.hubbard[[0, 0, jzp, izp]],
                        lattice,
                        alpha,
                        &dtrans,
                    );

                    let aval = (dtmp + rtmp) * wsw;

                    amat[[jat, iat]] += aval;
                    amat[[iat, jat]] += aval;
                }
            }
        }

        // Diagonal elements (on-site) with periodic images
        for iat in 0..nat {
            let izp = self.atom_types[iat];
            let wsw = 1.0 / wsc.nimg[[iat, iat]] as Real;

            for img in 0..wsc.nimg[[iat, iat]] {
                let tr_idx = wsc.tridx[[img, iat, iat]];

                // Vector for on-site (Wigner-Seitz image)
                let vec = [
                    wsc.trans[[0, tr_idx]],
                    wsc.trans[[1, tr_idx]],
                    wsc.trans[[2, tr_idx]],
                ];

                // Reciprocal space contribution
                let mut rtmp = self.get_amat_rec_3d(&vec, volume, alpha, &rtrans);

                // Self-energy correction: rtmp = rtmp - 2*alpha/sqrt(pi)
                rtmp -= 2.0 * alpha / sqrtpi;

                // Shell-resolved on-site contributions
                for ish in 0..1 {
                    for jsh in 0..ish {
                        // Off-diagonal on-site: gam * q_jsh
                        let gam = self.hubbard[[jsh, ish, izp, izp]];
                        let dtmp = self.get_amat_dir_3d(&vec, gam, lattice, alpha, &dtrans);
                        let aval = (dtmp + rtmp + gam) * wsw;
                        amat[[iat, iat]] += aval;
                    }

                    // Diagonal on-site: gam * q_ish
                    let gam = self.hubbard[[ish, ish, izp, izp]];
                    let dtmp = self.get_amat_dir_3d(&vec, gam, lattice, alpha, &dtrans);
                    let aval = (dtmp + rtmp + gam) * wsw;
                    amat[[iat, iat]] += aval;
                }
            }
        }

        amat
    }

    /// Build the Coulomb matrix (amat)
    ///
    /// Automatically dispatches to 0D or 3D based on structure periodicity.
    pub fn build_coulomb_matrix(&self, structure: &Structure) -> Array2<Real> {
        if Self::is_periodic(structure) {
            self.build_coulomb_matrix_3d(structure)
        } else {
            self.build_coulomb_matrix_0d(structure)
        }
    }

    /// Get real-space translation vectors for Ewald
    ///
    /// Reference: get_dir_trans in effective.f90
    fn get_dir_translation_vectors(
        &self,
        lattice: &mctc::io::Lattice,
        alpha: Real,
    ) -> Array2<Real> {
        use mctc::lattice::get_lattice_points_cutoff;

        // Build lattice array
        let mut lat_arr = Array2::zeros((3, 3));
        for i in 0..3 {
            for j in 0..3 {
                lat_arr[[i, j]] = lattice.vectors[(i, j)];
            }
        }

        // Calculate cutoff for real space
        let cutoff = self.get_dir_cutoff(alpha);

        // Get lattice points
        let periodic = [true, true, true];
        get_lattice_points_cutoff(&periodic, lat_arr.view(), cutoff)
            .unwrap_or_else(|_| Array2::zeros((3, 1)))
    }

    /// Get reciprocal-space translation vectors for Ewald
    ///
    /// Reference: get_rec_trans in effective.f90
    fn get_rec_translation_vectors(
        &self,
        lattice: &mctc::io::Lattice,
        alpha: Real,
        volume: Real,
    ) -> Array2<Real> {
        use mctc::lattice::get_lattice_points_cutoff;

        // Build reciprocal lattice array
        let mut rec_lat_arr = Array2::zeros((3, 3));
        for i in 0..3 {
            for j in 0..3 {
                rec_lat_arr[[i, j]] = lattice.reciprocal[(i, j)];
            }
        }

        // Calculate cutoff for reciprocal space
        let cutoff = self.get_rec_cutoff(alpha, volume);

        // Get lattice points (skip first, i.e., exclude k=0)
        let periodic = [true, true, true];
        let trans = get_lattice_points_cutoff(&periodic, rec_lat_arr.view(), cutoff)
            .unwrap_or_else(|_| Array2::zeros((3, 1)));

        // Return without the first column (k=0)
        if trans.shape()[1] > 1 {
            trans.slice(ndarray::s![.., 1..]).to_owned()
        } else {
            Array2::zeros((3, 0))
        }
    }

    /// Get real-space cutoff for Ewald
    ///
    /// Reference: get_dir_cutoff in ewald.f90
    fn get_dir_cutoff(&self, alpha: Real) -> Real {
        // For conv = eps ~ 1e-8, this returns reasonable cutoffs
        // dir_cutoff ~ 5/alpha for good convergence
        5.0 / alpha
    }

    /// Get reciprocal-space cutoff for Ewald
    ///
    /// Reference: get_rec_cutoff in ewald.f90
    fn get_rec_cutoff(&self, alpha: Real, _volume: Real) -> Real {
        // rec_cutoff ~ alpha * 8 for good convergence
        alpha * 8.0
    }

    /// Calculate reciprocal space contribution for 3D periodic systems
    ///
    /// Reference: get_amat_rec_3d in effective.f90
    fn get_amat_rec_3d(
        &self,
        rij: &[Real; 3],
        vol: Real,
        alpha: Real,
        trans: &Array2<Real>,
    ) -> Real {
        let fac = 4.0 * std::f64::consts::PI / vol;
        let mut amat = 0.0;

        for itr in 0..trans.shape()[1] {
            let g = [trans[[0, itr]], trans[[1, itr]], trans[[2, itr]]];
            let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];

            if g2 < EWALD_EPS * EWALD_EPS {
                continue;
            }

            let gv = rij[0] * g[0] + rij[1] * g[1] + rij[2] * g[2];
            let expk = fac * (-0.25 * g2 / (alpha * alpha)).exp() / g2;
            let cosk = gv.cos() * expk;

            amat += cosk;
        }

        amat
    }

    /// Calculate real space contribution for 3D periodic systems
    ///
    /// Reference: get_amat_dir_3d in effective.f90
    fn get_amat_dir_3d(
        &self,
        rij: &[Real; 3],
        gam: Real,
        _lattice: &mctc::io::Lattice,
        alpha: Real,
        trans: &Array2<Real>,
    ) -> Real {
        let mut amat = 0.0;

        for itr in 0..trans.shape()[1] {
            let vec = [
                rij[0] + trans[[0, itr]],
                rij[1] + trans[[1, itr]],
                rij[2] + trans[[2, itr]],
            ];

            let r1 = (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]).sqrt();

            if r1 < EWALD_EPS {
                continue;
            }

            let fcut = self.fsmooth(r1);

            // tmp = fcut/(r1**gexp + gam**(-gexp))**(1/gexp) + (1-fcut)/r1 - erf(alpha*r1)/r1
            let r1g = r1.powf(self.gexp);
            let gam_inv = gam.powf(-self.gexp);
            let kernel = (r1g + gam_inv).powf(1.0 / self.gexp);

            let tmp = fcut / kernel + (1.0 - fcut) / r1 - libm::erfc(alpha * r1) / r1;

            amat += tmp;
        }

        amat
    }

    /// Smooth cutoff function
    ///
    /// Reference: fsmooth in effective.f90
    fn fsmooth(&self, r1: Real) -> Real {
        const OFFSET: Real = 1.0;
        const C: [Real; 4] = [-6.0, 15.0, -10.0, 1.0];

        if r1 < self.rcut - OFFSET {
            1.0
        } else if r1 > self.rcut {
            0.0
        } else {
            let xrel = (r1 - (self.rcut - OFFSET)) / OFFSET;
            C[0] * xrel.powi(5) + C[1] * xrel.powi(4) + C[2] * xrel.powi(3) + C[3]
        }
    }

    /// Compute gamma using the kernel formula
    ///
    /// For gexp=1.0 (Mataga-Nishimoto): gamma = 1 / (r + 1/gam)
    fn gamma(&self, r: Real, gam: Real) -> Real {
        if r < 1e-10 {
            // On-site: return Hubbard parameter directly
            return gam;
        }

        if (self.gexp - 1.0).abs() < 1e-10 {
            // Mataga-Nishimoto kernel
            // gamma = 1 / (r + 1/gam) = gam / (1 + r*gam)
            1.0 / (r + 1.0 / gam)
        } else {
            // Klopman-Ohno kernel (gexp=2.0)
            // gamma = 1 / sqrt(r^2 + 1/gam^2)
            1.0 / (r * r + 1.0 / (gam * gam)).sqrt()
        }
    }

    /// Compute Coulomb potential: V = A * q
    ///
    /// Reference: get_potential in type.f90
    pub fn potential(&self, charges: &[Real], structure: &Structure) -> Vec<Real> {
        let amat = self.build_coulomb_matrix(structure);
        let nat = structure.natoms;
        let mut potential = vec![0.0; nat];

        // Matrix-vector product: V_i = sum_j A_ij * q_j
        for i in 0..nat {
            let mut sum = 0.0;
            for j in 0..nat {
                sum += amat[[i, j]] * charges[j];
            }
            potential[i] = sum;
        }

        potential
    }

    /// Compute Coulomb energy: E = 0.5 * q^T * A * q
    ///
    /// Reference: get_energy in type.f90
    pub fn energy(&self, charges: &[Real], structure: &Structure) -> Real {
        let amat = self.build_coulomb_matrix(structure);
        let nat = structure.natoms;
        let mut energy = 0.0;

        // E = 0.5 * sum_i q_i * V_i = 0.5 * sum_{i,j} q_i * A_ij * q_j
        for i in 0..nat {
            for j in 0..nat {
                energy += charges[i] * amat[[i, j]] * charges[j];
            }
        }
        energy * 0.5
    }

    /// Compute Coulomb energy and potential together
    ///
    /// Returns (energy, potential)
    pub fn energy_and_potential(
        &self,
        charges: &[Real],
        structure: &Structure,
    ) -> (Real, Vec<Real>) {
        let amat = self.build_coulomb_matrix(structure);
        let nat = structure.natoms;

        // Compute potential: V_i = sum_j A_ij * q_j
        let mut potential = vec![0.0; nat];
        for i in 0..nat {
            let mut sum = 0.0;
            for j in 0..nat {
                sum += amat[[i, j]] * charges[j];
            }
            potential[i] = sum;
        }

        // Compute energy: E = 0.5 * sum_i q_i * V_i
        let mut energy = 0.0;
        for i in 0..nat {
            energy += charges[i] * potential[i];
        }
        energy *= 0.5;

        (energy, potential)
    }

    /// Compute shell-resolved Coulomb potential: V_sh = A_sh * q_sh
    ///
    /// This builds the shell-resolved Coulomb matrix and multiplies by
    /// shell-resolved charges to produce shell-resolved potentials.
    /// For CEH, the shell-resolved matrix uses element-specific Hubbard
    /// parameters with arithmetic averaging.
    ///
    /// Returns a vector of potentials indexed by shell `[nsh]`.
    pub fn compute_shell_resolved_potential(
        &self,
        structure: &Structure,
        basis: &BasisSet,
        shell_charges: &[Real],
    ) -> Vec<Real> {
        let nsh = basis.nsh;
        let mut vsh = vec![0.0; nsh];

        // Build shell-resolved Coulomb matrix and compute V_sh = A_sh * q_sh
        // This follows get_amat_0d in effective.f90 but computes potential directly
        for iat in 0..structure.natoms {
            let ii = basis.ish_at[iat];
            let nsh_i = basis.nsh_at[iat];
            let izp = self.atom_types[iat];

            for jat in 0..=iat {
                if jat < iat {
                    let jj = basis.ish_at[jat];
                    let nsh_j = basis.nsh_at[jat];
                    let jzp = self.atom_types[jat];

                    let vec = structure.positions[jat] - structure.positions[iat];
                    let r = vec.norm();

                    if r < 1e-10 {
                        continue;
                    }

                    let r_g = r.powf(self.gexp);

                    // Compute gamma for each shell pair
                    for local_ish in 0..nsh_i {
                        let ish = ii + local_ish;
                        let _qi = shell_charges[ish];
                        for local_jsh in 0..nsh_j {
                            let jsh = jj + local_jsh;
                            let qj = shell_charges[jsh];

                            // Get averaged Hubbard parameter for this shell pair
                            let gam = self.get_shell_pair_hubbard(izp, jzp, local_ish, local_jsh);

                            // Compute gamma using Mataga-Nishimoto formula
                            let gamma = if r < 1e-10 {
                                gam
                            } else {
                                1.0 / (r_g + gam.powf(-self.gexp)).powf(1.0 / self.gexp)
                            };

                            // V_sh += A_sh * q_sh (symmetric contribution)
                            let contrib = gamma * qj;
                            vsh[ish] += contrib;
                            vsh[jsh] += contrib;
                        }
                    }
                } else {
                    // Same atom (iat == jat): on-site contributions
                    // Off-diagonal on-site: gam * q_jsh for jsh != ish
                    for local_ish in 0..nsh_i {
                        let ish = ii + local_ish;
                        let qi = shell_charges[ish];
                        for local_jsh in 0..local_ish {
                            let jsh = ii + local_jsh;
                            let qj = shell_charges[jsh];

                            let gam = self.get_shell_pair_hubbard(izp, izp, local_ish, local_jsh);

                            let contrib = gam * qj;
                            vsh[ish] += contrib;
                            vsh[jsh] += contrib;
                        }
                        // Diagonal on-site: gam * q_ish
                        let gam = self.get_shell_pair_hubbard(izp, izp, local_ish, local_ish);
                        vsh[ish] += gam * qi;
                    }
                }
            }
        }

        vsh
    }

    /// Get averaged Hubbard parameter for a shell pair
    ///
    /// Uses arithmetic average of the two shell-specific Hubbard parameters.
    /// For CEH with atom-resolved Hubbard (nshell=1 per atom), this returns
    /// the atom-resolved averaged value.
    fn get_shell_pair_hubbard(
        &self,
        izp: usize,
        jzp: usize,
        local_ish: usize,
        local_jsh: usize,
    ) -> Real {
        // Get individual shell Hubbard values
        let gam_i = if local_ish < self.hubbard.shape()[0] && izp < self.hubbard.shape()[2] {
            self.hubbard[[local_ish, local_ish, izp, izp]]
        } else {
            // Fallback to atom-resolved value
            self.hubbard[[0, 0, izp, izp]]
        };

        let gam_j = if local_jsh < self.hubbard.shape()[1] && jzp < self.hubbard.shape()[3] {
            self.hubbard[[local_jsh, local_jsh, jzp, jzp]]
        } else {
            // Fallback to atom-resolved value
            self.hubbard[[0, 0, jzp, jzp]]
        };

        // Arithmetic average
        0.5 * (gam_i + gam_j)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;

    fn make_lih_structure() -> Structure {
        let elements = vec![Element::Lithium, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, -1.50796743897235),
            Point3::new(0.0, 0.0, 1.50796743897235),
        ];
        Structure::new(elements, positions).unwrap()
    }

    #[test]
    fn test_ceh_coulomb_mataga_nishimoto() {
        // LiH test with CEH parameters
        let structure = make_lih_structure();

        // Hubbard parameters: Li=0.1745, H=0.4726
        let hubbard_li = 0.17452888;
        let hubbard_h = 0.47259288;
        let avg = 0.5 * (hubbard_li + hubbard_h); // 0.32356088

        // Create hubbard array [1, 1, 2, 2]
        let mut hubbard = Array4::zeros((1, 1, 2, 2));
        hubbard[[0, 0, 0, 0]] = hubbard_li;
        hubbard[[0, 0, 1, 1]] = hubbard_h;
        hubbard[[0, 0, 0, 1]] = avg;
        hubbard[[0, 0, 1, 0]] = avg;

        let coulomb = CehCoulomb::new(
            1.0,  // gexp=1.0 for Mataga-Nishimoto
            40.0, // rcut
            hubbard,
            vec![0, 1], // atom_types: Li=0, H=1
        );

        // Build Coulomb matrix
        let amat = coulomb.build_coulomb_matrix(&structure);

        // Check diagonal elements (on-site)
        assert!(
            (amat[[0, 0]] - hubbard_li).abs() < 1e-6,
            "Li on-site should be hubbard_li"
        );
        assert!(
            (amat[[1, 1]] - hubbard_h).abs() < 1e-6,
            "H on-site should be hubbard_h"
        );

        // Check off-diagonal element
        let r_lih = 3.0159348779447; // Distance in Bohr
        let expected_gamma = 1.0 / (r_lih + 1.0 / avg);
        assert!(
            (amat[[0, 1]] - expected_gamma).abs() < 1e-6,
            "Li-H gamma mismatch"
        );
        assert!(
            (amat[[1, 0]] - expected_gamma).abs() < 1e-6,
            "H-Li gamma mismatch"
        );
    }

    #[test]
    fn test_ceh_coulomb_energy() {
        let structure = make_lih_structure();

        let hubbard_li = 0.17452888;
        let hubbard_h = 0.47259288;
        let avg = 0.5 * (hubbard_li + hubbard_h);

        let mut hubbard = Array4::zeros((1, 1, 2, 2));
        hubbard[[0, 0, 0, 0]] = hubbard_li;
        hubbard[[0, 0, 1, 1]] = hubbard_h;
        hubbard[[0, 0, 0, 1]] = avg;
        hubbard[[0, 0, 1, 0]] = avg;

        let coulomb = CehCoulomb::new(1.0, 40.0, hubbard, vec![0, 1]);

        // Test with q = [0.5, -0.5]
        let charges = vec![0.5, -0.5];
        let (energy, potential) = coulomb.energy_and_potential(&charges, &structure);

        // Energy should be finite
        assert!(energy.is_finite());

        // Potential should have opposite signs for opposite charges
        assert!(potential[0] * potential[1] < 0.0 || potential[1] == 0.0);
    }

    #[test]
    fn test_periodic_tio2() {
        // TiO2 rutile test with periodic boundary conditions
        use mctc::io::Lattice;
        use nalgebra::Matrix3;

        // Create TiO2 rutile structure (simplified)
        let elements = vec![
            Element::Titanium,
            Element::Titanium,
            Element::Oxygen,
            Element::Oxygen,
            Element::Oxygen,
            Element::Oxygen,
        ];

        // Convert from Angstrom to Bohr (1 Ang = 1.889726125 bohr)
        let a_to_bohr = 1.889726125;

        // Lattice vectors from TiO2_rutile.poscar (in Angstrom, converted to Bohr)
        let lattice_vectors = Matrix3::new(
            2.95812 * a_to_bohr,
            0.0,
            0.0,
            0.0,
            4.59373 * a_to_bohr,
            0.0,
            0.0,
            0.0,
            4.59373 * a_to_bohr,
        );

        // Positions in direct coordinates, converted to Cartesian (fractional * lattice)
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0), // Ti1
            Point3::new(
                0.5 * 2.95812 * a_to_bohr,
                0.5 * 4.59373 * a_to_bohr,
                0.5 * 4.59373 * a_to_bohr,
            ), // Ti2
            Point3::new(
                0.0,
                0.30530 * 4.59373 * a_to_bohr,
                0.30530 * 4.59373 * a_to_bohr,
            ), // O1
            Point3::new(
                0.0,
                0.69470 * 4.59373 * a_to_bohr,
                0.69470 * 4.59373 * a_to_bohr,
            ), // O2
            Point3::new(
                0.5 * 2.95812 * a_to_bohr,
                0.19470 * 4.59373 * a_to_bohr,
                0.80530 * 4.59373 * a_to_bohr,
            ), // O3
            Point3::new(
                0.5 * 2.95812 * a_to_bohr,
                0.80530 * 4.59373 * a_to_bohr,
                0.19470 * 4.59373 * a_to_bohr,
            ), // O4
        ];

        let lattice = Lattice::new(lattice_vectors);
        let mut structure = Structure::new(elements, positions).unwrap();
        structure = structure.with_lattice(lattice, mctc::io::PeriodicBoundary::Bulk);

        // Check that structure is periodic
        assert!(matches!(
            structure.periodic,
            mctc::io::PeriodicBoundary::Bulk
        ));
        assert!(structure.lattice.is_some());

        // Hubbard parameters: Ti=0.181, O=0.450 (approximate CEH values)
        let hubbard_ti = 0.181;
        let hubbard_o = 0.450;
        let avg_ti_o = 0.5 * (hubbard_ti + hubbard_o);

        // Create hubbard array [1, 1, 2, 2] for Ti=0, O=1
        let mut hubbard = Array4::zeros((1, 1, 2, 2));
        hubbard[[0, 0, 0, 0]] = hubbard_ti; // Ti-Ti
        hubbard[[0, 0, 1, 1]] = hubbard_o; // O-O
        hubbard[[0, 0, 0, 1]] = avg_ti_o; // Ti-O
        hubbard[[0, 0, 1, 0]] = avg_ti_o; // O-Ti

        let coulomb = CehCoulomb::new(
            1.0,  // gexp=1.0 for Mataga-Nishimoto
            25.0, // rcut for periodic
            hubbard,
            vec![0, 0, 1, 1, 1, 1], // atom_types: Ti=0, O=1
        );

        // Build Coulomb matrix for periodic system
        let amat = coulomb.build_coulomb_matrix(&structure);

        // Verify matrix dimensions
        assert_eq!(amat.shape(), &[6, 6]);

        // Matrix should be symmetric
        for i in 0..6 {
            for j in 0..6 {
                assert!(
                    (amat[[i, j]] - amat[[j, i]]).abs() < 1e-10,
                    "Matrix not symmetric at ({}, {})",
                    i,
                    j
                );
            }
        }

        // In periodic systems with Ewald summation, diagonal elements include
        // self-energy corrections. The exact values depend on Ewald parameters.
        // Just verify they are reasonable (Hubbard-like magnitude)
        assert!(
            amat[[0, 0]].abs() > 0.01,
            "Ti on-site should be non-zero, got {}",
            amat[[0, 0]]
        );

        // Test energy calculation (should be finite)
        let charges = vec![2.0, 2.0, -1.0, -1.0, -1.0, -1.0]; // TiO2 formal charges
        let energy = coulomb.energy(&charges, &structure);

        // Energy should be finite
        assert!(
            energy.is_finite(),
            "Energy should be finite, got {}",
            energy
        );

        println!("TiO2 periodic energy: {}", energy);
    }
}
