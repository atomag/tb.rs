use anyhow::Result;
use mctc::env::Real;
use nalgebra::{Point3, Vector3};
use ndarray::{self, Array1};

/// Multipole-multipole Coulomb interactions
///
/// Reference: tblite/src/tblite/coulomb/multipole.f90
///
/// Implements GFN2-xTB multipole interactions with:
/// - Dual damping parameters (kdmp3 for 1/r², kdmp5 for 1/r³)
/// - CN-dependent radii for distance scaling
/// - On-site exchange-correlation kernels (dkernel, qkernel)
pub struct MultipoleCoulomb {
    /// Damping parameter (backward-compatible alias for kdmp3)
    pub damp: Real,
    /// Damping parameter for 1/r² (dipole) terms
    pub kdmp3: Real,
    /// Damping parameter for 1/r³ (quadrupole) terms
    pub kdmp5: Real,
    /// On-site dipole exchange-correlation kernel
    pub dkernel: Array1<Real>,
    /// On-site quadrupole exchange-correlation kernel
    pub qkernel: Array1<Real>,
    /// Base radius shift
    pub shift: Real,
    /// Radius exponent
    pub kexp: Real,
    /// Maximum radius
    pub rmax: Real,
    /// CN-dependent radii per atom
    pub rad: Array1<Real>,
    /// Valence coordination numbers
    pub valence_cn: Array1<Real>,
    /// Multipole expansion level (dipole, quadrupole)
    pub max_order: usize,
}

impl MultipoleCoulomb {
    /// Create for GFN2
    pub fn from_gfn2() -> Self {
        Self {
            damp: 2.0,  // Backward-compatible
            kdmp3: 3.0, // Fortran GFN2 mp_dmp3
            kdmp5: 4.0, // Fortran GFN2 mp_dmp5
            dkernel: Array1::zeros(0),
            qkernel: Array1::zeros(0),
            shift: 1.2, // Fortran GFN2 mp_shift
            kexp: 4.0,  // Fortran GFN2 mp_kexp
            rmax: 5.0,  // Fortran GFN2 mp_rmax
            rad: Array1::zeros(0),
            valence_cn: Array1::zeros(0),
            max_order: 2, // Include quadrupole
        }
    }

    /// Create for GFN1
    pub fn from_gfn1() -> Self {
        Self {
            damp: 2.0,   // Backward-compatible
            kdmp3: 4.0,  // Default for GFN1
            kdmp5: 20.0, // Default for GFN1
            dkernel: Array1::zeros(0),
            qkernel: Array1::zeros(0),
            shift: 0.0,
            kexp: 1.0,
            rmax: 40.0,
            rad: Array1::zeros(0),
            valence_cn: Array1::zeros(0),
            max_order: 1, // Only dipole for GFN1
        }
    }

    /// Set valence coordination numbers and update CN-dependent radii
    ///
    /// Reference: tblite/multipole.f90::set_valence_cn
    ///
    /// Updates `self.rad` based on `self.valence_cn` using:
    /// rad(i) = shift + kexp * sqrt(valence_cn(i))
    pub fn set_valence_cn(&mut self, valence_cn: &[Real]) {
        let nat = valence_cn.len();
        self.valence_cn = Array1::from(valence_cn.to_vec());

        if self.rad.len() != nat {
            self.rad = Array1::zeros(nat);
        }

        // Calculate CN-dependent radii
        // rad(i) = shift + kexp * sqrt(valence_cn(i))
        for i in 0..nat {
            let cn = self.valence_cn[i].max(0.0); // Ensure non-negative
            self.rad[i] = self.shift + self.kexp * cn.sqrt();
        }
    }

    /// Set on-site dipole and quadrupole exchange-correlation kernels
    pub fn set_kernels(&mut self, dkernel: &[Real], qkernel: &[Real]) {
        self.dkernel = Array1::from(dkernel.to_vec());
        self.qkernel = Array1::from(qkernel.to_vec());
    }

    /// Get the effective damping radius for a pair of atoms
    ///
    /// Reference: tblite/multipole.f90::get_rad
    ///
    /// Uses CN-dependent radii: r_eff = (rad(i) + rad(j)) / 2
    #[inline]
    fn get_effective_radius(&self, i: usize, j: usize) -> Real {
        if self.rad.len() > i && self.rad.len() > j {
            (self.rad[i] + self.rad[j]) * 0.5
        } else {
            1.0 // Fallback if radii not set
        }
    }

    /// Get damping factor for charge-dipole (1/r²) interaction
    ///
    /// Reference: tblite/multipole.f90::get_damping_3
    ///
    /// Uses kdmp3 and CN-dependent effective radius:
    /// damp = erf(kdmp3 * r / r_eff)
    #[inline]
    fn damping_3(&self, r: Real, r_eff: Real) -> Real {
        let arg = self.kdmp3 * r / r_eff;
        libm::erf(arg)
    }

    /// Get damping factor for dipole-dipole and charge-quadrupole (1/r³) interaction
    ///
    /// Reference: tblite/multipole.f90::get_damping_5
    ///
    /// Uses kdmp5 and CN-dependent effective radius:
    /// damp = erf(kdmp5 * r / r_eff)
    #[inline]
    fn damping_5(&self, r: Real, r_eff: Real) -> Real {
        let arg = self.kdmp5 * r / r_eff;
        libm::erf(arg)
    }

    /// Get on-site dipole XC energy
    ///
    /// Reference: tblite/multipole.f90::get_dipole_xc
    #[inline]
    fn get_dipole_xc(&self, i: usize, dipole: &Vector3<Real>) -> Real {
        if self.dkernel.len() > i {
            self.dkernel[i] * dipole.norm_squared()
        } else {
            0.0
        }
    }

    /// Get on-site quadrupole XC energy
    ///
    /// Reference: tblite/multipole.f90::get_quadrupole_xc
    #[inline]
    fn get_quadrupole_xc(&self, i: usize, quadrupole: &[Real; 6]) -> Real {
        if self.qkernel.len() > i {
            // Match Fortran get_kernel_energy scaling for quadrupoles:
            // mpscale = [1, 2, 1, 2, 2, 1]
            let q_sq = quadrupole[0] * quadrupole[0]
                + 2.0 * quadrupole[1] * quadrupole[1]
                + quadrupole[2] * quadrupole[2]
                + 2.0 * quadrupole[3] * quadrupole[3]
                + 2.0 * quadrupole[4] * quadrupole[4]
                + quadrupole[5] * quadrupole[5];
            self.qkernel[i] * q_sq
        } else {
            0.0
        }
    }

    /// Compute charge-dipole interaction energy (backward-compatible)
    ///
    /// Note: Use charge_dipole_energy_with_cn for CN-dependent damping
    pub fn charge_dipole_energy(
        &self,
        q1: f64,
        r1: &Point3<f64>,
        dip2: &Vector3<f64>,
        r2: &Point3<f64>,
    ) -> f64 {
        let r_vec = r1 - r2;
        let r = r_vec.norm();

        if r < 1e-12 {
            return 0.0;
        }

        // Charge-dipole: q * (dip · r) / r^3
        let interaction = q1 * dip2.dot(&r_vec) / (r * r * r);

        // Backward-compatible: use self.damp
        interaction * libm::erf(self.damp * r)
    }

    /// Compute charge-dipole interaction energy with CN-dependent damping
    ///
    /// Reference: tblite/multipole.f90::charge_dipole_energy
    pub fn charge_dipole_energy_with_cn(
        &self,
        q1: f64,
        r1: &Point3<f64>,
        dip2: &Vector3<f64>,
        r2: &Point3<f64>,
        i: usize,
        j: usize,
    ) -> f64 {
        let r_vec = r1 - r2;
        let r = r_vec.norm();

        if r < 1e-12 {
            return 0.0;
        }

        // Charge-dipole: q * (dip · r) / r^3
        let interaction = q1 * dip2.dot(&r_vec) / (r * r * r);

        // Apply CN-dependent damping for 1/r² term
        let r_eff = self.get_effective_radius(i, j);
        let damp = self.damping_3(r, r_eff);

        interaction * damp
    }

    /// Compute dipole-dipole interaction energy (backward-compatible)
    ///
    /// Note: Use dipole_dipole_energy_with_cn for CN-dependent damping
    pub fn dipole_dipole_energy(
        &self,
        dip1: &Vector3<f64>,
        r1: &Point3<f64>,
        dip2: &Vector3<f64>,
        r2: &Point3<f64>,
    ) -> f64 {
        let r_vec = r2 - r1;
        let r = r_vec.norm();

        if r < 1e-12 {
            return 0.0;
        }

        let r_hat = r_vec / r;

        // Dipole-dipole: (dip1 · dip2) - 3*(dip1 · r_hat)*(dip2 · r_hat)
        let dot_product = dip1.dot(dip2);
        let projection1 = dip1.dot(&r_hat);
        let projection2 = dip2.dot(&r_hat);

        let interaction = (dot_product - 3.0 * projection1 * projection2) / (r * r * r);

        // Backward-compatible: use self.damp
        interaction * libm::erf(self.damp * r)
    }

    /// Compute dipole-dipole interaction energy with CN-dependent damping
    ///
    /// Reference: tblite/multipole.f90::dipole_dipole_energy
    pub fn dipole_dipole_energy_with_cn(
        &self,
        dip1: &Vector3<f64>,
        r1: &Point3<f64>,
        dip2: &Vector3<f64>,
        r2: &Point3<f64>,
        i: usize,
        j: usize,
    ) -> f64 {
        let r_vec = r2 - r1;
        let r = r_vec.norm();

        if r < 1e-12 {
            return 0.0;
        }

        let r_hat = r_vec / r;

        // Dipole-dipole: (dip1 · dip2) - 3*(dip1 · r_hat)*(dip2 · r_hat)
        let dot_product = dip1.dot(dip2);
        let projection1 = dip1.dot(&r_hat);
        let projection2 = dip2.dot(&r_hat);

        let interaction = (dot_product - 3.0 * projection1 * projection2) / (r * r * r);

        // Apply CN-dependent damping for 1/r³ term
        let r_eff = self.get_effective_radius(i, j);
        let damp = self.damping_5(r, r_eff);

        interaction * damp
    }

    /// Compute total multipole energy for a set of atoms (backward-compatible)
    pub fn total_multipole_energy(
        &self,
        charges: &[f64],
        dipoles: &[Vector3<f64>],
        positions: &[Point3<f64>],
    ) -> f64 {
        let nat = charges.len().min(dipoles.len()).min(positions.len());
        let mut energy = 0.0;

        for i in 0..nat {
            for j in (i + 1)..nat {
                // Charge-charge
                let r_vec = positions[j] - positions[i];
                let r = r_vec.norm();
                let gamma = libm::erf(self.damp * r) / r;
                energy += charges[i] * charges[j] * gamma;

                // Charge-dipole
                if self.max_order >= 1 {
                    energy += self.charge_dipole_energy(
                        charges[i],
                        &positions[i],
                        &dipoles[j],
                        &positions[j],
                    );
                    energy += self.charge_dipole_energy(
                        charges[j],
                        &positions[j],
                        &dipoles[i],
                        &positions[i],
                    );
                }

                // Dipole-dipole
                if self.max_order >= 1 {
                    energy += self.dipole_dipole_energy(
                        &dipoles[i],
                        &positions[i],
                        &dipoles[j],
                        &positions[j],
                    );
                }
            }
        }

        energy
    }

    /// Compute total multipole energy for a set of atoms with full CN-dependent implementation
    ///
    /// Reference: tblite/multipole.f90::total_multipole_energy
    ///
    /// Includes:
    /// - Charge-charge interactions (with damping)
    /// - Charge-dipole interactions (with kdmp3 damping)
    /// - Dipole-dipole interactions (with kdmp5 damping)
    /// - On-site dipole and quadrupole XC contributions
    pub fn total_multipole_energy_with_cn(
        &self,
        charges: &[f64],
        dipoles: &[Vector3<f64>],
        quadrupoles: Option<&[[f64; 6]]>,
        positions: &[Point3<f64>],
    ) -> f64 {
        let nat = charges.len().min(dipoles.len()).min(positions.len());
        let mut energy = 0.0;

        // Pairwise interactions
        for i in 0..nat {
            for j in (i + 1)..nat {
                let r_vec = positions[j] - positions[i];
                let r = r_vec.norm();

                if r < 1e-12 {
                    continue;
                }

                let r_eff = self.get_effective_radius(i, j);

                // Charge-charge (using kdmp3 for consistency with GFN2)
                let damp_3 = self.damping_3(r, r_eff);
                let gamma = damp_3 / r;
                energy += charges[i] * charges[j] * gamma;

                // Charge-dipole
                if self.max_order >= 1 {
                    energy += self.charge_dipole_energy_with_cn(
                        charges[i],
                        &positions[i],
                        &dipoles[j],
                        &positions[j],
                        i,
                        j,
                    );
                    energy += self.charge_dipole_energy_with_cn(
                        charges[j],
                        &positions[j],
                        &dipoles[i],
                        &positions[i],
                        j,
                        i,
                    );
                }

                // Dipole-dipole
                if self.max_order >= 1 {
                    energy += self.dipole_dipole_energy_with_cn(
                        &dipoles[i],
                        &positions[i],
                        &dipoles[j],
                        &positions[j],
                        i,
                        j,
                    );
                }
            }
        }

        // On-site XC contributions
        for i in 0..nat {
            // On-site dipole XC
            energy += self.get_dipole_xc(i, &dipoles[i]);

            // On-site quadrupole XC
            if self.max_order >= 2 {
                if let Some(quads) = quadrupoles {
                    if i < quads.len() {
                        energy += self.get_quadrupole_xc(i, &quads[i]);
                    }
                }
            }
        }

        energy
    }

    /// Compute multipole-only energy terms (without charge-charge, backward-compatible)
    pub fn multipole_correction_energy(
        &self,
        charges: &[f64],
        dipoles: &[Vector3<f64>],
        positions: &[Point3<f64>],
    ) -> f64 {
        let nat = charges.len().min(dipoles.len()).min(positions.len());
        let mut energy = 0.0;

        for i in 0..nat {
            for j in (i + 1)..nat {
                if self.max_order >= 1 {
                    energy += self.charge_dipole_energy(
                        charges[i],
                        &positions[i],
                        &dipoles[j],
                        &positions[j],
                    );
                    energy += self.charge_dipole_energy(
                        charges[j],
                        &positions[j],
                        &dipoles[i],
                        &positions[i],
                    );
                    energy += self.dipole_dipole_energy(
                        &dipoles[i],
                        &positions[i],
                        &dipoles[j],
                        &positions[j],
                    );
                }
            }
        }

        energy
    }

    /// Compute multipole-only energy terms (without charge-charge) with CN-dependent implementation
    pub fn multipole_correction_energy_with_cn(
        &self,
        charges: &[f64],
        dipoles: &[Vector3<f64>],
        quadrupoles: Option<&[[f64; 6]]>,
        positions: &[Point3<f64>],
    ) -> f64 {
        let nat = charges.len().min(dipoles.len()).min(positions.len());
        let mut energy = 0.0;

        for i in 0..nat {
            for j in (i + 1)..nat {
                if self.max_order >= 1 {
                    energy += self.charge_dipole_energy_with_cn(
                        charges[i],
                        &positions[i],
                        &dipoles[j],
                        &positions[j],
                        i,
                        j,
                    );
                    energy += self.charge_dipole_energy_with_cn(
                        charges[j],
                        &positions[j],
                        &dipoles[i],
                        &positions[i],
                        j,
                        i,
                    );
                    energy += self.dipole_dipole_energy_with_cn(
                        &dipoles[i],
                        &positions[i],
                        &dipoles[j],
                        &positions[j],
                        i,
                        j,
                    );
                }
            }
        }

        // On-site XC contributions
        for i in 0..nat {
            energy += self.get_dipole_xc(i, &dipoles[i]);

            if self.max_order >= 2 {
                if let Some(quads) = quadrupoles {
                    if i < quads.len() {
                        energy += self.get_quadrupole_xc(i, &quads[i]);
                    }
                }
            }
        }

        energy
    }

    /// Accumulate damped multipole-style atomic potential terms with CN-dependent damping.
    ///
    /// This adds:
    /// - charge-dipole potential to `vat`
    /// - damped electric field to `vdp` (from charges and dipoles)
    /// - damped field-gradient terms to `vqp` (from charges)
    pub fn accumulate_potential(
        &self,
        charges: &[f64],
        dipoles: &[Vector3<f64>],
        quadrupoles: Option<&[[f64; 6]]>,
        positions: &[Point3<f64>],
        vat: &mut [f64],
        mut vdp: Option<&mut [[f64; 3]]>,
        mut vqp: Option<&mut [[f64; 6]]>,
    ) {
        let nat = charges
            .len()
            .min(dipoles.len())
            .min(positions.len())
            .min(vat.len());

        for i in 0..nat {
            for j in 0..nat {
                if i == j {
                    continue;
                }

                let r_vec = positions[i] - positions[j];
                let r = r_vec.norm();
                if r < 1e-12 {
                    continue;
                }

                let r_eff = self.get_effective_radius(i, j);
                let damp_3 = self.damping_3(r, r_eff);
                let damp_5 = self.damping_5(r, r_eff);

                let inv_r = 1.0 / r;
                let inv_r3 = inv_r * inv_r * inv_r;
                let inv_r5 = inv_r3 * inv_r * inv_r;

                // Charge-dipole contribution (damped with kdmp3).
                if self.max_order >= 1 {
                    vat[i] += damp_3 * dipoles[j].dot(&r_vec) * inv_r3;
                }

                // Damped electric field from charge j at atom i.
                if let Some(vdp_ref) = vdp.as_deref_mut() {
                    if i < vdp_ref.len() {
                        let pref = -charges[j] * damp_3 * inv_r3;
                        vdp_ref[i][0] += pref * r_vec[0];
                        vdp_ref[i][1] += pref * r_vec[1];
                        vdp_ref[i][2] += pref * r_vec[2];

                        if self.max_order >= 1 {
                            let mu = dipoles[j];
                            let mu_dot_r = mu.dot(&r_vec);
                            let dip_pref = damp_5 * inv_r5;
                            vdp_ref[i][0] += dip_pref * (3.0 * r_vec[0] * mu_dot_r - mu[0] * r * r);
                            vdp_ref[i][1] += dip_pref * (3.0 * r_vec[1] * mu_dot_r - mu[1] * r * r);
                            vdp_ref[i][2] += dip_pref * (3.0 * r_vec[2] * mu_dot_r - mu[2] * r * r);
                        }
                    }
                }

                if let Some(vqp_ref) = vqp.as_deref_mut() {
                    if i < vqp_ref.len() {
                        let pref = charges[j] * damp_5 * inv_r5;
                        let x = r_vec[0];
                        let y = r_vec[1];
                        let z = r_vec[2];
                        let rr = r * r;

                        // Traceless Cartesian components: xx, xy, xz, yy, yz, zz.
                        vqp_ref[i][0] += pref * (3.0 * x * x - rr);
                        vqp_ref[i][1] += pref * (3.0 * x * y);
                        vqp_ref[i][2] += pref * (3.0 * x * z);
                        vqp_ref[i][3] += pref * (3.0 * y * y - rr);
                        vqp_ref[i][4] += pref * (3.0 * y * z);
                        vqp_ref[i][5] += pref * (3.0 * z * z - rr);
                    }
                }
            }
        }

        // Add on-site XC contributions to potentials
        if let Some(vdp_ref) = vdp.as_deref_mut() {
            for i in 0..nat.min(vdp_ref.len()) {
                if self.dkernel.len() > i {
                    // Match Fortran get_kernel_potential: vm += 2 * kernel * mpat
                    vdp_ref[i][0] += 2.0 * self.dkernel[i] * dipoles[i][0];
                    vdp_ref[i][1] += 2.0 * self.dkernel[i] * dipoles[i][1];
                    vdp_ref[i][2] += 2.0 * self.dkernel[i] * dipoles[i][2];
                }
            }
        }
        if let (Some(vqp_ref), Some(quads)) = (vqp.as_deref_mut(), quadrupoles) {
            for i in 0..nat.min(vqp_ref.len()).min(quads.len()) {
                if self.qkernel.len() <= i {
                    continue;
                }
                // Match Fortran get_kernel_potential:
                // vm += 2 * kernel * mpat * mpscale with mpscale=[1,2,1,2,2,1]
                let k = 2.0 * self.qkernel[i];
                vqp_ref[i][0] += k * quads[i][0];
                vqp_ref[i][1] += 2.0 * k * quads[i][1];
                vqp_ref[i][2] += k * quads[i][2];
                vqp_ref[i][3] += 2.0 * k * quads[i][3];
                vqp_ref[i][4] += 2.0 * k * quads[i][4];
                vqp_ref[i][5] += k * quads[i][5];
            }
        }
    }

    /// Calculate stress tensor from multipole interactions with CN-dependent damping
    pub fn calculate_sigma(
        &self,
        charges: &[f64],
        dipoles: &[Vector3<f64>],
        quadrupoles: &[[f64; 6]],
        positions: &[Point3<f64>],
    ) -> Result<ndarray::Array2<f64>> {
        let mut sigma = ndarray::Array2::zeros((3, 3));
        let nat = charges
            .len()
            .min(dipoles.len())
            .min(positions.len())
            .min(quadrupoles.len());

        for i in 0..nat {
            for j in (i + 1)..nat {
                let r_vec = positions[i] - positions[j];
                let r = r_vec.norm();

                if r < 1e-10 {
                    continue;
                }

                let r_eff = self.get_effective_radius(i, j);
                let damp_3 = self.damping_3(r, r_eff);
                let damp_5 = self.damping_5(r, r_eff);

                let r2 = r * r;
                let vec = [r_vec.x, r_vec.y, r_vec.z];

                // Charge-charge contribution
                let cc_sigma = Self::sigma_charge_charge(charges[i], charges[j], vec, r2, damp_3);
                for ii in 0..3 {
                    for jj in 0..3 {
                        sigma[(ii, jj)] += cc_sigma[ii][jj];
                    }
                }

                // Charge-dipole contributions
                if self.max_order >= 1 {
                    let cd_sigma_i =
                        Self::sigma_charge_dipole(charges[i], dipoles[j].into(), vec, r2, damp_3);
                    let cd_sigma_j = Self::sigma_charge_dipole(
                        charges[j],
                        dipoles[i].into(),
                        [-vec[0], -vec[1], -vec[2]],
                        r2,
                        damp_3,
                    );

                    for ii in 0..3 {
                        for jj in 0..3 {
                            sigma[(ii, jj)] += cd_sigma_i[ii][jj] + cd_sigma_j[ii][jj];
                        }
                    }
                }

                // Dipole-dipole contribution
                if self.max_order >= 1 {
                    let dd_sigma = Self::sigma_dipole_dipole(
                        dipoles[i].into(),
                        dipoles[j].into(),
                        vec,
                        r2,
                        damp_5,
                    );
                    for ii in 0..3 {
                        for jj in 0..3 {
                            sigma[(ii, jj)] += dd_sigma[ii][jj];
                        }
                    }
                }

                // Charge-quadrupole contributions
                if self.max_order >= 2 {
                    let cq_sigma_i =
                        Self::sigma_charge_quadrupole(charges[i], quadrupoles[j], vec, r2, damp_5);
                    let cq_sigma_j = Self::sigma_charge_quadrupole(
                        charges[j],
                        quadrupoles[i],
                        [-vec[0], -vec[1], -vec[2]],
                        r2,
                        damp_5,
                    );

                    for ii in 0..3 {
                        for jj in 0..3 {
                            sigma[(ii, jj)] += cq_sigma_i[ii][jj] + cq_sigma_j[ii][jj];
                        }
                    }
                }
            }
        }

        Ok(sigma)
    }

    /// Stress from charge-charge interaction with damping
    fn sigma_charge_charge(qi: f64, qj: f64, vec: [f64; 3], r2: f64, damp: f64) -> [[f64; 3]; 3] {
        let r = r2.sqrt();
        let inv_r3 = 1.0 / (r2 * r);

        let mut sigma = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                sigma[i][j] = qi * qj * damp * inv_r3 * vec[i] * vec[j];
            }
        }

        sigma
    }

    /// Stress from charge-dipole interaction with damping
    fn sigma_charge_dipole(
        q: f64,
        dipole: [f64; 3],
        vec: [f64; 3],
        r2: f64,
        damp: f64,
    ) -> [[f64; 3]; 3] {
        let r = r2.sqrt();
        let inv_r3 = 1.0 / (r2 * r);
        let inv_r5 = inv_r3 / r2;

        let mu_dot_r = dipole[0] * vec[0] + dipole[1] * vec[1] + dipole[2] * vec[2];

        let mut sigma = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                sigma[i][j] = damp
                    * (3.0 * q * mu_dot_r * vec[i] * vec[j] * inv_r5
                        - q * (dipole[i] * vec[j] + dipole[j] * vec[i]) * inv_r3);
            }
        }

        sigma
    }

    /// Stress from dipole-dipole interaction with damping
    fn sigma_dipole_dipole(
        dipole1: [f64; 3],
        dipole2: [f64; 3],
        vec: [f64; 3],
        r2: f64,
        damp: f64,
    ) -> [[f64; 3]; 3] {
        let r = r2.sqrt();
        let inv_r3 = 1.0 / (r2 * r);
        let inv_r5 = inv_r3 / r2;
        let inv_r7 = inv_r5 / r2;

        let mu1_dot_r = dipole1[0] * vec[0] + dipole1[1] * vec[1] + dipole1[2] * vec[2];
        let mu2_dot_r = dipole2[0] * vec[0] + dipole2[1] * vec[1] + dipole2[2] * vec[2];
        let mu1_dot_mu2 =
            dipole1[0] * dipole2[0] + dipole1[1] * dipole2[1] + dipole1[2] * dipole2[2];

        let mut sigma = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let term1 = 3.0 * mu1_dot_r * mu2_dot_r * vec[i] * vec[j] * inv_r7;
                let term2 = -mu1_dot_mu2 * vec[i] * vec[j] * inv_r5;
                let term3 = -3.0 * mu1_dot_r * dipole2[i] * vec[j] * inv_r5;
                let term4 = -3.0 * mu2_dot_r * dipole1[j] * vec[i] * inv_r5;
                let term5 = 3.0 * dipole1[i] * dipole2[j] * inv_r3;
                let term6 = 3.0
                    * (dipole1[i] * vec[j] * mu2_dot_r + dipole2[j] * vec[i] * mu1_dot_r)
                    * inv_r5;

                sigma[i][j] = damp * (term1 + term2 + term3 + term4 + term5 + term6);
            }
        }

        sigma
    }

    /// Stress from charge-quadrupole interaction with damping
    fn sigma_charge_quadrupole(
        q: f64,
        quad: [f64; 6], // xx, xy, xz, yy, yz, zz
        vec: [f64; 3],
        r2: f64,
        damp: f64,
    ) -> [[f64; 3]; 3] {
        let r = r2.sqrt();
        let inv_r3 = 1.0 / (r2 * r);
        let inv_r5 = inv_r3 / r2;
        let inv_r7 = inv_r5 / r2;

        let mut sigma = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let mut term = 0.0;

                // xx component
                term += quad[0]
                    * (15.0 * vec[0] * vec[0] * vec[i] * vec[j] * inv_r7
                        - 3.0
                            * (vec[i] * vec[j]
                                + vec[0] * vec[0] * (if i == j { 1.0 } else { 0.0 }))
                            * inv_r5);
                // xy component
                term += quad[1]
                    * (15.0 * vec[0] * vec[1] * vec[i] * vec[j] * inv_r7
                        - 3.0 * (vec[0] * vec[j] + vec[1] * vec[i]) * inv_r5);
                // xz component
                term += quad[2]
                    * (15.0 * vec[0] * vec[2] * vec[i] * vec[j] * inv_r7
                        - 3.0 * (vec[0] * vec[j] + vec[2] * vec[i]) * inv_r5);
                // yy component
                term += quad[3]
                    * (15.0 * vec[1] * vec[1] * vec[i] * vec[j] * inv_r7
                        - 3.0
                            * (vec[i] * vec[j]
                                + vec[1] * vec[1] * (if i == j { 1.0 } else { 0.0 }))
                            * inv_r5);
                // yz component
                term += quad[4]
                    * (15.0 * vec[1] * vec[2] * vec[i] * vec[j] * inv_r7
                        - 3.0 * (vec[1] * vec[j] + vec[2] * vec[i]) * inv_r5);
                // zz component
                term += quad[5]
                    * (15.0 * vec[2] * vec[2] * vec[i] * vec[j] * inv_r7
                        - 3.0
                            * (vec[i] * vec[j]
                                + vec[2] * vec[2] * (if i == j { 1.0 } else { 0.0 }))
                            * inv_r5);

                sigma[i][j] = q * damp * term;
            }
        }

        sigma
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Point3, Vector3};

    #[test]
    fn test_set_valence_cn() {
        let mut coulomb = MultipoleCoulomb::from_gfn2();
        coulomb.shift = 2.0;
        coulomb.kexp = 1.0;

        let cn = vec![0.0, 4.0, 9.0];
        coulomb.set_valence_cn(&cn);

        // rad(i) = 2.0 + 1.0 * sqrt(cn(i))
        assert!((coulomb.rad[0] - 2.0).abs() < 1e-12); // sqrt(0) = 0
        assert!((coulomb.rad[1] - 4.0).abs() < 1e-12); // sqrt(4) = 2
        assert!((coulomb.rad[2] - 5.0).abs() < 1e-12); // sqrt(9) = 3
    }

    #[test]
    fn test_damping_factors() {
        let mut coulomb = MultipoleCoulomb::from_gfn2();
        coulomb.kdmp3 = 4.0;
        coulomb.kdmp5 = 20.0;
        coulomb.set_valence_cn(&[1.0, 1.0]);

        let r_eff = coulomb.get_effective_radius(0, 1);
        assert!(r_eff > 0.0);

        let r = 2.0;
        let damp3 = coulomb.damping_3(r, r_eff);
        let damp5 = coulomb.damping_5(r, r_eff);

        // damp5 should be closer to 1 than damp3 for same r
        assert!(damp3 > 0.0 && damp3 <= 1.0);
        assert!(damp5 > 0.0 && damp5 <= 1.0);
    }

    #[test]
    fn test_sigma_charge_charge() {
        let q1 = 1.0;
        let q2 = -1.0;
        let vec = [-1.0, 0.0, 0.0];
        let r2 = 1.0;
        let damp = 1.0;

        let sigma = MultipoleCoulomb::sigma_charge_charge(q1, q2, vec, r2, damp);

        // Expected value for xx component: 1*-1*1*1/1 = -1
        assert!((sigma[0][0] - (-1.0)).abs() < 1e-12);
    }

    #[test]
    fn test_sigma_charge_dipole() {
        let q = 1.0;
        let dipole = [1.0, 0.0, 0.0];
        let vec = [-1.0, 0.0, 0.0];
        let r2 = 1.0;
        let damp = 1.0;

        let sigma = MultipoleCoulomb::sigma_charge_dipole(q, dipole, vec, r2, damp);

        assert!((sigma[0][0] - (-1.0)).abs() < 1e-12);
    }

    #[test]
    fn test_sigma_dipole_dipole() {
        let dipole1 = [1.0, 0.0, 0.0];
        let dipole2 = [1.0, 0.0, 0.0];
        let vec = [1.0, 0.0, 0.0];
        let r2 = 1.0;
        let damp = 1.0;

        let sigma = MultipoleCoulomb::sigma_dipole_dipole(dipole1, dipole2, vec, r2, damp);

        assert!(sigma[0][0].is_finite());
        assert!(sigma[0][1].abs() < 1e-12);
    }

    #[test]
    fn test_calculate_sigma() {
        let mut coulomb = MultipoleCoulomb::from_gfn2();
        coulomb.set_valence_cn(&[1.0, 1.0]);

        let charges = vec![1.0, -1.0];
        let dipoles = vec![Vector3::new(0.1, 0.0, 0.0), Vector3::new(-0.1, 0.0, 0.0)];
        let quadrupoles = vec![[0.0; 6], [0.0; 6]];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];

        let sigma = coulomb
            .calculate_sigma(&charges, &dipoles, &quadrupoles, &positions)
            .unwrap();

        for i in 0..3 {
            for j in 0..3 {
                assert!(sigma[(i, j)].is_finite());
            }
        }
    }

    #[test]
    fn test_sigma_charge_quadrupole() {
        let q = 1.0;
        let quad = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]; // xx component only
        let vec = [1.0, 0.0, 0.0];
        let r2 = 1.0;
        let damp = 1.0;

        let sigma = MultipoleCoulomb::sigma_charge_quadrupole(q, quad, vec, r2, damp);

        // The xx component should be significant
        assert!(sigma[0][0].abs() > 1e-8);
    }

    #[test]
    fn test_charge_dipole_energy_with_cn() {
        let mut coulomb = MultipoleCoulomb::from_gfn2();
        coulomb.set_valence_cn(&[1.0, 1.0]);

        let q1 = 1.0;
        let r1 = Point3::new(0.0, 0.0, 0.0);
        let dip2 = Vector3::new(1.0, 0.0, 0.0);
        let r2 = Point3::new(1.0, 0.0, 0.0);

        let energy = coulomb.charge_dipole_energy_with_cn(q1, &r1, &dip2, &r2, 0, 1);

        assert!(energy.abs() < 1.0); // Sanity check
    }

    #[test]
    fn test_dipole_dipole_energy_with_cn() {
        let mut coulomb = MultipoleCoulomb::from_gfn2();
        coulomb.set_valence_cn(&[1.0, 1.0]);

        let dip1 = Vector3::new(1.0, 0.0, 0.0);
        let r1 = Point3::new(0.0, 0.0, 0.0);
        let dip2 = Vector3::new(1.0, 0.0, 0.0);
        let r2 = Point3::new(1.0, 0.0, 0.0);

        let energy = coulomb.dipole_dipole_energy_with_cn(&dip1, &r1, &dip2, &r2, 0, 1);

        assert!(energy.is_finite());
    }

    #[test]
    fn test_on_site_dipole_xc() {
        let mut coulomb = MultipoleCoulomb::from_gfn2();
        coulomb.dkernel = Array1::from(vec![0.5, 0.3]);

        let dipole = Vector3::new(1.0, 0.0, 0.0);
        let xc_energy = coulomb.get_dipole_xc(0, &dipole);

        // Fortran kernel form: +kernel * |mu|^2
        assert!((xc_energy - 0.5).abs() < 1e-12);
    }

    #[test]
    fn test_total_multipole_energy_with_xc() {
        let mut coulomb = MultipoleCoulomb::from_gfn2();
        coulomb.set_valence_cn(&[1.0, 1.0]);
        coulomb.dkernel = Array1::from(vec![0.5, 0.5]);

        let charges = vec![0.0, 0.0]; // No charge-charge
        let dipoles = vec![Vector3::new(1.0, 0.0, 0.0), Vector3::new(1.0, 0.0, 0.0)];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(100.0, 0.0, 0.0)]; // Far apart

        let energy = coulomb.total_multipole_energy_with_cn(&charges, &dipoles, None, &positions);

        // Should be dominated by on-site XC: 0.5*1 + 0.5*1 = 1.0
        assert!((energy - 1.0).abs() < 1e-3);
    }

    #[test]
    fn test_accumulate_potential_with_cn() {
        let mut coulomb = MultipoleCoulomb::from_gfn2();
        coulomb.set_valence_cn(&[1.0, 1.0]);
        coulomb.dkernel = Array1::from(vec![0.5, 0.5]);

        let charges = vec![1.0, -1.0];
        let dipoles = vec![Vector3::new(0.0, 0.0, 0.0), Vector3::new(0.2, 0.0, 0.0)];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)];

        let mut vat = vec![0.0; 2];
        let mut vdp = vec![[0.0; 3]; 2];
        let mut vqp = vec![[0.0; 6]; 2];
        coulomb.accumulate_potential(
            &charges,
            &dipoles,
            None,
            &positions,
            &mut vat,
            Some(&mut vdp),
            Some(&mut vqp),
        );

        // Just verify that everything is finite and the method completes
        assert!(vat[0].is_finite());
        assert!(vat[1].is_finite());
        assert!(vdp[0][0].is_finite());
        assert!(vdp[1][0].is_finite());
        assert!(vqp[0][0].is_finite());
        assert!(vqp[1][0].is_finite());
    }

    #[test]
    fn test_multipole_at_large_distance_with_cn() {
        let mut coulomb = MultipoleCoulomb::from_gfn2();
        coulomb.set_valence_cn(&[1.0, 1.0]);

        let charges = vec![1.0, -1.0];
        let dipoles = vec![Vector3::new(0.1, 0.0, 0.0), Vector3::new(-0.1, 0.0, 0.0)];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(10.0, 0.0, 0.0), // Large distance
        ];

        let total_energy =
            coulomb.total_multipole_energy_with_cn(&charges, &dipoles, None, &positions);

        // At large distances, damping factors ~ 1
        let r_eff = coulomb.get_effective_radius(0, 1);
        let damp = libm::erf(coulomb.kdmp3 * 10.0 / r_eff);
        let charge_charge_energy = charges[0] * charges[1] * damp / 10.0;

        assert!((total_energy - charge_charge_energy).abs() < 1e-2);
    }
}
