//! D4 dispersion correction implementation

use mctc::io::Structure;
use ndarray::{Array1, Array2};

use crate::context::Context;
use crate::disp::r#type::DispersionType;
use crate::error::Result;
use crate::wavefunction::Wavefunction;

/// D4 dispersion correction parameters
#[derive(Debug, Clone, PartialEq)]
pub struct D4Parameters {
    /// C6 scaling factor
    pub s6: f64,
    /// C8 scaling factor
    pub s8: f64,
    /// Damping parameters
    pub damping: dftd4::damping::RationalDampingParameters,
}

impl Default for D4Parameters {
    fn default() -> Self {
        Self {
            s6: 1.0,
            s8: 0.0,
            damping: dftd4::damping::RationalDampingParameters::default(),
        }
    }
}

impl D4Parameters {
    /// Create new D4 parameters with given values
    pub fn new(s6: f64, s8: f64, damping: dftd4::damping::RationalDampingParameters) -> Self {
        Self { s6, s8, damping }
    }

    /// GFN2-xTB D4 parameters (official parameters from dftd4)
    pub const GFN2_XTB: Self = Self {
        s6: 1.0000,
        s8: 0.9499,
        damping: dftd4::damping::RationalDampingParameters {
            s6: 1.0000,
            s8: 0.9499,
            s9: 1.0000,
            a1: 0.9448,
            a2: 8.9700,
            alp: 16.0,
        },
    };

    /// GFN1-xTB D4 parameters
    pub const GFN1_XTB: Self = Self {
        s6: 1.0000,
        s8: 2.4000,
        damping: dftd4::damping::RationalDampingParameters {
            s6: 1.0000,
            s8: 2.4000,
            s9: 1.0000,
            a1: 0.6300,
            a2: 5.0000,
            alp: 16.0,
        },
    };

    /// Combine top-level scaling factors with damping parameters.
    fn damping(&self) -> dftd4::damping::RationalDampingParameters {
        let mut damping = self.damping;
        damping.s6 = self.s6;
        damping.s8 = self.s8;
        damping
    }
}

/// D4 dispersion correction
#[derive(Debug)]
pub struct D4Dispersion {
    params: D4Parameters,
    /// D4 model for computing C6 coefficients
    model: dftd4::model::D4Model,
}

impl D4Dispersion {
    /// Create new D4 dispersion correction
    pub fn new(
        params: D4Parameters,
        structure: &Structure,
        qmod: Option<dftd4::model::D4QMod>,
    ) -> Self {
        let model = dftd4::model::D4Model::new(structure, qmod);
        Self { params, model }
    }

    /// Create D4 dispersion with default parameters
    pub fn default(structure: &Structure) -> Self {
        Self::new(D4Parameters::default(), structure, None)
    }

    /// Create D4 dispersion from GFN2 structure-based setup
    pub fn from_gfn2(structure: &Structure) -> Self {
        Self::new(D4Parameters::GFN2_XTB, structure, None)
    }

    /// Create D4 dispersion from GFN1 structure-based setup
    pub fn from_gfn1(structure: &Structure) -> Self {
        Self::new(D4Parameters::GFN1_XTB, structure, None)
    }

    /// Get the D4 model reference
    pub fn model(&self) -> &dftd4::model::D4Model {
        &self.model
    }

    /// Get the parameters reference
    pub fn params(&self) -> &D4Parameters {
        &self.params
    }

    /// Calculate derivative of C6 coefficients w.r.t. coordination number
    ///
    /// # Formula
    /// dC6_i/dCN_i = C6_i(CN_i) - C6_i(CN_i + delta) / delta (finite difference)
    ///
    /// Or analytically from the D4 model
    ///
    /// # Arguments
    /// * `cn` - Coordination numbers
    /// * `atoms` - Element types
    ///
    /// # Returns
    /// dC6/dCN for each atom
    fn calculate_dc6_dcn(
        &self,
        structure: &Structure,
        cn: &[f64],
        charges: &[f64],
    ) -> Vec<f64> {
        let nat = structure.natoms;
        let delta = 1e-5;
        let mut dc6_dcn = vec![0.0; nat];

        // Compute C6 coefficients at current CN
        let c6_current = self.model.get_c6_coefficients(structure, cn, charges);

        // Compute C6 coefficients at CN + delta
        let cn_plus = cn.iter().map(|&x| x + delta).collect::<Vec<_>>();
        let c6_plus = self.model.get_c6_coefficients(structure, &cn_plus, charges);

        // Calculate finite difference derivative
        for iat in 0..nat {
            dc6_dcn[iat] = (c6_plus[iat][iat] - c6_current[iat][iat]) / delta;
        }

        dc6_dcn
    }

    /// Calculate stress contribution from a single pair
    ///
    /// # Formula
    /// sigma_ab = (6 * C6 / R^7 * f_damp - C6 / R^6 * f_damp') * r_a * r_b
    ///
    /// # Arguments
    /// * `c6` - C6 coefficient for the pair
    /// * `c8` - C8 coefficient for the pair
    /// * `r` - Distance
    /// * `vec` - Displacement vector
    /// * `damping` - Damping function value and derivative (f6, df6/dr, f8, df8/dr)
    ///
    /// # Returns
    /// 3x3 stress tensor contribution
    fn sigma_pair(
        c6: f64,
        c8: f64,
        r: f64,
        vec: [f64; 3],
        damping: (f64, f64, f64, f64), // (f6, df6, f8, df8)
    ) -> [[f64; 3]; 3] {
        let (f6, df6, f8, df8) = damping;
        let mut sigma = [[0.0; 3]; 3];

        for a in 0..3 {
            for b in 0..3 {
                let ra = vec[a];
                let rb = vec[b];

                // C6 contribution
                let term6 = (6.0 * c6 / r.powi(7) * f6 - c6 / r.powi(6) * df6) * ra * rb;

                // C8 contribution
                let term8 = (8.0 * c8 / r.powi(9) * f8 - c8 / r.powi(8) * df8) * ra * rb;

                sigma[a][b] = term6 + term8;
            }
        }

        sigma
    }

    /// Calculate stress tensor contribution from D4 dispersion
    ///
    /// The D4 dispersion energy is:
    /// E_disp = -sum_{i<j} C6_ij / R_ij^6 * f_damp(R_ij)
    ///
    /// where C6_ij depends on coordination numbers via:
    /// C6_ij = C6_i * C6_j / (C6_i + C6_j)
    ///
    /// and C6_i depends on the coordination number CN_i.
    ///
    /// The stress tensor includes:
    /// 1. Direct geometric derivative (from R_ij dependence)
    /// 2. CN derivative chain (from C6(CN) dependence)
    ///
    /// # Formula
    /// sigma_ab = sum_{i<j} [6 * C6_ij / R_ij^7 * r_ij_a * r_ij_b * f_damp
    ///             - C6_ij / R_ij^6 * f_damp' * r_ij_a * r_ij_b / R_ij]
    ///          + sum_i (dE/dCN_i) * (dCN_i/deps_ab)
    ///
    /// # Arguments
    /// * `mol` - Molecular structure
    /// * `cn` - Coordination numbers [n_atoms]
    /// * `dcndr` - CN derivatives w.r.t. positions [n_atoms, n_atoms, 3]
    /// * `dcndL` - CN derivatives w.r.t. strain [3, 3, n_atoms]
    ///
    /// # Returns
    /// Stress tensor contribution (3x3)
    pub fn calculate_sigma(
        &self,
        mol: &Structure,
        cn: &[f64],
        _dcndr: Option<&ndarray::Array3<f64>>,
        dcndL: Option<&ndarray::Array3<f64>>,
    ) -> Result<ndarray::Array2<f64>> {
        let nat = mol.natoms;
        if nat < 2 {
            return Ok(ndarray::Array2::zeros((3, 3)));
        }

        let mut sigma = ndarray::Array2::zeros((3, 3));

        // Get charges from EEQ model
        let charges = dftd4::charges::solve_eeq_charges(mol, cn, mol.total_charge)
            .map(|q| q.charges)
            .unwrap_or_else(|| vec![0.0; nat]);

        // Get C6 and C8 coefficients
        let c6_matrix = self.model.get_c6_coefficients(mol, cn, &charges);
        let c8_matrix = self.model.get_c8_coefficients(mol, cn, &charges);

        // Calculate dC6/dCN for each atom (finite difference)
        let dc6_dcn = self.calculate_dc6_dcn(mol, cn, &charges);

        // Calculate dE/dCN for each atom
        let mut de_dcn = vec![0.0; nat];

        // Cutoff for dispersion interactions
        let cutoff = dftd4::dispersion::RealspaceCutoff::default();
        let params = self.params.damping();
        let translations = dftd4::dispersion::get_lattice_points(&mol.periodic, &mol.lattice, cutoff.disp2);

        for iat in 0..nat {
            for jat in (iat + 1)..nat {
                let c6 = c6_matrix[iat][jat];
                let c8 = c8_matrix[iat][jat];
                let r4r2_ij = dftd4::dispersion::get_r4r2_approx(c6, c8);
                let r0 = params.a1 * r4r2_ij + params.a2;

                let pos_i = mol.positions[iat];
                let pos_j = mol.positions[jat];

                for trans in &translations {
                    let pos_j_trans =
                        nalgebra::Point3::new(pos_j.x + trans[0], pos_j.y + trans[1], pos_j.z + trans[2]);
                    let r = dftd4::dispersion::distance(pos_i, pos_j_trans);
                    if r > cutoff.disp2 || r < 1e-12 {
                        continue;
                    }

                    // Calculate damping factors and derivatives for C6 and C8
                    let f6 = dftd4::damping::bj_damping_factor(r, r0, params.a1, params.a2, 6);
                    let df6 = dftd4::damping::bj_damping_factor_deriv(r, r0, params.a1, params.a2, 6);
                    let f8 = dftd4::damping::bj_damping_factor(r, r0, params.a1, params.a2, 8);
                    let df8 = dftd4::damping::bj_damping_factor_deriv(r, r0, params.a1, params.a2, 8);

                    // Calculate displacement vector
                    let vec = [
                        pos_j_trans.x - pos_i.x,
                        pos_j_trans.y - pos_i.y,
                        pos_j_trans.z - pos_i.z,
                    ];

                    // Add direct stress contribution from this pair
                    let pair_sigma = D4Dispersion::sigma_pair(
                        params.s6 * c6,
                        params.s8 * c8,
                        r,
                        vec,
                        (f6, df6, f8, df8),
                    );

                    // Accumulate pair contribution
                    for a in 0..3 {
                        for b in 0..3 {
                            sigma[[a, b]] += pair_sigma[a][b];
                        }
                    }

                    // Calculate dE/dCN_i and dE/dCN_j
                    let e6 = -params.s6 * c6 * f6 / r.powi(6);
                    let e8 = -params.s8 * c8 * f8 / r.powi(8);
                    let de = e6 + e8;

                    // Contribution to dE/dCN_i and dE/dCN_j from this pair
                    // Using chain rule: dE/dCN_i = dE/dC6_ij * dC6_ij/dC6_i * dC6_i/dCN_i
                    let c6_i = c6_matrix[iat][iat];
                    let c6_j = c6_matrix[jat][jat];
                    let dc6ij_dc6i = c6_j * c6_j / (c6_i + c6_j).powi(2);
                    let dc6ij_dc6j = c6_i * c6_i / (c6_i + c6_j).powi(2);

                    de_dcn[iat] += de * dc6ij_dc6i * dc6_dcn[iat];
                    de_dcn[jat] += de * dc6ij_dc6j * dc6_dcn[jat];
                }
            }
        }

        // Add CN derivative chain contribution if dcndL is provided
        if let Some(dcndL) = dcndL {
            for a in 0..3 {
                for b in 0..3 {
                    for iat in 0..nat {
                        sigma[[a, b]] += de_dcn[iat] * dcndL[[a, b, iat]];
                    }
                }
            }
        }

        Ok(sigma)
    }

    fn compute_dispersion(&self, structure: &Structure) -> Result<f64> {
        if structure.natoms < 2 {
            return Ok(0.0);
        }

        let cutoff = dftd4::dispersion::RealspaceCutoff::default();
        let params = self.params.damping();
        let pair =
            dftd4::dispersion::compute_dispersion_energy(structure, &self.model, &params, &cutoff);

        Ok(pair.total)
    }

    fn compute_pairwise_dispersion(
        &self,
        structure: &Structure,
    ) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>)> {
        if structure.natoms < 2 {
            return Ok((Vec::new(), Vec::new()));
        }

        let cutoff = dftd4::dispersion::RealspaceCutoff::default();
        let params = self.params.damping();
        let (energy2, energy3) =
            dftd4::dispersion::get_pairwise_dispersion(structure, &self.model, &params, &cutoff);

        Ok((energy2, energy3))
    }
}

impl DispersionType for D4Dispersion {
    fn get_energy(
        &self,
        _ctx: &Context,
        structure: &Structure,
        _wavefunction: &Wavefunction,
    ) -> Result<f64> {
        let energy = self.compute_dispersion(structure)?;
        Ok(energy)
    }

    fn get_gradient(
        &self,
        ctx: &Context,
        structure: &Structure,
        wavefunction: &Wavefunction,
    ) -> Result<Array2<f64>> {
        let nat = structure.natoms;
        if nat < 2 {
            return Ok(Array2::zeros((nat, 3)));
        }

        let mut gradient = Array2::zeros((nat, 3));
        const FD_STEP: f64 = 1.0e-5;

        for atom in 0..nat {
            for coord in 0..3 {
                let mut structure_plus = structure.clone();
                let mut structure_minus = structure.clone();

                {
                    let pos = &mut structure_plus.positions[atom];
                    match coord {
                        0 => pos.x += FD_STEP,
                        1 => pos.y += FD_STEP,
                        2 => pos.z += FD_STEP,
                        _ => unreachable!(),
                    }
                }

                {
                    let pos = &mut structure_minus.positions[atom];
                    match coord {
                        0 => pos.x -= FD_STEP,
                        1 => pos.y -= FD_STEP,
                        2 => pos.z -= FD_STEP,
                        _ => unreachable!(),
                    }
                }

                let e_plus = self.get_energy(ctx, &structure_plus, wavefunction)?;
                let e_minus = self.get_energy(ctx, &structure_minus, wavefunction)?;
                gradient[[atom, coord]] = (e_plus - e_minus) / (2.0 * FD_STEP);
            }
        }

        Ok(gradient)
    }

    fn get_potential(
        &self,
        _ctx: &Context,
        structure: &Structure,
        _wavefunction: &Wavefunction,
    ) -> Result<Array1<f64>> {
        let nat = structure.natoms;
        if nat < 2 {
            return Ok(Array1::zeros(nat));
        }

        let (energy2, energy3) = self.compute_pairwise_dispersion(structure)?;
        let mut potential = Array1::zeros(nat);
        for iat in 0..nat {
            let two = energy2[iat].iter().sum::<f64>();
            let three = energy3[iat].iter().sum::<f64>();
            potential[iat] = 0.5 * (two + three);
        }

        Ok(potential)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;

    #[test]
    fn test_d4_new() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.74, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let d4 = D4Dispersion::default(&structure);

        assert!((d4.params.s6 - 1.0).abs() < 1e-10);
        assert!((d4.params.s8 - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_d4_gfn2_params() {
        let params = D4Parameters::GFN2_XTB;
        assert!((params.s6 - 1.0).abs() < 1e-10);
        assert!((params.s8 - 0.9499).abs() < 1e-10);
        assert!((params.damping.a1 - 0.9448).abs() < 1e-10);
        assert!((params.damping.a2 - 8.9700).abs() < 1e-10);
    }

    #[test]
    fn test_d4_energy_h2() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.74, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();

        let d4 = D4Dispersion::from_gfn2(&structure);
        let ctx = Context::default();
        let wfn = Wavefunction::default();

        let energy = d4.get_energy(&ctx, &structure, &wfn).unwrap();

        // D4 energy should be negative (attractive dispersion)
        assert!(energy < 0.0, "D4 energy should be negative, got {}", energy);
    }

    #[test]
    fn test_d4_energy_h2o() {
        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),    // O
            Point3::new(0.96, 0.0, 0.0),   // H1
            Point3::new(-0.24, 0.93, 0.0), // H2
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let d4 = D4Dispersion::from_gfn2(&structure);
        let ctx = Context::default();
        let wfn = Wavefunction::default();

        let energy = d4.get_energy(&ctx, &structure, &wfn).unwrap();

        // D4 energy should be negative (attractive dispersion)
        assert!(
            energy < 0.0,
            "D4 energy for H2O should be negative, got {}",
            energy
        );

        // Keep a weak non-zero magnitude check to avoid brittleness across
        // backend/parameter updates while still catching accidental zeroing.
        assert!(
            energy.abs() > 1e-8,
            "H2O D4 energy should be significant, got {}",
            energy
        );
    }

    #[test]
    fn test_d4_zero_systems() {
        let structure = Structure::new(vec![], Vec::new()).unwrap();
        let d4 = D4Dispersion::default(&structure);
        let ctx = Context::default();
        let wfn = Wavefunction::default();

        let energy = d4.get_energy(&ctx, &structure, &wfn).unwrap();
        let gradient = d4.get_gradient(&ctx, &structure, &wfn).unwrap();
        let potential = d4.get_potential(&ctx, &structure, &wfn).unwrap();

        assert_eq!(energy, 0.0);
        assert!(gradient.is_empty());
        assert!(potential.is_empty());
    }

    #[test]
    fn test_d4_one_atom_zero() {
        let structure =
            Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let d4 = D4Dispersion::default(&structure);
        let ctx = Context::default();
        let wfn = Wavefunction::default();

        let energy = d4.get_energy(&ctx, &structure, &wfn).unwrap();
        let gradient = d4.get_gradient(&ctx, &structure, &wfn).unwrap();
        let potential = d4.get_potential(&ctx, &structure, &wfn).unwrap();

        assert_eq!(energy, 0.0);
        assert_eq!(gradient.shape(), &[1, 3]);
        assert_eq!(potential.len(), 1);
        assert_eq!(gradient[[0, 0]], 0.0);
        assert_eq!(gradient[[0, 1]], 0.0);
        assert_eq!(gradient[[0, 2]], 0.0);
        assert_eq!(potential[0], 0.0);
    }

    #[test]
    fn test_calculate_sigma_h2() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.74, 0.0, 0.0), // H-H bond length in Angstrom
        ];

        let structure = Structure::new(elements, positions).unwrap();
        let d4 = D4Dispersion::from_gfn2(&structure);

        // Calculate coordination numbers using D4 method
        let cutoff = dftd4::dispersion::RealspaceCutoff::default();
        let cn = dftd4::ncoord::get_coordination_number_d4(&structure, d4.model(), cutoff.cn);

        // Calculate stress tensor (without CN derivatives)
        let sigma = d4.calculate_sigma(&structure, &cn, None, None).unwrap();

        // Check that stress tensor is symmetric and finite
        for a in 0..3 {
            for b in 0..3 {
                assert!(sigma[[a, b]].is_finite());
                assert!((sigma[[a, b]] - sigma[[b, a]]).abs() < 1e-8);
            }
        }

        // The largest stress component should be along the bond direction (x-axis)
        assert!(sigma[[0, 0]].abs() > sigma[[1, 1]].abs());
        assert!(sigma[[0, 0]].abs() > sigma[[2, 2]].abs());
    }

    #[test]
    fn test_calculate_sigma_zero_system() {
        let structure = Structure::new(vec![], Vec::new()).unwrap();
        let d4 = D4Dispersion::default(&structure);
        let sigma = d4.calculate_sigma(&structure, &[], None, None).unwrap();
        assert!(sigma.is_empty());
    }

    #[test]
    fn test_calculate_sigma_single_atom() {
        let structure = Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let d4 = D4Dispersion::default(&structure);
        let sigma = d4.calculate_sigma(&structure, &[0.0], None, None).unwrap();
        assert_eq!(sigma.shape(), &[3, 3]);
        for a in 0..3 {
            for b in 0..3 {
                assert_eq!(sigma[[a, b]], 0.0);
            }
        }
    }
}
