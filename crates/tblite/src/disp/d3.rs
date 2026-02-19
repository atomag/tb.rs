use ndarray::Array1;
use ndarray::Array2;
use mctc::io::Structure;

use crate::context::Context;
use crate::disp::r#type::DispersionType;
use crate::wavefunction::Wavefunction;

/// D3 dispersion correction parameters
#[derive(Debug, Clone, PartialEq)]
pub struct D3Parameters {
    /// C6 scaling factor
    pub s6: f64,
    /// C8 scaling factor
    pub s8: f64,
    /// Damping parameters
    pub damping: dftd4::damping::RationalDampingParameters,
}

impl Default for D3Parameters {
    fn default() -> Self {
        Self {
            s6: 1.0,
            s8: 0.0,
            damping: dftd4::damping::RationalDampingParameters::default(),
        }
    }
}

impl D3Parameters {
    /// Create new D3 parameters with given scaling factors and damping parameters
    pub fn new(s6: f64, s8: f64, damping: dftd4::damping::RationalDampingParameters) -> Self {
        Self { s6, s8, damping }
    }
}

/// D3 dispersion correction
#[derive(Debug)]
pub struct D3Dispersion {
    params: D3Parameters,
}

impl D3Dispersion {
    /// Create new D3 dispersion correction
    pub fn new(params: D3Parameters) -> Self {
        Self { params }
    }

    /// Create D3 dispersion with default parameters
    pub fn default() -> Self {
        Self::new(D3Parameters::default())
    }
}

impl DispersionType for D3Dispersion {
    fn get_energy(
        &self,
        _ctx: &Context,
        structure: &Structure,
        _wavefunction: &Wavefunction,
    ) -> Result<f64, crate::error::Error> {
        // Calculate distance matrix
        let nat = structure.natoms;
        let mut distances = Array2::zeros((nat, nat));
        for i in 0..nat {
            for j in 0..nat {
                if i != j {
                    let dx = structure.atoms[i].position[0] - structure.atoms[j].position[0];
                    let dy = structure.atoms[i].position[1] - structure.atoms[j].position[1];
                    let dz = structure.atoms[i].position[2] - structure.atoms[j].position[2];
                    distances[[i, j]] = (dx.powi(2) + dy.powi(2) + dz.powi(2)).sqrt();
                }
            }
        }

        // Get covalent radii for each atom (from mctc data?)
        let mut rcov = vec![0.0; nat];
        for i in 0..nat {
            let atomic_number = structure.atoms[i].element.atomic_number() as usize;
            // TODO: Get covalent radius for atomic number (from mctc::data::covrad?)
            rcov[i] = 1.0; // Temporary placeholder
        }

        // Calculate coordination numbers
        let cn = mctc::ncoord::calculate_cn_matrix(&distances, &rcov, mctc::ncoord::exp::cn_exp);

        // TODO: Get reference C6 coefficients (from s-dftd3 reference data)
        let mut c6 = Array2::zeros((nat, nat));
        for i in 0..nat {
            for j in 0..nat {
                c6[[i, j]] = 100.0; // Temporary placeholder
            }
        }

        // Calculate dispersion energy
        let mut energy = 0.0;
        for i in 0..nat {
            for j in i+1..nat {
                let r = distances[[i, j]];
                let r0 = 1.0; // Temporary placeholder for vdW radius
                let e = dftd4::damping::compute_damped_c6(self.params.damping, r, r0, c6[[i, j]]);
                energy += e;
            }
        }

        Ok(energy)
    }

    fn get_gradient(
        &self,
        _ctx: &Context,
        structure: &Structure,
        _wavefunction: &Wavefunction,
    ) -> Result<Array2<f64>, crate::error::Error> {
        let nat = structure.natoms;
        Ok(Array2::zeros((nat, 3)))
    }

    fn get_potential(
        &self,
        _ctx: &Context,
        structure: &Structure,
        _wavefunction: &Wavefunction,
    ) -> Result<Array1<f64>, crate::error::Error> {
        let nat = structure.natoms;
        Ok(Array1::zeros(nat))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;

    #[test]
    fn test_d3_new() {
        let d3 = D3Dispersion::default();
        assert!((d3.params.s6 - 1.0).abs() < 1e-10);
        assert!((d3.params.s8 - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_d3_energy() {
        let d3 = D3Dispersion::default();
        let ctx = Context::default();
        let elements = vec![mctc::io::Element::Hydrogen, mctc::io::Element::Hydrogen];
        let positions = vec![
            nalgebra::Point3::new(0.0, 0.0, 0.0),
            nalgebra::Point3::new(0.74, 0.0, 0.0),
        ];
        let structure = mctc::io::Structure::new(elements, positions).unwrap();
        let wfn = Wavefunction::default();

        let energy = d3.get_energy(&ctx, &structure, &wfn).unwrap();
        assert!((energy - 0.0).abs() < 1e-10);
    }
}
