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
        let energy = 0.0; // TODO: Implement D3 energy calculation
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
