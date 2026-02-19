use ndarray::Array1;
use ndarray::Array2;

use crate::context::Context;
use crate::disp::r#type::DispersionType;
use crate::results::Results;
use crate::structure::Structure;
use crate::wavefunction::Wavefunction;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NoDispersion;

impl NoDispersion {
    pub fn new() -> Self {
        Self
    }
}

impl Default for NoDispersion {
    fn default() -> Self {
        Self::new()
    }
}

impl DispersionType for NoDispersion {
    fn get_energy(
        &self,
        _ctx: &Context,
        _structure: &Structure,
        _wavefunction: &Wavefunction,
    ) -> Result<f64, crate::error::Error> {
        Ok(0.0)
    }

    fn get_gradient(
        &self,
        _ctx: &Context,
        structure: &Structure,
        _wavefunction: &Wavefunction,
    ) -> Result<Array2<f64>, crate::error::Error> {
        let nat = structure.nat();
        Ok(Array2::zeros((nat, 3)))
    }

    fn get_potential(
        &self,
        _ctx: &Context,
        structure: &Structure,
        _wavefunction: &Wavefunction,
    ) -> Result<Array1<f64>, crate::error::Error> {
        let nat = structure.nat();
        Ok(Array1::zeros(nat))
    }
}
