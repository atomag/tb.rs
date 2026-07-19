use ndarray::Array1;
use ndarray::Array2;

use crate::container::ContainerCache;
use crate::context::Context;
use crate::disp::r#type::DispersionType;
use crate::wavefunction::Wavefunction;
use mctc::io::Structure;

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
    fn rebuilt_for_geometry(
        &self,
        _structure: &Structure,
    ) -> Result<Box<dyn DispersionType>, crate::error::Error> {
        Ok(Box::new(Self::new()))
    }

    fn get_energy(
        &self,
        _ctx: &Context,
        _structure: &Structure,
        _cache: &mut ContainerCache,
        _wavefunction: &Wavefunction,
    ) -> Result<f64, crate::error::Error> {
        Ok(0.0)
    }

    fn get_gradient(
        &self,
        _ctx: &Context,
        structure: &Structure,
        _cache: &mut ContainerCache,
        _wavefunction: &Wavefunction,
    ) -> Result<Array2<f64>, crate::error::Error> {
        let nat = structure.natoms;
        Ok(Array2::zeros((nat, 3)))
    }

    fn get_potential(
        &self,
        _ctx: &Context,
        structure: &Structure,
        _cache: &mut ContainerCache,
        _wavefunction: &Wavefunction,
    ) -> Result<Array1<f64>, crate::error::Error> {
        let nat = structure.natoms;
        Ok(Array1::zeros(nat))
    }
}
