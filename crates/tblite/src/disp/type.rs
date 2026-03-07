use ndarray::Array1;
use ndarray::Array2;

use mctc::env::Real;
use mctc::io::Structure;

use crate::container::ContainerCache;
use crate::context::Context;
use crate::results::Results;
use crate::wavefunction::Wavefunction;

pub trait DispersionType {
    fn update(
        &self,
        _structure: &Structure,
        _cache: &mut ContainerCache,
    ) -> Result<(), crate::error::Error> {
        Ok(())
    }

    fn get_engrad_nonsc(
        &self,
        _ctx: &Context,
        _structure: &Structure,
        _cache: &mut ContainerCache,
    ) -> Result<Real, crate::error::Error> {
        Ok(0.0)
    }

    fn get_energy(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
    ) -> Result<Real, crate::error::Error>;

    fn get_gradient(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
    ) -> Result<Array2<Real>, crate::error::Error>;

    fn get_potential(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
    ) -> Result<Array1<Real>, crate::error::Error>;

    fn get_results(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
    ) -> Result<Results, crate::error::Error> {
        let energy = self.get_energy(ctx, structure, cache, wavefunction)?;
        let gradient = self.get_gradient(ctx, structure, cache, wavefunction)?;
        let potential = self.get_potential(ctx, structure, cache, wavefunction)?;

        Ok(Results {
            energy,
            gradient: Some(gradient),
            potential: Some(potential.to_vec()),
            ..Results::default()
        })
    }
}
