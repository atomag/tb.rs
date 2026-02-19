use ndarray::Array1;
use ndarray::Array2;

use mctc::env::Real;
use mctc::io::Structure;

use crate::context::Context;
use crate::results::Results;
use crate::wavefunction::Wavefunction;

pub trait DispersionType {
    fn get_energy(
        &self,
        ctx: &Context,
        structure: &Structure,
        wavefunction: &Wavefunction,
    ) -> Result<Real, crate::error::Error>;

    fn get_gradient(
        &self,
        ctx: &Context,
        structure: &Structure,
        wavefunction: &Wavefunction,
    ) -> Result<Array2<Real>, crate::error::Error>;

    fn get_potential(
        &self,
        ctx: &Context,
        structure: &Structure,
        wavefunction: &Wavefunction,
    ) -> Result<Array1<Real>, crate::error::Error>;

    fn get_results(
        &self,
        ctx: &Context,
        structure: &Structure,
        wavefunction: &Wavefunction,
    ) -> Result<Results, crate::error::Error> {
        let energy = self.get_energy(ctx, structure, wavefunction)?;
        let gradient = self.get_gradient(ctx, structure, wavefunction)?;
        let potential = self.get_potential(ctx, structure, wavefunction)?;

        Ok(Results {
            energy,
            gradient: Some(gradient),
            potential: Some(potential.into_raw_vec()),
            ..Results::default()
        })
    }
}
