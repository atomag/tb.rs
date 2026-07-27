use ndarray::Array1;
use ndarray::Array2;

use mctc::env::Real;
use mctc::io::Structure;

use crate::container::ContainerCache;
use crate::context::Context;
use crate::error::Error;
use crate::results::Results;
use crate::scf::info::PotentialInfo;
use crate::wavefunction::Wavefunction;

pub trait DispersionType {
    fn rebuilt_for_geometry(
        &self,
        _structure: &Structure,
    ) -> Result<Box<dyn DispersionType>, crate::error::Error> {
        Err(Error::InvalidInput(format!(
            "{} cannot be rebuilt for a geometry-dependent basis",
            std::any::type_name::<Self>()
        )))
    }

    fn variable_info(&self) -> PotentialInfo {
        PotentialInfo::default()
    }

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

    fn get_engrad_nonsc_energies(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<Array1<Real>, crate::error::Error> {
        let energy = self.get_engrad_nonsc(ctx, structure, cache)?;
        if energy.abs() <= Real::EPSILON {
            Ok(Array1::zeros(structure.natoms))
        } else {
            Err(Error::InvalidInput(format!(
                "{} has no atom-resolved non-SCF dispersion energy implementation",
                std::any::type_name::<Self>()
            )))
        }
    }

    /// Evaluate scalar and atom-resolved non-SCF energies in one call.
    ///
    /// Implementations may override this compatibility default when their
    /// scalar is the sum of the atomwise ledger.
    fn get_engrad_nonsc_atomwise(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<(Real, Array1<Real>), crate::error::Error> {
        let energy = self.get_engrad_nonsc(ctx, structure, cache)?;
        let energies = self.get_engrad_nonsc_energies(ctx, structure, cache)?;
        Ok((energy, energies))
    }

    fn get_engrad_nonsc_sigma(
        &self,
        _ctx: &Context,
        structure: &Structure,
        _cache: &mut ContainerCache,
    ) -> Result<(Array2<Real>, Array2<Real>), crate::error::Error> {
        Ok((Array2::zeros((structure.natoms, 3)), Array2::zeros((3, 3))))
    }

    fn get_engrad_nonsc_full(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<(Real, Array2<Real>, Array2<Real>), crate::error::Error> {
        let energy = self.get_engrad_nonsc(ctx, structure, cache)?;
        let (gradient, sigma) = self.get_engrad_nonsc_sigma(ctx, structure, cache)?;
        Ok((energy, gradient, sigma))
    }

    fn get_engrad_nonsc_full_atomwise(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
    ) -> Result<(Real, Array1<Real>, Array2<Real>, Array2<Real>), crate::error::Error> {
        let (energy, gradient, sigma) = self.get_engrad_nonsc_full(ctx, structure, cache)?;
        let energies = self.get_engrad_nonsc_energies(ctx, structure, cache)?;
        Ok((energy, energies, gradient, sigma))
    }

    fn get_energy(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
    ) -> Result<Real, crate::error::Error>;

    fn get_energy_into(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
        energy: &mut Real,
    ) -> Result<(), crate::error::Error> {
        *energy += self.get_energy(ctx, structure, cache, wavefunction)?;
        Ok(())
    }

    fn get_energy_energies(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
    ) -> Result<Array1<Real>, crate::error::Error> {
        let energy = self.get_energy(ctx, structure, cache, wavefunction)?;
        if energy.abs() <= Real::EPSILON {
            Ok(Array1::zeros(structure.natoms))
        } else {
            Err(Error::InvalidInput(format!(
                "{} has no atom-resolved SCF dispersion energy implementation",
                std::any::type_name::<Self>()
            )))
        }
    }

    fn get_gradient(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
    ) -> Result<Array2<Real>, crate::error::Error>;

    fn get_gradient_sigma_into(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
        gradient: &mut Array2<Real>,
        sigma: &mut Array2<Real>,
    ) -> Result<(), crate::error::Error> {
        let (stage_gradient, stage_sigma) =
            self.get_gradient_sigma(ctx, structure, cache, wavefunction)?;
        *gradient += &stage_gradient;
        *sigma += &stage_sigma;
        Ok(())
    }

    fn get_gradient_sigma(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
    ) -> Result<(Array2<Real>, Array2<Real>), crate::error::Error> {
        let gradient = self.get_gradient(ctx, structure, cache, wavefunction)?;
        Ok((gradient, Array2::zeros((3, 3))))
    }

    fn get_potential(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
    ) -> Result<Array1<Real>, crate::error::Error>;

    fn get_potential_into(
        &self,
        ctx: &Context,
        structure: &Structure,
        cache: &mut ContainerCache,
        wavefunction: &Wavefunction,
        potential: &mut Array1<Real>,
    ) -> Result<(), crate::error::Error> {
        let stage = self.get_potential(ctx, structure, cache, wavefunction)?;
        let n = potential.len().min(stage.len());
        for i in 0..n {
            potential[i] += stage[i];
        }
        Ok(())
    }

    fn get_potential_response_into(
        &self,
        _ctx: &Context,
        _structure: &Structure,
        _cache: &mut ContainerCache,
        _base_wavefunction: &Wavefunction,
        _response_wavefunction: &Wavefunction,
        _potential: &mut Array1<Real>,
    ) -> Result<bool, crate::error::Error> {
        Ok(false)
    }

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
