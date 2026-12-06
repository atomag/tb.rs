//! Atomic monopole PCM condensation for self-consistent tight-binding / charge engines.
//! `G = sym(B^T K^-1 R B)`. Every SCF update is `V = G Q` and `E = Q^T V / 2`.
//! The source-space response is exact for the prepared discrete cavity.
use crate::{
    atomic_potential_map, DerivativeOrder, PreparedPcm, SolvationError as Error,
    SolvationEvaluation, SolvationResult as Result,
};
use nalgebra::{DMatrix, DVector};

#[derive(Clone, Debug)]
pub struct CondensedPcm {
    pcm: PreparedPcm,
    response: DMatrix<f64>,
}

impl CondensedPcm {
    pub fn new(pcm: PreparedPcm) -> Result<Self> {
        let map = atomic_potential_map(pcm.cavity());
        let response = pcm.source_response(&map)?;
        Ok(Self { pcm, response })
    }

    pub fn pcm(&self) -> &PreparedPcm {
        &self.pcm
    }

    /// Symmetric atomic response, in hartree per squared elementary charge.
    pub fn response_matrix(&self) -> &DMatrix<f64> {
        &self.response
    }

    fn validate(&self, charges: &[f64]) -> Result<()> {
        if charges.len() != self.response.nrows() || charges.iter().any(|q| !q.is_finite()) {
            return Err(Error::InvalidInput(
                "condensed PCM requires one finite charge per atom".into(),
            ));
        }
        Ok(())
    }

    pub fn charge_potential(&self, charges: &[f64]) -> Result<Vec<f64>> {
        self.validate(charges)?;
        Ok((&self.response * DVector::from_column_slice(charges))
            .as_slice()
            .to_vec())
    }

    /// Allocation-free SCF update into caller-owned output.
    pub fn charge_potential_into(&self, charges: &[f64], out: &mut [f64]) -> Result<f64> {
        self.validate(charges)?;
        if out.len() != charges.len() {
            return Err(Error::InvalidInput(
                "PCM potential output has the wrong length".into(),
            ));
        }
        out.fill(0.0);
        for (column, &charge) in self.response.column_iter().zip(charges) {
            for (value, coefficient) in out.iter_mut().zip(column.as_slice()) {
                *value += coefficient * charge;
            }
        }
        let energy = 0.5
            * charges
                .iter()
                .zip(out.iter())
                .map(|(q, v)| q * v)
                .sum::<f64>();
        if !energy.is_finite() || out.iter().any(|v| !v.is_finite()) {
            return Err(Error::ConvergenceFailed(
                "condensed PCM energy exceeds finite precision".into(),
            ));
        }
        Ok(energy)
    }

    pub fn energy(&self, charges: &[f64]) -> Result<f64> {
        let mut potential = vec![0.0; charges.len()];
        self.charge_potential_into(charges, &mut potential)
    }

    pub fn atom_energies(&self, charges: &[f64]) -> Result<Vec<f64>> {
        let potential = self.charge_potential(charges)?;
        Ok(charges
            .iter()
            .zip(potential)
            .map(|(q, v)| 0.5 * q * v)
            .collect())
    }

    /// Explicit fixed-charge geometry derivative. The electronic engine owns
    /// its density/charge response and its overlap/Pulay terms.
    pub fn evaluate(&self, charges: &[f64], order: DerivativeOrder) -> Result<SolvationEvaluation> {
        self.validate(charges)?;
        if order == DerivativeOrder::Energy {
            return Ok(SolvationEvaluation {
                energy: self.energy(charges)?,
                gradient: None,
                hessian: None,
            });
        }
        let mut out = self.pcm.evaluate_fixed_charges(charges, order)?;
        out.energy = self.energy(charges)?;
        Ok(out)
    }

    /// Rows are Cartesian coordinates (`3N`); columns are atomic charges (`N`).
    /// This is `d(GQ)/dR` at fixed `Q`, for analytic electronic/nuclear response.
    pub fn mixed_geometry_charge_response(&self, charges: &[f64]) -> Result<DMatrix<f64>> {
        self.validate(charges)?;
        Ok(self.pcm.fixed_charge_mixed_geometry(charges)?)
    }
}
