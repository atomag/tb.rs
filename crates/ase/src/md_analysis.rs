use crate::{Error, MdFrame, Result};
use mctc::env::Real;

#[derive(Debug, Clone)]
pub struct MdAnalysis<'a> {
    frames: &'a [MdFrame],
}

#[derive(Debug, Clone, PartialEq)]
pub struct MeanSquaredDisplacement {
    pub times_fs: Vec<Real>,
    pub values_bohr2: Vec<Real>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VelocityAutocorrelation {
    pub times_fs: Vec<Real>,
    pub values: Vec<Real>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TemperatureSeries {
    pub times_fs: Vec<Real>,
    pub temperatures_k: Vec<Real>,
}

impl<'a> MdAnalysis<'a> {
    pub fn new(frames: &'a [MdFrame]) -> Result<Self> {
        if frames.is_empty() {
            return Err(Error::InvalidInput(
                "MD analysis requires at least one frame".to_string(),
            ));
        }
        let natoms = frames[0].atoms.len();
        for frame in frames {
            if frame.atoms.len() != natoms {
                return Err(Error::InvalidInput(
                    "MD analysis frames must have the same atom count".to_string(),
                ));
            }
        }
        Ok(Self { frames })
    }

    pub fn mean_squared_displacement(&self) -> Result<MeanSquaredDisplacement> {
        let reference = &self.frames[0].atoms;
        let natoms = reference.len();
        let mut times_fs = Vec::with_capacity(self.frames.len());
        let mut values_bohr2 = Vec::with_capacity(self.frames.len());
        for frame in self.frames {
            let msd = frame
                .atoms
                .positions()
                .iter()
                .zip(reference.positions().iter())
                .map(|(position, original)| (position - original).norm_squared())
                .sum::<Real>()
                / natoms as Real;
            times_fs.push(frame.time_fs - self.frames[0].time_fs);
            values_bohr2.push(msd);
        }
        Ok(MeanSquaredDisplacement {
            times_fs,
            values_bohr2,
        })
    }

    pub fn velocity_autocorrelation(&self) -> Result<VelocityAutocorrelation> {
        let reference = &self.frames[0].atoms;
        let natoms = reference.len();
        let mut times_fs = Vec::with_capacity(self.frames.len());
        let mut values = Vec::with_capacity(self.frames.len());
        for frame in self.frames {
            let value = frame
                .atoms
                .velocities()
                .iter()
                .zip(reference.velocities().iter())
                .map(|(velocity, original)| velocity.dot(original))
                .sum::<Real>()
                / natoms as Real;
            times_fs.push(frame.time_fs - self.frames[0].time_fs);
            values.push(value);
        }
        Ok(VelocityAutocorrelation { times_fs, values })
    }

    pub fn temperature_series(&self) -> TemperatureSeries {
        TemperatureSeries {
            times_fs: self
                .frames
                .iter()
                .map(|frame| frame.time_fs - self.frames[0].time_fs)
                .collect(),
            temperatures_k: self
                .frames
                .iter()
                .map(|frame| frame.temperature_k)
                .collect(),
        }
    }
}

impl MeanSquaredDisplacement {
    pub fn diffusion_coefficient_bohr2_per_fs(&self, dimensions: usize) -> Result<Real> {
        if dimensions == 0 {
            return Err(Error::InvalidInput(
                "diffusion dimensions must be positive".to_string(),
            ));
        }
        if self.times_fs.len() < 2 || self.values_bohr2.len() != self.times_fs.len() {
            return Err(Error::InvalidInput(
                "diffusion fit requires at least two MSD points".to_string(),
            ));
        }
        let slope = linear_slope(&self.times_fs, &self.values_bohr2)?;
        Ok(slope / (2.0 * dimensions as Real))
    }
}

impl VelocityAutocorrelation {
    pub fn normalized(&self) -> Vec<Real> {
        let Some(&initial) = self.values.first() else {
            return Vec::new();
        };
        if initial.abs() <= Real::EPSILON {
            return vec![0.0; self.values.len()];
        }
        self.values.iter().map(|value| value / initial).collect()
    }
}

fn linear_slope(x: &[Real], y: &[Real]) -> Result<Real> {
    if x.len() != y.len() || x.len() < 2 {
        return Err(Error::InvalidInput(
            "linear slope requires matching arrays with at least two values".to_string(),
        ));
    }
    let xmean = x.iter().sum::<Real>() / x.len() as Real;
    let ymean = y.iter().sum::<Real>() / y.len() as Real;
    let mut numerator = 0.0;
    let mut denominator = 0.0;
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        numerator += (xi - xmean) * (yi - ymean);
        denominator += (xi - xmean) * (xi - xmean);
    }
    if denominator <= 0.0 {
        return Err(Error::InvalidInput(
            "linear slope requires non-degenerate x values".to_string(),
        ));
    }
    Ok(numerator / denominator)
}
