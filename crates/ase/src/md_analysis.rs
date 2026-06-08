use crate::fft::accumulate_real_autocorrelation_fft;
use crate::geometry::minimum_image_vector;
use crate::{Error, MdFrame, Result};
use mctc::env::Real;
use nalgebra::Vector3;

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
        self.mean_squared_displacement_impl(None)
    }

    pub fn mean_squared_displacement_for_atoms(
        &self,
        atom_indices: &[usize],
    ) -> Result<MeanSquaredDisplacement> {
        if atom_indices.is_empty() {
            return Err(Error::InvalidInput(
                "MSD atom selection must not be empty".to_string(),
            ));
        }
        self.mean_squared_displacement_impl(Some(atom_indices))
    }

    fn mean_squared_displacement_impl(
        &self,
        atom_indices: Option<&[usize]>,
    ) -> Result<MeanSquaredDisplacement> {
        let natoms = self.frames[0].atoms.len();
        let selected_count = atom_indices.map_or(natoms, <[usize]>::len);
        validate_atom_indices(atom_indices, self.frames[0].atoms.len(), "MSD")?;
        let mut unwrapped_displacements = vec![Vector3::zeros(); self.frames[0].atoms.len()];
        let mut times_fs = Vec::with_capacity(self.frames.len());
        let mut values_bohr2 = Vec::with_capacity(self.frames.len());

        for frame_index in 0..self.frames.len() {
            if frame_index > 0 {
                let previous = &self.frames[frame_index - 1].atoms;
                let current = &self.frames[frame_index].atoms;
                for atom in selected_atoms(atom_indices, natoms) {
                    let step = current.positions()[atom] - previous.positions()[atom];
                    unwrapped_displacements[atom] += minimum_image_vector(previous, step)?;
                }
            }
            let msd = selected_atoms(atom_indices, natoms)
                .map(|atom| unwrapped_displacements[atom].norm_squared())
                .sum::<Real>()
                / selected_count as Real;
            let frame = &self.frames[frame_index];
            times_fs.push(frame.time_fs - self.frames[0].time_fs);
            values_bohr2.push(msd);
        }
        Ok(MeanSquaredDisplacement {
            times_fs,
            values_bohr2,
        })
    }

    pub fn velocity_autocorrelation(&self) -> Result<VelocityAutocorrelation> {
        self.velocity_autocorrelation_impl(None)
    }

    pub fn velocity_autocorrelation_for_atoms(
        &self,
        atom_indices: &[usize],
    ) -> Result<VelocityAutocorrelation> {
        if atom_indices.is_empty() {
            return Err(Error::InvalidInput(
                "VACF atom selection must not be empty".to_string(),
            ));
        }
        self.velocity_autocorrelation_impl(Some(atom_indices))
    }

    fn velocity_autocorrelation_impl(
        &self,
        atom_indices: Option<&[usize]>,
    ) -> Result<VelocityAutocorrelation> {
        let natoms = self.frames[0].atoms.len();
        validate_atom_indices(atom_indices, natoms, "VACF")?;
        let selected = selected_atom_vec(atom_indices, natoms);
        let nframes = self.frames.len();
        let mut lag_sums = vec![0.0; nframes];
        let mut series = vec![0.0; nframes];
        let mut scratch = Vec::new();

        for &atom in &selected {
            for component in 0..3 {
                for (frame_index, frame) in self.frames.iter().enumerate() {
                    series[frame_index] = frame.atoms.velocities()[atom][component];
                }
                accumulate_real_autocorrelation_fft(&series, &mut lag_sums, &mut scratch)?;
            }
        }

        let mut time_prefix = Vec::with_capacity(nframes + 1);
        time_prefix.push(0.0);
        let base_time_fs = self.frames[0].time_fs;
        for frame in self.frames {
            time_prefix.push(time_prefix.last().copied().unwrap() + frame.time_fs - base_time_fs);
        }
        let mut times_fs = Vec::with_capacity(nframes);
        let mut values = Vec::with_capacity(nframes);
        for lag in 0..nframes {
            let origins = nframes - lag;
            let shifted_sum = time_prefix[nframes] - time_prefix[lag];
            let origin_sum = time_prefix[origins] - time_prefix[0];
            times_fs.push((shifted_sum - origin_sum) / origins as Real);
            values.push(lag_sums[lag] / (origins * selected.len()) as Real);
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

    pub fn diffusion_coefficient_bohr2_per_fs_window(
        &self,
        dimensions: usize,
        start_time_fs: Real,
        end_time_fs: Real,
    ) -> Result<Real> {
        if dimensions == 0 {
            return Err(Error::InvalidInput(
                "diffusion dimensions must be positive".to_string(),
            ));
        }
        if !start_time_fs.is_finite() || !end_time_fs.is_finite() || start_time_fs > end_time_fs {
            return Err(Error::InvalidInput(
                "diffusion fit window requires finite start <= end".to_string(),
            ));
        }
        if self.times_fs.len() != self.values_bohr2.len() {
            return Err(Error::InvalidInput(
                "diffusion fit requires matching MSD arrays".to_string(),
            ));
        }
        let mut times = Vec::new();
        let mut values = Vec::new();
        for (&time, &value) in self.times_fs.iter().zip(self.values_bohr2.iter()) {
            if time >= start_time_fs && time <= end_time_fs {
                times.push(time);
                values.push(value);
            }
        }
        if times.len() < 2 {
            return Err(Error::InvalidInput(
                "diffusion fit window must contain at least two MSD points".to_string(),
            ));
        }
        let slope = linear_slope(&times, &values)?;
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

fn selected_atoms(
    atom_indices: Option<&[usize]>,
    natoms: usize,
) -> impl Iterator<Item = usize> + '_ {
    atom_indices
        .into_iter()
        .flat_map(|indices| indices.iter().copied())
        .chain(
            (atom_indices.is_none())
                .then_some(0..natoms)
                .into_iter()
                .flatten(),
        )
}

fn selected_atom_vec(atom_indices: Option<&[usize]>, natoms: usize) -> Vec<usize> {
    atom_indices
        .map(|indices| indices.to_vec())
        .unwrap_or_else(|| (0..natoms).collect())
}

fn validate_atom_indices(atom_indices: Option<&[usize]>, natoms: usize, label: &str) -> Result<()> {
    for atom in selected_atoms(atom_indices, natoms) {
        if atom >= natoms {
            return Err(Error::InvalidInput(format!(
                "{label} atom index {atom} out of bounds for {natoms} atoms"
            )));
        }
    }
    Ok(())
}
