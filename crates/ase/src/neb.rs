use crate::bfgs::Bfgs;
use crate::cache::AtomsCacheKey;
use crate::optimize::{Optimizable, OptimizerCore, OptimizerRunResult};
use crate::{Atoms, Calculator, Error, Result};
use mctc::env::Real;
use nalgebra::{Point3, Vector3};
use ndarray::{Array1, Array2};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NebMethod {
    ImprovedTangent,
    Aseneb,
    FullSpring,
    Spline,
    String,
}

impl NebMethod {
    fn is_spline_based(self) -> bool {
        matches!(self, NebMethod::Spline | NebMethod::String)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum NebPreconditioner {
    Identity,
    Diagonal(Vec<Real>),
}

impl NebPreconditioner {
    pub fn identity() -> Self {
        Self::Identity
    }

    pub fn diagonal(weights: Vec<Real>) -> Self {
        Self::Diagonal(weights)
    }

    fn validate(&self, ndofs: usize) -> Result<()> {
        match self {
            Self::Identity => Ok(()),
            Self::Diagonal(weights) => {
                if weights.len() != ndofs {
                    return Err(Error::InvalidInput(format!(
                        "NEB diagonal preconditioner length mismatch: got {}, expected {ndofs}",
                        weights.len()
                    )));
                }
                if weights
                    .iter()
                    .any(|weight| *weight <= 0.0 || !weight.is_finite())
                {
                    return Err(Error::InvalidInput(
                        "NEB diagonal preconditioner weights must be positive finite values"
                            .to_string(),
                    ));
                }
                Ok(())
            }
        }
    }

    fn solve_array(&self, forces: &Array2<Real>, natoms: usize) -> Result<Array2<Real>> {
        let solved = self.solve_flat(&flatten_array(forces))?;
        array_from_flat(&solved, natoms)
    }

    fn solve_flat(&self, values: &[Real]) -> Result<Vec<Real>> {
        match self {
            Self::Identity => Ok(values.to_vec()),
            Self::Diagonal(weights) => {
                if weights.len() != values.len() {
                    return Err(Error::InvalidInput(format!(
                        "NEB diagonal preconditioner length mismatch: got {}, expected {}",
                        weights.len(),
                        values.len()
                    )));
                }
                Ok(values
                    .iter()
                    .zip(weights.iter())
                    .map(|(value, weight)| value / weight)
                    .collect())
            }
        }
    }

    fn p_dot_flat(&self, values: &[Real]) -> Vec<Real> {
        match self {
            Self::Identity => values.to_vec(),
            Self::Diagonal(weights) => values
                .iter()
                .zip(weights.iter())
                .map(|(value, weight)| value * weight)
                .collect(),
        }
    }

    fn dot_flat(&self, left: &[Real], right: &[Real]) -> Real {
        self.p_dot_flat(left)
            .iter()
            .zip(right.iter())
            .map(|(lvalue, rvalue)| lvalue * rvalue)
            .sum()
    }

    fn norm_flat(&self, values: &[Real]) -> Real {
        self.dot_flat(values, values).sqrt()
    }

    fn average_norm(&self, other: &Self, displacement: &[Real]) -> Real {
        (0.5 * (self.dot_flat(displacement, displacement)
            + other.dot_flat(displacement, displacement)))
        .sqrt()
    }

    fn residual_array(&self, forces: &Array2<Real>) -> Real {
        self.p_dot_flat(&flatten_array(forces))
            .into_iter()
            .map(|value| value.abs())
            .fold(0.0, Real::max)
    }

    fn vdot_vectors(&self, left: &[Vector3<Real>], right: &[Vector3<Real>]) -> Real {
        self.dot_flat(&flatten_vectors(left), &flatten_vectors(right))
    }
}

#[derive(Debug, Clone)]
pub struct ClimbingImageNeb {
    images: Vec<Atoms>,
    k: Vec<Real>,
    climb: bool,
    method: NebMethod,
    preconditioners: Vec<NebPreconditioner>,
    dynamic_relaxation: bool,
    dynamic_fmax: Real,
    scale_fmax: Real,
    energies: Option<Vec<Real>>,
    real_forces: Option<Vec<Array2<Real>>>,
    residuals: Option<Vec<Real>>,
    imax: Option<usize>,
    emax: Real,
    endpoint_energy_cache: Vec<Option<ImageEnergyCacheEntry>>,
}

#[derive(Debug, Clone)]
struct Spring {
    t: Vec<Vector3<Real>>,
    nt: Real,
    k: Real,
}

#[derive(Debug, Clone)]
struct ImageEnergyCacheEntry {
    key: AtomsCacheKey,
    calc_addr: usize,
    calc_generation: u64,
    energy: Real,
}

#[derive(Debug, Clone)]
pub struct IdppCalculator {
    target: Vec<Vec<Real>>,
    mic: bool,
}

impl ClimbingImageNeb {
    pub fn new(images: Vec<Atoms>) -> Self {
        let spring_count = images.len().saturating_sub(1);
        Self {
            images,
            k: vec![0.1; spring_count],
            climb: true,
            method: NebMethod::ImprovedTangent,
            preconditioners: vec![NebPreconditioner::Identity; spring_count + 1],
            dynamic_relaxation: false,
            dynamic_fmax: 0.05,
            scale_fmax: 0.0,
            energies: None,
            real_forces: None,
            residuals: None,
            imax: None,
            emax: Real::NAN,
            endpoint_energy_cache: vec![None; spring_count + 1],
        }
    }

    pub fn with_spring_constant(mut self, k: Real) -> Self {
        self.k = vec![k; self.images.len().saturating_sub(1)];
        self
    }

    pub fn with_spring_constants(mut self, k: Vec<Real>) -> Self {
        self.k = k;
        self
    }

    pub fn with_climb(mut self, climb: bool) -> Self {
        self.climb = climb;
        self
    }

    pub fn with_method(mut self, method: NebMethod) -> Self {
        self.method = method;
        self
    }

    pub fn with_preconditioner(mut self, preconditioner: NebPreconditioner) -> Self {
        self.preconditioners = vec![preconditioner; self.images.len()];
        self
    }

    pub fn with_preconditioners(mut self, preconditioners: Vec<NebPreconditioner>) -> Self {
        self.preconditioners = preconditioners;
        self
    }

    pub fn with_dynamic_relaxation(mut self, fmax: Real, scale_fmax: Real) -> Self {
        self.dynamic_relaxation = true;
        self.dynamic_fmax = fmax;
        self.scale_fmax = scale_fmax;
        self
    }

    pub fn with_dynamic_relaxation_enabled(mut self, enabled: bool) -> Self {
        self.dynamic_relaxation = enabled;
        self
    }

    pub fn images(&self) -> &[Atoms] {
        &self.images
    }

    pub fn images_mut(&mut self) -> &mut [Atoms] {
        &mut self.images
    }

    pub fn highest_image(&self) -> Option<usize> {
        self.imax
    }

    pub fn potential_energy(&self) -> Real {
        self.emax
    }

    pub fn residual(&self) -> Option<Real> {
        self.residuals.as_ref().and_then(|values| {
            (!values.is_empty()).then(|| values.iter().copied().fold(0.0, Real::max))
        })
    }

    pub fn positions(&self) -> Vec<[Real; 3]> {
        self.images[1..self.images.len().saturating_sub(1)]
            .iter()
            .flat_map(|image| {
                image
                    .positions()
                    .iter()
                    .map(|position| [position.x, position.y, position.z])
            })
            .collect()
    }

    pub fn set_positions(&mut self, positions: &[[Real; 3]]) -> Result<()> {
        self.validate()?;
        let nimages = self.images.len();
        let expected = (nimages - 2) * self.natoms();
        if positions.len() != expected {
            return Err(Error::InvalidInput(format!(
                "NEB position row mismatch: got {}, expected {expected}",
                positions.len()
            )));
        }
        let natoms = self.natoms();
        let mut adjusted_positions = positions.to_vec();
        if self.method == NebMethod::String {
            adjusted_positions = self.string_adjust_positions(positions)?;
        }
        for (image_index, image) in self.images[1..nimages - 1].iter_mut().enumerate() {
            let start = image_index * natoms;
            let end = start + natoms;
            image.set_positions_bohr(&adjusted_positions[start..end])?;
        }
        Ok(())
    }

    pub fn interpolate_linear(&mut self) -> Result<()> {
        self.validate()?;
        let nimages = self.images.len();
        let natoms = self.natoms();
        let initial = self.images[0].positions().clone();
        let final_positions = self.images[nimages - 1].positions().clone();
        for image_index in 1..nimages - 1 {
            let fraction = image_index as Real / (nimages - 1) as Real;
            let positions = (0..natoms)
                .map(|iat| {
                    let displacement = final_positions[iat] - initial[iat];
                    let position = initial[iat] + displacement * fraction;
                    [position.x, position.y, position.z]
                })
                .collect::<Vec<_>>();
            self.images[image_index].set_positions_bohr(&positions)?;
        }
        Ok(())
    }

    pub fn interpolate_idpp(&mut self, fmax: Real, steps: usize) -> Result<OptimizerRunResult> {
        self.validate()?;
        self.interpolate_linear()?;
        let nimages = self.images.len();
        let d1 = all_distances(&self.images[0]);
        let d2 = all_distances(&self.images[nimages - 1]);
        let mut calculators = (0..nimages)
            .map(|image_index| {
                let fraction = image_index as Real / (nimages - 1) as Real;
                let target = interpolate_distance_matrix(&d1, &d2, fraction);
                IdppCalculator::new(target)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut optimizable = NebOptimizable::new(self, &mut calculators);
        Bfgs::new()
            .with_fmax(fmax)
            .with_max_steps(steps)
            .with_alpha(70.0)
            .run(&mut optimizable)
    }

    pub fn get_forces<C: Calculator>(&mut self, calculators: &mut [C]) -> Result<Array2<Real>> {
        self.validate()?;
        let nimages = self.images.len();
        let natoms = self.natoms();
        if calculators.len() != nimages {
            return Err(Error::InvalidInput(format!(
                "NEB requires one calculator per image: got {}, expected {nimages}",
                calculators.len()
            )));
        }
        if self.k.len() != nimages - 1 {
            return Err(Error::InvalidInput(format!(
                "NEB spring count mismatch: got {}, expected {}",
                self.k.len(),
                nimages - 1
            )));
        }

        let mut raw_forces = vec![Array2::<Real>::zeros((natoms, 3)); nimages - 2];
        let mut real_forces = vec![Array2::<Real>::zeros((natoms, 3)); nimages];
        let mut energies = vec![0.0; nimages];

        if self.method != NebMethod::Aseneb {
            energies[0] = self.cached_endpoint_energy(0, &mut calculators[0])?;
            energies[nimages - 1] =
                self.cached_endpoint_energy(nimages - 1, &mut calculators[nimages - 1])?;
        }
        for image_index in 1..nimages - 1 {
            let calculation = calculators[image_index]
                .calculate(&self.images[image_index], &["energy", "forces"])?;
            energies[image_index] = calculation.energy;
            let mut image_forces = calculation
                .forces
                .ok_or_else(|| Error::MissingProperty("forces".to_string()))?;
            self.images[image_index].adjust_forces(&mut image_forces);
            raw_forces[image_index - 1] = image_forces.clone();
            real_forces[image_index] = image_forces;
        }

        let imax = 1 + energies[1..nimages - 1]
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(index, _)| index)
            .unwrap_or(0);
        self.imax = Some(imax);
        self.emax = energies[imax];

        let eqlength = self.equal_length();
        let spline_based = self.method.is_spline_based();
        let spline_fit = if spline_based {
            Some(self.spline_fit(None)?)
        } else {
            None
        };
        let raw_forces_for_tangent;
        let mut forces = if spline_based {
            let preconditioned = self.apply_preconditioners(&raw_forces)?;
            raw_forces_for_tangent = Some(raw_forces);
            preconditioned
        } else {
            raw_forces_for_tangent = None;
            raw_forces
        };
        let mut spring1 = self.spring(0)?;
        let mut residuals = Vec::with_capacity(nimages.saturating_sub(2));
        for image_index in 1..nimages - 1 {
            let spring2 = self.spring(image_index)?;
            let tangent = self.tangent(
                &energies,
                imax,
                &spring1,
                &spring2,
                image_index,
                eqlength,
                spline_fit.as_ref(),
            )?;
            let tangent_force_source = raw_forces_for_tangent
                .as_ref()
                .map(|raw_forces| &raw_forces[image_index - 1])
                .unwrap_or(&forces[image_index - 1]);
            let tangential_force = array_dot_vectors(tangent_force_source, &tangent);
            let imgforce = &mut forces[image_index - 1];
            if image_index == imax && self.climb {
                if self.method == NebMethod::Aseneb {
                    let tangent_mag = nonzero_tangent_magnitude(&tangent);
                    add_scaled_vectors_to_array(
                        imgforce,
                        &tangent,
                        -2.0 * tangential_force / tangent_mag,
                    );
                } else {
                    add_scaled_vectors_to_array(imgforce, &tangent, -2.0 * tangential_force);
                }
            } else {
                self.add_image_force(
                    &energies,
                    imax,
                    eqlength,
                    tangential_force,
                    &tangent,
                    imgforce,
                    &spring1,
                    &spring2,
                    image_index,
                    spline_fit.as_ref(),
                )?;
                let residual = if self.method.is_spline_based() {
                    self.preconditioners[image_index].residual_array(imgforce)
                } else {
                    array_max_norm(imgforce)
                };
                residuals.push(residual);
            }
            spring1 = spring2;
        }

        let mut flattened = Array2::<Real>::zeros(((nimages - 2) * natoms, 3));
        for (image_index, image_forces) in forces.iter().enumerate() {
            for iat in 0..natoms {
                for axis in 0..3 {
                    flattened[[image_index * natoms + iat, axis]] = image_forces[[iat, axis]];
                }
            }
        }
        if self.dynamic_relaxation {
            self.apply_dynamic_relaxation(&mut flattened);
        }
        self.energies = Some(energies);
        self.real_forces = Some(real_forces);
        self.residuals = Some(residuals);
        Ok(flattened)
    }

    fn validate(&self) -> Result<()> {
        if self.images.len() < 3 {
            return Err(Error::InvalidInput(
                "NEB requires at least three images".to_string(),
            ));
        }
        let natoms = self.images[0].len();
        let numbers = self.images[0].numbers();
        let pbc = self.images[0].pbc();
        for image in &self.images {
            if image.len() != natoms {
                return Err(Error::InvalidInput(
                    "NEB images have different atom counts".to_string(),
                ));
            }
            if image.numbers() != numbers {
                return Err(Error::InvalidInput(
                    "NEB images have atoms in different orders".to_string(),
                ));
            }
            if image.pbc() != pbc {
                return Err(Error::InvalidInput(
                    "NEB images have different boundary conditions".to_string(),
                ));
            }
        }
        if self.preconditioners.len() != self.images.len() {
            return Err(Error::InvalidInput(format!(
                "NEB preconditioner count mismatch: got {}, expected {}",
                self.preconditioners.len(),
                self.images.len()
            )));
        }
        if !self.method.is_spline_based()
            && self
                .preconditioners
                .iter()
                .any(|precon| !matches!(precon, NebPreconditioner::Identity))
        {
            return Err(Error::InvalidInput(
                "NEB preconditioners are only supported for spline and string methods".to_string(),
            ));
        }
        let ndofs = 3 * natoms;
        for preconditioner in &self.preconditioners {
            preconditioner.validate(ndofs)?;
        }
        Ok(())
    }

    fn cached_endpoint_energy<C: Calculator>(
        &mut self,
        image_index: usize,
        calc: &mut C,
    ) -> Result<Real> {
        let calc_addr = calc as *const C as usize;
        let calc_generation = calc.cache_generation();
        if let Some(entry) = self
            .endpoint_energy_cache
            .get(image_index)
            .and_then(Option::as_ref)
        {
            if entry.key.matches_atoms(&self.images[image_index])
                && entry.calc_addr == calc_addr
                && entry.calc_generation == calc_generation
            {
                return Ok(entry.energy);
            }
        }

        let key = AtomsCacheKey::new(&self.images[image_index]);
        let energy = self.images[image_index].get_potential_energy(calc)?;
        if self.endpoint_energy_cache.len() != self.images.len() {
            self.endpoint_energy_cache = vec![None; self.images.len()];
        }
        self.endpoint_energy_cache[image_index] = Some(ImageEnergyCacheEntry {
            key,
            calc_addr,
            calc_generation,
            energy,
        });
        Ok(energy)
    }

    fn apply_dynamic_relaxation(&self, forces: &mut Array2<Real>) {
        let Some(imax) = self.imax else {
            return;
        };
        let natoms = self.natoms();
        let positions = self.positions();
        let imax_start = (imax - 1) * natoms;
        let imax_positions = &positions[imax_start..imax_start + natoms];
        for image_index in 1..self.images.len() - 1 {
            if image_index == imax {
                continue;
            }
            let force_start = (image_index - 1) * natoms;
            let image_force = (0..natoms)
                .map(|iat| {
                    let row = force_start + iat;
                    (forces[[row, 0]] * forces[[row, 0]]
                        + forces[[row, 1]] * forces[[row, 1]]
                        + forces[[row, 2]] * forces[[row, 2]])
                    .sqrt()
                })
                .fold(0.0, Real::max);
            let image_start = (image_index - 1) * natoms;
            let rel_pos = positions[image_start..image_start + natoms]
                .iter()
                .zip(imax_positions.iter())
                .map(|(position, imax_position)| {
                    let dx = position[0] - imax_position[0];
                    let dy = position[1] - imax_position[1];
                    let dz = position[2] - imax_position[2];
                    dx * dx + dy * dy + dz * dz
                })
                .sum::<Real>()
                .sqrt();
            if image_force < self.dynamic_fmax * (1.0 + rel_pos * self.scale_fmax) {
                for iat in 0..natoms {
                    let row = force_start + iat;
                    for axis in 0..3 {
                        forces[[row, axis]] = 0.0;
                    }
                }
            }
        }
    }

    fn natoms(&self) -> usize {
        self.images[0].len()
    }

    fn spring(&self, index: usize) -> Result<Spring> {
        let atoms1 = &self.images[index];
        let atoms2 = &self.images[index + 1];
        let t = atoms1
            .positions()
            .iter()
            .zip(atoms2.positions().iter())
            .map(|(pos1, pos2)| pos2 - pos1)
            .collect::<Vec<_>>();
        let nt = vector_norm(&t);
        Ok(Spring {
            t,
            nt,
            k: self.k[index],
        })
    }

    fn equal_length(&self) -> Real {
        let beeline = self.images[0]
            .positions()
            .iter()
            .zip(self.images[self.images.len() - 1].positions().iter())
            .map(|(initial, final_position)| final_position - initial)
            .collect::<Vec<_>>();
        vector_norm(&beeline) / (self.images.len() - 1) as Real
    }

    fn tangent(
        &self,
        energies: &[Real],
        imax: usize,
        spring1: &Spring,
        spring2: &Spring,
        image_index: usize,
        eqlength: Real,
        spline_fit: Option<&SplineFit>,
    ) -> Result<Vec<Vector3<Real>>> {
        match self.method {
            NebMethod::ImprovedTangent => {
                Ok(improved_tangent(energies, spring1, spring2, image_index))
            }
            NebMethod::Aseneb => Ok(aseneb_tangent(imax, spring1, spring2, image_index)),
            NebMethod::FullSpring => Ok(full_spring_tangent(spring1, spring2, eqlength)),
            NebMethod::Spline | NebMethod::String => {
                let spline_fit = spline_fit.ok_or_else(|| {
                    Error::InvalidInput(
                        "NEB spline fit is required for spline/string method".into(),
                    )
                })?;
                let tangent = spline_fit.dx_ds(spline_fit.s[image_index]);
                let norm = self.preconditioners[image_index].norm_flat(&tangent);
                if norm <= 0.0 {
                    return Err(Error::InvalidInput(
                        "NEB spline tangent has zero preconditioned norm".to_string(),
                    ));
                }
                Ok(flat_to_vectors(
                    &tangent
                        .into_iter()
                        .map(|component| component / norm)
                        .collect::<Vec<_>>(),
                ))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn add_image_force(
        &self,
        energies: &[Real],
        imax: usize,
        eqlength: Real,
        tangential_force: Real,
        tangent: &[Vector3<Real>],
        imgforce: &mut Array2<Real>,
        spring1: &Spring,
        spring2: &Spring,
        image_index: usize,
        spline_fit: Option<&SplineFit>,
    ) -> Result<()> {
        match self.method {
            NebMethod::ImprovedTangent => {
                add_scaled_vectors_to_array(imgforce, tangent, -tangential_force);
                add_scaled_vectors_to_array(
                    imgforce,
                    tangent,
                    spring2.nt * spring2.k - spring1.nt * spring1.k,
                );
            }
            NebMethod::Aseneb => {
                let tangent_mag = nonzero_tangent_magnitude(tangent);
                let factor = tangent
                    .iter()
                    .map(|value| value / tangent_mag)
                    .collect::<Vec<_>>();
                add_scaled_vectors_to_array(imgforce, &factor, -tangential_force);
                let spring_force = spring1
                    .t
                    .iter()
                    .zip(spring2.t.iter())
                    .map(|(left, right)| left * spring1.k - right * spring2.k)
                    .collect::<Vec<_>>();
                add_scaled_vectors_to_array(imgforce, &factor, -vector_dot(&spring_force, tangent));
            }
            NebMethod::FullSpring => {
                add_scaled_vectors_to_array(imgforce, tangent, -tangential_force);
                let f1 = spring1
                    .t
                    .iter()
                    .map(|value| value * (-(spring1.nt - eqlength) * spring1.k / spring1.nt))
                    .collect::<Vec<_>>();
                let f2 = spring2
                    .t
                    .iter()
                    .map(|value| value * ((spring2.nt - eqlength) * spring2.k / spring2.nt))
                    .collect::<Vec<_>>();
                let spring_force = f1
                    .iter()
                    .zip(f2.iter())
                    .map(|(left, right)| left + right)
                    .collect::<Vec<_>>();
                let scale = if self.climb && image_index.abs_diff(imax) == 1 {
                    let deltavmax = (energies[image_index + 1] - energies[image_index])
                        .abs()
                        .max((energies[image_index - 1] - energies[image_index]).abs());
                    let deltavmin = (energies[image_index + 1] - energies[image_index])
                        .abs()
                        .min((energies[image_index - 1] - energies[image_index]).abs());
                    if deltavmax == 0.0 {
                        1.0
                    } else {
                        deltavmin / deltavmax
                    }
                } else {
                    1.0
                };
                add_scaled_vectors_to_array(imgforce, &spring_force, scale);
            }
            NebMethod::Spline => {
                add_scaled_vectors_to_array(imgforce, tangent, -tangential_force);
                let spline_fit = spline_fit.ok_or_else(|| {
                    Error::InvalidInput("NEB spline fit is required for spline method".into())
                })?;
                let eta = self.spline_spring_force(
                    spline_fit,
                    image_index,
                    spring1.k,
                    spring2.k,
                    tangent,
                )?;
                add_scaled_vectors_to_array(imgforce, tangent, eta);
            }
            NebMethod::String => {
                add_scaled_vectors_to_array(imgforce, tangent, -tangential_force);
            }
        }
        Ok(())
    }

    fn apply_preconditioners(&self, raw_forces: &[Array2<Real>]) -> Result<Vec<Array2<Real>>> {
        raw_forces
            .iter()
            .enumerate()
            .map(|(force_index, forces)| {
                self.preconditioners[force_index + 1].solve_array(forces, self.natoms())
            })
            .collect()
    }

    fn spline_spring_force(
        &self,
        spline_fit: &SplineFit,
        image_index: usize,
        k1: Real,
        k2: Real,
        tangent: &[Vector3<Real>],
    ) -> Result<Real> {
        let curvature = flat_to_vectors(&spline_fit.d2x_ds2(spline_fit.s[image_index]));
        let spring = 0.5 * (k1 + k2) / (self.images.len() as Real).powi(2);
        Ok(spring * self.preconditioners[image_index].vdot_vectors(&curvature, tangent))
    }

    fn string_adjust_positions(&self, positions: &[[Real; 3]]) -> Result<Vec<[Real; 3]>> {
        let spline_fit = self.spline_fit(Some(positions))?;
        let nimages = self.images.len();
        let natoms = self.natoms();
        let mut adjusted = Vec::with_capacity((nimages - 2) * natoms);
        for image_index in 1..nimages - 1 {
            let s = image_index as Real / (nimages - 1) as Real;
            let flat = spline_fit.x(s);
            for chunk in flat.chunks_exact(3) {
                adjusted.push([chunk[0], chunk[1], chunk[2]]);
            }
        }
        Ok(adjusted)
    }

    fn spline_fit(&self, positions: Option<&[[Real; 3]]>) -> Result<SplineFit> {
        let rows = self.position_rows(positions)?;
        let s = self.reaction_coordinates(&rows)?;
        SplineFit::new(s, rows)
    }

    fn position_rows(&self, positions: Option<&[[Real; 3]]>) -> Result<Vec<Vec<Real>>> {
        let natoms = self.natoms();
        let nimages = self.images.len();
        if let Some(positions) = positions {
            let expected = (nimages - 2) * natoms;
            if positions.len() != expected {
                return Err(Error::InvalidInput(format!(
                    "NEB position row mismatch: got {}, expected {expected}",
                    positions.len()
                )));
            }
            let mut rows = Vec::with_capacity(nimages);
            rows.push(flatten_points(self.images[0].positions()));
            for image_index in 0..nimages - 2 {
                let start = image_index * natoms;
                let end = start + natoms;
                rows.push(flatten_position_rows(&positions[start..end]));
            }
            rows.push(flatten_points(self.images[nimages - 1].positions()));
            Ok(rows)
        } else {
            Ok(self
                .images
                .iter()
                .map(|image| flatten_points(image.positions()))
                .collect())
        }
    }

    fn reaction_coordinates(&self, rows: &[Vec<Real>]) -> Result<Vec<Real>> {
        let nimages = self.images.len();
        let mut distances = vec![0.0; nimages];
        for image_index in 1..nimages {
            let displacement = rows[image_index]
                .iter()
                .zip(rows[image_index - 1].iter())
                .map(|(right, left)| right - left)
                .collect::<Vec<_>>();
            distances[image_index] = self.preconditioners[image_index]
                .average_norm(&self.preconditioners[image_index - 1], &displacement);
        }
        let total: Real = distances.iter().sum();
        if total <= 0.0 || !total.is_finite() {
            return Err(Error::InvalidInput(
                "NEB spline/string path has zero preconditioned length".to_string(),
            ));
        }
        let mut cumulative = 0.0;
        let mut s = Vec::with_capacity(nimages);
        for distance in distances {
            cumulative += distance;
            s.push(cumulative / total);
        }
        Ok(s)
    }
}

impl IdppCalculator {
    pub fn new(target: Vec<Vec<Real>>) -> Result<Self> {
        Self::with_mic(target, false)
    }

    pub fn with_mic(target: Vec<Vec<Real>>, mic: bool) -> Result<Self> {
        let n = target.len();
        if target.iter().any(|row| row.len() != n) {
            return Err(Error::InvalidInput(
                "IDPP target distance matrix must be square".to_string(),
            ));
        }
        Ok(Self { target, mic })
    }
}

impl Calculator for IdppCalculator {
    fn calculate(&mut self, atoms: &Atoms, properties: &[&str]) -> Result<crate::Calculation> {
        if self.mic {
            return Err(Error::InvalidInput(
                "IDPP minimum-image convention is not implemented yet".to_string(),
            ));
        }
        if atoms.len() != self.target.len() {
            return Err(Error::InvalidInput(format!(
                "IDPP target size mismatch: got {}, expected {} atoms",
                self.target.len(),
                atoms.len()
            )));
        }
        let natoms = atoms.len();
        let mut distances = vec![vec![0.0; natoms]; natoms];
        let mut displacements = vec![vec![Vector3::zeros(); natoms]; natoms];
        for iat in 0..natoms {
            for jat in 0..natoms {
                let displacement = atoms.positions()[jat] - atoms.positions()[iat];
                displacements[iat][jat] = displacement;
                distances[iat][jat] = displacement.norm();
            }
        }

        let mut energy = 0.0;
        let mut forces = Array2::<Real>::zeros((natoms, 3));
        for iat in 0..natoms {
            for jat in 0..natoms {
                let raw_distance = distances[iat][jat];
                let dd = raw_distance - self.target[iat][jat];
                let mut distance = raw_distance;
                if iat == jat {
                    distance = 1.0;
                } else if distance <= 0.0 {
                    return Err(Error::InvalidInput(
                        "IDPP encountered coincident atoms".to_string(),
                    ));
                }
                energy += 0.5 * dd * dd / distance.powi(4);
                let prefactor = dd * (1.0 - 2.0 * dd / distance) / distance.powi(5);
                let contribution = displacements[iat][jat] * prefactor;
                forces[[jat, 0]] += -2.0 * contribution.x;
                forces[[jat, 1]] += -2.0 * contribution.y;
                forces[[jat, 2]] += -2.0 * contribution.z;
            }
        }
        let wants_forces = properties
            .iter()
            .any(|property| matches!(*property, "forces" | "gradient"));
        Ok(crate::Calculation {
            energy,
            energies: Array1::zeros(natoms),
            classical_energy: energy,
            scf_energy: 0.0,
            gradient: wants_forces.then(|| forces.mapv(|value| -value)),
            forces: wants_forces.then_some(forces),
            stress: None,
            dipole: None,
            converged: true,
            iterations: 1,
        })
    }
}

pub struct NebOptimizable<'a, C: Calculator> {
    neb: &'a mut ClimbingImageNeb,
    calculators: &'a mut [C],
}

impl<'a, C: Calculator> NebOptimizable<'a, C> {
    pub fn new(neb: &'a mut ClimbingImageNeb, calculators: &'a mut [C]) -> Self {
        Self { neb, calculators }
    }
}

impl<C: Calculator> Optimizable for NebOptimizable<'_, C> {
    fn ndofs(&self) -> usize {
        self.neb.positions().len() * 3
    }

    fn get_x(&self) -> Vec<Real> {
        self.neb
            .positions()
            .into_iter()
            .flat_map(|position| position)
            .collect()
    }

    fn set_x(&mut self, x: &[Real]) -> Result<()> {
        OptimizerCore::validate_x_len(self.ndofs(), x.len(), "NEB position")?;
        let positions = x
            .chunks_exact(3)
            .map(|chunk| [chunk[0], chunk[1], chunk[2]])
            .collect::<Vec<_>>();
        self.neb.set_positions(&positions)
    }

    fn get_gradient(&mut self) -> Result<Vec<Real>> {
        let forces = self.neb.get_forces(self.calculators)?;
        Ok(forces.iter().map(|force| -*force).collect())
    }

    fn get_value(&mut self) -> Result<Real> {
        if self.neb.highest_image().is_none() {
            let _ = self.neb.get_forces(self.calculators)?;
        }
        Ok(self.neb.potential_energy())
    }

    fn converged(&self, gradient: &[Real], fmax: Real) -> bool {
        self.neb
            .residual()
            .map(|residual| residual < fmax)
            .unwrap_or_else(|| OptimizerCore::max_gradient_norm(self, gradient) < fmax)
    }
}

#[derive(Debug, Clone)]
struct SplineFit {
    s: Vec<Real>,
    x: Vec<Vec<Real>>,
    second: Vec<Vec<Real>>,
}

impl SplineFit {
    fn new(s: Vec<Real>, x: Vec<Vec<Real>>) -> Result<Self> {
        if s.len() != x.len() {
            return Err(Error::InvalidInput(format!(
                "NEB spline coordinate count mismatch: got {} s values and {} rows",
                s.len(),
                x.len()
            )));
        }
        if s.len() < 2 {
            return Err(Error::InvalidInput(
                "NEB spline requires at least two images".to_string(),
            ));
        }
        let ndofs = x[0].len();
        if x.iter().any(|row| row.len() != ndofs) {
            return Err(Error::InvalidInput(
                "NEB spline rows have inconsistent dimensions".to_string(),
            ));
        }
        for pair in s.windows(2) {
            if pair[1] <= pair[0] {
                return Err(Error::InvalidInput(
                    "NEB spline reaction coordinates must be strictly increasing".to_string(),
                ));
            }
        }
        let second = not_a_knot_second_derivatives(&s, &x)?;
        Ok(Self { s, x, second })
    }

    fn x(&self, value: Real) -> Vec<Real> {
        self.evaluate(value, 0)
    }

    fn dx_ds(&self, value: Real) -> Vec<Real> {
        self.evaluate(value, 1)
    }

    fn d2x_ds2(&self, value: Real) -> Vec<Real> {
        self.evaluate(value, 2)
    }

    fn evaluate(&self, value: Real, derivative: usize) -> Vec<Real> {
        let interval = self.interval(value);
        let left_s = self.s[interval];
        let right_s = self.s[interval + 1];
        let h = right_s - left_s;
        let clamped = value.max(left_s).min(right_s);
        let a = (right_s - clamped) / h;
        let b = (clamped - left_s) / h;
        let h2 = h * h;
        let ndofs = self.x[0].len();
        let mut result = vec![0.0; ndofs];
        for (idof, value) in result.iter_mut().enumerate() {
            let y0 = self.x[interval][idof];
            let y1 = self.x[interval + 1][idof];
            let m0 = self.second[interval][idof];
            let m1 = self.second[interval + 1][idof];
            *value = match derivative {
                0 => a * y0 + b * y1 + ((a * a * a - a) * m0 + (b * b * b - b) * m1) * h2 / 6.0,
                1 => {
                    (y1 - y0) / h + h * (-(3.0 * a * a - 1.0) * m0 + (3.0 * b * b - 1.0) * m1) / 6.0
                }
                2 => a * m0 + b * m1,
                _ => 0.0,
            };
        }
        result
    }

    fn interval(&self, value: Real) -> usize {
        if value <= self.s[0] {
            return 0;
        }
        let last_interval = self.s.len() - 2;
        if value >= self.s[self.s.len() - 1] {
            return last_interval;
        }
        let mut low = 0;
        let mut high = self.s.len() - 1;
        while high - low > 1 {
            let mid = (low + high) / 2;
            if self.s[mid] <= value {
                low = mid;
            } else {
                high = mid;
            }
        }
        low.min(last_interval)
    }
}

fn not_a_knot_second_derivatives(s: &[Real], x: &[Vec<Real>]) -> Result<Vec<Vec<Real>>> {
    let n = s.len();
    let ndofs = x[0].len();
    if n == 2 {
        return Ok(vec![vec![0.0; ndofs]; 2]);
    }

    let h = s
        .windows(2)
        .map(|pair| pair[1] - pair[0])
        .collect::<Vec<_>>();
    let mut matrix = vec![vec![0.0; n]; n];
    let mut rhs = vec![vec![0.0; ndofs]; n];

    if n == 3 {
        matrix[0][0] = 1.0;
        matrix[0][1] = -1.0;
        matrix[2][1] = 1.0;
        matrix[2][2] = -1.0;
    } else {
        matrix[0][0] = -1.0 / h[0];
        matrix[0][1] = 1.0 / h[0] + 1.0 / h[1];
        matrix[0][2] = -1.0 / h[1];
        matrix[n - 1][n - 3] = 1.0 / h[n - 3];
        matrix[n - 1][n - 2] = -1.0 / h[n - 2] - 1.0 / h[n - 3];
        matrix[n - 1][n - 1] = 1.0 / h[n - 2];
    }

    for i in 1..n - 1 {
        matrix[i][i - 1] = h[i - 1];
        matrix[i][i] = 2.0 * (h[i - 1] + h[i]);
        matrix[i][i + 1] = h[i];
        for idof in 0..ndofs {
            rhs[i][idof] = 6.0
                * ((x[i + 1][idof] - x[i][idof]) / h[i] - (x[i][idof] - x[i - 1][idof]) / h[i - 1]);
        }
    }

    solve_dense(matrix, rhs)
}

fn solve_dense(mut matrix: Vec<Vec<Real>>, mut rhs: Vec<Vec<Real>>) -> Result<Vec<Vec<Real>>> {
    let n = matrix.len();
    let nrhs = rhs[0].len();
    for pivot_col in 0..n {
        let mut pivot_row = pivot_col;
        let mut pivot_abs = matrix[pivot_col][pivot_col].abs();
        for (row, values) in matrix.iter().enumerate().skip(pivot_col + 1) {
            let candidate = values[pivot_col].abs();
            if candidate > pivot_abs {
                pivot_abs = candidate;
                pivot_row = row;
            }
        }
        if pivot_abs <= 1.0e-14 {
            return Err(Error::InvalidInput(
                "NEB spline coefficient system is singular".to_string(),
            ));
        }
        if pivot_row != pivot_col {
            matrix.swap(pivot_col, pivot_row);
            rhs.swap(pivot_col, pivot_row);
        }

        for row in pivot_col + 1..n {
            let factor = matrix[row][pivot_col] / matrix[pivot_col][pivot_col];
            matrix[row][pivot_col] = 0.0;
            for col in pivot_col + 1..n {
                matrix[row][col] -= factor * matrix[pivot_col][col];
            }
            for irhs in 0..nrhs {
                rhs[row][irhs] -= factor * rhs[pivot_col][irhs];
            }
        }
    }

    let mut solution = vec![vec![0.0; nrhs]; n];
    for row in (0..n).rev() {
        for irhs in 0..nrhs {
            let mut value = rhs[row][irhs];
            for (col, solution_row) in solution.iter().enumerate().skip(row + 1) {
                value -= matrix[row][col] * solution_row[irhs];
            }
            solution[row][irhs] = value / matrix[row][row];
        }
    }
    Ok(solution)
}

fn improved_tangent(
    energies: &[Real],
    spring1: &Spring,
    spring2: &Spring,
    image_index: usize,
) -> Vec<Vector3<Real>> {
    let tangent = if energies[image_index + 1] > energies[image_index]
        && energies[image_index] > energies[image_index - 1]
    {
        spring2.t.clone()
    } else if energies[image_index + 1] < energies[image_index]
        && energies[image_index] < energies[image_index - 1]
    {
        spring1.t.clone()
    } else {
        let deltavmax = (energies[image_index + 1] - energies[image_index])
            .abs()
            .max((energies[image_index - 1] - energies[image_index]).abs());
        let deltavmin = (energies[image_index + 1] - energies[image_index])
            .abs()
            .min((energies[image_index - 1] - energies[image_index]).abs());
        if energies[image_index + 1] > energies[image_index - 1] {
            spring2
                .t
                .iter()
                .zip(spring1.t.iter())
                .map(|(right, left)| right * deltavmax + left * deltavmin)
                .collect()
        } else {
            spring2
                .t
                .iter()
                .zip(spring1.t.iter())
                .map(|(right, left)| right * deltavmin + left * deltavmax)
                .collect()
        }
    };
    normalize_vectors(tangent)
}

fn aseneb_tangent(
    imax: usize,
    spring1: &Spring,
    spring2: &Spring,
    image_index: usize,
) -> Vec<Vector3<Real>> {
    if image_index < imax {
        spring2.t.clone()
    } else if image_index > imax {
        spring1.t.clone()
    } else {
        spring1
            .t
            .iter()
            .zip(spring2.t.iter())
            .map(|(left, right)| left + right)
            .collect()
    }
}

fn full_spring_tangent(spring1: &Spring, spring2: &Spring, _eqlength: Real) -> Vec<Vector3<Real>> {
    normalize_vectors(
        spring1
            .t
            .iter()
            .zip(spring2.t.iter())
            .map(|(left, right)| left / spring1.nt + right / spring2.nt)
            .collect(),
    )
}

fn normalize_vectors(mut vectors: Vec<Vector3<Real>>) -> Vec<Vector3<Real>> {
    let norm = vector_norm(&vectors);
    if norm > 0.0 {
        for vector in &mut vectors {
            *vector /= norm;
        }
    }
    vectors
}

fn vector_norm(vectors: &[Vector3<Real>]) -> Real {
    vector_dot(vectors, vectors).sqrt()
}

fn vector_dot(left: &[Vector3<Real>], right: &[Vector3<Real>]) -> Real {
    left.iter()
        .zip(right.iter())
        .map(|(lvalue, rvalue)| lvalue.dot(rvalue))
        .sum()
}

fn nonzero_tangent_magnitude(tangent: &[Vector3<Real>]) -> Real {
    let tangent_mag = vector_dot(tangent, tangent);
    if tangent_mag == 0.0 {
        1.0
    } else {
        tangent_mag
    }
}

fn array_dot_vectors(array: &Array2<Real>, vectors: &[Vector3<Real>]) -> Real {
    vectors
        .iter()
        .enumerate()
        .map(|(iat, vector)| {
            array[[iat, 0]] * vector.x + array[[iat, 1]] * vector.y + array[[iat, 2]] * vector.z
        })
        .sum()
}

fn add_scaled_vectors_to_array(array: &mut Array2<Real>, vectors: &[Vector3<Real>], scale: Real) {
    for (iat, vector) in vectors.iter().enumerate() {
        array[[iat, 0]] += scale * vector.x;
        array[[iat, 1]] += scale * vector.y;
        array[[iat, 2]] += scale * vector.z;
    }
}

fn array_max_norm(array: &Array2<Real>) -> Real {
    (0..array.nrows())
        .map(|row| {
            (array[[row, 0]] * array[[row, 0]]
                + array[[row, 1]] * array[[row, 1]]
                + array[[row, 2]] * array[[row, 2]])
            .sqrt()
        })
        .fold(0.0, Real::max)
}

fn flatten_array(array: &Array2<Real>) -> Vec<Real> {
    let mut flattened = Vec::with_capacity(array.nrows() * 3);
    for row in 0..array.nrows() {
        flattened.push(array[[row, 0]]);
        flattened.push(array[[row, 1]]);
        flattened.push(array[[row, 2]]);
    }
    flattened
}

fn array_from_flat(values: &[Real], natoms: usize) -> Result<Array2<Real>> {
    if values.len() != 3 * natoms {
        return Err(Error::InvalidInput(format!(
            "NEB flat vector length mismatch: got {}, expected {}",
            values.len(),
            3 * natoms
        )));
    }
    let mut array = Array2::<Real>::zeros((natoms, 3));
    for (iat, chunk) in values.chunks_exact(3).enumerate() {
        array[[iat, 0]] = chunk[0];
        array[[iat, 1]] = chunk[1];
        array[[iat, 2]] = chunk[2];
    }
    Ok(array)
}

fn flatten_points(points: &[Point3<Real>]) -> Vec<Real> {
    points
        .iter()
        .flat_map(|point| [point.x, point.y, point.z])
        .collect()
}

fn flatten_position_rows(rows: &[[Real; 3]]) -> Vec<Real> {
    rows.iter().flat_map(|row| row.iter().copied()).collect()
}

fn flatten_vectors(vectors: &[Vector3<Real>]) -> Vec<Real> {
    vectors
        .iter()
        .flat_map(|vector| [vector.x, vector.y, vector.z])
        .collect()
}

fn flat_to_vectors(values: &[Real]) -> Vec<Vector3<Real>> {
    values
        .chunks_exact(3)
        .map(|chunk| Vector3::new(chunk[0], chunk[1], chunk[2]))
        .collect()
}

fn all_distances(atoms: &Atoms) -> Vec<Vec<Real>> {
    let natoms = atoms.len();
    let mut distances = vec![vec![0.0; natoms]; natoms];
    for iat in 0..natoms {
        for jat in 0..natoms {
            distances[iat][jat] = (atoms.positions()[jat] - atoms.positions()[iat]).norm();
        }
    }
    distances
}

fn interpolate_distance_matrix(
    start: &[Vec<Real>],
    end: &[Vec<Real>],
    fraction: Real,
) -> Vec<Vec<Real>> {
    start
        .iter()
        .zip(end.iter())
        .map(|(left_row, right_row)| {
            left_row
                .iter()
                .zip(right_row.iter())
                .map(|(left, right)| left + fraction * (right - left))
                .collect()
        })
        .collect()
}
