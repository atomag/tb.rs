use crate::optimize::{Optimizable, OptimizerCore};
use crate::{Atoms, Calculator, Error, Result};
use mctc::env::Real;
use nalgebra::Vector3;
use ndarray::Array2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NebMethod {
    ImprovedTangent,
    Aseneb,
    FullSpring,
}

#[derive(Debug, Clone)]
pub struct ClimbingImageNeb {
    images: Vec<Atoms>,
    k: Vec<Real>,
    climb: bool,
    method: NebMethod,
    energies: Option<Vec<Real>>,
    real_forces: Option<Vec<Array2<Real>>>,
    residuals: Option<Vec<Real>>,
    imax: Option<usize>,
    emax: Real,
}

#[derive(Debug, Clone)]
struct Spring {
    t: Vec<Vector3<Real>>,
    nt: Real,
    k: Real,
}

impl ClimbingImageNeb {
    pub fn new(images: Vec<Atoms>) -> Self {
        let spring_count = images.len().saturating_sub(1);
        Self {
            images,
            k: vec![0.1; spring_count],
            climb: true,
            method: NebMethod::ImprovedTangent,
            energies: None,
            real_forces: None,
            residuals: None,
            imax: None,
            emax: Real::NAN,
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
        self.residuals
            .as_ref()
            .map(|values| values.iter().copied().fold(0.0, Real::max))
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
        for (image_index, image) in self.images[1..nimages - 1].iter_mut().enumerate() {
            let start = image_index * natoms;
            let end = start + natoms;
            image.set_positions_bohr(&positions[start..end])?;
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

        let mut forces = vec![Array2::<Real>::zeros((natoms, 3)); nimages - 2];
        let mut real_forces = vec![Array2::<Real>::zeros((natoms, 3)); nimages];
        let mut energies = vec![0.0; nimages];

        if self.method != NebMethod::Aseneb {
            energies[0] = self.images[0].get_potential_energy(&mut calculators[0])?;
            energies[nimages - 1] =
                self.images[nimages - 1].get_potential_energy(&mut calculators[nimages - 1])?;
        }
        for image_index in 1..nimages - 1 {
            let calculation = calculators[image_index]
                .calculate(&self.images[image_index], &["energy", "forces"])?;
            energies[image_index] = calculation.energy;
            let mut image_forces = calculation
                .forces
                .ok_or_else(|| Error::MissingProperty("forces".to_string()))?;
            self.images[image_index].adjust_forces(&mut image_forces);
            forces[image_index - 1] = image_forces.clone();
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
        let mut spring1 = self.spring(0)?;
        let mut residuals = Vec::with_capacity(nimages.saturating_sub(2));
        for image_index in 1..nimages - 1 {
            let spring2 = self.spring(image_index)?;
            let tangent = self.tangent(&energies, imax, &spring1, &spring2, image_index, eqlength);
            let tangential_force = array_dot_vectors(&forces[image_index - 1], &tangent);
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
                );
                residuals.push(array_max_norm(imgforce));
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
        Ok(())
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
    ) -> Vec<Vector3<Real>> {
        match self.method {
            NebMethod::ImprovedTangent => improved_tangent(energies, spring1, spring2, image_index),
            NebMethod::Aseneb => aseneb_tangent(imax, spring1, spring2, image_index),
            NebMethod::FullSpring => full_spring_tangent(spring1, spring2, eqlength),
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
    ) {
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
        }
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
