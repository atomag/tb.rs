use crate::cache::AtomsCacheKey;
use crate::optimize::{Optimizable, OptimizerCore};
use crate::{Atoms, Calculator, Error, Result};
use mctc::env::Real;
use nalgebra::{Point3, Vector3};
use ndarray::Array2;

#[derive(Debug, Clone)]
pub struct DimerControl {
    f_rot_min: Real,
    f_rot_max: Real,
    max_num_rot: usize,
    trial_angle: Real,
    trial_trans_step: Real,
    maximum_translation: Real,
    cg_translation: bool,
    use_central_forces: bool,
    dimer_separation: Real,
    initial_eigenmode_method: String,
    extrapolate_forces: bool,
    displacement_method: String,
    gauss_std: Real,
    mask: Option<Vec<bool>>,
    displacement_center: Option<DimerDisplacementCenter>,
    displacement_radius: Option<Real>,
    number_of_displacement_atoms: Option<usize>,
    random_seed: u64,
    order: usize,
    forcecalls: usize,
    rotcount: usize,
    optcount: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub enum DimerDisplacementCenter {
    Atom(usize),
    Position(Vector3<Real>),
}

#[derive(Debug, Clone)]
struct DimerRng {
    state: u64,
}

impl Default for DimerControl {
    fn default() -> Self {
        Self::new()
    }
}

impl DimerControl {
    pub fn new() -> Self {
        Self {
            f_rot_min: 0.1,
            f_rot_max: 1.0,
            max_num_rot: 1,
            trial_angle: std::f64::consts::FRAC_PI_4,
            trial_trans_step: 0.001,
            maximum_translation: 0.1,
            cg_translation: true,
            use_central_forces: true,
            dimer_separation: 0.0001,
            initial_eigenmode_method: "gauss".to_string(),
            extrapolate_forces: false,
            displacement_method: "gauss".to_string(),
            gauss_std: 0.1,
            mask: None,
            displacement_center: None,
            displacement_radius: None,
            number_of_displacement_atoms: None,
            random_seed: 1,
            order: 1,
            forcecalls: 0,
            rotcount: 0,
            optcount: 0,
        }
    }

    pub fn with_f_rot_min(mut self, value: Real) -> Self {
        self.f_rot_min = value;
        self
    }

    pub fn with_f_rot_max(mut self, value: Real) -> Self {
        self.f_rot_max = value;
        self
    }

    pub fn with_max_num_rot(mut self, value: usize) -> Self {
        self.max_num_rot = value;
        self
    }

    pub fn with_trial_angle(mut self, value: Real) -> Self {
        self.trial_angle = value;
        self
    }

    pub fn with_trial_trans_step(mut self, value: Real) -> Self {
        self.trial_trans_step = value;
        self
    }

    pub fn with_maximum_translation(mut self, value: Real) -> Self {
        self.maximum_translation = value;
        self
    }

    pub fn with_cg_translation(mut self, value: bool) -> Self {
        self.cg_translation = value;
        self
    }

    pub fn with_use_central_forces(mut self, value: bool) -> Self {
        self.use_central_forces = value;
        self
    }

    pub fn with_dimer_separation(mut self, value: Real) -> Self {
        self.dimer_separation = value;
        self
    }

    pub fn with_initial_eigenmode_method(mut self, value: impl Into<String>) -> Self {
        self.initial_eigenmode_method = value.into();
        self
    }

    pub fn with_extrapolate_forces(mut self, value: bool) -> Self {
        self.extrapolate_forces = value;
        self
    }

    pub fn with_displacement_method(mut self, value: impl Into<String>) -> Self {
        self.displacement_method = value.into();
        self
    }

    pub fn with_gauss_std(mut self, value: Real) -> Self {
        self.gauss_std = value;
        self
    }

    pub fn with_mask(mut self, value: Vec<bool>) -> Self {
        self.mask = Some(value);
        self
    }

    pub fn with_displacement_center_atom(mut self, value: usize) -> Self {
        self.displacement_center = Some(DimerDisplacementCenter::Atom(value));
        self
    }

    pub fn with_displacement_center_position(mut self, value: Vector3<Real>) -> Self {
        self.displacement_center = Some(DimerDisplacementCenter::Position(value));
        self
    }

    pub fn with_displacement_radius(mut self, value: Real) -> Self {
        self.displacement_radius = Some(value);
        self
    }

    pub fn with_number_of_displacement_atoms(mut self, value: usize) -> Self {
        self.number_of_displacement_atoms = Some(value);
        self
    }

    pub fn with_random_seed(mut self, value: u64) -> Self {
        self.random_seed = value;
        self
    }

    pub fn with_order(mut self, value: usize) -> Self {
        self.order = value;
        self
    }

    pub fn forcecalls(&self) -> usize {
        self.forcecalls
    }

    pub fn rotcount(&self) -> usize {
        self.rotcount
    }

    pub fn optcount(&self) -> usize {
        self.optcount
    }
}

impl DimerRng {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9e37_79b9_7f4a_7c15
            } else {
                seed
            },
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn uniform(&mut self) -> Real {
        const SCALE: Real = 1.0 / ((1u64 << 53) as Real);
        (((self.next_u64() >> 11) as Real) * SCALE).clamp(Real::MIN_POSITIVE, 1.0 - Real::EPSILON)
    }

    fn standard_normal(&mut self) -> Real {
        let u1 = self.uniform();
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

#[derive(Debug, Clone)]
pub struct MinModeAtoms {
    atoms: Atoms,
    atoms0: Atoms,
    control: DimerControl,
    eigenmodes: Vec<Vec<Vector3<Real>>>,
    curvatures: Vec<Real>,
    minmode_init: bool,
    forces0: Option<Array2<Real>>,
    virtual_forces_cache: Option<DimerForcesCache>,
    energy0: Real,
    rotation_required: bool,
    rng: DimerRng,
}

#[derive(Debug, Clone)]
struct DimerForcesCache {
    key: AtomsCacheKey,
    calc_addr: usize,
    calc_generation: u64,
    forces: Array2<Real>,
}

impl MinModeAtoms {
    pub fn new(atoms: Atoms, control: DimerControl) -> Self {
        let order = control.order.max(1);
        let random_seed = control.random_seed;
        Self {
            atoms0: atoms.clone(),
            atoms,
            control,
            eigenmodes: Vec::new(),
            curvatures: vec![100.0; order],
            minmode_init: true,
            forces0: None,
            virtual_forces_cache: None,
            energy0: Real::NAN,
            rotation_required: true,
            rng: DimerRng::new(random_seed),
        }
    }

    pub fn with_eigenmode(mut self, eigenmode: Vec<Vector3<Real>>) -> Self {
        self.eigenmodes = vec![normalize_mode(eigenmode)];
        self.minmode_init = false;
        self
    }

    pub fn with_eigenmodes(mut self, eigenmodes: Vec<Vec<Vector3<Real>>>) -> Self {
        self.eigenmodes = eigenmodes;
        self.normalize_eigenmodes();
        self.minmode_init = false;
        self
    }

    pub fn with_curvature(mut self, curvature: Real) -> Self {
        if self.curvatures.is_empty() {
            self.curvatures.push(curvature);
        } else {
            self.curvatures[0] = curvature;
        }
        self
    }

    pub fn atoms(&self) -> &Atoms {
        &self.atoms
    }

    pub fn atoms_mut(&mut self) -> &mut Atoms {
        &mut self.atoms
    }

    pub fn control(&self) -> &DimerControl {
        &self.control
    }

    pub fn control_mut(&mut self) -> &mut DimerControl {
        &mut self.control
    }

    pub fn curvature(&self) -> Real {
        self.curvatures
            .iter()
            .copied()
            .fold(Real::NEG_INFINITY, Real::max)
    }

    pub fn eigenmode(&self) -> &[Vector3<Real>] {
        &self.eigenmodes[0]
    }

    pub fn eigenmode_order(&self, order: usize) -> &[Vector3<Real>] {
        &self.eigenmodes[order.saturating_sub(1)]
    }

    pub fn set_eigenmode(&mut self, eigenmode: Vec<Vector3<Real>>, order: usize) {
        let index = order.saturating_sub(1);
        if self.eigenmodes.len() <= index {
            self.eigenmodes
                .resize_with(index + 1, || vec![Vector3::zeros(); self.atoms.len()]);
        }
        self.eigenmodes[index] = normalize_mode(eigenmode);
    }

    pub fn set_curvature(&mut self, curvature: Real, order: usize) {
        let index = order.saturating_sub(1);
        if self.curvatures.len() <= index {
            self.curvatures.resize(index + 1, 100.0);
        }
        self.curvatures[index] = curvature;
    }

    pub fn displace_vector(&mut self, displacement_vector: &[Vector3<Real>]) -> Result<()> {
        self.displace(Some(displacement_vector))
    }

    pub fn displace_gaussian(&mut self) -> Result<()> {
        self.displace(None)
    }

    fn displace(&mut self, displacement_vector: Option<&[Vector3<Real>]>) -> Result<()> {
        let method = self.control.displacement_method.to_lowercase();
        if displacement_vector.is_some() && method != "vector" {
            return Err(Error::InvalidInput(
                "displacement_vector was supplied but displacement_method is not 'vector'"
                    .to_string(),
            ));
        }
        if displacement_vector.is_none() && method == "vector" {
            return Err(Error::InvalidInput(
                "a displacement vector must be supplied when displacement_method is 'vector'"
                    .to_string(),
            ));
        }
        if self.control.displacement_center.is_some()
            && self.control.displacement_radius.is_none()
            && self.control.number_of_displacement_atoms.is_none()
        {
            return Err(Error::InvalidInput(
                "displacement_center requires displacement_radius or number_of_displacement_atoms"
                    .to_string(),
            ));
        }

        let mask = self.displacement_mask()?;
        let displacement = if let Some(values) = displacement_vector {
            if values.len() != self.atoms.len() {
                return Err(Error::InvalidInput(format!(
                    "Dimer displacement vector row mismatch: got {}, expected {}",
                    values.len(),
                    self.atoms.len()
                )));
            }
            values.to_vec()
        } else if method == "gauss" {
            let std = self.control.gauss_std;
            if std <= 0.0 {
                return Err(Error::InvalidInput(
                    "Dimer Gaussian displacement std must be positive".to_string(),
                ));
            }
            (0..self.atoms.len())
                .map(|_| {
                    Vector3::new(
                        self.rng.standard_normal() * std,
                        self.rng.standard_normal() * std,
                        self.rng.standard_normal() * std,
                    )
                })
                .collect::<Vec<_>>()
        } else {
            return Err(Error::InvalidInput(format!(
                "invalid dimer displacement method '{}'",
                self.control.displacement_method
            )));
        };

        let new_positions = self
            .get_positions()
            .iter()
            .zip(displacement.iter())
            .zip(mask.iter())
            .map(|((position, displacement), active)| {
                if *active {
                    position + displacement
                } else {
                    *position
                }
            })
            .collect::<Vec<_>>();
        self.set_positions(&new_positions)?;
        Ok(())
    }

    pub fn get_positions(&self) -> Vec<Vector3<Real>> {
        self.atoms
            .positions()
            .iter()
            .map(|position| position.coords)
            .collect()
    }

    pub fn set_positions(&mut self, positions: &[Vector3<Real>]) -> Result<()> {
        self.set_positions_internal(positions, true)
    }

    fn set_positions_internal(
        &mut self,
        positions: &[Vector3<Real>],
        invalidate: bool,
    ) -> Result<()> {
        if positions.len() != self.atoms.len() {
            return Err(Error::InvalidInput(format!(
                "MinModeAtoms position row mismatch: got {}, expected {}",
                positions.len(),
                self.atoms.len()
            )));
        }
        let points = positions
            .iter()
            .map(|position| Point3::from(*position))
            .collect();
        self.atoms.set_positions_points_bohr(points)?;
        if invalidate {
            self.forces0 = None;
            self.virtual_forces_cache = None;
            self.energy0 = Real::NAN;
            self.rotation_required = true;
        }
        Ok(())
    }

    fn displacement_mask(&self) -> Result<Vec<bool>> {
        let natoms = self.atoms.len();
        let mut mask = self
            .control
            .mask
            .clone()
            .unwrap_or_else(|| vec![true; natoms]);
        if mask.len() != natoms {
            return Err(Error::InvalidInput(format!(
                "Dimer displacement mask length mismatch: got {}, expected {natoms}",
                mask.len()
            )));
        }

        if let Some(center) = &self.control.displacement_center {
            let distances = self.displacement_center_distances(center)?;
            let radius_mask = if let Some(radius) = self.control.displacement_radius {
                distances
                    .iter()
                    .map(|(_, distance)| *distance < radius)
                    .collect::<Vec<_>>()
            } else {
                vec![true; natoms]
            };
            let number_mask = if let Some(number) = self.control.number_of_displacement_atoms {
                let mut sorted = distances.clone();
                sorted.sort_by(|(_, left), (_, right)| {
                    left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal)
                });
                let selected = sorted
                    .into_iter()
                    .take(number)
                    .map(|(index, _)| index)
                    .collect::<Vec<_>>();
                (0..natoms)
                    .map(|index| selected.contains(&index))
                    .collect::<Vec<_>>()
            } else {
                vec![true; natoms]
            };
            for index in 0..natoms {
                mask[index] = mask[index] && radius_mask[index] && number_mask[index];
            }
        }
        Ok(mask)
    }

    fn displacement_center_distances(
        &self,
        center: &DimerDisplacementCenter,
    ) -> Result<Vec<(usize, Real)>> {
        match center {
            DimerDisplacementCenter::Atom(index) => {
                if *index >= self.atoms.len() {
                    return Err(Error::InvalidInput(format!(
                        "Dimer displacement center atom {index} out of bounds for {} atoms",
                        self.atoms.len()
                    )));
                }
                let center_position = self.atoms.positions()[*index];
                Ok(self
                    .atoms
                    .positions()
                    .iter()
                    .enumerate()
                    .map(|(iat, position)| (iat, (position - center_position).norm()))
                    .collect())
            }
            DimerDisplacementCenter::Position(center_position) => Ok(self
                .atoms
                .positions()
                .iter()
                .enumerate()
                .map(|(iat, position)| (iat, (position.coords - center_position).norm()))
                .collect()),
        }
    }

    pub fn get_projected_forces<C: Calculator>(&mut self, calc: &mut C) -> Result<Array2<Real>> {
        if self.forces0.is_none() {
            self.calculate_real_forces_and_energy(calc)?;
        }
        let mut forces = self
            .forces0
            .as_ref()
            .expect("forces0 calculated above")
            .clone();
        for (index, mode) in self.eigenmodes.iter().enumerate() {
            let curvature = self.curvatures[index];
            let parallel = parallel_array(&forces, mode);
            if curvature > 0.0 && self.control.order == 1 {
                forces = scale_array(&parallel, -1.0);
            } else {
                add_array_scaled(&mut forces, &parallel, -2.0);
            }
        }
        Ok(forces)
    }

    pub fn real_forces_at<C: Calculator>(
        &mut self,
        calc: &mut C,
        positions: Option<&[Vector3<Real>]>,
    ) -> Result<Array2<Real>> {
        if let Some(positions) = positions {
            let old_positions = self.get_positions();
            self.set_positions_internal(positions, false)?;
            let calc_addr = calc as *const C as usize;
            let calc_generation = calc.cache_generation();
            if let Some(cache) = &self.virtual_forces_cache {
                if cache.key.matches_atoms(&self.atoms)
                    && cache.calc_addr == calc_addr
                    && cache.calc_generation == calc_generation
                {
                    let forces = cache.forces.clone();
                    self.set_positions_internal(&old_positions, false)?;
                    return Ok(forces);
                }
            }
            let key = AtomsCacheKey::new(&self.atoms);
            let forces = self.atoms.get_forces(calc)?;
            self.control.forcecalls += 1;
            self.virtual_forces_cache = Some(DimerForcesCache {
                key,
                calc_addr,
                calc_generation,
                forces: forces.clone(),
            });
            self.set_positions_internal(&old_positions, false)?;
            Ok(forces)
        } else {
            self.calculate_real_forces_and_energy(calc)?;
            Ok(self
                .forces0
                .as_ref()
                .expect("forces0 calculated above")
                .clone())
        }
    }

    pub fn potential_energy<C: Calculator>(&mut self, calc: &mut C) -> Result<Real> {
        if self.forces0.is_none() || !self.energy0.is_finite() {
            self.calculate_real_forces_and_energy(calc)?;
        }
        Ok(self.energy0)
    }

    fn calculate_real_forces_and_energy<C: Calculator>(&mut self, calc: &mut C) -> Result<()> {
        if self.minmode_init {
            self.initialize_eigenmodes()?;
        }
        self.rotation_required = true;
        let calculation = calc.calculate(&self.atoms, &["energy", "forces"])?;
        let mut forces = calculation
            .forces
            .ok_or_else(|| Error::MissingProperty("forces".to_string()))?;
        self.atoms.adjust_forces(&mut forces);
        self.energy0 = calculation.energy;
        self.forces0 = Some(forces);
        self.control.forcecalls += 1;
        Ok(())
    }

    fn initialize_eigenmodes(&mut self) -> Result<()> {
        if !self.eigenmodes.is_empty() {
            self.normalize_eigenmodes();
            self.minmode_init = false;
            return Ok(());
        }
        let displacement = self
            .atoms
            .positions()
            .iter()
            .zip(self.atoms0.positions().iter())
            .map(|(position, original)| position - original)
            .collect::<Vec<_>>();
        let method = self.control.initial_eigenmode_method.to_lowercase();
        if method == "displacement" && mode_norm(&displacement) > 0.0 {
            self.eigenmodes = vec![normalize_mode(displacement)];
            self.minmode_init = false;
            return Ok(());
        }
        if method == "gauss" {
            let positions = self.get_positions();
            self.displace_gaussian()?;
            let new_positions = self.get_positions();
            let eigenmode = normalize_mode(sub_modes(&new_positions, &positions));
            self.set_positions_internal(&positions, false)?;
            self.eigenmodes = vec![eigenmode];
            while self.eigenmodes.len() < self.control.order.max(1) {
                self.displace_gaussian()?;
                let new_positions = self.get_positions();
                let eigenmode = normalize_mode(sub_modes(&new_positions, &positions));
                self.set_positions_internal(&positions, false)?;
                self.eigenmodes.push(eigenmode);
            }
            self.normalize_eigenmodes();
            self.minmode_init = false;
            return Ok(());
        }
        Err(Error::InvalidInput(
            "Dimer initial eigenmode requires a supplied eigenmode, Gaussian displacement, or displacement from the original positions".to_string(),
        ))
    }

    fn normalize_eigenmodes(&mut self) {
        let order = self.control.order.max(1).min(self.eigenmodes.len());
        for index in 0..order {
            self.eigenmodes[index] = normalize_mode(self.eigenmodes[index].clone());
        }
        self.eigenmodes.truncate(order);
    }

    pub fn find_eigenmodes<C: Calculator>(&mut self, calc: &mut C) -> Result<()> {
        if self.eigenmodes.is_empty() {
            self.initialize_eigenmodes()?;
        }
        let order = self.control.order.max(1).min(self.eigenmodes.len());
        for index in 0..order {
            if index > 0 {
                let mut mode = self.eigenmodes[index].clone();
                for basis_index in 0..index {
                    mode = perpendicular_mode(&mode, &self.eigenmodes[basis_index]);
                }
                self.eigenmodes[index] = normalize_mode(mode);
            }
            let basis = self.eigenmodes[..index].to_vec();
            DimerEigenmodeSearch::new().converge_order_to_eigenmode(
                self,
                calc,
                index + 1,
                basis,
            )?;
        }
        self.rotation_required = false;
        self.control.optcount += 1;
        Ok(())
    }
}

pub struct DimerEigenmodeSearch;

impl Default for DimerEigenmodeSearch {
    fn default() -> Self {
        Self::new()
    }
}

impl DimerEigenmodeSearch {
    pub fn new() -> Self {
        Self
    }

    pub fn converge_to_eigenmode<C: Calculator>(
        &mut self,
        dimeratoms: &mut MinModeAtoms,
        calc: &mut C,
    ) -> Result<()> {
        self.converge_order_to_eigenmode(dimeratoms, calc, 1, Vec::new())?;
        dimeratoms.control.optcount += 1;
        Ok(())
    }

    pub fn converge_order_to_eigenmode<C: Calculator>(
        &mut self,
        dimeratoms: &mut MinModeAtoms,
        calc: &mut C,
        order: usize,
        basis: Vec<Vec<Vector3<Real>>>,
    ) -> Result<()> {
        if dimeratoms.eigenmodes.is_empty() {
            dimeratoms.initialize_eigenmodes()?;
        }
        let mut search = DimerSearchState::new(dimeratoms, calc, order, basis)?;
        let f_rot_min = search.dimeratoms.control.f_rot_min;
        let f_rot_max = search.dimeratoms.control.f_rot_max;
        let trial_angle = search.dimeratoms.control.trial_angle;
        let max_num_rot = search.dimeratoms.control.max_num_rot;
        let extrapolate = search.dimeratoms.control.extrapolate_forces;

        loop {
            if search.forces1e.is_none() {
                search.update_virtual_forces(false)?;
            } else {
                search.update_virtual_forces(extrapolate)?;
            }
            let forces1a = search.forces1.clone();
            search.update_curvature(None);
            let f_rot_a = search.rotational_force();
            let f_rot_norm = mode_norm(&f_rot_a);

            if f_rot_norm <= f_rot_min || search.dimeratoms.control.rotcount >= max_num_rot {
                break;
            }

            let n_a = search.eigenmode.clone();
            let rot_unit_a = normalize_mode(f_rot_a);
            let c0 = search.curvature;
            let c0d = mode_dot(&sub_modes(&search.forces2, &search.forces1), &rot_unit_a)
                / search.dimeratoms.control.dimer_separation;

            let (n_b, rot_unit_b) = rotate_modes(&n_a, &rot_unit_a, trial_angle);
            search.eigenmode = n_b;
            search.update_virtual_forces(false)?;
            let forces1b = search.forces1.clone();
            let c1d = mode_dot(&sub_modes(&search.forces2, &search.forces1), &rot_unit_b)
                / search.dimeratoms.control.dimer_separation;

            let a1 = c0d * (2.0 * trial_angle).cos() - c1d / (2.0 * (2.0 * trial_angle).sin());
            let b1 = 0.5 * c0d;
            let a0 = 2.0 * (c0 - a1);
            let mut rotangle = (b1 / a1).atan() / 2.0;
            let cmin = a0 / 2.0 + a1 * (2.0 * rotangle).cos() + b1 * (2.0 * rotangle).sin();
            if c0 < cmin {
                rotangle += std::f64::consts::FRAC_PI_2;
            }
            let (n_min, _) = rotate_modes(&n_a, &rot_unit_a, rotangle);
            search.update_eigenmode(n_min);
            search.update_curvature(Some(cmin));

            if extrapolate {
                let sin_trial = trial_angle.sin();
                let term_a = scale_mode(&forces1a, (trial_angle - rotangle).sin() / sin_trial);
                let term_b = scale_mode(&forces1b, rotangle.sin() / sin_trial);
                let term_0 = scale_mode(
                    &search.forces0,
                    1.0 - rotangle.cos() - rotangle.sin() * (trial_angle / 2.0).tan(),
                );
                search.forces1e = Some(add_modes(&add_modes(&term_a, &term_b), &term_0));
            } else {
                search.forces1e = None;
            }

            if mode_norm(&search.rotational_force()) <= f_rot_max {
                break;
            }
        }

        search.finish()
    }
}

struct DimerSearchState<'a, C: Calculator> {
    dimeratoms: &'a mut MinModeAtoms,
    calc: &'a mut C,
    order: usize,
    basis: Vec<Vec<Vector3<Real>>>,
    eigenmode: Vec<Vector3<Real>>,
    pos0: Vec<Vector3<Real>>,
    pos1: Vec<Vector3<Real>>,
    pos2: Vec<Vector3<Real>>,
    forces0: Vec<Vector3<Real>>,
    forces1: Vec<Vector3<Real>>,
    forces2: Vec<Vector3<Real>>,
    forces1e: Option<Vec<Vector3<Real>>>,
    curvature: Real,
}

impl<'a, C: Calculator> DimerSearchState<'a, C> {
    fn new(
        dimeratoms: &'a mut MinModeAtoms,
        calc: &'a mut C,
        order: usize,
        basis: Vec<Vec<Vector3<Real>>>,
    ) -> Result<Self> {
        let pos0 = dimeratoms.get_positions();
        let forces0_array = dimeratoms.real_forces_at(calc, None)?;
        let forces0 = array_to_vectors(&forces0_array);
        let index = order.saturating_sub(1);
        if index >= dimeratoms.eigenmodes.len() {
            return Err(Error::InvalidInput(format!(
                "Dimer eigenmode order {order} out of bounds for {} modes",
                dimeratoms.eigenmodes.len()
            )));
        }
        let eigenmode = dimeratoms.eigenmodes[index].clone();
        let mut state = Self {
            dimeratoms,
            calc,
            order,
            basis,
            eigenmode,
            pos0,
            pos1: Vec::new(),
            pos2: Vec::new(),
            forces0,
            forces1: Vec::new(),
            forces2: Vec::new(),
            forces1e: None,
            curvature: 100.0,
        };
        state.update_virtual_positions();
        state.dimeratoms.control.rotcount = 0;
        Ok(state)
    }

    fn update_virtual_positions(&mut self) {
        let dr = self.dimeratoms.control.dimer_separation;
        self.pos1.resize(self.pos0.len(), Vector3::zeros());
        self.pos2.resize(self.pos0.len(), Vector3::zeros());
        for index in 0..self.pos0.len() {
            let displacement = self.eigenmode[index] * dr;
            self.pos1[index] = self.pos0[index] + displacement;
            self.pos2[index] = self.pos0[index] - displacement;
        }
    }

    fn update_virtual_forces(&mut self, extrapolated_forces: bool) -> Result<()> {
        self.update_virtual_positions();
        if extrapolated_forces {
            self.forces1 = self
                .forces1e
                .as_ref()
                .expect("extrapolated forces requested only when available")
                .clone();
        } else {
            let forces = self
                .dimeratoms
                .real_forces_at(self.calc, Some(&self.pos1))?;
            self.forces1 = array_to_vectors(&forces);
        }
        if self.dimeratoms.control.use_central_forces {
            self.forces2 = sub_modes(&scale_mode(&self.forces0, 2.0), &self.forces1);
        } else {
            let forces = self
                .dimeratoms
                .real_forces_at(self.calc, Some(&self.pos2))?;
            self.forces2 = array_to_vectors(&forces);
        }
        Ok(())
    }

    fn update_curvature(&mut self, curvature: Option<Real>) {
        self.curvature = curvature.unwrap_or_else(|| {
            mode_dot(&sub_modes(&self.forces2, &self.forces1), &self.eigenmode)
                / (2.0 * self.dimeratoms.control.dimer_separation)
        });
    }

    fn rotational_force(&self) -> Vec<Vector3<Real>> {
        let mut force = scale_mode(
            &perpendicular_mode(&sub_modes(&self.forces1, &self.forces2), &self.eigenmode),
            1.0 / (2.0 * self.dimeratoms.control.dimer_separation),
        );
        for base in &self.basis {
            force = perpendicular_mode(&force, base);
        }
        force
    }

    fn update_eigenmode(&mut self, eigenmode: Vec<Vector3<Real>>) {
        let mut eigenmode = eigenmode;
        for base in &self.basis {
            eigenmode = perpendicular_mode(&eigenmode, base);
        }
        self.eigenmode = normalize_mode(eigenmode);
        self.update_virtual_positions();
        self.dimeratoms.control.rotcount += 1;
    }

    fn finish(self) -> Result<()> {
        self.dimeratoms.set_positions_internal(&self.pos0, false)?;
        self.dimeratoms.set_eigenmode(self.eigenmode, self.order);
        self.dimeratoms.set_curvature(self.curvature, self.order);
        self.dimeratoms.rotation_required = false;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct MinModeTranslate {
    cg_init: bool,
    direction_old: Option<Vec<Vector3<Real>>>,
    cg_direction: Option<Vec<Vector3<Real>>>,
}

#[derive(Debug, Clone)]
pub struct MinModeTranslateResult {
    pub converged: bool,
    pub steps: usize,
    pub final_fmax: Real,
    pub curvature: Real,
    pub forcecalls: usize,
    pub rotcount: usize,
    pub optcount: usize,
}

impl Default for MinModeTranslate {
    fn default() -> Self {
        Self::new()
    }
}

impl MinModeTranslate {
    pub fn new() -> Self {
        Self {
            cg_init: true,
            direction_old: None,
            cg_direction: None,
        }
    }

    pub fn run<C: Calculator>(
        &mut self,
        dimeratoms: &mut MinModeAtoms,
        calc: &mut C,
        fmax: Real,
        steps: usize,
    ) -> Result<MinModeTranslateResult> {
        if fmax <= 0.0 {
            return Err(Error::InvalidInput(
                "MinModeTranslate fmax must be positive".to_string(),
            ));
        }

        let mut accepted_steps = 0;
        loop {
            if dimeratoms.rotation_required {
                dimeratoms.find_eigenmodes(calc)?;
            }
            let forces = dimeratoms.get_projected_forces(calc)?;
            let final_fmax = max_force_norm(&forces);
            let curvature = dimeratoms.curvature();
            if final_fmax < fmax && curvature < 0.0 {
                return Ok(MinModeTranslateResult {
                    converged: true,
                    steps: accepted_steps,
                    final_fmax,
                    curvature,
                    forcecalls: dimeratoms.control.forcecalls(),
                    rotcount: dimeratoms.control.rotcount(),
                    optcount: dimeratoms.control.optcount(),
                });
            }
            if accepted_steps >= steps {
                return Ok(MinModeTranslateResult {
                    converged: false,
                    steps: accepted_steps,
                    final_fmax,
                    curvature,
                    forcecalls: dimeratoms.control.forcecalls(),
                    rotcount: dimeratoms.control.rotcount(),
                    optcount: dimeratoms.control.optcount(),
                });
            }
            self.step(dimeratoms, calc)?;
            accepted_steps += 1;
        }
    }

    pub fn step<C: Calculator>(
        &mut self,
        dimeratoms: &mut MinModeAtoms,
        calc: &mut C,
    ) -> Result<()> {
        if dimeratoms.rotation_required {
            dimeratoms.find_eigenmodes(calc)?;
        }
        let f = array_to_vectors(&dimeratoms.get_projected_forces(calc)?);
        let r = dimeratoms.get_positions();
        let curv = dimeratoms.curvature();
        let mut direction = f.clone();
        if dimeratoms.control.cg_translation {
            direction = self.cg_direction(direction);
        }
        if !mode_norm(&direction).is_finite() {
            return Err(Error::InvalidInput(
                "Dimer calculation diverged".to_string(),
            ));
        }
        direction = normalize_mode(direction);
        let max_step = dimeratoms.control.maximum_translation;
        let step = if curv > 0.0 {
            scale_mode(&direction, max_step)
        } else {
            let trial_step = dimeratoms.control.trial_trans_step;
            let r0t = add_modes(&r, &scale_mode(&direction, trial_step));
            let f0tp = array_to_vectors(&dimeratoms.get_projected_forces_at(calc, &r0t)?);
            let f_value = mode_dot(&add_modes(&f0tp, &f), &direction) / 2.0;
            let c_value = mode_dot(&sub_modes(&f0tp, &f), &direction) / trial_step;
            let mut step_scale = -f_value / c_value + trial_step / 2.0;
            if !step_scale.is_finite() || step_scale.abs() > max_step {
                step_scale = max_step;
            }
            scale_mode(&direction, step_scale)
        };
        dimeratoms.set_positions(&add_modes(&r, &step))?;
        Ok(())
    }

    fn cg_direction(&mut self, direction: Vec<Vector3<Real>>) -> Vec<Vector3<Real>> {
        if self.cg_init {
            self.cg_init = false;
            self.direction_old = Some(direction.clone());
            self.cg_direction = Some(direction.clone());
            return direction;
        }
        let direction_old = self
            .direction_old
            .as_ref()
            .expect("CG old direction initialized above");
        let old_norm = mode_dot(direction_old, direction_old);
        let beta = if old_norm != 0.0 {
            (mode_dot(&direction, &sub_modes(&direction, direction_old)) / old_norm).max(0.0)
        } else {
            0.0
        };
        let cg_direction = add_modes(
            &direction,
            &scale_mode(
                self.cg_direction
                    .as_ref()
                    .expect("CG direction initialized above"),
                beta,
            ),
        );
        self.direction_old = Some(direction);
        self.cg_direction = Some(cg_direction.clone());
        cg_direction
    }
}

fn max_force_norm(forces: &Array2<Real>) -> Real {
    (0..forces.nrows())
        .map(|row| {
            let fx = forces[[row, 0]];
            let fy = forces[[row, 1]];
            let fz = forces[[row, 2]];
            (fx * fx + fy * fy + fz * fz).sqrt()
        })
        .fold(0.0, Real::max)
}

impl MinModeAtoms {
    fn get_projected_forces_at<C: Calculator>(
        &mut self,
        calc: &mut C,
        positions: &[Vector3<Real>],
    ) -> Result<Array2<Real>> {
        let mut forces = self.real_forces_at(calc, Some(positions))?;
        for (index, mode) in self.eigenmodes.iter().enumerate() {
            let parallel = parallel_array(&forces, mode);
            if self.curvatures[index] > 0.0 && self.control.order == 1 {
                forces = scale_array(&parallel, -1.0);
            } else {
                add_array_scaled(&mut forces, &parallel, -2.0);
            }
        }
        Ok(forces)
    }
}

pub struct DimerOptimizable<'a, C: Calculator> {
    dimeratoms: &'a mut MinModeAtoms,
    calc: &'a mut C,
}

impl<'a, C: Calculator> DimerOptimizable<'a, C> {
    pub fn new(dimeratoms: &'a mut MinModeAtoms, calc: &'a mut C) -> Self {
        Self { dimeratoms, calc }
    }
}

impl<C: Calculator> Optimizable for DimerOptimizable<'_, C> {
    fn ndofs(&self) -> usize {
        3 * self.dimeratoms.atoms.len()
    }

    fn get_x(&self) -> Vec<Real> {
        self.dimeratoms
            .get_positions()
            .into_iter()
            .flat_map(|position| [position.x, position.y, position.z])
            .collect()
    }

    fn set_x(&mut self, x: &[Real]) -> Result<()> {
        OptimizerCore::validate_x_len(self.ndofs(), x.len(), "Dimer position")?;
        let positions = x
            .chunks_exact(3)
            .map(|chunk| Vector3::new(chunk[0], chunk[1], chunk[2]))
            .collect::<Vec<_>>();
        self.dimeratoms.set_positions(&positions)
    }

    fn get_gradient(&mut self) -> Result<Vec<Real>> {
        if self.dimeratoms.rotation_required {
            self.dimeratoms.find_eigenmodes(self.calc)?;
        }
        let forces = self.dimeratoms.get_projected_forces(self.calc)?;
        Ok(forces.iter().map(|force| -*force).collect())
    }

    fn get_value(&mut self) -> Result<Real> {
        self.dimeratoms.potential_energy(self.calc)
    }

    fn converged(&self, gradient: &[Real], fmax: Real) -> bool {
        OptimizerCore::max_gradient_norm(self, gradient) < fmax && self.dimeratoms.curvature() < 0.0
    }
}

fn array_to_vectors(array: &Array2<Real>) -> Vec<Vector3<Real>> {
    (0..array.nrows())
        .map(|row| Vector3::new(array[[row, 0]], array[[row, 1]], array[[row, 2]]))
        .collect()
}

fn vectors_to_array(vectors: &[Vector3<Real>]) -> Array2<Real> {
    let mut array = Array2::<Real>::zeros((vectors.len(), 3));
    for (row, vector) in vectors.iter().enumerate() {
        array[[row, 0]] = vector.x;
        array[[row, 1]] = vector.y;
        array[[row, 2]] = vector.z;
    }
    array
}

fn mode_norm(mode: &[Vector3<Real>]) -> Real {
    mode_dot(mode, mode).sqrt()
}

fn mode_dot(left: &[Vector3<Real>], right: &[Vector3<Real>]) -> Real {
    left.iter()
        .zip(right.iter())
        .map(|(lvalue, rvalue)| lvalue.dot(rvalue))
        .sum()
}

fn normalize_mode(mut mode: Vec<Vector3<Real>>) -> Vec<Vector3<Real>> {
    let norm = mode_norm(&mode);
    if norm > 0.0 {
        for value in &mut mode {
            *value /= norm;
        }
    }
    mode
}

fn scale_mode(mode: &[Vector3<Real>], scale: Real) -> Vec<Vector3<Real>> {
    mode.iter().map(|value| value * scale).collect()
}

fn add_modes(left: &[Vector3<Real>], right: &[Vector3<Real>]) -> Vec<Vector3<Real>> {
    left.iter()
        .zip(right.iter())
        .map(|(lvalue, rvalue)| lvalue + rvalue)
        .collect()
}

fn sub_modes(left: &[Vector3<Real>], right: &[Vector3<Real>]) -> Vec<Vector3<Real>> {
    left.iter()
        .zip(right.iter())
        .map(|(lvalue, rvalue)| lvalue - rvalue)
        .collect()
}

fn parallel_mode(vector: &[Vector3<Real>], base: &[Vector3<Real>]) -> Vec<Vector3<Real>> {
    scale_mode(base, mode_dot(vector, base))
}

fn perpendicular_mode(vector: &[Vector3<Real>], base: &[Vector3<Real>]) -> Vec<Vector3<Real>> {
    sub_modes(vector, &parallel_mode(vector, base))
}

fn rotate_modes(
    v1: &[Vector3<Real>],
    v2: &[Vector3<Real>],
    angle: Real,
) -> (Vec<Vector3<Real>>, Vec<Vector3<Real>>) {
    let c = angle.cos();
    let s = angle.sin();
    let raw_v1 = add_modes(&scale_mode(v1, c), &scale_mode(v2, s));
    let raw_v2 = sub_modes(&scale_mode(v2, c), &scale_mode(v1, s));
    (
        scale_mode(&normalize_mode(raw_v1), mode_norm(v1)),
        scale_mode(&normalize_mode(raw_v2), mode_norm(v2)),
    )
}

fn parallel_array(array: &Array2<Real>, mode: &[Vector3<Real>]) -> Array2<Real> {
    let vectors = array_to_vectors(array);
    vectors_to_array(&parallel_mode(&vectors, mode))
}

fn scale_array(array: &Array2<Real>, scale: Real) -> Array2<Real> {
    array.mapv(|value| value * scale)
}

fn add_array_scaled(target: &mut Array2<Real>, values: &Array2<Real>, scale: Real) {
    for row in 0..target.nrows() {
        for col in 0..target.ncols() {
            target[[row, col]] += scale * values[[row, col]];
        }
    }
}
