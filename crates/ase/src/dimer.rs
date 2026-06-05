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
    extrapolate_forces: bool,
    order: usize,
    forcecalls: usize,
    rotcount: usize,
    optcount: usize,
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
            extrapolate_forces: false,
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

    pub fn with_extrapolate_forces(mut self, value: bool) -> Self {
        self.extrapolate_forces = value;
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

#[derive(Debug, Clone)]
pub struct MinModeAtoms {
    atoms: Atoms,
    atoms0: Atoms,
    control: DimerControl,
    eigenmodes: Vec<Vec<Vector3<Real>>>,
    curvatures: Vec<Real>,
    minmode_init: bool,
    forces0: Option<Array2<Real>>,
    energy0: Real,
    rotation_required: bool,
}

impl MinModeAtoms {
    pub fn new(atoms: Atoms, control: DimerControl) -> Self {
        let order = control.order.max(1);
        Self {
            atoms0: atoms.clone(),
            atoms,
            control,
            eigenmodes: Vec::new(),
            curvatures: vec![100.0; order],
            minmode_init: true,
            forces0: None,
            energy0: Real::NAN,
            rotation_required: true,
        }
    }

    pub fn with_eigenmode(mut self, eigenmode: Vec<Vector3<Real>>) -> Self {
        self.eigenmodes = vec![normalize_mode(eigenmode)];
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
            self.energy0 = Real::NAN;
            self.rotation_required = true;
        }
        Ok(())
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
            let forces = self.atoms.get_forces(calc)?;
            self.control.forcecalls += 1;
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
            self.eigenmodes = self
                .eigenmodes
                .drain(..)
                .map(normalize_mode)
                .collect::<Vec<_>>();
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
        if mode_norm(&displacement) > 0.0 {
            self.eigenmodes = vec![normalize_mode(displacement)];
            self.minmode_init = false;
            return Ok(());
        }
        Err(Error::InvalidInput(
            "Dimer initial eigenmode requires a supplied eigenmode or displacement".to_string(),
        ))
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
        if dimeratoms.eigenmodes.is_empty() {
            dimeratoms.initialize_eigenmodes()?;
        }
        let mut search = DimerSearchState::new(dimeratoms, calc)?;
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
    fn new(dimeratoms: &'a mut MinModeAtoms, calc: &'a mut C) -> Result<Self> {
        let pos0 = dimeratoms.get_positions();
        let forces0_array = dimeratoms.real_forces_at(calc, None)?;
        let forces0 = array_to_vectors(&forces0_array);
        let eigenmode = dimeratoms.eigenmode().to_vec();
        let mut state = Self {
            dimeratoms,
            calc,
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
        self.pos1 = add_modes(&self.pos0, &scale_mode(&self.eigenmode, dr));
        self.pos2 = add_modes(&self.pos0, &scale_mode(&self.eigenmode, -dr));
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
        scale_mode(
            &perpendicular_mode(&sub_modes(&self.forces1, &self.forces2), &self.eigenmode),
            1.0 / (2.0 * self.dimeratoms.control.dimer_separation),
        )
    }

    fn update_eigenmode(&mut self, eigenmode: Vec<Vector3<Real>>) {
        self.eigenmode = normalize_mode(eigenmode);
        self.update_virtual_positions();
        self.dimeratoms.control.rotcount += 1;
    }

    fn finish(self) -> Result<()> {
        self.dimeratoms.set_positions_internal(&self.pos0, false)?;
        self.dimeratoms.set_eigenmode(self.eigenmode, 1);
        self.dimeratoms.set_curvature(self.curvature, 1);
        self.dimeratoms.rotation_required = false;
        self.dimeratoms.control.optcount += 1;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct MinModeTranslate {
    cg_init: bool,
    direction_old: Option<Vec<Vector3<Real>>>,
    cg_direction: Option<Vec<Vector3<Real>>>,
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

    pub fn step<C: Calculator>(
        &mut self,
        dimeratoms: &mut MinModeAtoms,
        calc: &mut C,
    ) -> Result<()> {
        if dimeratoms.rotation_required {
            DimerEigenmodeSearch::new().converge_to_eigenmode(dimeratoms, calc)?;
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
            DimerEigenmodeSearch::new().converge_to_eigenmode(self.dimeratoms, self.calc)?;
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
