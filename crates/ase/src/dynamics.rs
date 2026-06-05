use crate::trajectory::TrajectoryWriter;
use crate::{Atoms, Calculator, Error, Result};
use mctc::env::Real;
use mctc::io::PeriodicBoundary;
use nalgebra::Vector3;
use ndarray::Array2;

const FS_TO_AU: Real = 1.0 / 0.024_188_843_265_05;
const KB_HARTREE_PER_K: Real = 3.166_811_563_455_607e-6;
const HARTREE_TO_EV: Real = 27.211_386_245_988;
const BOHR_TO_ANGSTROM: Real = 0.529_177_210_92;
const EV_PER_ANGSTROM3_TO_HA_PER_BOHR3: Real =
    BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM / HARTREE_TO_EV;
const ANGSTROM3_PER_EV_TO_BOHR3_PER_HA: Real =
    HARTREE_TO_EV / (BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DynamicsMode {
    VelocityVerlet,
    NvtBerendsen,
    NptBerendsen,
    Langevin,
    Andersen,
}

#[derive(Debug, Clone)]
pub struct MolecularDynamics {
    mode: DynamicsMode,
    timestep_fs: Real,
    steps: usize,
    temperature_k: Real,
    taut_fs: Real,
    taup_fs: Real,
    pressure_ha_per_bohr3: Real,
    compressibility_bohr3_per_ha: Option<Real>,
    friction_per_fs: Real,
    andersen_probability: Real,
    fix_com: bool,
    seed: u64,
    frame_interval: usize,
    store_frames: bool,
}

pub type VelocityVerlet = MolecularDynamics;

#[derive(Debug, Clone)]
pub struct MdFrame {
    pub step: usize,
    pub time_fs: Real,
    pub potential_energy: Real,
    pub kinetic_energy: Real,
    pub total_energy: Real,
    pub temperature_k: Real,
    pub atoms: Atoms,
}

#[derive(Debug, Clone)]
pub struct MolecularDynamicsResult {
    pub steps: usize,
    pub final_energy: Real,
    pub final_kinetic_energy: Real,
    pub final_temperature_k: Real,
    pub frames: Vec<MdFrame>,
}

#[derive(Debug, Clone)]
struct MdRng {
    state: u64,
}

impl MdRng {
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
        let value = ((self.next_u64() >> 11) as Real) * SCALE;
        value.clamp(Real::MIN_POSITIVE, 1.0 - Real::EPSILON)
    }

    fn standard_normal(&mut self) -> Real {
        let u1 = self.uniform();
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

impl MolecularDynamics {
    pub fn velocity_verlet() -> Self {
        Self {
            mode: DynamicsMode::VelocityVerlet,
            timestep_fs: 1.0,
            steps: 50,
            temperature_k: 300.0,
            taut_fs: 100.0,
            taup_fs: 1000.0,
            pressure_ha_per_bohr3: 0.0,
            compressibility_bohr3_per_ha: None,
            friction_per_fs: 0.01,
            andersen_probability: 0.01,
            fix_com: false,
            seed: 1,
            frame_interval: 1,
            store_frames: true,
        }
    }

    pub fn nvt_berendsen() -> Self {
        Self {
            mode: DynamicsMode::NvtBerendsen,
            fix_com: true,
            ..Self::velocity_verlet()
        }
    }

    pub fn npt_berendsen() -> Self {
        Self {
            mode: DynamicsMode::NptBerendsen,
            fix_com: true,
            ..Self::velocity_verlet()
        }
    }

    pub fn langevin() -> Self {
        Self {
            mode: DynamicsMode::Langevin,
            fix_com: true,
            ..Self::velocity_verlet()
        }
    }

    pub fn andersen() -> Self {
        Self {
            mode: DynamicsMode::Andersen,
            fix_com: true,
            ..Self::velocity_verlet()
        }
    }

    pub fn with_timestep_fs(mut self, timestep_fs: Real) -> Self {
        self.timestep_fs = timestep_fs;
        self
    }

    pub fn with_steps(mut self, steps: usize) -> Self {
        self.steps = steps;
        self
    }

    pub fn with_temperature_k(mut self, temperature_k: Real) -> Self {
        self.temperature_k = temperature_k;
        self
    }

    pub fn with_taut_fs(mut self, taut_fs: Real) -> Self {
        self.taut_fs = taut_fs;
        self
    }

    pub fn with_taup_fs(mut self, taup_fs: Real) -> Self {
        self.taup_fs = taup_fs;
        self
    }

    pub fn with_pressure_ev_per_angstrom3(mut self, pressure: Real) -> Self {
        self.pressure_ha_per_bohr3 = pressure * EV_PER_ANGSTROM3_TO_HA_PER_BOHR3;
        self
    }

    pub fn with_pressure_ha_per_bohr3(mut self, pressure: Real) -> Self {
        self.pressure_ha_per_bohr3 = pressure;
        self
    }

    pub fn with_compressibility_angstrom3_per_ev(mut self, compressibility: Real) -> Self {
        self.compressibility_bohr3_per_ha =
            Some(compressibility * ANGSTROM3_PER_EV_TO_BOHR3_PER_HA);
        self
    }

    pub fn with_compressibility_bohr3_per_ha(mut self, compressibility: Real) -> Self {
        self.compressibility_bohr3_per_ha = Some(compressibility);
        self
    }

    pub fn with_friction_per_fs(mut self, friction_per_fs: Real) -> Self {
        self.friction_per_fs = friction_per_fs;
        self
    }

    pub fn with_andersen_probability(mut self, andersen_probability: Real) -> Self {
        self.andersen_probability = andersen_probability;
        self
    }

    pub fn with_fix_com(mut self, fix_com: bool) -> Self {
        self.fix_com = fix_com;
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn with_frame_interval(mut self, frame_interval: usize) -> Self {
        self.frame_interval = frame_interval;
        self
    }

    pub fn with_store_frames(mut self, store_frames: bool) -> Self {
        self.store_frames = store_frames;
        self
    }

    pub fn run<C: Calculator + ?Sized>(
        &self,
        atoms: &mut Atoms,
        calc: &mut C,
    ) -> Result<MolecularDynamicsResult> {
        self.run_with_writer(atoms, calc, None::<&mut crate::XyzTrajectory>)
    }

    pub fn run_with_writer<C, W>(
        &self,
        atoms: &mut Atoms,
        calc: &mut C,
        mut writer: Option<W>,
    ) -> Result<MolecularDynamicsResult>
    where
        C: Calculator + ?Sized,
        W: TrajectoryWriter,
    {
        self.validate(atoms)?;

        let mut rng = MdRng::new(self.seed);
        let dt = self.timestep_fs * FS_TO_AU;
        let mut frames = if self.store_frames {
            Vec::with_capacity(self.steps / self.frame_interval.max(1) + 1)
        } else {
            Vec::new()
        };
        let mut final_energy = 0.0;
        let mut final_kinetic = 0.0;
        let mut final_temperature = 0.0;

        for step in 0..self.steps {
            let step_number = step + 1;
            match self.mode {
                DynamicsMode::VelocityVerlet => self.velocity_verlet_step(atoms, calc, dt)?,
                DynamicsMode::NvtBerendsen => {
                    self.scale_berendsen_velocities(atoms, dt)?;
                    self.velocity_verlet_step(atoms, calc, dt)?;
                }
                DynamicsMode::NptBerendsen => {
                    self.scale_berendsen_velocities(atoms, dt)?;
                    self.scale_berendsen_cell(atoms, calc)?;
                    self.velocity_verlet_step(atoms, calc, dt)?;
                }
                DynamicsMode::Langevin => self.langevin_step(atoms, calc, dt, &mut rng)?,
                DynamicsMode::Andersen => self.andersen_step(atoms, calc, dt, &mut rng)?,
            }

            let frame_due = step_number % self.frame_interval == 0;
            let should_store = self.store_frames && frame_due;
            let should_write = writer.is_some() && frame_due;
            let is_final = step_number == self.steps;
            if should_store || should_write || is_final {
                let kinetic = atoms.kinetic_energy();
                let potential = atoms.get_potential_energy(calc)?;
                let temperature = atoms.temperature_k();
                final_energy = potential;
                final_kinetic = kinetic;
                final_temperature = temperature;
                if should_store || should_write {
                    let frame = MdFrame {
                        step: step_number,
                        time_fs: step_number as Real * self.timestep_fs,
                        potential_energy: potential,
                        kinetic_energy: kinetic,
                        total_energy: potential + kinetic,
                        temperature_k: temperature,
                        atoms: atoms.clone(),
                    };
                    if let Some(writer) = writer.as_mut() {
                        writer.write_frame(&frame)?;
                    }
                    if should_store {
                        frames.push(frame);
                    }
                }
            }
        }

        Ok(MolecularDynamicsResult {
            steps: self.steps,
            final_energy,
            final_kinetic_energy: final_kinetic,
            final_temperature_k: final_temperature,
            frames,
        })
    }

    fn validate(&self, atoms: &Atoms) -> Result<()> {
        if self.timestep_fs <= 0.0 {
            return Err(Error::InvalidInput(
                "MD timestep must be positive".to_string(),
            ));
        }
        if self.steps == 0 {
            return Err(Error::InvalidInput(
                "MD step count must be positive".to_string(),
            ));
        }
        if self.frame_interval == 0 {
            return Err(Error::InvalidInput(
                "MD frame interval must be positive".to_string(),
            ));
        }
        if self.temperature_k <= 0.0 {
            return Err(Error::InvalidInput(
                "MD temperature must be positive".to_string(),
            ));
        }
        match self.mode {
            DynamicsMode::NvtBerendsen | DynamicsMode::NptBerendsen if self.taut_fs <= 0.0 => {
                return Err(Error::InvalidInput(
                    "Berendsen thermostat time constant must be positive".to_string(),
                ))
            }
            _ => {}
        }
        if self.mode == DynamicsMode::NptBerendsen {
            if atoms.pbc() == PeriodicBoundary::None || atoms.cell().is_none() {
                return Err(Error::InvalidInput(
                    "NPT Berendsen MD requires a periodic cell".to_string(),
                ));
            }
            if self.taup_fs <= 0.0 {
                return Err(Error::InvalidInput(
                    "Berendsen barostat time constant must be positive".to_string(),
                ));
            }
            let Some(compressibility) = self.compressibility_bohr3_per_ha else {
                return Err(Error::InvalidInput(
                    "NPT Berendsen MD requires compressibility".to_string(),
                ));
            };
            if compressibility <= 0.0 {
                return Err(Error::InvalidInput(
                    "NPT Berendsen compressibility must be positive".to_string(),
                ));
            }
        }
        if self.mode == DynamicsMode::Langevin && self.friction_per_fs <= 0.0 {
            return Err(Error::InvalidInput(
                "Langevin friction must be positive".to_string(),
            ));
        }
        if self.mode == DynamicsMode::Andersen && !(0.0..=1.0).contains(&self.andersen_probability)
        {
            return Err(Error::InvalidInput(
                "Andersen probability must be in [0, 1]".to_string(),
            ));
        }
        Ok(())
    }

    fn velocity_verlet_step<C: Calculator + ?Sized>(
        &self,
        atoms: &mut Atoms,
        calc: &mut C,
        dt: Real,
    ) -> Result<()> {
        let masses = atoms.masses_me();
        let forces = atoms.get_forces(calc)?;
        let mut velocities = atoms.velocities().clone();
        for iat in 0..atoms.len() {
            velocities[iat].x += 0.5 * dt * forces[[iat, 0]] / masses[iat];
            velocities[iat].y += 0.5 * dt * forces[[iat, 1]] / masses[iat];
            velocities[iat].z += 0.5 * dt * forces[[iat, 2]] / masses[iat];
        }

        let old_positions = atoms.positions().clone();
        let trial_positions = old_positions
            .iter()
            .zip(velocities.iter())
            .map(|(position, velocity)| position + velocity * dt)
            .collect::<Vec<_>>();
        atoms.set_positions_points_bohr(trial_positions)?;
        for iat in 0..atoms.len() {
            velocities[iat] = (atoms.positions()[iat] - old_positions[iat]) / dt;
        }
        atoms.set_velocity_vectors_bohr_per_au(&velocities)?;

        let next_forces = atoms.get_forces(calc)?;
        let mut velocities = atoms.velocities().clone();
        for iat in 0..atoms.len() {
            velocities[iat].x += 0.5 * dt * next_forces[[iat, 0]] / masses[iat];
            velocities[iat].y += 0.5 * dt * next_forces[[iat, 1]] / masses[iat];
            velocities[iat].z += 0.5 * dt * next_forces[[iat, 2]] / masses[iat];
        }
        atoms.set_velocity_vectors_bohr_per_au(&velocities)?;
        Ok(())
    }

    fn scale_berendsen_velocities(&self, atoms: &mut Atoms, dt: Real) -> Result<()> {
        let old_temperature = atoms.temperature_k();
        if old_temperature <= 0.0 {
            return Ok(());
        }
        let taut = self.taut_fs * FS_TO_AU;
        let scale = (1.0 + (self.temperature_k / old_temperature - 1.0) * dt / taut)
            .sqrt()
            .clamp(0.9, 1.1);
        for velocity in atoms.velocities_mut() {
            *velocity *= scale;
        }
        if self.fix_com {
            atoms.remove_center_of_mass_velocity();
        }
        atoms.zero_fixed_velocities();
        Ok(())
    }

    fn scale_berendsen_cell<C: Calculator + ?Sized>(
        &self,
        atoms: &mut Atoms,
        calc: &mut C,
    ) -> Result<()> {
        let stress = atoms.get_stress(calc)?;
        let old_pressure = pressure_from_stress(&stress)? + ideal_gas_pressure(atoms);
        let compressibility = self
            .compressibility_bohr3_per_ha
            .expect("NPT settings were validated");
        let scale = 1.0
            - (self.timestep_fs / self.taup_fs)
                * compressibility
                * (self.pressure_ha_per_bohr3 - old_pressure)
                / 3.0;
        if !scale.is_finite() || scale <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "Berendsen cell scale is invalid: {scale}"
            )));
        }
        let cell = atoms
            .cell()
            .copied()
            .ok_or_else(|| Error::InvalidInput("NPT Berendsen requires a cell".to_string()))?;
        atoms.set_cell_scaled(cell * scale, atoms.pbc(), true)?;
        Ok(())
    }

    fn langevin_step<C: Calculator + ?Sized>(
        &self,
        atoms: &mut Atoms,
        calc: &mut C,
        dt: Real,
        rng: &mut MdRng,
    ) -> Result<()> {
        let natoms = atoms.len();
        let masses = atoms.masses_me();
        let forces = atoms.get_forces(calc)?;
        let friction = self.friction_per_fs / FS_TO_AU;
        let kt = KB_HARTREE_PER_K * self.temperature_k;
        let mut velocities = atoms.velocities().clone();
        let mut rnd_pos = vec![Vector3::zeros(); natoms];
        let mut rnd_vel = vec![Vector3::zeros(); natoms];
        let xi = (0..natoms).map(|_| random_vector(rng)).collect::<Vec<_>>();
        let eta = (0..natoms).map(|_| random_vector(rng)).collect::<Vec<_>>();

        for iat in 0..natoms {
            let sigma = (2.0 * kt * friction / masses[iat]).sqrt();
            let c1 = dt / 2.0 - dt * dt * friction / 8.0;
            let c2 = dt * friction / 2.0 - dt * dt * friction * friction / 8.0;
            let c3 = dt.sqrt() * sigma / 2.0 - dt.powf(1.5) * friction * sigma / 8.0;
            let c5 = dt.powf(1.5) * sigma / (2.0 * 3.0_f64.sqrt());
            let c4 = friction * c5 / 2.0;
            rnd_pos[iat] = eta[iat] * c5;
            rnd_vel[iat] = xi[iat] * c3 - eta[iat] * c4;

            velocities[iat].x +=
                c1 * forces[[iat, 0]] / masses[iat] - c2 * velocities[iat].x + rnd_vel[iat].x;
            velocities[iat].y +=
                c1 * forces[[iat, 1]] / masses[iat] - c2 * velocities[iat].y + rnd_vel[iat].y;
            velocities[iat].z +=
                c1 * forces[[iat, 2]] / masses[iat] - c2 * velocities[iat].z + rnd_vel[iat].z;
        }

        if self.fix_com {
            remove_random_center_of_mass(atoms, &mut rnd_pos, &mut rnd_vel);
        }

        let old_positions = atoms.positions().clone();
        let trial_positions = old_positions
            .iter()
            .zip(velocities.iter())
            .zip(rnd_pos.iter())
            .map(|((position, velocity), random_position)| {
                position + velocity * dt + random_position
            })
            .collect::<Vec<_>>();
        atoms.set_positions_points_bohr(trial_positions)?;
        for iat in 0..natoms {
            velocities[iat] = (atoms.positions()[iat] - old_positions[iat] - rnd_pos[iat]) / dt;
        }

        let next_forces = atoms.get_forces(calc)?;
        for iat in 0..natoms {
            let c1 = dt / 2.0 - dt * dt * friction / 8.0;
            let c2 = dt * friction / 2.0 - dt * dt * friction * friction / 8.0;
            velocities[iat].x +=
                c1 * next_forces[[iat, 0]] / masses[iat] - c2 * velocities[iat].x + rnd_vel[iat].x;
            velocities[iat].y +=
                c1 * next_forces[[iat, 1]] / masses[iat] - c2 * velocities[iat].y + rnd_vel[iat].y;
            velocities[iat].z +=
                c1 * next_forces[[iat, 2]] / masses[iat] - c2 * velocities[iat].z + rnd_vel[iat].z;
        }
        atoms.set_velocity_vectors_bohr_per_au(&velocities)?;
        if self.fix_com {
            atoms.remove_center_of_mass_velocity();
        }
        Ok(())
    }

    fn andersen_step<C: Calculator + ?Sized>(
        &self,
        atoms: &mut Atoms,
        calc: &mut C,
        dt: Real,
        rng: &mut MdRng,
    ) -> Result<()> {
        let masses = atoms.masses_me();
        let kt = KB_HARTREE_PER_K * self.temperature_k;
        let forces = atoms.get_forces(calc)?;
        let mut velocities = atoms.velocities().clone();
        let random_x = (0..atoms.len())
            .map(|_| random_uniform_vector(rng))
            .collect::<Vec<_>>();
        let random_y = (0..atoms.len())
            .map(|_| random_uniform_vector(rng))
            .collect::<Vec<_>>();
        let andersen_chance = (0..atoms.len())
            .map(|_| random_uniform_vector(rng))
            .collect::<Vec<_>>();

        for iat in 0..atoms.len() {
            velocities[iat].x += 0.5 * dt * forces[[iat, 0]] / masses[iat];
            velocities[iat].y += 0.5 * dt * forces[[iat, 1]] / masses[iat];
            velocities[iat].z += 0.5 * dt * forces[[iat, 2]] / masses[iat];
            let width = (kt / masses[iat]).sqrt();
            let random_velocity = Vector3::new(
                boltzmann_random(width, random_x[iat].x, random_y[iat].x),
                boltzmann_random(width, random_x[iat].y, random_y[iat].y),
                boltzmann_random(width, random_x[iat].z, random_y[iat].z),
            );
            if andersen_chance[iat].x <= self.andersen_probability {
                velocities[iat].x = random_velocity.x;
            }
            if andersen_chance[iat].y <= self.andersen_probability {
                velocities[iat].y = random_velocity.y;
            }
            if andersen_chance[iat].z <= self.andersen_probability {
                velocities[iat].z = random_velocity.z;
            }
        }
        if self.fix_com {
            remove_center_of_mass_from_velocities(&mut velocities, &masses);
        }

        let old_positions = atoms.positions().clone();
        let trial_positions = old_positions
            .iter()
            .zip(velocities.iter())
            .map(|(position, velocity)| position + velocity * dt)
            .collect::<Vec<_>>();
        atoms.set_positions_points_bohr(trial_positions)?;
        for iat in 0..atoms.len() {
            velocities[iat] = (atoms.positions()[iat] - old_positions[iat]) / dt;
        }

        let next_forces = atoms.get_forces(calc)?;
        for iat in 0..atoms.len() {
            velocities[iat].x += 0.5 * dt * next_forces[[iat, 0]] / masses[iat];
            velocities[iat].y += 0.5 * dt * next_forces[[iat, 1]] / masses[iat];
            velocities[iat].z += 0.5 * dt * next_forces[[iat, 2]] / masses[iat];
        }
        if self.fix_com {
            remove_center_of_mass_from_velocities(&mut velocities, &masses);
        }
        atoms.set_velocity_vectors_bohr_per_au(&velocities)?;
        Ok(())
    }
}

fn pressure_from_stress(stress: &Array2<Real>) -> Result<Real> {
    if stress.shape() != [3, 3] {
        return Err(Error::InvalidInput(format!(
            "expected 3x3 stress tensor, got {:?}",
            stress.shape()
        )));
    }
    Ok(-(stress[[0, 0]] + stress[[1, 1]] + stress[[2, 2]]) / 3.0)
}

fn ideal_gas_pressure(atoms: &Atoms) -> Real {
    let Some(cell) = atoms.cell() else {
        return 0.0;
    };
    let volume = cell.determinant().abs();
    if volume <= 0.0 {
        return 0.0;
    }
    2.0 * atoms.kinetic_energy() / (3.0 * volume)
}

fn random_vector(rng: &mut MdRng) -> Vector3<Real> {
    Vector3::new(
        rng.standard_normal(),
        rng.standard_normal(),
        rng.standard_normal(),
    )
}

fn random_uniform_vector(rng: &mut MdRng) -> Vector3<Real> {
    Vector3::new(rng.uniform(), rng.uniform(), rng.uniform())
}

fn boltzmann_random(width: Real, x: Real, y: Real) -> Real {
    width * (2.0 * std::f64::consts::PI * x).cos() * (-2.0 * (1.0 - y).ln()).sqrt()
}

fn remove_random_center_of_mass(
    atoms: &Atoms,
    rnd_pos: &mut [Vector3<Real>],
    rnd_vel: &mut [Vector3<Real>],
) {
    let natoms = atoms.len();
    if natoms <= 1 {
        return;
    }
    let factor = (natoms as Real / (natoms as Real - 1.0)).sqrt();
    let pos_mean = rnd_pos.iter().copied().sum::<Vector3<Real>>() / natoms as Real;
    for random_position in rnd_pos.iter_mut() {
        *random_position = (*random_position - pos_mean) * factor;
    }

    let masses = atoms.masses_me();
    let momentum_sum = rnd_vel
        .iter()
        .zip(masses.iter())
        .map(|(velocity, mass)| velocity * *mass)
        .sum::<Vector3<Real>>();
    for (velocity, mass) in rnd_vel.iter_mut().zip(masses.iter()) {
        *velocity = (*velocity - momentum_sum / (*mass * natoms as Real)) * factor;
    }
}

fn remove_center_of_mass_from_velocities(velocities: &mut [Vector3<Real>], masses: &[Real]) {
    let total_mass = masses.iter().sum::<Real>();
    if total_mass <= 0.0 {
        return;
    }
    let com = velocities
        .iter()
        .zip(masses.iter())
        .map(|(velocity, mass)| velocity * *mass)
        .sum::<Vector3<Real>>()
        / total_mass;
    for velocity in velocities {
        *velocity -= com;
    }
}
