use crate::trajectory::TrajectoryWriter;
use crate::{Atoms, Calculator, Error, Result};
use mctc::env::Real;
use mctc::io::PeriodicBoundary;
use nalgebra::{Matrix3, Point3, SymmetricEigen, Vector3};
use ndarray::Array2;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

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
    Bussi,
    NoseHooverChainNvt,
    IsotropicMtkNpt,
    MtkNpt,
    MaskedMtkNpt,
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
    tchain: usize,
    pchain: usize,
    tloop: usize,
    ploop: usize,
    mtk_mask: Option<[bool; 3]>,
    fix_com: bool,
    seed: u64,
    frame_interval: usize,
    store_frames: bool,
    log_path: Option<PathBuf>,
}

pub type VelocityVerlet = MolecularDynamics;

#[derive(Debug, Clone)]
struct DynamicsState {
    rng: MdRng,
    kind: DynamicsStateKind,
    masses: Vec<Real>,
}

#[derive(Debug, Clone)]
enum DynamicsStateKind {
    None,
    Bussi(BussiState),
    NoseHooverChainNvt(NoseHooverChainThermostat),
    IsotropicMtkNpt(IsotropicMtkState),
    MtkNpt(MtkState),
}

#[derive(Debug, Clone)]
struct BussiState {
    ndof: usize,
    target_kinetic_energy: Real,
    exp_term: Real,
    transferred_energy: Real,
}

#[derive(Debug, Clone)]
struct NoseHooverChainThermostat {
    num_atoms: usize,
    masses: Vec<Real>,
    kt: Real,
    q: Vec<Real>,
    eta: Vec<Real>,
    p_eta: Vec<Real>,
    tloop: usize,
}

#[derive(Debug, Clone)]
struct IsotropicMtkState {
    thermostat: NoseHooverChainThermostat,
    barostat: IsotropicMtkBarostat,
    pressure: Real,
    cell0: Matrix3<Real>,
    volume0: Real,
    eps: Real,
    p_eps: Real,
}

#[derive(Debug, Clone)]
struct IsotropicMtkBarostat {
    num_atoms: usize,
    kt: Real,
    w: Real,
    r: Vec<Real>,
    xi: Vec<Real>,
    p_xi: Vec<Real>,
    ploop: usize,
}

#[derive(Debug, Clone)]
struct MtkState {
    thermostat: NoseHooverChainThermostat,
    barostat: MtkBarostat,
    pressure: Real,
    cell_state: MtkCellState,
}

#[derive(Debug, Clone)]
enum MtkCellState {
    Full {
        p_g: Matrix3<Real>,
    },
    Masked {
        basis: [Vector3<Real>; 3],
        p_c: Vector3<Real>,
        mask: [bool; 3],
    },
}

#[derive(Debug, Clone)]
struct MtkBarostat {
    num_atoms: usize,
    cell_dof: usize,
    kt: Real,
    w: Real,
    r: Vec<Real>,
    xi: Vec<Real>,
    p_xi: Vec<Real>,
    ploop: usize,
}

const FOURTH_ORDER_COEFFS: [Real; 3] = [
    1.351_207_191_959_657_8,
    -1.702_414_383_919_315_3,
    1.351_207_191_959_657_8,
];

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
    pub trace: Vec<MdTraceEntry>,
    pub restart: MolecularDynamicsRestart,
}

#[derive(Debug, Clone)]
pub struct MdTraceEntry {
    pub step: usize,
    pub time_fs: Real,
    pub potential_energy: Real,
    pub kinetic_energy: Real,
    pub total_energy: Real,
    pub temperature_k: Real,
    pub cell: Option<[[Real; 3]; 3]>,
}

#[derive(Debug, Clone)]
pub struct MolecularDynamicsRestart {
    pub step: usize,
    pub atoms: Atoms,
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

    fn chi_square(&mut self, ndof: usize) -> Real {
        (0..ndof)
            .map(|_| {
                let noise = self.standard_normal();
                noise * noise
            })
            .sum()
    }
}

impl DynamicsState {
    fn new(settings: &MolecularDynamics, atoms: &Atoms, dt: Real) -> Result<Self> {
        let masses = atoms.masses_me();
        let kind = match settings.mode {
            DynamicsMode::Bussi => {
                DynamicsStateKind::Bussi(BussiState::new(settings, atoms, &masses, dt)?)
            }
            DynamicsMode::NoseHooverChainNvt => {
                DynamicsStateKind::NoseHooverChainNvt(NoseHooverChainThermostat::new(
                    atoms.len(),
                    &masses,
                    settings.temperature_k,
                    settings.taut_fs,
                    settings.tchain,
                    settings.tloop,
                )?)
            }
            DynamicsMode::IsotropicMtkNpt => DynamicsStateKind::IsotropicMtkNpt(
                IsotropicMtkState::new(settings, atoms, &masses)?,
            ),
            DynamicsMode::MtkNpt | DynamicsMode::MaskedMtkNpt => {
                DynamicsStateKind::MtkNpt(MtkState::new(settings, atoms, &masses)?)
            }
            _ => DynamicsStateKind::None,
        };
        Ok(Self {
            rng: MdRng::new(settings.seed),
            kind,
            masses,
        })
    }
}

impl NoseHooverChainThermostat {
    fn new(
        natoms: usize,
        masses: &[Real],
        temperature_k: Real,
        tdamp_fs: Real,
        tchain: usize,
        tloop: usize,
    ) -> Result<Self> {
        if tchain == 0 {
            return Err(Error::InvalidInput(
                "thermostat chain length must be at least 1".to_string(),
            ));
        }
        if tloop == 0 {
            return Err(Error::InvalidInput(
                "thermostat loop count must be at least 1".to_string(),
            ));
        }
        let kt = KB_HARTREE_PER_K * temperature_k;
        let tdamp = tdamp_fs * FS_TO_AU;
        let mut q = vec![kt * tdamp * tdamp; tchain];
        q[0] *= 3.0 * natoms as Real;
        Ok(Self {
            num_atoms: natoms,
            masses: masses.to_vec(),
            kt,
            q,
            eta: vec![0.0; tchain],
            p_eta: vec![0.0; tchain],
            tloop,
        })
    }

    fn integrate_nhc(&mut self, momenta: &mut [Vector3<Real>], delta: Real) {
        for _ in 0..self.tloop {
            for coeff in FOURTH_ORDER_COEFFS {
                self.integrate_nhc_loop(momenta, coeff * delta / self.tloop as Real);
            }
        }
    }

    #[allow(dead_code)]
    fn thermostat_energy(&self) -> Real {
        let mut energy = 3.0 * self.num_atoms as Real * self.kt * self.eta[0];
        energy += self
            .eta
            .iter()
            .skip(1)
            .map(|eta| self.kt * *eta)
            .sum::<Real>();
        energy += self
            .p_eta
            .iter()
            .zip(self.q.iter())
            .map(|(p_eta, q)| 0.5 * p_eta * p_eta / q)
            .sum::<Real>();
        energy
    }

    fn integrate_nhc_loop(&mut self, momenta: &mut [Vector3<Real>], delta: Real) {
        let delta2 = delta / 2.0;
        let delta4 = delta / 4.0;
        for offset in 0..self.q.len() {
            let index = self.q.len() - offset - 1;
            self.integrate_p_eta_j(momenta, index, delta2, delta4);
        }
        self.integrate_eta(delta);
        self.integrate_nhc_p(momenta, delta);
        for index in 0..self.q.len() {
            self.integrate_p_eta_j(momenta, index, delta2, delta4);
        }
    }

    fn integrate_p_eta_j(
        &mut self,
        momenta: &[Vector3<Real>],
        index: usize,
        delta2: Real,
        delta4: Real,
    ) {
        if index + 1 < self.q.len() {
            self.p_eta[index] *= (-delta4 * self.p_eta[index + 1] / self.q[index + 1]).exp();
        }

        let g_j = if index == 0 {
            kinetic_sum_from_momenta(momenta, &self.masses) - 3.0 * self.num_atoms as Real * self.kt
        } else {
            self.p_eta[index - 1] * self.p_eta[index - 1] / self.q[index - 1] - self.kt
        };
        self.p_eta[index] += delta2 * g_j;

        if index + 1 < self.q.len() {
            self.p_eta[index] *= (-delta4 * self.p_eta[index + 1] / self.q[index + 1]).exp();
        }
    }

    fn integrate_eta(&mut self, delta: Real) {
        for index in 0..self.eta.len() {
            self.eta[index] += delta * self.p_eta[index] / self.q[index];
        }
    }

    fn integrate_nhc_p(&self, momenta: &mut [Vector3<Real>], delta: Real) {
        let scale = (-delta * self.p_eta[0] / self.q[0]).exp();
        for momentum in momenta {
            *momentum *= scale;
        }
    }
}

impl IsotropicMtkState {
    fn new(settings: &MolecularDynamics, atoms: &Atoms, masses: &[Real]) -> Result<Self> {
        if !atoms.constraints().is_empty() {
            return Err(Error::InvalidInput(
                "Current MTK NPT implementation does not support constraints".to_string(),
            ));
        }
        let cell0 = atoms
            .cell()
            .copied()
            .ok_or_else(|| Error::InvalidInput("MTK NPT requires a cell".to_string()))?;
        let volume0 = cell0.determinant().abs();
        if volume0 <= 0.0 {
            return Err(Error::InvalidInput(
                "MTK NPT requires a positive cell volume".to_string(),
            ));
        }
        Ok(Self {
            thermostat: NoseHooverChainThermostat::new(
                atoms.len(),
                masses,
                settings.temperature_k,
                settings.taut_fs,
                settings.tchain,
                settings.tloop,
            )?,
            barostat: IsotropicMtkBarostat::new(
                atoms.len(),
                settings.temperature_k,
                settings.taup_fs,
                settings.pchain,
                settings.ploop,
            )?,
            pressure: settings.pressure_ha_per_bohr3,
            cell0,
            volume0,
            eps: 0.0,
            p_eps: 0.0,
        })
    }

    fn volume(&self) -> Real {
        self.volume0 * (3.0 * self.eps).exp()
    }

    fn cell(&self) -> nalgebra::Matrix3<Real> {
        self.cell0 * self.eps.exp()
    }

    fn update_atoms(
        &self,
        atoms: &mut Atoms,
        positions: &[nalgebra::Point3<Real>],
        momenta: &[Vector3<Real>],
    ) -> Result<()> {
        atoms.set_positions_points_bohr(positions.to_vec())?;
        atoms.set_momenta_with_masses(momenta, &self.thermostat.masses)?;
        atoms.set_cell(self.cell(), atoms.pbc());
        Ok(())
    }

    fn integrate_q(
        &self,
        positions: &mut [nalgebra::Point3<Real>],
        momenta: &[Vector3<Real>],
        delta: Real,
    ) {
        let x = delta * self.p_eps / self.barostat.w;
        let expx = x.exp();
        let rel = exprel(x);
        for iat in 0..positions.len() {
            let mass = self.thermostat.masses[iat];
            positions[iat] = nalgebra::Point3::from(
                positions[iat].coords * expx + momenta[iat] * (delta * rel / mass),
            );
        }
    }

    fn integrate_p<C: Calculator + ?Sized>(
        &self,
        atoms: &mut Atoms,
        calc: &mut C,
        positions: &[nalgebra::Point3<Real>],
        momenta: &mut [Vector3<Real>],
        delta: Real,
    ) -> Result<()> {
        self.update_atoms(atoms, positions, momenta)?;
        let forces = atoms.get_forces(calc)?;
        let x =
            (1.0 + 1.0 / self.barostat.num_atoms as Real) * self.p_eps * delta / self.barostat.w;
        let expx = (-x).exp();
        let rel = exprel(-x);
        for iat in 0..atoms.len() {
            momenta[iat].x = momenta[iat].x * expx + delta * forces[[iat, 0]] * rel;
            momenta[iat].y = momenta[iat].y * expx + delta * forces[[iat, 1]] * rel;
            momenta[iat].z = momenta[iat].z * expx + delta * forces[[iat, 2]] * rel;
        }
        Ok(())
    }

    fn integrate_q_cell(&mut self, delta: Real) {
        self.eps += delta * self.p_eps / self.barostat.w;
    }

    fn integrate_p_cell<C: Calculator + ?Sized>(
        &mut self,
        atoms: &mut Atoms,
        calc: &mut C,
        positions: &[nalgebra::Point3<Real>],
        momenta: &[Vector3<Real>],
        delta: Real,
    ) -> Result<()> {
        self.update_atoms(atoms, positions, momenta)?;
        let stress = atoms.get_stress(calc)?;
        let pressure = pressure_from_stress(&stress)?
            + ideal_gas_pressure_with_masses(atoms, &self.thermostat.masses);
        let kinetic_sum = kinetic_sum_from_momenta(momenta, &self.thermostat.masses)
            / self.barostat.num_atoms as Real;
        let g = 3.0 * self.volume() * (pressure - self.pressure) + kinetic_sum;
        self.p_eps += delta * g;
        Ok(())
    }
}

impl IsotropicMtkBarostat {
    fn new(
        num_atoms: usize,
        temperature_k: Real,
        pdamp_fs: Real,
        pchain: usize,
        ploop: usize,
    ) -> Result<Self> {
        if pchain == 0 {
            return Err(Error::InvalidInput(
                "barostat chain length must be at least 1".to_string(),
            ));
        }
        if ploop == 0 {
            return Err(Error::InvalidInput(
                "barostat loop count must be at least 1".to_string(),
            ));
        }
        let kt = KB_HARTREE_PER_K * temperature_k;
        let pdamp = pdamp_fs * FS_TO_AU;
        let w = (3.0 * num_atoms as Real + 3.0) * kt * pdamp * pdamp;
        let mut r = vec![kt * pdamp * pdamp; pchain];
        r[0] *= 9.0;
        Ok(Self {
            num_atoms,
            kt,
            w,
            r,
            xi: vec![0.0; pchain],
            p_xi: vec![0.0; pchain],
            ploop,
        })
    }

    #[allow(dead_code)]
    fn barostat_energy(&self) -> Real {
        self.p_xi
            .iter()
            .zip(self.r.iter())
            .map(|(p_xi, r)| 0.5 * p_xi * p_xi / r)
            .sum::<Real>()
            + self.kt * self.xi.iter().sum::<Real>()
    }

    fn integrate_nhc_baro(&mut self, mut p_eps: Real, delta: Real) -> Real {
        for _ in 0..self.ploop {
            for coeff in FOURTH_ORDER_COEFFS {
                p_eps = self.integrate_nhc_baro_loop(p_eps, coeff * delta / self.ploop as Real);
            }
        }
        p_eps
    }

    fn integrate_nhc_baro_loop(&mut self, mut p_eps: Real, delta: Real) -> Real {
        let delta2 = delta / 2.0;
        let delta4 = delta / 4.0;
        for offset in 0..self.r.len() {
            let index = self.r.len() - offset - 1;
            self.integrate_p_xi_j(p_eps, index, delta2, delta4);
        }
        self.integrate_xi(delta);
        p_eps *= (-delta * self.p_xi[0] / self.r[0]).exp();
        for index in 0..self.r.len() {
            self.integrate_p_xi_j(p_eps, index, delta2, delta4);
        }
        p_eps
    }

    fn integrate_p_xi_j(&mut self, p_eps: Real, index: usize, delta2: Real, delta4: Real) {
        if index + 1 < self.r.len() {
            self.p_xi[index] *= (-delta4 * self.p_xi[index + 1] / self.r[index + 1]).exp();
        }
        let g_j = if index == 0 {
            p_eps * p_eps / self.w - self.kt
        } else {
            self.p_xi[index - 1] * self.p_xi[index - 1] / self.r[index - 1] - self.kt
        };
        self.p_xi[index] += delta2 * g_j;
        if index + 1 < self.r.len() {
            self.p_xi[index] *= (-delta4 * self.p_xi[index + 1] / self.r[index + 1]).exp();
        }
    }

    fn integrate_xi(&mut self, delta: Real) {
        for index in 0..self.xi.len() {
            self.xi[index] += delta * self.p_xi[index] / self.r[index];
        }
    }
}

impl MtkState {
    fn new(settings: &MolecularDynamics, atoms: &Atoms, masses: &[Real]) -> Result<Self> {
        if !atoms.constraints().is_empty() {
            return Err(Error::InvalidInput(
                "Current MTK NPT implementation does not support constraints".to_string(),
            ));
        }
        let cell = atoms
            .cell()
            .copied()
            .ok_or_else(|| Error::InvalidInput("MTK NPT requires a cell".to_string()))?;
        if cell.determinant().abs() <= 0.0 {
            return Err(Error::InvalidInput(
                "MTK NPT requires a positive cell volume".to_string(),
            ));
        }
        let cell_state = match settings.mode {
            DynamicsMode::MaskedMtkNpt => {
                let mask = settings.mtk_mask.ok_or_else(|| {
                    Error::InvalidInput("masked MTK NPT requires a mask".to_string())
                })?;
                if !mask.iter().any(|enabled| *enabled) {
                    return Err(Error::InvalidInput(
                        "masked MTK NPT requires at least one enabled axis".to_string(),
                    ));
                }
                let basis = normalized_cell_columns(&cell)?;
                MtkCellState::Masked {
                    basis,
                    p_c: Vector3::zeros(),
                    mask,
                }
            }
            _ => MtkCellState::Full {
                p_g: Matrix3::zeros(),
            },
        };
        let cell_dof = match &cell_state {
            MtkCellState::Full { .. } => 9,
            MtkCellState::Masked { mask, .. } => mask.iter().filter(|enabled| **enabled).count(),
        };
        Ok(Self {
            thermostat: NoseHooverChainThermostat::new(
                atoms.len(),
                masses,
                settings.temperature_k,
                settings.taut_fs,
                settings.tchain,
                settings.tloop,
            )?,
            barostat: MtkBarostat::new(
                atoms.len(),
                settings.temperature_k,
                settings.taup_fs,
                settings.pchain,
                settings.ploop,
                cell_dof,
            )?,
            pressure: settings.pressure_ha_per_bohr3,
            cell_state,
        })
    }

    fn update_atoms(
        &self,
        atoms: &mut Atoms,
        positions: &[Point3<Real>],
        momenta: &[Vector3<Real>],
        cell: Matrix3<Real>,
    ) -> Result<()> {
        atoms.set_positions_points_bohr(positions.to_vec())?;
        atoms.set_momenta_with_masses(momenta, &self.thermostat.masses)?;
        atoms.set_cell(cell, atoms.pbc());
        Ok(())
    }

    fn cell_momentum(&self) -> Matrix3<Real> {
        match &self.cell_state {
            MtkCellState::Full { p_g } => *p_g,
            MtkCellState::Masked { basis, p_c, .. } => {
                let mut p_g = Matrix3::zeros();
                for axis in 0..3 {
                    p_g += basis[axis] * basis[axis].transpose() * p_c[axis];
                }
                p_g
            }
        }
    }

    fn integrate_cell_by_barostat(&mut self, delta: Real) {
        match &mut self.cell_state {
            MtkCellState::Full { p_g } => self.barostat.integrate_nhc_baro_matrix(p_g, delta),
            MtkCellState::Masked { p_c, .. } => self.barostat.integrate_nhc_baro_vector(p_c, delta),
        }
    }

    fn integrate_q(&self, positions: &mut [Point3<Real>], momenta: &[Vector3<Real>], delta: Real) {
        let (eigvals, eigvecs) = symmetric_eigensystem(self.cell_momentum());
        for iat in 0..positions.len() {
            let x = eigvecs.transpose() * positions[iat].coords;
            let y = eigvecs.transpose() * momenta[iat];
            let mut sol = Vector3::zeros();
            for axis in 0..3 {
                let arg = eigvals[axis] * delta / self.barostat.w;
                sol[axis] = x[axis] * arg.exp()
                    + delta * y[axis] / self.thermostat.masses[iat] * exprel(arg);
            }
            positions[iat] = Point3::from(eigvecs * sol);
        }
    }

    fn integrate_p<C: Calculator + ?Sized>(
        &self,
        atoms: &mut Atoms,
        calc: &mut C,
        positions: &[Point3<Real>],
        momenta: &mut [Vector3<Real>],
        cell: Matrix3<Real>,
        delta: Real,
    ) -> Result<()> {
        self.update_atoms(atoms, positions, momenta, cell)?;
        let forces = atoms.get_forces(calc)?;
        let (eigvals, eigvecs) = symmetric_eigensystem(self.cell_momentum());
        let trace = eigvals[0] + eigvals[1] + eigvals[2];
        for iat in 0..atoms.len() {
            let y = eigvecs.transpose() * momenta[iat];
            let force = Vector3::new(forces[[iat, 0]], forces[[iat, 1]], forces[[iat, 2]]);
            let force_y = eigvecs.transpose() * force;
            let mut sol = Vector3::zeros();
            for axis in 0..3 {
                let kappa = eigvals[axis] + trace / (3.0 * self.barostat.num_atoms as Real);
                let arg = -kappa * delta / self.barostat.w;
                sol[axis] = y[axis] * arg.exp() + delta * force_y[axis] * exprel(arg);
            }
            momenta[iat] = eigvecs * sol;
        }
        Ok(())
    }

    fn integrate_q_cell(&self, cell: &mut Matrix3<Real>, delta: Real) {
        let (eigvals, eigvecs) = symmetric_eigensystem(self.cell_momentum());
        let scale = Matrix3::from_diagonal(&Vector3::new(
            (eigvals[0] * delta / self.barostat.w).exp(),
            (eigvals[1] * delta / self.barostat.w).exp(),
            (eigvals[2] * delta / self.barostat.w).exp(),
        ));
        *cell = eigvecs * scale * eigvecs.transpose() * *cell;
    }

    fn integrate_p_cell<C: Calculator + ?Sized>(
        &mut self,
        atoms: &mut Atoms,
        calc: &mut C,
        positions: &[Point3<Real>],
        momenta: &[Vector3<Real>],
        cell: Matrix3<Real>,
        delta: Real,
    ) -> Result<()> {
        self.update_atoms(atoms, positions, momenta, cell)?;
        let pressure_tensor = pressure_tensor(atoms, calc, &self.thermostat.masses)?;
        let volume = cell.determinant().abs();
        let particle_dof = 3.0 * self.barostat.num_atoms as Real;
        let kinetic_term =
            kinetic_sum_from_momenta(momenta, &self.thermostat.masses) / particle_dof;
        let pv_tensor = volume * (pressure_tensor - self.pressure * Matrix3::identity());
        match &mut self.cell_state {
            MtkCellState::Full { p_g } => {
                *p_g += delta * (pv_tensor + kinetic_term * Matrix3::identity());
            }
            MtkCellState::Masked { basis, p_c, mask } => {
                for axis in 0..3 {
                    if mask[axis] {
                        let projected = basis[axis].dot(&(pv_tensor * basis[axis]));
                        p_c[axis] += delta * (projected + kinetic_term);
                    }
                }
            }
        }
        Ok(())
    }
}

impl MtkBarostat {
    fn new(
        num_atoms: usize,
        temperature_k: Real,
        pdamp_fs: Real,
        pchain: usize,
        ploop: usize,
        cell_dof: usize,
    ) -> Result<Self> {
        if pchain == 0 {
            return Err(Error::InvalidInput(
                "barostat chain length must be at least 1".to_string(),
            ));
        }
        if ploop == 0 {
            return Err(Error::InvalidInput(
                "barostat loop count must be at least 1".to_string(),
            ));
        }
        if cell_dof == 0 {
            return Err(Error::InvalidInput(
                "MTK barostat requires at least one cell degree of freedom".to_string(),
            ));
        }
        let kt = KB_HARTREE_PER_K * temperature_k;
        let pdamp = pdamp_fs * FS_TO_AU;
        let w = (num_atoms as Real + 1.0) * kt * pdamp * pdamp;
        let mut r = vec![kt * pdamp * pdamp; pchain];
        r[0] *= cell_dof as Real;
        Ok(Self {
            num_atoms,
            cell_dof,
            kt,
            w,
            r,
            xi: vec![0.0; pchain],
            p_xi: vec![0.0; pchain],
            ploop,
        })
    }

    #[allow(dead_code)]
    fn barostat_energy(&self) -> Real {
        self.p_xi
            .iter()
            .zip(self.r.iter())
            .map(|(p_xi, r)| 0.5 * p_xi * p_xi / r)
            .sum::<Real>()
            + self.cell_dof as Real * self.kt * self.xi[0]
            + self.kt * self.xi.iter().skip(1).sum::<Real>()
    }

    fn integrate_nhc_baro_matrix(&mut self, p_cell: &mut Matrix3<Real>, delta: Real) {
        let mut norm_sq = matrix_norm_squared(p_cell);
        for _ in 0..self.ploop {
            for coeff in FOURTH_ORDER_COEFFS {
                let scale =
                    self.integrate_nhc_baro_loop(norm_sq, coeff * delta / self.ploop as Real);
                *p_cell *= scale;
                norm_sq *= scale * scale;
            }
        }
    }

    fn integrate_nhc_baro_vector(&mut self, p_cell: &mut Vector3<Real>, delta: Real) {
        let mut norm_sq = p_cell.norm_squared();
        for _ in 0..self.ploop {
            for coeff in FOURTH_ORDER_COEFFS {
                let scale =
                    self.integrate_nhc_baro_loop(norm_sq, coeff * delta / self.ploop as Real);
                *p_cell *= scale;
                norm_sq *= scale * scale;
            }
        }
    }

    fn integrate_nhc_baro_loop(&mut self, mut p_cell_norm_sq: Real, delta: Real) -> Real {
        let delta2 = delta / 2.0;
        let delta4 = delta / 4.0;
        for offset in 0..self.r.len() {
            let index = self.r.len() - offset - 1;
            self.integrate_p_xi_j(p_cell_norm_sq, index, delta2, delta4);
        }
        self.integrate_xi(delta);
        let scale = (-delta * self.p_xi[0] / self.r[0]).exp();
        p_cell_norm_sq *= scale * scale;
        for index in 0..self.r.len() {
            self.integrate_p_xi_j(p_cell_norm_sq, index, delta2, delta4);
        }
        scale
    }

    fn integrate_p_xi_j(&mut self, p_cell_norm_sq: Real, index: usize, delta2: Real, delta4: Real) {
        if index + 1 < self.r.len() {
            self.p_xi[index] *= (-delta4 * self.p_xi[index + 1] / self.r[index + 1]).exp();
        }
        let g_j = if index == 0 {
            p_cell_norm_sq / self.w - self.cell_dof as Real * self.kt
        } else {
            self.p_xi[index - 1] * self.p_xi[index - 1] / self.r[index - 1] - self.kt
        };
        self.p_xi[index] += delta2 * g_j;
        if index + 1 < self.r.len() {
            self.p_xi[index] *= (-delta4 * self.p_xi[index + 1] / self.r[index + 1]).exp();
        }
    }

    fn integrate_xi(&mut self, delta: Real) {
        for index in 0..self.xi.len() {
            self.xi[index] += delta * self.p_xi[index] / self.r[index];
        }
    }
}

impl BussiState {
    fn new(settings: &MolecularDynamics, atoms: &Atoms, masses: &[Real], dt: Real) -> Result<Self> {
        let kinetic = kinetic_energy_with_masses(atoms, masses);
        if kinetic.abs() <= 1.0e-12 {
            return Err(Error::InvalidInput(
                "Initial kinetic energy is zero. Please set the initial velocities before running Bussi NVT.".to_string(),
            ));
        }
        let ndof = atoms.degrees_of_freedom();
        if ndof == 0 {
            return Err(Error::InvalidInput(
                "Bussi NVT requires at least one degree of freedom".to_string(),
            ));
        }
        let target_kinetic_energy = 0.5 * KB_HARTREE_PER_K * settings.temperature_k * ndof as Real;
        let taut = settings.taut_fs * FS_TO_AU;
        Ok(Self {
            ndof,
            target_kinetic_energy,
            exp_term: (-dt / taut).exp(),
            transferred_energy: 0.0,
        })
    }

    fn calculate_alpha(&self, kinetic_energy: Real, rng: &mut MdRng) -> Real {
        let energy_scaling_term =
            (1.0 - self.exp_term) * self.target_kinetic_energy / kinetic_energy / self.ndof as Real;
        let normal_noise = rng.standard_normal();
        let sum_of_noises = rng.chi_square(self.ndof.saturating_sub(1));
        (self.exp_term
            + energy_scaling_term * (sum_of_noises + normal_noise * normal_noise)
            + 2.0 * normal_noise * (self.exp_term * energy_scaling_term).sqrt())
        .sqrt()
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
            tchain: 3,
            pchain: 3,
            tloop: 1,
            ploop: 1,
            mtk_mask: None,
            fix_com: false,
            seed: 1,
            frame_interval: 1,
            store_frames: true,
            log_path: None,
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

    pub fn bussi() -> Self {
        Self {
            mode: DynamicsMode::Bussi,
            fix_com: false,
            ..Self::velocity_verlet()
        }
    }

    pub fn nose_hoover_chain_nvt() -> Self {
        Self {
            mode: DynamicsMode::NoseHooverChainNvt,
            fix_com: false,
            ..Self::velocity_verlet()
        }
    }

    pub fn isotropic_mtk_npt() -> Self {
        Self {
            mode: DynamicsMode::IsotropicMtkNpt,
            fix_com: false,
            ..Self::velocity_verlet()
        }
    }

    pub fn mtk_npt() -> Self {
        Self {
            mode: DynamicsMode::MtkNpt,
            fix_com: false,
            mtk_mask: None,
            ..Self::velocity_verlet()
        }
    }

    pub fn masked_mtk_npt(mask: [bool; 3]) -> Self {
        Self {
            mode: DynamicsMode::MaskedMtkNpt,
            fix_com: false,
            mtk_mask: Some(mask),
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

    pub fn with_tdamp_fs(mut self, tdamp_fs: Real) -> Self {
        self.taut_fs = tdamp_fs;
        self
    }

    pub fn with_pdamp_fs(mut self, pdamp_fs: Real) -> Self {
        self.taup_fs = pdamp_fs;
        self
    }

    pub fn with_tchain(mut self, tchain: usize) -> Self {
        self.tchain = tchain;
        self
    }

    pub fn with_pchain(mut self, pchain: usize) -> Self {
        self.pchain = pchain;
        self
    }

    pub fn with_tloop(mut self, tloop: usize) -> Self {
        self.tloop = tloop;
        self
    }

    pub fn with_ploop(mut self, ploop: usize) -> Self {
        self.ploop = ploop;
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

    pub fn with_log_path(mut self, path: impl AsRef<Path>) -> Self {
        self.log_path = Some(path.as_ref().to_path_buf());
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

        let dt = self.timestep_fs * FS_TO_AU;
        let mut state = DynamicsState::new(self, atoms, dt)?;
        let mut frames = if self.store_frames {
            Vec::with_capacity(self.steps / self.frame_interval.max(1) + 1)
        } else {
            Vec::new()
        };
        let mut final_energy = 0.0;
        let mut final_kinetic = 0.0;
        let mut final_temperature = 0.0;
        let mut trace = Vec::new();
        let mut velocity_verlet_forces = None;
        let mut log = self
            .log_path
            .as_ref()
            .map(|path| {
                let mut writer = BufWriter::new(File::create(path)?);
                writeln!(
                    writer,
                    "step time_fs potential_energy_hartree kinetic_energy_hartree total_energy_hartree temperature_k cell"
                )?;
                Ok::<_, Error>(writer)
            })
            .transpose()?;

        for step in 0..self.steps {
            let step_number = step + 1;
            let frame_due = step_number % self.frame_interval == 0;
            let needs_observables = (self.store_frames && frame_due)
                || writer.is_some() && frame_due
                || log.is_some()
                || step_number == self.steps;
            let mut step_potential = None;
            match self.mode {
                DynamicsMode::VelocityVerlet => {
                    step_potential = self.velocity_verlet_step_cached(
                        atoms,
                        calc,
                        dt,
                        &state.masses,
                        &mut velocity_verlet_forces,
                        needs_observables,
                    )?;
                }
                DynamicsMode::NvtBerendsen => {
                    self.scale_berendsen_velocities(atoms, dt, &state.masses)?;
                    step_potential = self.velocity_verlet_step_cached(
                        atoms,
                        calc,
                        dt,
                        &state.masses,
                        &mut velocity_verlet_forces,
                        needs_observables,
                    )?;
                }
                DynamicsMode::NptBerendsen => {
                    self.scale_berendsen_velocities(atoms, dt, &state.masses)?;
                    self.scale_berendsen_cell(atoms, calc, &state.masses)?;
                    velocity_verlet_forces = None;
                    step_potential = self.velocity_verlet_step_cached(
                        atoms,
                        calc,
                        dt,
                        &state.masses,
                        &mut velocity_verlet_forces,
                        needs_observables,
                    )?;
                }
                DynamicsMode::Bussi => {
                    self.scale_bussi_velocities(atoms, &mut state)?;
                    step_potential = self.velocity_verlet_step_cached(
                        atoms,
                        calc,
                        dt,
                        &state.masses,
                        &mut velocity_verlet_forces,
                        needs_observables,
                    )?;
                }
                DynamicsMode::NoseHooverChainNvt => {
                    self.nose_hoover_chain_nvt_step(atoms, calc, dt, &mut state)?
                }
                DynamicsMode::IsotropicMtkNpt => {
                    self.isotropic_mtk_npt_step(atoms, calc, dt, &mut state)?
                }
                DynamicsMode::MtkNpt | DynamicsMode::MaskedMtkNpt => {
                    self.mtk_npt_step(atoms, calc, dt, &mut state)?
                }
                DynamicsMode::Langevin => {
                    self.langevin_step(atoms, calc, dt, &state.masses, &mut state.rng)?
                }
                DynamicsMode::Andersen => {
                    self.andersen_step(atoms, calc, dt, &state.masses, &mut state.rng)?
                }
            }

            let should_store = self.store_frames && frame_due;
            let should_write = writer.is_some() && frame_due;
            let should_log = log.is_some();
            let is_final = step_number == self.steps;
            if should_store || should_write || should_log || is_final {
                let kinetic = kinetic_energy_with_masses(atoms, &state.masses);
                let potential = step_potential
                    .take()
                    .map(Ok)
                    .unwrap_or_else(|| atoms.get_potential_energy(calc))?;
                let temperature = temperature_from_kinetic(atoms, kinetic);
                final_energy = potential;
                final_kinetic = kinetic;
                final_temperature = temperature;
                let trace_entry = MdTraceEntry {
                    step: step_number,
                    time_fs: step_number as Real * self.timestep_fs,
                    potential_energy: potential,
                    kinetic_energy: kinetic,
                    total_energy: potential + kinetic,
                    temperature_k: temperature,
                    cell: atoms.cell().map(matrix_to_array),
                };
                if let Some(log) = log.as_mut() {
                    write_md_log_entry(log, &trace_entry)?;
                }
                trace.push(trace_entry);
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
            trace,
            restart: MolecularDynamicsRestart {
                step: self.steps,
                atoms: atoms.clone(),
            },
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
            DynamicsMode::NvtBerendsen
            | DynamicsMode::NptBerendsen
            | DynamicsMode::Bussi
            | DynamicsMode::NoseHooverChainNvt
            | DynamicsMode::IsotropicMtkNpt
            | DynamicsMode::MtkNpt
            | DynamicsMode::MaskedMtkNpt
                if self.taut_fs <= 0.0 =>
            {
                return Err(Error::InvalidInput(
                    "thermostat time constant must be positive".to_string(),
                ))
            }
            _ => {}
        }
        if matches!(
            self.mode,
            DynamicsMode::NptBerendsen
                | DynamicsMode::IsotropicMtkNpt
                | DynamicsMode::MtkNpt
                | DynamicsMode::MaskedMtkNpt
        ) {
            if atoms.pbc() == PeriodicBoundary::None || atoms.cell().is_none() {
                return Err(Error::InvalidInput(
                    "NPT MD requires a periodic cell".to_string(),
                ));
            }
            if self.taup_fs <= 0.0 {
                return Err(Error::InvalidInput(
                    "barostat time constant must be positive".to_string(),
                ));
            }
            if self.mode == DynamicsMode::NptBerendsen {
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
        match self.mode {
            DynamicsMode::NoseHooverChainNvt
            | DynamicsMode::IsotropicMtkNpt
            | DynamicsMode::MtkNpt
            | DynamicsMode::MaskedMtkNpt => {
                if self.tchain == 0 {
                    return Err(Error::InvalidInput(
                        "thermostat chain length must be at least 1".to_string(),
                    ));
                }
                if self.tloop == 0 {
                    return Err(Error::InvalidInput(
                        "thermostat loop count must be at least 1".to_string(),
                    ));
                }
                if matches!(
                    self.mode,
                    DynamicsMode::IsotropicMtkNpt
                        | DynamicsMode::MtkNpt
                        | DynamicsMode::MaskedMtkNpt
                ) {
                    if self.pchain == 0 {
                        return Err(Error::InvalidInput(
                            "barostat chain length must be at least 1".to_string(),
                        ));
                    }
                    if self.ploop == 0 {
                        return Err(Error::InvalidInput(
                            "barostat loop count must be at least 1".to_string(),
                        ));
                    }
                    if !atoms.constraints().is_empty() {
                        return Err(Error::InvalidInput(
                            "Current MTK NPT implementation does not support constraints"
                                .to_string(),
                        ));
                    }
                    if self.mode == DynamicsMode::MaskedMtkNpt {
                        let mask = self.mtk_mask.ok_or_else(|| {
                            Error::InvalidInput("masked MTK NPT requires a mask".to_string())
                        })?;
                        if !mask.iter().any(|enabled| *enabled) {
                            return Err(Error::InvalidInput(
                                "masked MTK NPT requires at least one enabled axis".to_string(),
                            ));
                        }
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn scale_bussi_velocities(&self, atoms: &mut Atoms, state: &mut DynamicsState) -> Result<()> {
        let DynamicsStateKind::Bussi(bussi) = &mut state.kind else {
            return Err(Error::InvalidInput(
                "Bussi thermostat state is missing".to_string(),
            ));
        };
        let kinetic_energy = kinetic_energy_with_masses(atoms, &state.masses);
        if kinetic_energy <= 0.0 {
            return Err(Error::InvalidInput(
                "Initial kinetic energy is zero. Please set the initial velocities before running Bussi NVT.".to_string(),
            ));
        }
        let alpha = bussi.calculate_alpha(kinetic_energy, &mut state.rng);
        if !alpha.is_finite() {
            return Err(Error::InvalidInput(format!(
                "Bussi velocity scaling is invalid: {alpha}"
            )));
        }
        for velocity in atoms.velocities_mut() {
            *velocity *= alpha;
        }
        if self.fix_com {
            atoms.remove_center_of_mass_velocity();
        }
        atoms.zero_fixed_velocities();
        bussi.transferred_energy += (alpha * alpha - 1.0) * kinetic_energy;
        Ok(())
    }

    fn nose_hoover_chain_nvt_step<C: Calculator + ?Sized>(
        &self,
        atoms: &mut Atoms,
        calc: &mut C,
        dt: Real,
        state: &mut DynamicsState,
    ) -> Result<()> {
        let DynamicsStateKind::NoseHooverChainNvt(thermostat) = &mut state.kind else {
            return Err(Error::InvalidInput(
                "Nose-Hoover chain thermostat state is missing".to_string(),
            ));
        };
        let dt2 = dt / 2.0;
        let mut momenta = atoms.momenta_with_masses(&thermostat.masses);
        thermostat.integrate_nhc(&mut momenta, dt2);
        integrate_momenta(atoms, calc, &mut momenta, &thermostat.masses, dt2)?;
        integrate_positions_from_momenta(atoms, &mut momenta, &thermostat.masses, dt)?;
        integrate_momenta(atoms, calc, &mut momenta, &thermostat.masses, dt2)?;
        thermostat.integrate_nhc(&mut momenta, dt2);
        atoms.set_momenta_with_masses(&momenta, &thermostat.masses)?;
        Ok(())
    }

    fn isotropic_mtk_npt_step<C: Calculator + ?Sized>(
        &self,
        atoms: &mut Atoms,
        calc: &mut C,
        dt: Real,
        state: &mut DynamicsState,
    ) -> Result<()> {
        let DynamicsStateKind::IsotropicMtkNpt(mtk) = &mut state.kind else {
            return Err(Error::InvalidInput(
                "isotropic MTK NPT state is missing".to_string(),
            ));
        };
        let dt2 = dt / 2.0;
        let mut positions = atoms.positions().clone();
        let mut momenta = atoms.momenta_with_masses(&mtk.thermostat.masses);

        mtk.p_eps = mtk.barostat.integrate_nhc_baro(mtk.p_eps, dt2);
        mtk.thermostat.integrate_nhc(&mut momenta, dt2);
        mtk.integrate_p_cell(atoms, calc, &positions, &momenta, dt2)?;
        mtk.integrate_p(atoms, calc, &positions, &mut momenta, dt2)?;
        mtk.integrate_q(&mut positions, &momenta, dt);
        mtk.integrate_q_cell(dt);
        mtk.integrate_p(atoms, calc, &positions, &mut momenta, dt2)?;
        mtk.integrate_p_cell(atoms, calc, &positions, &momenta, dt2)?;
        mtk.thermostat.integrate_nhc(&mut momenta, dt2);
        mtk.p_eps = mtk.barostat.integrate_nhc_baro(mtk.p_eps, dt2);
        mtk.update_atoms(atoms, &positions, &momenta)?;
        Ok(())
    }

    fn mtk_npt_step<C: Calculator + ?Sized>(
        &self,
        atoms: &mut Atoms,
        calc: &mut C,
        dt: Real,
        state: &mut DynamicsState,
    ) -> Result<()> {
        let DynamicsStateKind::MtkNpt(mtk) = &mut state.kind else {
            return Err(Error::InvalidInput("MTK NPT state is missing".to_string()));
        };
        let dt2 = dt / 2.0;
        let mut positions = atoms.positions().clone();
        let mut momenta = atoms.momenta_with_masses(&mtk.thermostat.masses);
        let mut cell = atoms
            .cell()
            .copied()
            .ok_or_else(|| Error::InvalidInput("MTK NPT requires a cell".to_string()))?;

        mtk.integrate_cell_by_barostat(dt2);
        mtk.thermostat.integrate_nhc(&mut momenta, dt2);
        mtk.integrate_p_cell(atoms, calc, &positions, &momenta, cell, dt2)?;
        mtk.integrate_p(atoms, calc, &positions, &mut momenta, cell, dt2)?;
        mtk.integrate_q(&mut positions, &momenta, dt);
        mtk.integrate_q_cell(&mut cell, dt);
        mtk.integrate_p(atoms, calc, &positions, &mut momenta, cell, dt2)?;
        mtk.integrate_p_cell(atoms, calc, &positions, &momenta, cell, dt2)?;
        mtk.thermostat.integrate_nhc(&mut momenta, dt2);
        mtk.integrate_cell_by_barostat(dt2);
        mtk.update_atoms(atoms, &positions, &momenta, cell)?;
        Ok(())
    }

    fn velocity_verlet_step_cached<C: Calculator + ?Sized>(
        &self,
        atoms: &mut Atoms,
        calc: &mut C,
        dt: Real,
        masses: &[Real],
        cached_forces: &mut Option<Array2<Real>>,
        request_energy: bool,
    ) -> Result<Option<Real>> {
        let forces = match cached_forces.take() {
            Some(forces) => forces,
            None => atoms.get_forces(calc)?,
        };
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

        let (next_forces, potential_energy) = if request_energy {
            let calculation = calc.calculate(atoms, &["energy", "forces"])?;
            let mut forces = calculation
                .forces
                .ok_or_else(|| Error::MissingProperty("forces".to_string()))?;
            atoms.adjust_forces(&mut forces);
            (forces, Some(calculation.energy))
        } else {
            (atoms.get_forces(calc)?, None)
        };
        let mut velocities = atoms.velocities().clone();
        for iat in 0..atoms.len() {
            velocities[iat].x += 0.5 * dt * next_forces[[iat, 0]] / masses[iat];
            velocities[iat].y += 0.5 * dt * next_forces[[iat, 1]] / masses[iat];
            velocities[iat].z += 0.5 * dt * next_forces[[iat, 2]] / masses[iat];
        }
        atoms.set_velocity_vectors_bohr_per_au(&velocities)?;
        *cached_forces = Some(next_forces);
        Ok(potential_energy)
    }

    fn scale_berendsen_velocities(
        &self,
        atoms: &mut Atoms,
        dt: Real,
        masses: &[Real],
    ) -> Result<()> {
        let old_temperature =
            temperature_from_kinetic(atoms, kinetic_energy_with_masses(atoms, masses));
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
        masses: &[Real],
    ) -> Result<()> {
        let stress = atoms.get_stress(calc)?;
        let old_pressure =
            pressure_from_stress(&stress)? + ideal_gas_pressure_with_masses(atoms, masses);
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
        masses: &[Real],
        rng: &mut MdRng,
    ) -> Result<()> {
        let natoms = atoms.len();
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
            remove_random_center_of_mass(atoms, masses, &mut rnd_pos, &mut rnd_vel);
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
        masses: &[Real],
        rng: &mut MdRng,
    ) -> Result<()> {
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

fn kinetic_energy_with_masses(atoms: &Atoms, masses: &[Real]) -> Real {
    atoms
        .velocities()
        .iter()
        .zip(masses.iter())
        .map(|(velocity, mass)| 0.5 * mass * velocity.norm_squared())
        .sum()
}

fn temperature_from_kinetic(atoms: &Atoms, kinetic: Real) -> Real {
    let dof = atoms.degrees_of_freedom();
    if dof == 0 {
        0.0
    } else {
        2.0 * kinetic / (dof as Real * KB_HARTREE_PER_K)
    }
}

impl MolecularDynamicsRestart {
    pub fn new(step: usize, atoms: &Atoms) -> Self {
        Self {
            step,
            atoms: atoms.clone(),
        }
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut writer = BufWriter::new(File::create(path)?);
        writeln!(writer, "ase-rs-md-restart-v1")?;
        writeln!(writer, "step {}", self.step)?;
        writeln!(writer, "natoms {}", self.atoms.len())?;
        writeln!(writer, "pbc {:?}", self.atoms.pbc())?;
        if let Some(cell) = self.atoms.cell() {
            writeln!(
                writer,
                "cell {:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e}",
                cell[(0, 0)],
                cell[(0, 1)],
                cell[(0, 2)],
                cell[(1, 0)],
                cell[(1, 1)],
                cell[(1, 2)],
                cell[(2, 0)],
                cell[(2, 1)],
                cell[(2, 2)]
            )?;
        } else {
            writeln!(writer, "cell none")?;
        }
        for ((symbol, position), velocity) in self
            .atoms
            .symbols()
            .iter()
            .zip(self.atoms.positions().iter())
            .zip(self.atoms.velocities().iter())
        {
            writeln!(
                writer,
                "atom {symbol} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e}",
                position.x, position.y, position.z, velocity.x, velocity.y, velocity.z
            )?;
        }
        writer.flush()?;
        Ok(())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path)?;
        let mut lines = BufReader::new(file).lines();
        let header = next_restart_line(&mut lines, "MD restart header")?;
        if header.trim() != "ase-rs-md-restart-v1" {
            return Err(Error::InvalidInput(format!(
                "invalid MD restart header: {header}"
            )));
        }
        let step = parse_named_usize(&next_restart_line(&mut lines, "step")?, "step")?;
        let natoms = parse_named_usize(&next_restart_line(&mut lines, "natoms")?, "natoms")?;
        let pbc = parse_pbc_line(&next_restart_line(&mut lines, "pbc")?)?;
        let cell = parse_cell_line(&next_restart_line(&mut lines, "cell")?)?;
        let mut symbols = Vec::with_capacity(natoms);
        let mut positions = Vec::with_capacity(natoms);
        let mut velocities = Vec::with_capacity(natoms);
        for _ in 0..natoms {
            let line = next_restart_line(&mut lines, "atom")?;
            let fields = line.split_whitespace().collect::<Vec<_>>();
            if fields.len() != 8 || fields[0] != "atom" {
                return Err(Error::InvalidInput(format!(
                    "invalid MD restart atom line: {line}"
                )));
            }
            symbols.push(fields[1].to_string());
            positions.push([
                parse_restart_real(fields[2], "x")?,
                parse_restart_real(fields[3], "y")?,
                parse_restart_real(fields[4], "z")?,
            ]);
            velocities.push([
                parse_restart_real(fields[5], "vx")?,
                parse_restart_real(fields[6], "vy")?,
                parse_restart_real(fields[7], "vz")?,
            ]);
        }
        let symbol_refs = symbols.iter().map(String::as_str).collect::<Vec<_>>();
        let mut atoms = Atoms::from_symbols_positions_bohr(&symbol_refs, &positions)?;
        atoms.set_velocities_bohr_per_au(&velocities)?;
        if let Some(cell) = cell {
            atoms.set_cell(cell, pbc);
        }
        Ok(Self { step, atoms })
    }
}

fn write_md_log_entry<W: Write>(writer: &mut W, entry: &MdTraceEntry) -> Result<()> {
    let cell = entry
        .cell
        .map(|cell| {
            cell.iter()
                .flat_map(|row| row.iter())
                .map(|value| format!("{value:.8e}"))
                .collect::<Vec<_>>()
                .join(";")
        })
        .unwrap_or_else(|| "none".to_string());
    writeln!(
        writer,
        "{} {:.8e} {:.16e} {:.16e} {:.16e} {:.8e} {}",
        entry.step,
        entry.time_fs,
        entry.potential_energy,
        entry.kinetic_energy,
        entry.total_energy,
        entry.temperature_k,
        cell
    )?;
    writer.flush()?;
    Ok(())
}

fn matrix_to_array(matrix: &Matrix3<Real>) -> [[Real; 3]; 3] {
    [
        [matrix[(0, 0)], matrix[(0, 1)], matrix[(0, 2)]],
        [matrix[(1, 0)], matrix[(1, 1)], matrix[(1, 2)]],
        [matrix[(2, 0)], matrix[(2, 1)], matrix[(2, 2)]],
    ]
}

fn next_restart_line<I>(lines: &mut I, context: &str) -> Result<String>
where
    I: Iterator<Item = std::io::Result<String>>,
{
    lines
        .next()
        .ok_or_else(|| Error::InvalidInput(format!("missing {context} line")))?
        .map_err(Error::from)
}

fn parse_named_usize(line: &str, name: &str) -> Result<usize> {
    let fields = line.split_whitespace().collect::<Vec<_>>();
    if fields.len() != 2 || fields[0] != name {
        return Err(Error::InvalidInput(format!("invalid {name} line: {line}")));
    }
    fields[1]
        .parse::<usize>()
        .map_err(|err| Error::InvalidInput(format!("{name}: {err}")))
}

fn parse_restart_real(token: &str, context: &str) -> Result<Real> {
    token
        .parse::<Real>()
        .map_err(|err| Error::InvalidInput(format!("{context}: {err}")))
}

fn parse_pbc_line(line: &str) -> Result<PeriodicBoundary> {
    let fields = line.split_whitespace().collect::<Vec<_>>();
    if fields.len() != 2 || fields[0] != "pbc" {
        return Err(Error::InvalidInput(format!("invalid pbc line: {line}")));
    }
    match fields[1] {
        "None" => Ok(PeriodicBoundary::None),
        "Chain" => Ok(PeriodicBoundary::Chain),
        "Slab" => Ok(PeriodicBoundary::Slab),
        "Bulk" => Ok(PeriodicBoundary::Bulk),
        other => Err(Error::InvalidInput(format!("invalid pbc value: {other}"))),
    }
}

fn parse_cell_line(line: &str) -> Result<Option<Matrix3<Real>>> {
    if line.trim() == "cell none" {
        return Ok(None);
    }
    let fields = line.split_whitespace().collect::<Vec<_>>();
    if fields.len() != 10 || fields[0] != "cell" {
        return Err(Error::InvalidInput(format!("invalid cell line: {line}")));
    }
    let values = fields[1..]
        .iter()
        .map(|token| parse_restart_real(token, "cell"))
        .collect::<Result<Vec<_>>>()?;
    Ok(Some(Matrix3::new(
        values[0], values[1], values[2], values[3], values[4], values[5], values[6], values[7],
        values[8],
    )))
}

fn pressure_tensor<C: Calculator + ?Sized>(
    atoms: &Atoms,
    calc: &mut C,
    masses: &[Real],
) -> Result<Matrix3<Real>> {
    let stress = atoms.get_stress(calc)?;
    if stress.shape() != [3, 3] {
        return Err(Error::InvalidInput(format!(
            "expected 3x3 stress tensor, got {:?}",
            stress.shape()
        )));
    }
    let total_stress = matrix_from_array(&stress) + ideal_gas_stress_with_masses(atoms, masses);
    Ok(-total_stress)
}

fn matrix_from_array(array: &Array2<Real>) -> Matrix3<Real> {
    Matrix3::new(
        array[[0, 0]],
        array[[0, 1]],
        array[[0, 2]],
        array[[1, 0]],
        array[[1, 1]],
        array[[1, 2]],
        array[[2, 0]],
        array[[2, 1]],
        array[[2, 2]],
    )
}

fn ideal_gas_stress_with_masses(atoms: &Atoms, masses: &[Real]) -> Matrix3<Real> {
    let Some(cell) = atoms.cell() else {
        return Matrix3::zeros();
    };
    let volume = cell.determinant().abs();
    if volume <= 0.0 {
        return Matrix3::zeros();
    }
    let mut tensor = Matrix3::zeros();
    for (velocity, mass) in atoms.velocities().iter().zip(masses.iter()) {
        let momentum = velocity * *mass;
        tensor -= momentum * momentum.transpose() / (*mass * volume);
    }
    tensor
}

fn ideal_gas_pressure_with_masses(atoms: &Atoms, masses: &[Real]) -> Real {
    let Some(cell) = atoms.cell() else {
        return 0.0;
    };
    let volume = cell.determinant().abs();
    if volume <= 0.0 {
        return 0.0;
    }
    2.0 * kinetic_energy_with_masses(atoms, masses) / (3.0 * volume)
}

fn normalized_cell_columns(cell: &Matrix3<Real>) -> Result<[Vector3<Real>; 3]> {
    let mut basis = [Vector3::zeros(), Vector3::zeros(), Vector3::zeros()];
    for (axis, vector) in basis.iter_mut().enumerate() {
        let column = cell.column(axis);
        let norm = column.norm();
        if norm <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "MTK masked cell axis {axis} is degenerate"
            )));
        }
        *vector = column.into_owned() / norm;
    }
    Ok(basis)
}

fn symmetric_eigensystem(matrix: Matrix3<Real>) -> (Vector3<Real>, Matrix3<Real>) {
    let symmetric = 0.5 * (matrix + matrix.transpose());
    let eig = SymmetricEigen::new(symmetric);
    (eig.eigenvalues, eig.eigenvectors)
}

fn matrix_norm_squared(matrix: &Matrix3<Real>) -> Real {
    matrix.iter().map(|value| value * value).sum()
}

fn kinetic_sum_from_momenta(momenta: &[Vector3<Real>], masses: &[Real]) -> Real {
    momenta
        .iter()
        .zip(masses.iter())
        .map(|(momentum, mass)| momentum.norm_squared() / mass)
        .sum()
}

fn exprel(x: Real) -> Real {
    if x.abs() < 1.0e-8 {
        1.0 + x / 2.0 + x * x / 6.0 + x * x * x / 24.0 + x.powi(4) / 120.0
    } else {
        x.exp_m1() / x
    }
}

fn integrate_momenta<C: Calculator + ?Sized>(
    atoms: &mut Atoms,
    calc: &mut C,
    momenta: &mut [Vector3<Real>],
    masses: &[Real],
    delta: Real,
) -> Result<()> {
    atoms.set_momenta_with_masses(momenta, masses)?;
    let forces = atoms.get_forces(calc)?;
    for iat in 0..atoms.len() {
        momenta[iat].x += delta * forces[[iat, 0]];
        momenta[iat].y += delta * forces[[iat, 1]];
        momenta[iat].z += delta * forces[[iat, 2]];
    }
    Ok(())
}

fn integrate_positions_from_momenta(
    atoms: &mut Atoms,
    momenta: &mut [Vector3<Real>],
    masses: &[Real],
    delta: Real,
) -> Result<()> {
    let old_positions = atoms.positions().clone();
    let trial_positions = old_positions
        .iter()
        .zip(momenta.iter())
        .zip(masses.iter())
        .map(|((position, momentum), mass)| position + momentum * (delta / mass))
        .collect::<Vec<_>>();
    atoms.set_positions_points_bohr(trial_positions)?;
    for iat in 0..atoms.len() {
        momenta[iat] = (atoms.positions()[iat] - old_positions[iat]) * (masses[iat] / delta);
    }
    atoms.set_momenta_with_masses(momenta, masses)?;
    Ok(())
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
    masses: &[Real],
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
