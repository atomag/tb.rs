use crate::{Atoms, Calculator, Error, Result};
use mctc::env::Real;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EosModel {
    BirchMurnaghan,
    P3,
}

#[derive(Debug, Clone)]
pub struct EquationOfState {
    volumes: Vec<Real>,
    energies: Vec<Real>,
    model: EosModel,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EosFit {
    pub model: EosModel,
    pub e0: Real,
    pub v0: Real,
    pub b0: Real,
    pub bp: Real,
    pub rms: Real,
}

#[derive(Debug, Clone)]
pub struct EosScan {
    pub volumes: Vec<Real>,
    pub energies: Vec<Real>,
}

impl EquationOfState {
    pub fn new(volumes: Vec<Real>, energies: Vec<Real>) -> Self {
        Self {
            volumes,
            energies,
            model: EosModel::BirchMurnaghan,
        }
    }

    pub fn with_model(mut self, model: EosModel) -> Self {
        self.model = model;
        self
    }

    pub fn volumes(&self) -> &[Real] {
        &self.volumes
    }

    pub fn energies(&self) -> &[Real] {
        &self.energies
    }

    pub fn fit(&self) -> Result<EosFit> {
        self.validate()?;
        match self.model {
            EosModel::BirchMurnaghan => self.fit_birch_murnaghan(),
            EosModel::P3 => self.fit_p3(),
        }
    }

    pub fn scan<C: Calculator>(
        atoms: &Atoms,
        calc: &mut C,
        scale_factors: &[Real],
    ) -> Result<EosScan> {
        let cell = atoms
            .cell()
            .copied()
            .ok_or_else(|| Error::InvalidInput("EOS scan requires a periodic cell".to_string()))?;
        let pbc = atoms.pbc();
        let mut volumes = Vec::with_capacity(scale_factors.len());
        let mut energies = Vec::with_capacity(scale_factors.len());
        for &scale in scale_factors {
            if !scale.is_finite() || scale <= 0.0 {
                return Err(Error::InvalidInput(format!(
                    "EOS scale factor must be positive, got {scale}"
                )));
            }
            let mut strained = atoms.clone();
            strained.set_cell_scaled(cell * scale, pbc, true)?;
            volumes.push(
                strained
                    .cell()
                    .expect("cell assigned above")
                    .determinant()
                    .abs(),
            );
            energies.push(strained.get_potential_energy(calc)?);
        }
        Ok(EosScan { volumes, energies })
    }

    fn validate(&self) -> Result<()> {
        if self.volumes.len() != self.energies.len() {
            return Err(Error::InvalidInput(format!(
                "EOS volume/energy length mismatch: {} vs {}",
                self.volumes.len(),
                self.energies.len()
            )));
        }
        if self.volumes.len() < 4 {
            return Err(Error::InvalidInput(
                "EOS fit requires at least four volume-energy points".to_string(),
            ));
        }
        for (&volume, &energy) in self.volumes.iter().zip(self.energies.iter()) {
            if !volume.is_finite() || volume <= 0.0 || !energy.is_finite() {
                return Err(Error::InvalidInput(
                    "EOS volumes must be positive and energies finite".to_string(),
                ));
            }
        }
        Ok(())
    }

    fn fit_birch_murnaghan(&self) -> Result<EosFit> {
        let mut params = self.initial_bm_params()?;
        let mut lambda = 1.0e-6;
        let mut sse = self.sse_bm(params);
        for _ in 0..200 {
            let (jtj, jtr) = self.bm_normal_equations(params);
            let mut lhs = jtj;
            for i in 0..4 {
                lhs[i][i] += lambda * jtj[i][i].abs().max(1.0);
            }
            let rhs = [-jtr[0], -jtr[1], -jtr[2], -jtr[3]];
            let Some(delta) = solve_linear_4(lhs, rhs) else {
                lambda *= 10.0;
                continue;
            };
            let candidate = [
                params[0] + delta[0],
                (params[1] + delta[1]).max(Real::MIN_POSITIVE),
                (params[2] + delta[2]).max(Real::MIN_POSITIVE),
                params[3] + delta[3],
            ];
            let candidate_sse = self.sse_bm(candidate);
            if candidate_sse.is_finite() && candidate_sse < sse {
                params = candidate;
                if (sse - candidate_sse).abs() < 1.0e-24 {
                    sse = candidate_sse;
                    break;
                }
                sse = candidate_sse;
                lambda = (lambda * 0.2).max(1.0e-14);
            } else {
                lambda *= 10.0;
            }
        }
        Ok(EosFit {
            model: EosModel::BirchMurnaghan,
            e0: params[0],
            v0: params[1],
            b0: params[2],
            bp: params[3],
            rms: (sse / self.volumes.len() as Real).sqrt(),
        })
    }

    fn fit_p3(&self) -> Result<EosFit> {
        let center = self.volumes.iter().sum::<Real>() / self.volumes.len() as Real;
        let scale = self
            .volumes
            .iter()
            .map(|volume| (volume - center).abs())
            .fold(0.0, Real::max)
            .max(1.0);
        let reduced = self
            .volumes
            .iter()
            .map(|volume| (volume - center) / scale)
            .collect::<Vec<_>>();
        let coeffs = polyfit_cubic(&reduced, &self.energies)?;
        let roots = quadratic_roots(3.0 * coeffs[3], 2.0 * coeffs[2], coeffs[1]);
        let mut best = None;
        for root in roots {
            let volume = center + scale * root;
            if volume > 0.0 && root.is_finite() {
                let energy = polyval(&coeffs, root);
                let curvature = (2.0 * coeffs[2] + 6.0 * coeffs[3] * root) / (scale * scale);
                if curvature > 0.0 {
                    match best {
                        Some((_, best_energy, _)) if energy >= best_energy => {}
                        _ => best = Some((volume, energy, curvature)),
                    }
                }
            }
        }
        let Some((v0, e0, curvature)) = best else {
            return Err(Error::InvalidInput(
                "P3 EOS fit did not find a positive minimum".to_string(),
            ));
        };
        let b0 = curvature * v0;
        Ok(EosFit {
            model: EosModel::P3,
            e0,
            v0,
            b0,
            bp: Real::NAN,
            rms: self
                .energies
                .iter()
                .zip(reduced.iter())
                .map(|(&energy, &z)| {
                    let residual = polyval(&coeffs, z) - energy;
                    residual * residual
                })
                .sum::<Real>()
                / (self.energies.len() as Real).sqrt(),
        })
    }

    fn initial_bm_params(&self) -> Result<[Real; 4]> {
        let min_index = self
            .energies
            .iter()
            .enumerate()
            .min_by(|(_, left), (_, right)| {
                left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(index, _)| index)
            .expect("validated non-empty");
        let e0 = self.energies[min_index];
        let v0 = self.volumes[min_index];
        let b0 = quadratic_bulk_guess(&self.volumes, &self.energies, v0).unwrap_or(0.5);
        Ok([e0, v0, b0.max(1.0e-8), 4.0])
    }

    fn sse_bm(&self, params: [Real; 4]) -> Real {
        self.volumes
            .iter()
            .zip(self.energies.iter())
            .map(|(&volume, &energy)| {
                let residual = birch_murnaghan(volume, params) - energy;
                residual * residual
            })
            .sum()
    }

    fn bm_normal_equations(&self, params: [Real; 4]) -> ([[Real; 4]; 4], [Real; 4]) {
        let mut jtj = [[0.0; 4]; 4];
        let mut jtr = [0.0; 4];
        for (&volume, &energy) in self.volumes.iter().zip(self.energies.iter()) {
            let residual = birch_murnaghan(volume, params) - energy;
            let jac = bm_numeric_jacobian(volume, params);
            for i in 0..4 {
                jtr[i] += jac[i] * residual;
                for j in 0..4 {
                    jtj[i][j] += jac[i] * jac[j];
                }
            }
        }
        (jtj, jtr)
    }
}

fn birch_murnaghan(volume: Real, params: [Real; 4]) -> Real {
    let [e0, v0, b0, bp] = params;
    let x = (v0 / volume).powf(2.0 / 3.0);
    let eta = x - 1.0;
    e0 + 9.0 * v0 * b0 / 16.0 * (bp * eta.powi(3) + (6.0 - 4.0 * x) * eta.powi(2))
}

fn bm_numeric_jacobian(volume: Real, params: [Real; 4]) -> [Real; 4] {
    let mut jac = [0.0; 4];
    for i in 0..4 {
        let step = (params[i].abs() * 1.0e-6).max(1.0e-7);
        let mut plus = params;
        let mut minus = params;
        plus[i] += step;
        minus[i] -= step;
        if i == 1 || i == 2 {
            minus[i] = minus[i].max(Real::MIN_POSITIVE);
        }
        jac[i] =
            (birch_murnaghan(volume, plus) - birch_murnaghan(volume, minus)) / (plus[i] - minus[i]);
    }
    jac
}

fn quadratic_bulk_guess(volumes: &[Real], energies: &[Real], v0: Real) -> Option<Real> {
    let coeffs = polyfit_quadratic(volumes, energies).ok()?;
    let curvature = 2.0 * coeffs[2];
    (curvature > 0.0).then_some(curvature * v0)
}

fn polyfit_quadratic(x: &[Real], y: &[Real]) -> Result<[Real; 3]> {
    let mut lhs = [[0.0; 3]; 3];
    let mut rhs = [0.0; 3];
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let basis = [1.0, xi, xi * xi];
        for i in 0..3 {
            rhs[i] += basis[i] * yi;
            for j in 0..3 {
                lhs[i][j] += basis[i] * basis[j];
            }
        }
    }
    solve_linear_3(lhs, rhs)
        .ok_or_else(|| Error::InvalidInput("quadratic fit normal equation is singular".to_string()))
}

fn polyfit_cubic(x: &[Real], y: &[Real]) -> Result<[Real; 4]> {
    let mut lhs = [[0.0; 4]; 4];
    let mut rhs = [0.0; 4];
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let basis = [1.0, xi, xi * xi, xi * xi * xi];
        for i in 0..4 {
            rhs[i] += basis[i] * yi;
            for j in 0..4 {
                lhs[i][j] += basis[i] * basis[j];
            }
        }
    }
    solve_linear_4(lhs, rhs)
        .ok_or_else(|| Error::InvalidInput("cubic fit normal equation is singular".to_string()))
}

fn polyval(coeffs: &[Real; 4], x: Real) -> Real {
    coeffs[0] + coeffs[1] * x + coeffs[2] * x * x + coeffs[3] * x * x * x
}

fn quadratic_roots(a: Real, b: Real, c: Real) -> Vec<Real> {
    if a.abs() < 1.0e-14 {
        if b.abs() < 1.0e-14 {
            return Vec::new();
        }
        return vec![-c / b];
    }
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        Vec::new()
    } else {
        let root = disc.sqrt();
        vec![(-b - root) / (2.0 * a), (-b + root) / (2.0 * a)]
    }
}

fn solve_linear_3(mut a: [[Real; 3]; 3], mut b: [Real; 3]) -> Option<[Real; 3]> {
    for col in 0..3 {
        let pivot = (col..3).max_by(|&i, &j| {
            a[i][col]
                .abs()
                .partial_cmp(&a[j][col].abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })?;
        if a[pivot][col].abs() < 1.0e-20 {
            return None;
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in (col + 1)..3 {
            let factor = a[row][col] / a[col][col];
            for k in col..3 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0; 3];
    for i in (0..3).rev() {
        let sum = ((i + 1)..3).map(|j| a[i][j] * x[j]).sum::<Real>();
        x[i] = (b[i] - sum) / a[i][i];
    }
    Some(x)
}

fn solve_linear_4(mut a: [[Real; 4]; 4], mut b: [Real; 4]) -> Option<[Real; 4]> {
    for col in 0..4 {
        let pivot = (col..4).max_by(|&i, &j| {
            a[i][col]
                .abs()
                .partial_cmp(&a[j][col].abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })?;
        if a[pivot][col].abs() < 1.0e-20 {
            return None;
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in (col + 1)..4 {
            let factor = a[row][col] / a[col][col];
            for k in col..4 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0; 4];
    for i in (0..4).rev() {
        let sum = ((i + 1)..4).map(|j| a[i][j] * x[j]).sum::<Real>();
        x[i] = (b[i] - sum) / a[i][i];
    }
    Some(x)
}
