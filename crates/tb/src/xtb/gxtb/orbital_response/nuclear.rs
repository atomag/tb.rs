//! Nuclear response in the symmetric AO metric gauge.
//!
//! Use the orthonormal chart C(CᵀSC)⁻¹ᐟ². With f the occupation matrix and
//! X = CᵀS' C, the metric density tangent is -C{X,f}Cᵀ/2.
//! The independent-particle response in the chart is -TTᵀ. Its diagonal
//! block projects out the constant potential at fixed spin population.
//! Solve (I + TᵀJT)u = -TᵀB for each nuclear perturbation.

use super::{generalized_eigh, solve_cp_response, CpksOptions};
use crate::electronic::fermi_conserving::conserving_fermi_filling;
use crate::error::{Error, Result};
use crate::{basis::BasisSet, scf::dense_fock::DenseFockInput};
use crate::xtb::gxtb::calculation::{InteractionCurvature, NuclearPotentialResponse};
use crate::xtb::gxtb::exchange::{Fock, NuclearExchange};
use crate::xtb::gxtb::{GxtbCalculation, GxtbFockResponse, GxtbUnrestrictedFockResponse};
use crate::xtb::qvszp::NuclearMetricResponse;
use crate::xtb::{EnergyResult, ScfOptions};
use mctc::io::PeriodicBoundary;
use ndarray::{s, Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut1, ArrayViewMut2, Axis, ShapeBuilder};
use std::collections::BTreeMap;
use std::ops::Range;

/// Energy and Cartesian derivatives of one fixed-density energy component.
#[derive(Debug)]
pub struct NuclearEnergyTerm {
    /// Energy in Hartree.
    pub energy: f64,
    /// Atom-major gradient in Hartree/Bohr.
    pub gradient: Array1<f64>,
    /// Atom-major Hessian in Hartree/Bohr².
    pub hessian: Array2<f64>,
}

/// Electronic relaxation and molecular dipole derivatives for nuclear perturbations.
#[derive(Debug)]
pub struct NuclearOrbitalResponse {
    /// Energy of the converged SCF reference for these derivatives.
    pub reference_energy: EnergyResult,
    /// Electronic relaxation in Hartree/Bohr².
    pub relaxation: Array2<f64>,
    /// Metric terms in the fixed-occupation Hessian, in Hartree/Bohr².
    pub metric: Array2<f64>,
    /// Energy components at fixed AO densities.
    pub fixed_density_terms: BTreeMap<&'static str, NuclearEnergyTerm>,
    /// Molecular dipole derivatives in e, in atom-major order. Empty for bulk.
    pub dipole_derivatives: Array2<f64>,
    /// Largest absolute residual in the susceptibility-scaled response equations.
    pub residual_max: f64,
}

impl NuclearOrbitalResponse {
    /// Assemble the Cartesian Hessian and return its molecular dipole derivatives.
    pub fn into_derivatives(self) -> (Array2<f64>, Array2<f64>) {
        let mut hessian = self.metric + self.relaxation;
        for term in self.fixed_density_terms.values() {
            hessian += &term.hessian;
        }
        (hessian, self.dipole_derivatives)
    }
}

type Matrix = Array2<f64>;
const RESPONSE_CACHE_ELEMENTS: usize = (16 * 1024 * 1024) / std::mem::size_of::<f64>();

/// Form Cᵀ A C with the shared BLAS and the symmetry of A.
fn congruence(matrix: &Matrix, basis: ArrayView2<'_, f64>) -> Matrix {
    let left = algebra::blas::gemm_views(basis.t(), matrix.view())
        .expect("compatible response matrix shapes");
    let mut out = algebra::blas::gemm_views(left.view(), basis)
        .expect("compatible response matrix shapes");
    for i in 0..out.nrows() {
        for j in 0..i {
            out[[j, i]] = out[[i, j]];
        }
    }
    out
}

struct DipoleResponse {
    fock: [Matrix; 3],
    derivatives: Matrix,
}

struct CartesianColumn {
    metric: Array1<f64>,
    metric_cross: Array1<f64>,
    dipole: [f64; 3],
}

struct CartesianMetric<const N: usize> {
    overlap: Matrix,
    chart: [Matrix; N],
    dipole: [f64; 3],
}

struct CartesianRows<'a> {
    metric: ArrayViewMut2<'a, f64>,
    cross: ArrayViewMut2<'a, f64>,
    relaxation: ArrayViewMut2<'a, f64>,
    dipole: Option<ArrayViewMut2<'a, f64>>,
}

impl<'a> CartesianRows<'a> {
    fn split_at(self, rows: usize) -> (Self, Self) {
        let (metric, metric_tail) = self.metric.split_at(Axis(0), rows);
        let (cross, cross_tail) = self.cross.split_at(Axis(0), rows);
        let (relaxation, relaxation_tail) = self.relaxation.split_at(Axis(0), rows);
        let (dipole, dipole_tail) = self.dipole.map(|matrix| matrix.split_at(Axis(0), rows)).unzip();
        (
            Self { metric, cross, relaxation, dipole },
            Self {
                metric: metric_tail, cross: cross_tail, relaxation: relaxation_tail, dipole: dipole_tail,
            },
        )
    }

    fn store_geometry(&mut self, row: usize, column: CartesianColumn) {
        self.metric.row_mut(row).scaled_add(1.0, &column.metric);
        self.cross.row_mut(row).assign(&column.metric_cross);
        if let Some(dipole) = &mut self.dipole {
            for (target, value) in dipole.row_mut(row).iter_mut().zip(column.dipole) {
                *target += value;
            }
        }
    }

    fn store_relaxation(
        &mut self,
        row: usize,
        relaxed: Array1<f64>,
        field_source: Option<&Matrix>,
        amplitude: ArrayView1<'_, f64>,
    ) {
        self.relaxation.row_mut(row).assign(&relaxed);
        if let (Some(dipole), Some(field)) = (&mut self.dipole, field_source) {
            dipole.row_mut(row).scaled_add(-1.0, &field.t().dot(&amplitude));
        }
    }
}

struct ElectronicKernel<'a> {
    scc: NuclearPotentialResponse<'a>,
    exchange: &'a NuclearExchange,
    exchange_owner: &'a Fock,
    input: DenseFockInput<'a>,
}

impl ElectronicKernel<'_> {
    fn apply<const N: usize>(&mut self, density: &[Matrix; N]) -> Result<[Matrix; N]> {
        self.scc.prepare(self.input.structure, density);
        let mut fock = self.exchange.jacobian(
            self.exchange_owner, self.input, density, self.scc.shell_charge_change(),
        )?;
        self.scc.add_fock(&mut fock, None);
        Ok(fock)
    }

    fn apply_and_contract<const N: usize>(
        &mut self,
        density: &[Matrix; N],
        overlap_weight: &mut Matrix,
    ) -> Result<([Matrix; N], Array1<f64>)> {
        self.scc.prepare(self.input.structure, density);
        let (mut fock, gradient) = self.exchange.jacobian_and_contract(
            self.exchange_owner, self.input, density,
            self.scc.shell_charge_change(), overlap_weight,
        )?;
        self.scc.add_fock(&mut fock, None);
        Ok((fock, gradient))
    }

    fn apply_panel<const N: usize>(
        &mut self,
        densities: &[[Matrix; N]],
    ) -> Result<Vec<[Matrix; N]>> {
        if let [density] = densities {
            return Ok(vec![self.apply(density)?]);
        }
        let scc = self.scc.prepare_panel(self.input.structure, densities)?;
        let charges = scc.iter().map(|(_, charge)| charge.view()).collect::<Vec<_>>();
        let mut fock = self.exchange.jacobian_panel(
            self.exchange_owner, self.input, densities, &charges,
        )?;
        for (matrix, (potential, _)) in fock.iter_mut().zip(scc) {
            self.scc.add_fock(matrix, Some(&potential));
        }
        Ok(fock)
    }
}

trait NuclearKernel<const N: usize> {
    fn interactions(&mut self) -> &mut crate::container::ContainerCache;

    fn with_interactions<T>(
        &mut self, retained: &mut crate::container::ContainerCache,
        run: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        std::mem::swap(self.interactions(),retained);
        let result=run(self);
        std::mem::swap(self.interactions(),retained);
        result
    }

    fn jacobian(&mut self, density: &[Matrix; N]) -> Result<[Matrix; N]>;
    fn contract(&mut self, density: &[Matrix; N], metric: &Matrix) -> Result<Matrix>;
}

impl NuclearKernel<1> for GxtbFockResponse<'_> {
    fn interactions(&mut self) -> &mut crate::container::ContainerCache { self.runtime.interaction_cache_mut() }

    fn jacobian(&mut self, density: &[Matrix; 1]) -> Result<[Matrix; 1]> {
        Ok([self.apply(&density[0])?])
    }

    fn contract(&mut self, density: &[Matrix; 1], metric: &Matrix) -> Result<Matrix> {
        Ok(self
            .explicit_nuclear_derivative_contraction(&density[0], metric)?
            .gradient)
    }
}

impl NuclearKernel<2> for GxtbUnrestrictedFockResponse<'_> {
    fn interactions(&mut self) -> &mut crate::container::ContainerCache { self.runtime.interaction_cache_mut() }

    fn jacobian(&mut self, density: &[Matrix; 2]) -> Result<[Matrix; 2]> {
        self.apply(density)
    }

    fn contract(&mut self, density: &[Matrix; 2], metric: &Matrix) -> Result<Matrix> {
        Ok(self
            .explicit_nuclear_derivative_contraction(density, metric)?
            .gradient)
    }
}

struct Pair {
    i: usize,
    j: usize,
    factor: f64,
}

struct SpinOrbitals {
    coefficients: Matrix,
    energies: Array1<f64>,
    occupation: Array1<f64>,
    pairs: Vec<Pair>,
    slope_sum: f64,
    occupied_virtual_split: Option<usize>,
}

impl SpinOrbitals {
    fn new(
        fock: &Matrix,
        overlap: &Matrix,
        population: f64,
        capacity: f64,
        kt: f64,
    ) -> Result<Self> {
        let (energies, coefficients) = generalized_eigh(fock, overlap)?;
        let n = energies.len();
        let mut occupation = Array1::zeros(n);
        let mut vacancy = Array1::zeros(n);
        if kt > 0.0 {
            let report =
                conserving_fermi_filling(population, kt, energies.view(), &mut occupation)?;
            if let Some(mu) = report.relative_chemical_potential {
                for (v, &energy) in vacancy.iter_mut().zip(&energies) {
                    let z = ((energy - report.energy_reference) - mu) / kt;
                    let tail = z.exp().min(f64::MAX);
                    *v = tail / (1.0 + tail);
                }
            } else {
                vacancy.fill(1.0 - population / n as f64);
            }
        } else {
            if population < 0.0 || population > n as f64 || population != population.round() {
                return Err(Error::UnsupportedProperty(
                    "zero-temperature nuclear response requires integer spin populations".into(),
                ));
            }
            occupation.slice_mut(s![..population as usize]).fill(1.0);
        }
        occupation *= capacity;
        let mut slope_sum = 0.0;
        let mut pairs = Vec::new();
        for i in 0..n {
            if kt > 0.0 {
                let slope = occupation[i] * vacancy[i] / kt;
                if slope > 0.0 {
                    slope_sum += slope;
                    pairs.push(Pair {
                        i,
                        j: i,
                        factor: slope.sqrt(),
                    });
                }
            }
            for j in i + 1..n {
                let gap = energies[j] - energies[i];
                let slope = if kt > 0.0 {
                    // Evaluate the Fermi divided difference without subtracting nearby occupations.
                    let z = gap / kt;
                    let divided = if z == 0.0 {
                        kt.recip()
                    } else {
                        -(-z).exp_m1() / gap
                    };
                    occupation[i] * vacancy[j] * divided
                } else if occupation[i] == occupation[j] {
                    0.0
                } else {
                    if gap <= 1.0e-8 {
                        return Err(Error::Numerical(
                            "zero-temperature nuclear response requires a positive orbital gap"
                                .into(),
                        ));
                    }
                    (occupation[i] - occupation[j]) / gap
                };
                if slope > 0.0 {
                    pairs.push(Pair {
                        i,
                        j,
                        factor: (0.5 * slope).sqrt(),
                    });
                }
            }
        }
        if !slope_sum.is_finite() || pairs.iter().any(|p| !p.factor.is_finite()) {
            return Err(Error::Numerical("nonfinite Fermi response".into()));
        }
        // The Fermi tails can underflow. Use the rectangular transform only
        // when the retained pairs form the complete occupied-virtual block.
        let occupied_virtual_split = pairs.first().map(|p| p.j).filter(|&split| {
            let virtuals = n - split;
            split > 0 && pairs.len() == split * virtuals
                && pairs.iter().enumerate().all(|(index, pair)| {
                    pair.i == index / virtuals && pair.j == split + index % virtuals
                })
        });
        Ok(Self {
            coefficients,
            energies,
            occupation,
            pairs,
            slope_sum,
            occupied_virtual_split,
        })
    }

    fn to_mo(&self, matrix: &Matrix) -> Matrix {
        congruence(matrix, self.coefficients.view())
    }

    fn to_ao(&self, matrix: &Matrix) -> Matrix {
        congruence(matrix, self.coefficients.t())
    }

    // A metric weight contains at least one occupied index in each term.
    // Keep its occupied columns and restore symmetry after the AO transform.
    fn metric_chart(&self, matrix: &Matrix) -> Matrix {
        let Some(split) = self.metric_split() else {
            return self.to_mo(matrix);
        };
        let occupied = self.coefficients.slice(s![.., ..split]);
        let right = algebra::blas::gemm_views(matrix.view(), occupied)
            .expect("compatible occupied metric columns");
        algebra::blas::gemm_views(self.coefficients.t(), right.view())
            .expect("compatible metric transform")
    }

    fn metric_split(&self) -> Option<usize> {
        self.occupied_virtual_split.filter(|&split| {
            self.occupation.slice(s![split..]).iter().all(|&f| f == 0.0)
        })
    }

    fn metric_to_ao(&self, matrix: &Matrix) -> Matrix {
        if matrix.is_square() {
            return self.to_ao(matrix);
        }
        let occupied = self.coefficients.slice(s![.., ..matrix.ncols()]);
        let left = algebra::blas::gemm_views(self.coefficients.view(), matrix.view())
            .expect("compatible metric chart");
        let half = algebra::blas::gemm_views(left.view(), occupied.t())
            .expect("compatible occupied metric columns");
        &half + &half.t()
    }

    fn response_density_ao(&self, amplitudes: ArrayView1<'_, f64>) -> Matrix {
        let Some(split) = self.occupied_virtual_split else {
            return self.to_ao(&self.response_density_mo(amplitudes));
        };
        let occupied = self.coefficients.slice(s![.., ..split]);
        let virtuals = self.coefficients.slice(s![.., split..]);
        let mut block = Matrix::zeros((split, virtuals.ncols()));
        for ((value, pair), &amplitude) in block.iter_mut().zip(&self.pairs).zip(amplitudes) {
            *value = pair.factor * amplitude;
        }
        let left = algebra::blas::gemm_views(occupied, block.view())
            .expect("compatible occupied response block");
        let half = algebra::blas::gemm_views(left.view(), virtuals.t())
            .expect("compatible virtual response block");
        &half + &half.t()
    }

    fn response_density_panel(&self, amplitudes: ArrayView2<'_, f64>) -> Vec<Matrix> {
        let Some(split) = self.occupied_virtual_split.filter(|_| amplitudes.ncols() > 1) else {
            return amplitudes.columns().into_iter()
                .map(|column| self.response_density_ao(column)).collect();
        };
        let occupied = self.coefficients.slice(s![.., ..split]);
        let virtuals = self.coefficients.slice(s![.., split..]);
        let nv = virtuals.ncols();
        let a = self.coefficients.nrows();
        let width = amplitudes.ncols();
        let mut block = Matrix::zeros((split, nv * width));
        for (lane, column) in amplitudes.columns().into_iter().enumerate() {
            let tile = block.slice_mut(s![.., lane * nv..(lane + 1) * nv]);
            for ((value, pair), &amplitude) in tile.into_iter().zip(&self.pairs).zip(column) {
                *value = pair.factor * amplitude;
            }
        }
        let left = algebra::blas::gemm_views(occupied, block.view())
            .expect("compatible occupied panel");
        let mut stacked = Matrix::zeros((width * a, nv));
        for lane in 0..width {
            stacked.slice_mut(s![lane * a..(lane + 1) * a, ..])
                .assign(&left.slice(s![.., lane * nv..(lane + 1) * nv]));
        }
        let half = algebra::blas::gemm_views(stacked.view(), virtuals.t())
            .expect("compatible virtual panel");
        (0..width).map(|lane| {
            let tile = half.slice(s![lane * a..(lane + 1) * a, ..]);
            &tile + &tile.t()
        }).collect()
    }

    fn add_ao_perturbation(&self, fock: &Matrix, mut column: ArrayViewMut1<'_, f64>) {
        let Some(split) = self.occupied_virtual_split else {
            self.add_perturbation(&self.to_mo(fock), column);
            return;
        };
        let occupied = self.coefficients.slice(s![.., ..split]);
        let virtuals = self.coefficients.slice(s![.., split..]);
        let left = algebra::blas::gemm_views(virtuals.t(), fock.view())
            .expect("compatible virtual Fock block");
        let block = algebra::blas::gemm_views(left.view(), occupied)
            .expect("compatible occupied Fock block");
        for (value, pair) in column.iter_mut().zip(&self.pairs) {
            *value += 2.0 * pair.factor * block[[pair.j - split, pair.i]];
        }
    }

    fn metric_density(&self, matrix: &Matrix) -> Matrix {
        let full = matrix.is_square();
        Matrix::from_shape_fn(matrix.dim(), |(i, j)| {
            let occupation = self.occupation[j] + if full { self.occupation[i] } else { 0.0 };
            -0.5 * occupation * matrix[[i, j]]
        })
    }

    fn add_metric_energy(&self, overlap: &Matrix, weight: &mut Matrix) {
        let full = overlap.is_square();
        for ((i, j), value) in weight.indexed_iter_mut() {
            let (ei, ej) = (self.energies[i], self.energies[j]);
            let right = self.occupation[j] * (0.75 * ej + 0.25 * ei);
            let left = if full { self.occupation[i] * (0.75 * ei + 0.25 * ej) } else { 0.0 };
            *value += overlap[[i, j]] * (right + left);
        }
    }

    fn contract_metric_density(&self, density: &Matrix, field: &Matrix) -> f64 {
        let field = field.slice(s![.., ..density.ncols()]);
        let value = density.iter().zip(field).map(|(&p, &f)| p * f).sum::<f64>();
        if density.is_square() { value } else { 2.0 * value }
    }

    fn add_energy_density(&self, amplitudes: ArrayView1<'_, f64>, weight: &mut Matrix) {
        if weight.is_square() {
            let density = self.response_density_mo(amplitudes);
            for ((i, j), value) in weight.indexed_iter_mut() {
                *value -= 0.5 * (self.energies[i] + self.energies[j]) * density[[i, j]];
            }
        } else {
            for (pair, &amplitude) in self.pairs.iter().zip(amplitudes) {
                let (i, j) = (pair.i, pair.j);
                weight[[j, i]] -= 0.5 * (self.energies[i] + self.energies[j]) * pair.factor * amplitude;
            }
        }
    }

    fn response_density_mo(&self, amplitudes: ArrayView1<'_, f64>) -> Matrix {
        let mut density = Matrix::zeros(self.coefficients.dim());
        let mut trace = 0.0;
        for (p, &x) in self.pairs.iter().zip(amplitudes) {
            let value = p.factor * x;
            density[[p.i, p.j]] = value;
            density[[p.j, p.i]] = value;
            if p.i == p.j {
                trace += value;
            }
        }
        for p in self.pairs.iter().filter(|p| p.i == p.j) {
            density[[p.i, p.i]] -= (p.factor * p.factor / self.slope_sum) * trace;
        }
        density
    }

    fn remove_chemical_potential(&self, mut column: ArrayViewMut1<'_, f64>) {
        let diagonal = || self.pairs.iter().enumerate().filter(|(_, p)| p.i == p.j);
        let weighted: f64 = diagonal().map(|(i, p)| p.factor * column[i]).sum();
        for (i, p) in diagonal() {
            column[i] -= p.factor * (weighted / self.slope_sum);
        }
    }

    fn add_perturbation(&self, fock: &Matrix, mut column: ArrayViewMut1<'_, f64>) {
        if !fock.is_square() {
            for (b, p) in column.iter_mut().zip(&self.pairs) {
                *b += 2.0 * p.factor * fock[[p.j, p.i]];
            }
            return;
        }
        for (b, p) in column.iter_mut().zip(&self.pairs) {
            *b += p.factor * fock[[p.i, p.j]];
            if p.i != p.j {
                *b += p.factor * fock[[p.j, p.i]];
            }
        }
    }
}

struct Susceptibility<const N: usize> {
    spins: [SpinOrbitals; N],
    ranges: [Range<usize>; N],
    pairs: usize,
    shell_preconditioner: Option<Matrix>,
}

impl<const N: usize> Susceptibility<N> {
    fn new(spins: [SpinOrbitals; N]) -> Self {
        let mut offset = 0;
        let ranges = std::array::from_fn(|s| {
            let start = offset;
            offset += spins[s].pairs.len();
            start..offset
        });
        Self {
            spins,
            ranges,
            pairs: offset,
            shell_preconditioner: None,
        }
    }

    /// Invert the positive shell-charge part with the Woodbury identity.
    /// The Krylov operator still includes the complete SCC and exchange kernel.
    fn prepare_shell_preconditioner(
        &mut self,
        basis: &BasisSet,
        overlap: &Matrix,
        kernels: &[Matrix],
    ) -> Result<()> {
        let shells = N * basis.nsh;
        if self.pairs == 0 || shells.saturating_mul(self.pairs) > RESPONSE_CACHE_ELEMENTS {
            return Ok(());
        }
        let overlap_mo: [Matrix; N] =
            std::array::from_fn(|s| overlap.dot(&self.spins[s].coefficients));
        let shell_projection = |channel, shell, mut target: ArrayViewMut1<'_, f64>| {
            let ao = basis.iao_sh[shell]..basis.iao_sh[shell] + basis.nao_sh[shell];
            for (s, spin) in self.spins.iter().enumerate() {
                let sign = if channel == 0 || s == 0 { 1.0 } else { -1.0 };
                let sc = &overlap_mo[s];
                let c = &spin.coefficients;
                let mut row = target.slice_mut(s![self.ranges[s].clone()]);
                for (value, pair) in row.iter_mut().zip(&spin.pairs) {
                    let (i, j) = (pair.i, pair.j);
                    let sum: f64 = ao.clone()
                        .map(|mu| c[[mu, i]] * sc[[mu, j]] + c[[mu, j]] * sc[[mu, i]])
                        .sum();
                    let factor = if i == j { 0.5 } else { 1.0 };
                    *value = -sign * factor * pair.factor * sum;
                }
                spin.remove_chemical_potential(row);
            }
        };
        let mut projection = Matrix::zeros((shells, self.pairs));
        for (channel, kernel) in kernels.iter().enumerate() {
            let mut block = Matrix::zeros((basis.nsh, self.pairs));
            for (shell, row) in block.rows_mut().into_iter().enumerate() {
                shell_projection(channel, shell, row);
            }
            let (values, vectors) = crate::lapack::eigenvalues_eigenvectors(kernel)?;
            let sqrt = values.mapv(|v| v.max(0.0).sqrt());
            let start = channel * basis.nsh;
            projection.slice_mut(s![start..start + basis.nsh, ..])
                .assign(&((&vectors * &sqrt).t().dot(&block)));
        }
        // Q = (I + B Bᵀ)⁻¹/² B, up to an orthogonal rotation of its rows.
        // The preconditioner is I - Qᵀ Q.
        let mut gram = projection.dot(&projection.t());
        gram.diag_mut().mapv_inplace(|v| v + 1.0);
        let (values, vectors) = crate::lapack::eigenvalues_eigenvectors(&gram)?;
        let inverse_sqrt = values.mapv(|v| v.max(1.0).sqrt().recip());
        self.shell_preconditioner = Some((&vectors * &inverse_sqrt).t().dot(&projection));
        Ok(())
    }

    fn mo_density(&self, amplitudes: ArrayView1<'_, f64>) -> [Matrix; N] {
        std::array::from_fn(|s| {
            self.spins[s].response_density_mo(amplitudes.slice(s![self.ranges[s].clone()]))
        })
    }

    fn amplitude_density(&self, amplitudes: ArrayView1<'_, f64>) -> [Matrix; N] {
        std::array::from_fn(|s| {
            self.spins[s].response_density_ao(amplitudes.slice(s![self.ranges[s].clone()]))
        })
    }

    fn solve(
        &self,
        rhs: &Matrix,
        mut jacobian: impl FnMut(&[Matrix; N]) -> Result<[Matrix; N]>,
    ) -> Result<(Matrix, f64)> {
        let (amplitude, _, residual) =
            solve_cp_response(rhs, &CpksOptions::default(), |u| self.precondition(u), |u| {
                let density = self.amplitude_density(u.column(0));
                let jvp = jacobian(&density)?;
                let mut out = Matrix::zeros(u.dim());
                for (s, spin) in self.spins.iter().enumerate() {
                    let mut column = out.slice_mut(s![self.ranges[s].clone(), 0]);
                    spin.add_ao_perturbation(&jvp[s], column.view_mut());
                    spin.remove_chemical_potential(column);
                }
                Ok(out + u)
            })?;
        Ok((amplitude, residual))
    }

    fn precondition(&self, v: &Matrix) -> Matrix {
        match &self.shell_preconditioner {
            Some(q) => v - &q.t().dot(&q.dot(v)),
            None => v.clone(),
        }
    }

    fn solve_panel(
        &self,
        rhs: &Matrix,
        mut jacobian: impl FnMut(&[[Matrix; N]]) -> Result<Vec<[Matrix; N]>>,
    ) -> Result<(Matrix, f64)> {
        solve_response_columns(rhs, |u| self.precondition(u), |u| {
            let mut spin_density: [std::vec::IntoIter<Matrix>; N] = std::array::from_fn(|s| {
                self.spins[s].response_density_panel(u.slice(s![self.ranges[s].clone(), ..]))
                    .into_iter()
            });
            let density = (0..u.ncols()).map(|_| {
                std::array::from_fn(|s| spin_density[s].next().expect("one matrix per lane"))
            }).collect::<Vec<[Matrix; N]>>();
            let mut result = u.to_owned();
            for (lane, jvp) in jacobian(&density)?.iter().enumerate() {
                for (s, spin) in self.spins.iter().enumerate() {
                    let mut projected = Array1::zeros(spin.pairs.len());
                    spin.add_ao_perturbation(&jvp[s], projected.view_mut());
                    spin.remove_chemical_potential(projected.view_mut());
                    result.slice_mut(s![self.ranges[s].clone(), lane]).scaled_add(1.0, &projected);
                }
            }
            Ok(result)
        })
    }
}

/// Advance independent CG residuals with a shared Jacobian panel.
fn solve_response_columns(
    rhs: &Matrix,
    precondition: impl Fn(&Matrix) -> Matrix,
    mut apply: impl FnMut(ArrayView2<'_, f64>) -> Result<Matrix>,
) -> Result<(Matrix, f64)> {
    let options = CpksOptions::default();
    let norm = |v: ArrayView1<'_, f64>| {
        v.iter().fold(0.0_f64, |m, &v| if v.is_finite() { m.max(v.abs()) } else { f64::INFINITY })
    };
    let mut solution = precondition(rhs);
    let mut residual = rhs - &apply(solution.view())?;
    let mut norms: Vec<_> = residual.columns().into_iter().map(norm).collect();
    let mut active: Vec<_> = (0..rhs.ncols()).filter(|&i| norms[i] >= options.tolerance).collect();
    let mut direction = precondition(&residual);
    let mut rz: Vec<_> = residual.columns().into_iter().zip(direction.columns())
        .map(|(r, z)| r.dot(&z)).collect();
    for _ in 0..options.max_iterations {
        if active.is_empty() {
            break;
        }
        let packed;
        let directions = if active.len() == rhs.ncols() {
            direction.view()
        } else {
            packed = direction.select(Axis(1), &active);
            packed.view()
        };
        let applied = apply(directions)?;
        let mut advancing = Vec::with_capacity(active.len());
        for (&column, ap) in active.iter().zip(applied.columns()) {
            let p = direction.column(column);
            let curvature = p.dot(&ap);
            let alpha = rz[column] / curvature;
            if curvature <= 0.0 || !alpha.is_finite() || alpha <= 0.0 {
                continue;
            }
            solution.column_mut(column).scaled_add(alpha, &p);
            residual.column_mut(column).scaled_add(-alpha, &ap);
            norms[column] = norm(residual.column(column));
            if norms[column] >= options.tolerance {
                advancing.push(column);
            }
        }
        active.clear();
        if advancing.is_empty() {
            break;
        }
        let z = if advancing.len() == rhs.ncols() {
            precondition(&residual)
        } else {
            precondition(&residual.select(Axis(1), &advancing))
        };
        for (column, z) in advancing.into_iter().zip(z.columns()) {
            let next = residual.column(column).dot(&z);
            let beta = next / rz[column];
            if next <= 0.0 || !beta.is_finite() {
                continue;
            }
            rz[column] = next;
            direction.column_mut(column).zip_mut_with(&z, |p, &z| *p = z + beta * *p);
            active.push(column);
        }
    }
    for (column, error) in norms.iter_mut().enumerate() {
        if *error >= options.tolerance {
            let rhs = rhs.slice(s![.., column..=column]).to_owned();
            let (value, _, residual) =
                solve_cp_response(&rhs, &options, &precondition, |v| apply(v.view()))?;
            solution.column_mut(column).assign(&value.column(0));
            *error = residual;
        }
    }
    Ok((solution, norms.into_iter().fold(0.0, f64::max)))
}

fn dipole_adjoint<const N: usize>(
    kernel: &mut impl NuclearKernel<N>,
    spins: [SpinOrbitals; N],
    dipole: DipoleResponse,
) -> Result<Matrix> {
    let response = Susceptibility::new(spins);
    let mut derivatives = dipole.derivatives;
    let dof = derivatives.nrows();
    for (beta, field) in dipole.fock.iter().enumerate() {
        let mut source = Matrix::zeros((response.pairs, 1));
        for (s, spin) in response.spins.iter().enumerate() {
            let mut column = source.slice_mut(s![response.ranges[s].clone(), 0]);
            spin.add_perturbation(&spin.to_mo(field), column.view_mut());
            spin.remove_chemical_potential(column);
        }
        let (amplitude, _) = response.solve(&-source, |density| kernel.jacobian(density))?;
        let density_mo = response.mo_density(amplitude.column(0));
        let field_density = response.amplitude_density(amplitude.column(0));
        let jvp = kernel.jacobian(&field_density)?;
        let mut overlap_weight = Matrix::zeros(field.dim());
        for (s, spin) in response.spins.iter().enumerate() {
            let p = &density_mo[s];
            let screened_field = spin.to_mo(&(field + &jvp[s]));
            // The metric tangent contributes half of each anticommutator {e,P} and {f,F}.
            let weight = Matrix::from_shape_fn(field.dim(), |(i, j)| {
                0.5 * ((spin.energies[i] + spin.energies[j]) * p[[i, j]]
                    + (spin.occupation[i] + spin.occupation[j]) * screened_field[[i, j]])
            });
            overlap_weight += &spin.to_ao(&weight);
        }
        let fock_weight = field_density.map(|p| -p);
        let gradient = kernel
            .contract(&fock_weight, &overlap_weight)?
            .into_shape_with_order(dof)?;
        derivatives.column_mut(beta).scaled_add(1.0, &gradient);
    }
    if derivatives.iter().any(|v| !v.is_finite()) {
        return Err(Error::Numerical("nonfinite dipole derivative".into()));
    }
    Ok(derivatives)
}

fn nuclear_response<const N: usize>(
    spins: [SpinOrbitals; N],
    mut dipole: Option<DipoleResponse>,
    calculation: &GxtbCalculation,
    reference_energy: EnergyResult,
    cache_limit: usize,
    interaction: Option<InteractionCurvature>,
) -> Result<NuclearOrbitalResponse> {
    let dof = 3 * calculation.structure().natoms;
    let nao = calculation.basis().nao();
    let mut response = Susceptibility::new(spins);
    let pairs = response.pairs;
    // Cap the optional cache of Cartesian sources at 16 MiB.
    // Larger systems apply the transpose of the source map in AO space.
    let cache = pairs.checked_mul(dof).filter(|&size| size <= cache_limit)
        .map(|_| Matrix::zeros((pairs, dof)));
    let mut energy_density = Matrix::zeros((nao, nao));
    for spin in &response.spins {
        let weighted = &spin.energies * &spin.occupation;
        energy_density += &(&spin.coefficients * &weighted).dot(&spin.coefficients.t());
    }
    let (metric, mut fixed_density_terms, mut potential, h0) =
        calculation.nuclear_metric_response(&energy_density, interaction)?;
    let NuclearMetricResponse {
        first,
        weighted_second,
        charge_derivatives: charges,
        basis_derivatives: basis,
    } = metric;
    calculation.add_dispersion_curvature(
        &charges.first,
        &first,
        &basis.descriptors,
        &mut potential,
        &mut fixed_density_terms,
    )?;
    let (exchange_owner, exchange, core) =
        calculation.add_basis_curvatures(&basis, &charges, &first, h0, &mut potential, &mut fixed_density_terms)?;
    let state = calculation.state()?.ok_or_else(|| {
        Error::InvalidInput("missing exchange response density".into())
    })?;
    let exchange_input = DenseFockInput {
        structure: calculation.prepared_nuclear_structure(),
        basis: calculation.basis(),
        overlap: calculation.overlap()?,
        density: &state.density,
        nspin: N,
        charge_shell_charges: Some(state.qsh[0].view()),
    };
    response.prepare_shell_preconditioner(
        exchange_input.basis, exchange_input.overlap, potential.shell_kernels(),
    )?;
    let ranges = &response.ranges;
    let spins = &response.spins;
    let build_kernel = || ElectronicKernel {
        scc: core.potential_response(exchange_input.structure, &potential, N),
        exchange: &exchange,
        exchange_owner: &exchange_owner,
        input: exchange_input,
    };
    let field_mo: Option<[[Matrix; 3]; N]> = dipole.as_ref().map(|dipole| {
        std::array::from_fn(|s| std::array::from_fn(|b| spins[s].to_mo(&dipole.fock[b])))
    });
    let field_source = field_mo.as_ref().map(|fields| {
        let mut sources = Matrix::zeros((pairs, 3));
        for (s, spin) in spins.iter().enumerate() {
            for beta in 0..3 {
                let mut column = sources.slice_mut(s![ranges[s].clone(), beta]);
                spin.add_perturbation(&fields[s][beta], column.view_mut());
                spin.remove_chemical_potential(column);
            }
        }
        sources
    });

    let metric_tangent = |x| {
        let sx = first.direction(x);
        let x_mo: [Matrix; N] = std::array::from_fn(|s| spins[s].metric_chart(&sx));
        let mut ir = [0.0; 3];
        let px = std::array::from_fn(|s| {
            let px_mo = spins[s].metric_density(&x_mo[s]);
            if let Some(fields) = &field_mo {
                for (value, field) in ir.iter_mut().zip(&fields[s]) {
                    *value -= spins[s].contract_metric_density(&px_mo, field);
                }
            }
            spins[s].metric_to_ao(&px_mo)
        });
        (CartesianMetric { overlap: sx, chart: x_mo, dipole: ir }, px)
    };
    let assemble = |x, tangent: CartesianMetric<N>, jpx: [Matrix; N]| -> Result<(Array1<f64>, CartesianColumn)> {
        let CartesianMetric { overlap: sx, chart: x_mo, dipole: ir } = tangent;
        let mut weight = Matrix::zeros((nao, nao));
        let mut fock_weight = Matrix::zeros((nao, nao));
        let mut fock_x = core.direction(exchange_input.structure, &basis.descriptors.first, &potential, &sx, x)?;
        let exchange_x = exchange.direction(&exchange_owner, exchange_input, x, sx.view())?;
        for (fock, exchange) in fock_x.iter_mut().zip(exchange_x) {
            *fock += &exchange;
        }
        let mut source = Array1::zeros(pairs);
        for (s, spin) in spins.iter().enumerate() {
            let mut column = source.slice_mut(s![ranges[s].clone()]);
            let jpx_mo = spin.metric_chart(&jpx[s]);
            let fock_mo = spin.metric_chart(&fock_x[s]);
            spin.add_perturbation(&jpx_mo, column.view_mut());
            spin.add_perturbation(&fock_mo, column.view_mut());
            for (source, p) in column.iter_mut().zip(&spin.pairs) {
                let scale = if p.i == p.j { 0.5 } else { 1.0 };
                *source -= scale * p.factor * (spin.energies[p.i] + spin.energies[p.j])
                    * x_mo[s][[p.j, p.i]];
            }
            spin.remove_chemical_potential(column);
            let mut spin_weight = spin.metric_density(&jpx_mo);
            spin.add_metric_energy(&x_mo[s], &mut spin_weight);
            weight += &spin.metric_to_ao(&spin_weight);
            fock_weight += &spin.metric_to_ao(&spin.metric_density(&fock_mo));
        }
        if source.iter().any(|v| !v.is_finite()) {
            return Err(Error::Numerical("nonfinite nuclear response source".into()));
        }
        Ok((source, CartesianColumn {
            metric: first.contract(weight.view()),
            metric_cross: first.contract(fock_weight.view()),
            dipole: ir,
        }))
    };

    let contract = |amplitude: ArrayView1<'_, f64>, electronic: &mut ElectronicKernel<'_>| {
        let density = response.amplitude_density(amplitude);
        let mut overlap_weight = Matrix::zeros((nao, nao));
        let (jvp, mut row) = electronic.apply_and_contract(&density, &mut overlap_weight)?;
        for (s, (spin, fock)) in spins.iter().zip(&jvp).enumerate() {
            let mut weight = spin.metric_density(&spin.metric_chart(fock));
            spin.add_energy_density(amplitude.slice(s![ranges[s].clone()]), &mut weight);
            overlap_weight += &spin.metric_to_ao(&weight);
        }
        row += &electronic.scc.contract(&density, &basis.descriptors.first, &mut overlap_weight)?;
        row += &first.contract(overlap_weight.view());
        Ok::<_, Error>(row)
    };

    let mut metric = -weighted_second;
    let mut cross = Matrix::zeros((dof, dof));
    let mut relaxation = Matrix::zeros((dof, dof).f());
    let rows = CartesianRows {
        metric: metric.view_mut(),
        cross: cross.view_mut(),
        relaxation: relaxation.view_mut().reversed_axes(),
        dipole: dipole.as_mut().map(|dipole| dipole.derivatives.view_mut()),
    };
    let mut residual_max = 0.0_f64;

    if let Some(mixed) = cache {
        let mut mixed = mixed;
        let mut electronic = build_kernel();
        let mut rows = rows;
        for (x, mut target) in mixed.columns_mut().into_iter().enumerate() {
            let (tangent, density) = metric_tangent(x);
            let (source, column) = assemble(x, tangent, electronic.apply(&density)?)?;
            target.assign(&source);
            rows.store_geometry(x, column);
        }
        for x in 0..dof {
            let rhs = -mixed.slice(s![.., x..=x]).to_owned();
            let (amplitude, residual) = response.solve(&rhs, |density| electronic.apply(density))?;
            residual_max = residual_max.max(residual);
            let amplitude = amplitude.column(0);
            rows.store_relaxation(x, mixed.t().dot(&amplitude), field_source.as_ref(), amplitude);
        }
    } else {
        let ao_elements = N.saturating_mul(nao).saturating_mul(nao).max(1);
        let panel_width = (RESPONSE_CACHE_ELEMENTS / ao_elements).max(1).min(dof.max(1));
        let panel_count = dof.div_ceil(panel_width);
        let workers = crate::parallel::thread_count(panel_count, panel_count, 1);
        let run = |start: usize, mut rows: CartesianRows<'_>| -> Result<f64> {
            let mut electronic = build_kernel();
            let mut residual_max = 0.0_f64;
            let count = rows.metric.nrows();
            for row in (0..count).step_by(panel_width) {
                let width = panel_width.min(count - row);
                let mut rhs = Matrix::zeros((pairs, width).f());
                let (tangents, density): (Vec<_>, Vec<_>) =
                    (start + row..start + row + width).map(metric_tangent).unzip();
                let applied = electronic.apply_panel(&density)?;
                drop(density);
                for (lane, (mut target, (tangent, jpx))) in rhs.columns_mut().into_iter()
                    .zip(tangents.into_iter().zip(applied)).enumerate()
                {
                    let (source, column) = assemble(start + row + lane, tangent, jpx)?;
                    target.zip_mut_with(&source, |r, &s| *r = -s);
                    rows.store_geometry(row + lane, column);
                }
                let (amplitudes, residual) = if width == 1 {
                    response.solve(&rhs, |density| electronic.apply(density))?
                } else {
                    response.solve_panel(&rhs, |density| electronic.apply_panel(density))?
                };
                residual_max = residual_max.max(residual);
                for (lane, amplitude) in amplitudes.columns().into_iter().enumerate() {
                    let relaxed = contract(amplitude, &mut electronic)?;
                    rows.store_relaxation(row + lane, relaxed, field_source.as_ref(), amplitude);
                }
            }
            Ok(residual_max)
        };
        if workers == 1 {
            residual_max = run(0, rows)?;
        } else {
            #[cfg(not(target_arch = "wasm32"))]
            {
                use std::sync::Mutex;
                let mut rows = rows;
                let mut start = 0;
                let mut tasks = Vec::with_capacity(workers);
                let mut output = Vec::with_capacity(workers);
                for worker in 0..workers {
                    let end = (((worker + 1) * panel_count / workers) * panel_width).min(dof);
                    let (head, tail) = rows.split_at(end - start);
                    tasks.push(Mutex::new(Some((start, head))));
                    output.push(Mutex::new(Ok(0.0_f64)));
                    rows = tail;
                    start = end;
                }
                crate::parallel::parallel_for(workers, |worker| {
                    let (start, rows) = tasks[worker].lock().expect("exclusive worker input")
                        .take().expect("one row block per worker");
                    *output[worker].lock().expect("exclusive worker output") = run(start, rows);
                });
                for result in output {
                    residual_max = residual_max.max(result.into_inner().expect("worker completed")?);
                }
            }
            #[cfg(target_arch = "wasm32")]
            unreachable!("WASM uses one CPU response worker");
        }
    }
    // The metric contains the explicit Fock cross derivative on both axes.
    metric += &cross;
    metric += &cross.t();
    let dipole = dipole.map_or_else(|| Matrix::zeros((0, 3)), |d| d.derivatives);
    if relaxation
        .iter()
        .chain(metric.iter())
        .chain(dipole.iter())
        .any(|v| !v.is_finite())
    {
        return Err(Error::Numerical("nonfinite nuclear response output".into()));
    }
    Ok(NuclearOrbitalResponse {
        reference_energy,
        relaxation,
        metric,
        fixed_density_terms,
        dipole_derivatives: dipole,
        residual_max,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn streamed_nuclear_response_matches_cached_columns() {
        use crate::xtb::{ElectronicTemperature, Gxtb};
        use mctc::io::{Element, Structure};

        let mut water = Structure::new(
            vec![Element::O, Element::H, Element::H],
            vec![[0.0, 0.0, 0.0].into(), [1.43, 0.0, 1.10].into(), [-1.43, 0.0, 1.10].into()],
        ).unwrap();
        water.total_charge = 1.0;
        water.num_unpaired = 1;
        let options = ScfOptions {
            energy_tolerance: 1.0e-12,
            density_tolerance: 1.0e-10,
            electronic_temperature: ElectronicTemperature::Explicit(0.15),
            ..Default::default()
        };
        let method = Gxtb::default().with_spin_polarization();
        let mut calculation = method.prepare(water).unwrap();
        let reference = calculation.converged_nuclear_energy(&options).unwrap();
        let run = |limit| {
            let NuclearReference::Unrestricted(_, spins, dipole) =
                calculation.nuclear_reference(&options, &mut Default::default()).unwrap()
            else {
                panic!("expected unrestricted g-xTB reference");
            };
            nuclear_response(spins, dipole, &calculation, reference.clone(), limit, None).unwrap()
        };
        let cached = run(RESPONSE_CACHE_ELEMENTS);
        let streamed = run(0);
        for (a, b) in [(&cached.relaxation, &streamed.relaxation), (&cached.metric, &streamed.metric),
            (&cached.dipole_derivatives, &streamed.dipole_derivatives)]
        {
            let error = (a - b).iter().fold(0.0_f64, |norm, &value| norm.max(value.abs()));
            assert!(error < 1.0e-8, "streamed response error {error:e}");
        }
    }

    #[test]
    fn batched_response_matches_a_direct_solve() {
        let operator = array![
            [2.0, 0.3, 0.2, 0.0],
            [0.3, 1.5, 0.0, 0.2],
            [0.2, 0.0, 3.0, 0.8],
            [0.0, 0.2, 0.8, 2.5],
        ];
        let rhs = array![[1.0, 0.0, 0.3], [-1.0, 0.0, 0.4], [0.5, 0.0, 1.1], [0.2, 0.0, -0.5]];
        let (actual, residual) =
            solve_response_columns(&rhs, Matrix::clone, |v| Ok(operator.dot(&v))).unwrap();
        assert!(residual < CpksOptions::default().tolerance);
        let expected = algebra::lapack::solve_linear_matrix(&operator, &rhs).unwrap();
        assert!((&actual - &expected).iter().all(|v| v.abs() < 1.0e-11));
    }

    #[test]
    fn thermal_susceptibility_conserves_population_with_degenerate_orbitals() {
        let kt = 0.09;
        let overlap = Matrix::eye(4);
        let fock = Matrix::from_diag(&array![-0.21, 0.08, 0.08, 0.31]);
        let spin = SpinOrbitals::new(&fock, &overlap, 2.3, 2.0, kt).unwrap();
        let field = array![
            [0.22, -0.3, 0.5, 0.1],
            [-0.3, 0.1, 0.6, 0.0],
            [0.5, 0.6, -0.3, 0.2],
            [0.1, 0.0, 0.2, -0.45],
        ];
        let mo_field = spin.to_mo(&field);
        let mut amplitudes = Array1::zeros(spin.pairs.len());
        spin.add_perturbation(&mo_field, amplitudes.view_mut());
        spin.remove_chemical_potential(amplitudes.view_mut());
        let density = spin.response_density_mo((-amplitudes).view());
        let slopes = spin.occupation.mapv(|f| -f * (1.0 - 0.5 * f) / kt);
        let chemical_potential = slopes.dot(&mo_field.diag()) / slopes.sum();
        let expected = Matrix::from_shape_fn((4, 4), |(i, j)| {
            if i == j {
                slopes[i] * (mo_field[[i, i]] - chemical_potential)
            } else if spin.energies[i] == spin.energies[j] {
                slopes[i] * mo_field[[i, j]]
            } else {
                mo_field[[i, j]] * (spin.occupation[i] - spin.occupation[j])
                    / (spin.energies[i] - spin.energies[j])
            }
        });
        assert!(density.diag().sum().abs() < 1.0e-14);
        assert!(density[[1, 2]].abs() > 1.0e-2);
        assert!((&density - &expected).iter().all(|v| v.abs() < 1.0e-14));
    }
}

fn explicit_dipole(
    charges: &Array1<f64>,
    fock: [Matrix; 3],
    mut lowering: impl FnMut(usize) -> Result<Matrix>,
) -> Result<DipoleResponse> {
    let mut result = Matrix::zeros((3 * charges.len(), 3));
    for beta in 0..3 {
        let integral = lowering(beta)?;
        for (atom, &charge) in charges.iter().enumerate() {
            for axis in 0..3 {
                result[[3 * atom + axis, beta]] = -integral[[atom, axis]];
            }
            result[[3 * atom + beta, beta]] += charge;
        }
    }
    Ok(DipoleResponse {
        fock,
        derivatives: result,
    })
}

enum NuclearReference<'a> {
    Restricted(
        GxtbFockResponse<'a>,
        [SpinOrbitals; 1],
        Option<DipoleResponse>,
    ),
    Unrestricted(
        GxtbUnrestrictedFockResponse<'a>,
        [SpinOrbitals; 2],
        Option<DipoleResponse>,
    ),
}

impl GxtbCalculation {
    /// Compute fixed-lattice Gamma nuclear curvature and molecular dipole derivatives.
    pub fn nuclear_orbital_response(
        &mut self,
        options: &ScfOptions,
    ) -> Result<NuclearOrbitalResponse> {
        let energy = self.converged_nuclear_energy(options)?;
        self.nuclear_response_at_energy(options, energy)
    }

    /// Evaluate the Hessian at the accepted state with the same numerical settings.
    pub fn retained_nuclear_response(&mut self, options: &ScfOptions) -> Result<NuclearOrbitalResponse> {
        if !self.supports_nuclear_hessian(options) {
            return Err(Error::UnsupportedProperty("unsupported retained nuclear response".into()));
        }
        let energy = self.accepted_energy()?;
        self.nuclear_response_at_energy(options, energy)
    }

    fn nuclear_response_at_energy(&mut self, options: &ScfOptions, energy: EnergyResult) -> Result<NuclearOrbitalResponse> {
        let interaction = self.interaction_curvature()?;
        self.with_response_interactions(|calc, cache| match calc.nuclear_reference(options, cache)? {
            NuclearReference::Restricted(operator, spins, dipole) => {
                drop(operator);
                nuclear_response(spins, dipole, calc, energy, RESPONSE_CACHE_ELEMENTS, interaction)
            }
            NuclearReference::Unrestricted(operator, spins, dipole) => {
                drop(operator);
                nuclear_response(spins, dipole, calc, energy, RESPONSE_CACHE_ELEMENTS, interaction)
            }
        })
    }

    /// Return the converged SCF energy and molecular dipole derivatives in atomic units.
    /// Use three electric-field adjoint solves without assembling the nuclear Hessian.
    pub fn nuclear_dipole_derivatives(
        &mut self,
        options: &ScfOptions,
    ) -> Result<(EnergyResult, Array2<f64>)> {
        if self.structure().periodic != PeriodicBoundary::None {
            return Err(Error::UnsupportedProperty(
                "molecular dipole derivatives require a nonperiodic structure".into(),
            ));
        }
        let energy = self.converged_nuclear_energy(options)?;
        let derivatives = self.retained_nuclear_dipole_derivatives(options)?;
        Ok((energy, derivatives))
    }

    /// Differentiate the molecular dipole of the accepted state with unchanged settings.
    pub fn retained_nuclear_dipole_derivatives(&mut self, options: &ScfOptions) -> Result<Array2<f64>> {
        if self.structure().periodic != PeriodicBoundary::None || !self.supports_nuclear_hessian(options)
            || self.last_total_energy().is_none() {
            return Err(Error::UnsupportedProperty("dipole derivatives require an accepted molecular reference".into()));
        }
        self.with_response_interactions(|calc, cache| match calc.nuclear_reference(options,cache)? {
            NuclearReference::Restricted(mut op, spins, Some(dipole)) =>
                op.with_interactions(cache, |op| dipole_adjoint(op, spins, dipole)),
            NuclearReference::Unrestricted(mut op, spins, Some(dipole)) =>
                op.with_interactions(cache, |op| dipole_adjoint(op, spins, dipole)),
            _ => Err(Error::Numerical("missing molecular dipole response".into())),
        })
    }

    fn converged_nuclear_energy(&mut self, options: &ScfOptions) -> Result<EnergyResult> {
        if !self.supports_nuclear_hessian(options) {
            let method = if self.structure().periodic == PeriodicBoundary::None {
                "molecular g-xTB"
            } else {
                "periodic g-xTB"
            };
            return Err(Error::UnsupportedProperty(format!(
                "analytical Hessian not available for {method} with this configuration"
            )));
        }
        let energy = self.energy(options)?;
        if !energy.convergence.converged || !energy.total.is_finite() {
            return Err(Error::Convergence(
                "g-xTB nuclear orbital response requires a converged reference".into(),
            ));
        }
        Ok(energy)
    }

    fn nuclear_reference(&self, options: &ScfOptions, cache:&mut crate::container::ContainerCache) -> Result<NuclearReference<'_>> {
        let kt = self.temperature(options.electronic_temperature)?;
        let molecular = self.structure().periodic == PeriodicBoundary::None;
        let state = self
            .state()?
            .ok_or_else(|| Error::Numerical("missing converged g-xTB state".into()))?;
        if state.nel.len() != 2 || state.nel.iter().any(|&n| !n.is_finite() || n < 0.0) {
            return Err(Error::InvalidInput(
                "invalid g-xTB nuclear response populations".into(),
            ));
        }
        match state.density.as_slice() {
            [p] if state.nel[0] == state.nel[1] => {
                let mut op = self.fock_response(p, options)?;
                let spin = SpinOrbitals::new(&op.with_interactions(cache, |op| op.fock())?, &op.overlap()?, state.nel[0], 2.0, kt)?;
                let dipole = if molecular {
                    let fields = op.unit_field_focks()?;
                    let charges = op.state().qat[0].clone();
                    Some(explicit_dipole(&charges, fields, |beta| {
                        Ok(op.unit_field_ao_lowering_gradient(p, beta)?.gradient)
                    })?)
                } else {
                    None
                };
                Ok(NuclearReference::Restricted(op, [spin], dipole))
            }
            [pa, pb] => {
                let mut op = self.unrestricted_fock_response(&[pa.clone(), pb.clone()], options)?;
                let (f, overlap) = (op.with_interactions(cache, |op| op.focks())?, op.overlap()?);
                let spins = [
                    SpinOrbitals::new(&f[0], &overlap, state.nel[0], 1.0, kt)?,
                    SpinOrbitals::new(&f[1], &overlap, state.nel[1], 1.0, kt)?,
                ];
                let dipole = if molecular {
                    let fields = op.unit_field_focks()?;
                    let total = pa + pb;
                    let charges = op.state().qat[0].clone();
                    Some(explicit_dipole(&charges, fields, |beta| {
                        Ok(op.unit_field_ao_lowering_gradient(&total, beta)?.gradient)
                    })?)
                } else {
                    None
                };
                Ok(NuclearReference::Unrestricted(op, spins, dipole))
            }
            _ => Err(Error::InvalidInput(
                "invalid g-xTB density channel count or restricted electron populations".into(),
            )),
        }
    }
}
