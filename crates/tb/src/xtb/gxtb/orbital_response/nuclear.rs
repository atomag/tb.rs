//! Nuclear response in the symmetric AO metric gauge.
//!
//! Use the orthonormal chart C(CᵀSC)⁻¹ᐟ². With f the occupation matrix and
//! X = CᵀS' C, the metric density tangent is -C{X,f}Cᵀ/2.
//! The independent-particle response in the chart is -TTᵀ. Its diagonal
//! block projects out the constant potential at fixed spin population.
//! Solve (I + TᵀJT)u = -TᵀB for each nuclear perturbation.

use super::{generalized_eigh, solve_cp_response, CpksOptions};
use crate::electronic::fermi_conserving::conserving_fermi_filling;
use crate::properties::MolecularPolarizability;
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

#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
mod device;
mod field_pair;
mod berry;
mod symmetry;

/// Energy and Cartesian derivatives of one fixed-density energy component.
#[derive(Debug, Default)]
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
    /// Electronic polarizability in Bohr³ and its Cartesian derivative in Bohr².
    pub polarizability: Option<MolecularPolarizability>,
    pub polarizability_derivatives: Option<ndarray::Array3<f64>>,
    /// Unit-cell first hyperpolarizability from the periodic electric enthalpy.
    pub cell_hyperpolarizability: Option<[[[f64;3];3];3]>,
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
    beta: Option<[Matrix;3]>,
    links: Option<berry::Links>,
    derivatives: Matrix,
    fields: Option<(MolecularPolarizability, Matrix, Option<crate::xtb::gxtb::calculation::RamanWeights>, RamanMode)>,
}

impl DipoleResponse {
    fn operator(&self, spin:usize, axis:usize) -> &Matrix {
        match (spin,&self.beta) { (1,Some(fields))=>&fields[axis], _=>&self.fock[axis] }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum RamanMode { NuclearAmplitudes, FieldAdjoints, BornNuclear, BornField }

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
    raman: Option<ArrayViewMut2<'a, f64>>,
}

impl<'a> CartesianRows<'a> {
    fn split_at(self, rows: usize) -> (Self, Self) {
        let (metric, metric_tail) = self.metric.split_at(Axis(0), rows);
        let (cross, cross_tail) = self.cross.split_at(Axis(0), rows);
        let (relaxation, relaxation_tail) = self.relaxation.split_at(Axis(0), rows);
        let (dipole, dipole_tail) = self.dipole.map(|matrix| matrix.split_at(Axis(0), rows)).unzip();
        let (raman, raman_tail) = self.raman.map(|matrix| matrix.split_at(Axis(0), rows)).unzip();
        (
            Self { metric, cross, relaxation, dipole, raman },
            Self {
                metric: metric_tail, cross: cross_tail, relaxation: relaxation_tail, dipole: dipole_tail, raman: raman_tail,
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
        pair_source: Option<&Matrix>,
        amplitude: ArrayView1<'_, f64>,
    ) {
        self.relaxation.row_mut(row).assign(&relaxed);
        if let (Some(raman),Some(weights)) = (&mut self.raman,pair_source) {
            raman.row_mut(row).scaled_add(1.0,&weights.t().dot(&amplitude));
        }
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

    fn potential_jacobian(&mut self,density:&[Matrix;N])->Result<([Matrix;N],Array1<f64>)>;
    fn jacobian(&mut self, density: &[Matrix; N]) -> Result<[Matrix; N]>;
    fn contract(&mut self, density: &[Matrix; N], metric: &Matrix) -> Result<Matrix>;
    fn shell_preconditioner_kernels(&mut self) -> Result<Vec<Matrix>> {
        Ok(Vec::new())
    }
}

impl NuclearKernel<1> for GxtbFockResponse<'_> {
    fn interactions(&mut self) -> &mut crate::container::ContainerCache { self.runtime.interaction_cache_mut() }

    fn potential_jacobian(&mut self,p:&[Matrix;1])->Result<([Matrix;1],Array1<f64>)> {
        self.apply_sectors(&p[0],crate::xtb::singlepoint::GxtbFockJvpSectors{potential:true,exchange:false}).map(|(f,q)|([f],q))
    }

    fn jacobian(&mut self, density: &[Matrix; 1]) -> Result<[Matrix; 1]> {
        Ok([self.apply(&density[0])?])
    }

    fn contract(&mut self, density: &[Matrix; 1], metric: &Matrix) -> Result<Matrix> {
        Ok(self
            .explicit_nuclear_derivative_contraction(&density[0], metric)?
            .gradient)
    }

    fn shell_preconditioner_kernels(&mut self) -> Result<Vec<Matrix>> {
        GxtbFockResponse::shell_preconditioner_kernels(self)
    }
}

impl NuclearKernel<2> for GxtbUnrestrictedFockResponse<'_> {
    fn interactions(&mut self) -> &mut crate::container::ContainerCache { self.runtime.interaction_cache_mut() }

    fn potential_jacobian(&mut self,p:&[Matrix;2])->Result<([Matrix;2],Array1<f64>)> {
        self.apply_sectors(p,crate::xtb::singlepoint::GxtbFockJvpSectors{potential:true,exchange:false})
    }

    fn jacobian(&mut self, density: &[Matrix; 2]) -> Result<[Matrix; 2]> {
        self.apply(density)
    }

    fn contract(&mut self, density: &[Matrix; 2], metric: &Matrix) -> Result<Matrix> {
        Ok(self
            .explicit_nuclear_derivative_contraction(density, metric)?
            .gradient)
    }

    fn shell_preconditioner_kernels(&mut self) -> Result<Vec<Matrix>> {
        GxtbUnrestrictedFockResponse::shell_preconditioner_kernels(self)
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
    kt: f64,
    capacity: f64,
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
            kt,
            capacity,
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

    // The pair coordinates form an orthonormal symmetric-matrix basis. The
    // off-diagonal basis vectors carry 1/sqrt(2), including in Fermi tails.
    fn rotate_amplitude(
        &self,
        u: ArrayView1<'_, f64>,
        rows: &symmetry::AoRows,
        overlap: &Matrix,
    ) -> Array1<f64> {
        let c = &self.coefficients;
        let mut uc = Matrix::zeros(c.dim());
        for (i, row) in rows.iter().enumerate() {
            for &(j, w) in row {
                uc.row_mut(i).scaled_add(w, &c.row(j));
            }
        }
        let r = c.t().dot(&overlap.dot(&uc));
        let mut q = Matrix::zeros(c.dim());
        for (p, &v) in self.pairs.iter().zip(u) {
            let value = if p.i == p.j {
                v
            } else {
                std::f64::consts::FRAC_1_SQRT_2 * v
            };
            q[[p.i, p.j]] = value;
            q[[p.j, p.i]] = value;
        }
        let rotated = congruence(&q, r.t());
        Array1::from_iter(self.pairs.iter().map(|p| {
            rotated[[p.i, p.j]]
                * if p.i == p.j {
                    1.
                } else {
                    std::f64::consts::SQRT_2
                }
        }))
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

enum ShellPreconditioner<const N: usize> {
    Dense(Matrix),
    MatrixFree {
        k_eff: Matrix,
        nsh: usize,
        iao_sh: Vec<usize>,
        nao_sh: Vec<usize>,
        ao2sh: Vec<usize>,
        overlap_mo: [Matrix; N],
    },
}

struct Susceptibility<const N: usize> {
    spins: [SpinOrbitals; N],
    ranges: [Range<usize>; N],
    pairs: usize,
    shell_preconditioner: Option<ShellPreconditioner<N>>,
    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    device: Option<crate::scf::f32_native::ResidentCp>,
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
            #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
            device: None,
        }
    }

    fn for_calculation(spins: [SpinOrbitals; N], _calc: &GxtbCalculation) -> Result<Self> {
        #[allow(unused_mut)]
        let mut response = Self::new(spins);
        #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
        if _calc.resident_nuclear_response_enabled() {
            response.device = Some(crate::scf::f32_native::ResidentCp::new(
                _calc.response_device()?, _calc.basis().nao(),
            ));
        }
        Ok(response)
    }

    fn on_device(&self) -> bool {
        #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
        if self.device.is_some() { return true; }
        false
    }

    /// Invert the positive shell-charge part with the Woodbury identity.
    /// The Krylov operator still includes the complete SCC and exchange kernel.
    /// Uses dense `Q` when `shells * pairs <= RESPONSE_CACHE_ELEMENTS`, and a
    /// matrix-free `O(nsh^2 + nao^2)` `K_eff` representation otherwise.
    fn prepare_shell_preconditioner(
        &mut self,
        basis: &BasisSet,
        overlap: &Matrix,
        kernels: &[Matrix],
    ) -> Result<()> {
        if self.on_device() { return Ok(()); }
        let nsh = basis.nsh;
        let shells = kernels.len() * nsh;
        if self.pairs == 0 || shells == 0 {
            return Ok(());
        }
        let overlap_mo: [Matrix; N] =
            std::array::from_fn(|s| overlap.dot(&self.spins[s].coefficients));
        if shells.saturating_mul(self.pairs) <= RESPONSE_CACHE_ELEMENTS {
            let shell_projection = |channel, shell, mut target: ArrayViewMut1<'_, f64>| {
                let ao = basis.iao_sh[shell]..basis.iao_sh[shell] + basis.nao_sh[shell];
                for (s, spin) in self.spins.iter().enumerate() {
                    let sign = if channel == 0 || s == 0 { 1.0 } else { -1.0 };
                    let sc = &overlap_mo[s];
                    let c = &spin.coefficients;
                    let mut row = target.slice_mut(s![self.ranges[s].clone()]);
                    for (value, pair) in row.iter_mut().zip(&spin.pairs) {
                        let (i, j) = (pair.i, pair.j);
                        let sum: f64 = ao
                            .clone()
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
                let mut block = Matrix::zeros((nsh, self.pairs));
                for (shell, row) in block.rows_mut().into_iter().enumerate() {
                    shell_projection(channel, shell, row);
                }
                let (values, vectors) = crate::lapack::eigenvalues_eigenvectors(kernel)?;
                let sqrt = values.mapv(|v| v.max(0.0).sqrt());
                let start = channel * nsh;
                projection
                    .slice_mut(s![start..start + nsh, ..])
                    .assign(&((&vectors * &sqrt).t().dot(&block)));
            }
            // Q = (I + B Bᵀ)⁻¹/² B, up to an orthogonal rotation of its rows.
            // The preconditioner is I - Qᵀ Q.
            let mut gram = projection.dot(&projection.t());
            gram.diag_mut().mapv_inplace(|v| v + 1.0);
            let (values, vectors) = crate::lapack::eigenvalues_eigenvectors(&gram)?;
            let inverse_sqrt = values.mapv(|v| v.max(1.0).sqrt().recip());
            self.shell_preconditioner = Some(ShellPreconditioner::Dense(
                (&vectors * &inverse_sqrt).t().dot(&projection),
            ));
            return Ok(());
        }

        // Matrix-free path: build `chi0_s = P_s P_s^T` (`nsh x nsh`) per spin in pair batches,
        // avoiding any `O(shells * pairs)` allocation.
        let mut chi0_spin: [Matrix; N] = std::array::from_fn(|_| Matrix::zeros((nsh, nsh)));
        const PAIR_BATCH: usize = 2048;
        for (s, spin) in self.spins.iter().enumerate() {
            let sc = &overlap_mo[s];
            let c = &spin.coefficients;
            // Collect off-diagonal pairs in batches; diagonal pairs (kT > 0) together for chem-pot removal.
            let mut diag_indices = Vec::new();
            let mut off_indices = Vec::new();
            for (idx, p) in spin.pairs.iter().enumerate() {
                if p.i == p.j {
                    diag_indices.push(idx);
                } else {
                    off_indices.push(idx);
                }
            }
            let mut blk = Matrix::zeros((nsh, PAIR_BATCH.min(off_indices.len().max(1))));
            for chunk in off_indices.chunks(PAIR_BATCH) {
                let mut view = blk.slice_mut(s![.., ..chunk.len()]);
                for (col, &p_idx) in chunk.iter().enumerate() {
                    let pair = &spin.pairs[p_idx];
                    let (i, j) = (pair.i, pair.j);
                    for sh in 0..nsh {
                        let ao0 = basis.iao_sh[sh];
                        let ao1 = ao0 + basis.nao_sh[sh];
                        let mut sum = 0.0;
                        for mu in ao0..ao1 {
                            sum += c[[mu, i]] * sc[[mu, j]] + c[[mu, j]] * sc[[mu, i]];
                        }
                        view[[sh, col]] = -pair.factor * sum;
                    }
                }
                algebra::blas::gemm_update_into(
                    view.view(),
                    view.t(),
                    chi0_spin[s].view_mut(),
                    1.0,
                    1.0,
                )
                .map_err(|e| Error::Linalg(e.to_string()))?;
            }
            if !diag_indices.is_empty() {
                let mut dblk = Matrix::zeros((nsh, diag_indices.len()));
                for sh in 0..nsh {
                    let ao0 = basis.iao_sh[sh];
                    let ao1 = ao0 + basis.nao_sh[sh];
                    let mut weighted = 0.0;
                    for (col, &p_idx) in diag_indices.iter().enumerate() {
                        let pair = &spin.pairs[p_idx];
                        let i = pair.i;
                        let mut sum = 0.0;
                        for mu in ao0..ao1 {
                            sum += c[[mu, i]] * sc[[mu, i]];
                        }
                        let val = -pair.factor * sum;
                        dblk[[sh, col]] = val;
                        weighted += pair.factor * val;
                    }
                    let shift = weighted / spin.slope_sum;
                    for (col, &p_idx) in diag_indices.iter().enumerate() {
                        dblk[[sh, col]] -= spin.pairs[p_idx].factor * shift;
                    }
                }
                algebra::blas::gemm_update_into(
                    dblk.view(),
                    dblk.t(),
                    chi0_spin[s].view_mut(),
                    1.0,
                    1.0,
                )
                .map_err(|e| Error::Linalg(e.to_string()))?;
            }
        }

        // Assemble coupled channel susceptibility `chi0` (`shells x shells`).
        let mut chi0 = Matrix::zeros((shells, shells));
        for c0 in 0..kernels.len() {
            for c1 in 0..kernels.len() {
                let mut block = Matrix::zeros((nsh, nsh));
                for s in 0..N {
                    let sign0 = if c0 == 0 || s == 0 { 1.0 } else { -1.0 };
                    let sign1 = if c1 == 0 || s == 0 { 1.0 } else { -1.0 };
                    block.scaled_add(sign0 * sign1, &chi0_spin[s]);
                }
                chi0.slice_mut(s![c0 * nsh..(c0 + 1) * nsh, c1 * nsh..(c1 + 1) * nsh])
                    .assign(&block);
            }
        }

        // Factor positive-semidefinite part of each channel kernel into block-diagonal `L` (`shells x r`).
        let mut l_cols: Vec<(usize, Array1<f64>)> = Vec::new();
        for (channel, kernel) in kernels.iter().enumerate() {
            let sym = (kernel + &kernel.t()) * 0.5;
            let (values, vectors) = crate::lapack::eigenvalues_eigenvectors(&sym)?;
            for (k, &v) in values.iter().enumerate() {
                if v > 1e-12 {
                    l_cols.push((channel, &vectors.column(k) * v.sqrt()));
                }
            }
        }
        if l_cols.is_empty() {
            return Ok(());
        }
        let r = l_cols.len();
        let mut l_mat = Matrix::zeros((shells, r));
        for (col, (channel, vec)) in l_cols.iter().enumerate() {
            l_mat
                .slice_mut(s![channel * nsh..(channel + 1) * nsh, col])
                .assign(vec);
        }
        let mut gram = l_mat.t().dot(&chi0.dot(&l_mat));
        gram.diag_mut().mapv_inplace(|v| v + 1.0);
        let gram_sym = (&gram + &gram.t()) * 0.5;
        let (g_vals, g_vecs) = crate::lapack::eigenvalues_eigenvectors(&gram_sym)?;
        let g_inv_sqrt = g_vals.mapv(|v| v.max(1.0).sqrt().recip());
        let l_u = l_mat.dot(&g_vecs);
        let mut l_tilde = Matrix::zeros((shells, r));
        for col in 0..r {
            let scale = g_inv_sqrt[col];
            for row in 0..shells {
                l_tilde[[row, col]] = l_u[[row, col]] * scale;
            }
        }
        let k_eff = l_tilde.dot(&l_tilde.t());
        if k_eff.iter().any(|x| !x.is_finite()) {
            return Ok(());
        }
        self.shell_preconditioner = Some(ShellPreconditioner::MatrixFree {
            k_eff,
            nsh,
            iao_sh: basis.iao_sh.clone(),
            nao_sh: basis.nao_sh.clone(),
            ao2sh: basis.ao2sh.clone(),
            overlap_mo,
        });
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

    /// Keep the three field amplitudes in columns for the electric response contractions.
    fn spin_field_response<'a>(
        &self,
        kernel: &mut impl NuclearKernel<N>,
        calc: &GxtbCalculation,
        group: &symmetry::ResponseGroup,
        field: impl Fn(usize, usize) -> &'a Matrix,
    ) -> Result<(MolecularPolarizability, Matrix)> {
        let mut sources = Matrix::zeros((self.pairs, 3));
        for axis in 0..3 {
            for (s, spin) in self.spins.iter().enumerate() {
                let mut column = sources.slice_mut(s![self.ranges[s].clone(), axis]);
                spin.add_ao_perturbation(field(s, axis), column.view_mut());
                spin.remove_chemical_potential(column);
            }
        }
        let rhs = -sources.select(Axis(1), &group.fields.0);
        let (owner, exchange) = calc.field_exchange()?;
        let input = calc.exchange_input()?;
        let jacobian = |panel: &[[Matrix; N]]| {
            let potentials = panel
                .iter()
                .map(|p| kernel.potential_jacobian(p))
                .collect::<Result<Vec<_>>>()?;
            let charges: Vec<_> = potentials.iter().map(|(_, q)| q.view()).collect();
            let mut result = exchange.jacobian_panel(&owner, input, panel, &charges)?;
            for (f, (potential, _)) in result.iter_mut().zip(potentials) {
                for (target, add) in f.iter_mut().zip(potential) {
                    *target += &add;
                }
            }
            Ok(result)
        };
        // Standalone electric response has no nuclear curvature cache.
        // Supply its AO panels explicitly, keeping the molecular Hessian
        // path independent of the host Jacobian until certification.
        #[allow(unused_mut)]
        let mut jacobian = jacobian;
        #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
        if let Some(device) = &self.device {
            let nao = self.spins[0].coefficients.nrows();
            device.assemble(self.pairs, nao, |index| std::array::from_fn(|s| {
                let spin = &self.spins[s];
                if !self.ranges[s].contains(&index) {
                    return Matrix::zeros((nao, nao));
                }
                let k = index - self.ranges[s].start;
                let pair = &spin.pairs[k];
                if pair.i == pair.j {
                    // Preserve the trace correction for Fermi occupations.
                    let mut unit = Array1::zeros(spin.pairs.len());
                    unit[k] = 1.0;
                    return spin.response_density_ao(unit.view());
                }
                let a = spin.coefficients.column(pair.i);
                let b = spin.coefficients.column(pair.j);
                Matrix::from_shape_fn((nao, nao), |(i, j)| {
                    pair.factor * (a[i] * b[j] + b[i] * a[j])
                })
            }), &mut jacobian)?;
        }
        let (reps, _) = self.solve_panel(&rhs, None, jacobian)?;
        let mut amplitudes = Matrix::zeros((self.pairs, 3).f());
        for (axis, terms) in group.fields.1.iter().enumerate() {
            for &(slot, g, w) in terms {
                if g == 0 {
                    amplitudes
                        .column_mut(axis)
                        .scaled_add(w, &reps.column(slot));
                    continue;
                }
                let ao = group.ops[g]
                    .ao_rows(calc.basis())?
                    .expect("certified AO operation");
                for (s, spin) in self.spins.iter().enumerate() {
                    let range = self.ranges[s].clone();
                    let rotated = spin.rotate_amplitude(
                        reps.slice(s![range.clone(), slot]),
                        &ao,
                        calc.overlap()?,
                    );
                    amplitudes
                        .slice_mut(s![range, axis])
                        .scaled_add(w, &rotated);
                }
            }
        }
        let a = -sources.t().dot(&amplitudes);
        let tensor =
            std::array::from_fn(|i| std::array::from_fn(|j| 0.5 * (a[[i, j]] + a[[j, i]])));
        if a.iter().any(|x| !x.is_finite()) {
            return Err(Error::Numerical("nonfinite field response".into()));
        }
        Ok((MolecularPolarizability::from_tensor(tensor), amplitudes))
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
            Some(ShellPreconditioner::Dense(q)) => v - &q.t().dot(&q.dot(v)),
            Some(ShellPreconditioner::MatrixFree {
                k_eff,
                nsh,
                iao_sh,
                nao_sh,
                ao2sh,
                overlap_mo,
            }) => {
                let nsh = *nsh;
                let channels = k_eff.nrows() / nsh;
                let ncols = v.ncols();
                let mut q_chan = Matrix::zeros((channels * nsh, ncols));
                for col in 0..ncols {
                    let mut dq_spin: [Array1<f64>; N] = std::array::from_fn(|_| Array1::zeros(nsh));
                    for (s, spin) in self.spins.iter().enumerate() {
                        let u = v.slice(s![self.ranges[s].clone(), col]);
                        let sc = &overlap_mo[s];
                        let c = &spin.coefficients;
                        if let Some(split) = spin.occupied_virtual_split {
                            let nv = c.ncols() - split;
                            let mut u_mat = Matrix::zeros((nv, split));
                            for (p, &val) in spin.pairs.iter().zip(u.iter()) {
                                u_mat[[p.j - split, p.i]] = p.factor * val;
                            }
                            let c_o = c.slice(s![.., ..split]);
                            let c_v = c.slice(s![.., split..]);
                            let sc_o = sc.slice(s![.., ..split]);
                            let sc_v = sc.slice(s![.., split..]);
                            let x = algebra::blas::gemm_views(c_v, u_mat.view())
                                .expect("compatible preconditioner C_v * U");
                            let y = algebra::blas::gemm_views(sc_v, u_mat.view())
                                .expect("compatible preconditioner SC_v * U");
                            for sh in 0..nsh {
                                let ao0 = iao_sh[sh];
                                let ao1 = ao0 + nao_sh[sh];
                                let mut sum = 0.0;
                                for mu in ao0..ao1 {
                                    for i in 0..split {
                                        sum += x[[mu, i]] * sc_o[[mu, i]]
                                            + y[[mu, i]] * c_o[[mu, i]];
                                    }
                                }
                                dq_spin[s][sh] = -sum;
                            }
                        } else {
                            let d_mo = spin.response_density_mo(u);
                            let x = algebra::blas::gemm_views(c.view(), d_mo.view())
                                .expect("compatible preconditioner C * D");
                            let nao_cols = c.ncols();
                            for sh in 0..nsh {
                                let ao0 = iao_sh[sh];
                                let ao1 = ao0 + nao_sh[sh];
                                let mut sum = 0.0;
                                for mu in ao0..ao1 {
                                    for i in 0..nao_cols {
                                        sum += x[[mu, i]] * sc[[mu, i]];
                                    }
                                }
                                dq_spin[s][sh] = -sum;
                            }
                        }
                    }
                    for ch in 0..channels {
                        let mut dst = q_chan.slice_mut(s![ch * nsh..(ch + 1) * nsh, col]);
                        for s in 0..N {
                            let sign = if ch == 0 || s == 0 { 1.0 } else { -1.0 };
                            dst.scaled_add(sign, &dq_spin[s]);
                        }
                    }
                }
                let v_chan = k_eff.dot(&q_chan);
                let mut out = v.clone();
                for col in 0..ncols {
                    for (s, spin) in self.spins.iter().enumerate() {
                        let mut v_s = Array1::<f64>::zeros(nsh);
                        for ch in 0..channels {
                            let sign = if ch == 0 || s == 0 { 1.0 } else { -1.0 };
                            v_s.scaled_add(sign, &v_chan.slice(s![ch * nsh..(ch + 1) * nsh, col]));
                        }
                        let sc = &overlap_mo[s];
                        let c = &spin.coefficients;
                        let nao = c.nrows();
                        let mut target = out.slice_mut(s![self.ranges[s].clone(), col]);
                        if let Some(split) = spin.occupied_virtual_split {
                            let c_o = c.slice(s![.., ..split]);
                            let c_v = c.slice(s![.., split..]);
                            let sc_o = sc.slice(s![.., ..split]);
                            let sc_v = sc.slice(s![.., split..]);
                            let mut v_sc_o = Matrix::zeros((nao, split));
                            let mut v_c_o = Matrix::zeros((nao, split));
                            for mu in 0..nao {
                                let vm = v_s[ao2sh[mu]];
                                for i in 0..split {
                                    v_sc_o[[mu, i]] = vm * sc_o[[mu, i]];
                                    v_c_o[[mu, i]] = vm * c_o[[mu, i]];
                                }
                            }
                            let w1 = algebra::blas::gemm_views(c_v.t(), v_sc_o.view())
                                .expect("compatible preconditioner C_v^T * vSC_o");
                            let w2 = algebra::blas::gemm_views(sc_v.t(), v_c_o.view())
                                .expect("compatible preconditioner SC_v^T * vC_o");
                            for (dst, p) in target.iter_mut().zip(&spin.pairs) {
                                let (a, i) = (p.j - split, p.i);
                                // P^T v_s has negative sign, so `v - P^T (K_eff P v)` adds `+p.factor * (w1 + w2)`.
                                *dst += p.factor * (w1[[a, i]] + w2[[a, i]]);
                            }
                        } else {
                            let nmo = c.ncols();
                            let mut v_sc = Matrix::zeros((nao, nmo));
                            let mut v_c = Matrix::zeros((nao, nmo));
                            for mu in 0..nao {
                                let vm = v_s[ao2sh[mu]];
                                for i in 0..nmo {
                                    v_sc[[mu, i]] = vm * sc[[mu, i]];
                                    v_c[[mu, i]] = vm * c[[mu, i]];
                                }
                            }
                            let w1 = algebra::blas::gemm_views(c.t(), v_sc.view())
                                .expect("compatible preconditioner C^T * vSC");
                            let w2 = algebra::blas::gemm_views(sc.t(), v_c.view())
                                .expect("compatible preconditioner SC^T * vC");
                            let f_mo = (&w1 + &w2) * 0.5;
                            let mut corr = Array1::<f64>::zeros(spin.pairs.len());
                            spin.add_perturbation(&f_mo, corr.view_mut());
                            spin.remove_chemical_potential(corr.view_mut());
                            target.scaled_add(1.0, &corr);
                        }
                    }
                }
                out
            }
            None => v.clone(),
        }
    }

    fn solve_panel(
        &self,
        rhs: &Matrix,
        _relaxation: Option<&mut Matrix>,
        mut jacobian: impl FnMut(&[[Matrix; N]]) -> Result<Vec<[Matrix; N]>>,
    ) -> Result<(Matrix, f64)> {
        let apply = |u: ArrayView2<'_, f64>| {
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
        };
        #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
        if let Some(device) = &self.device {
            let options = CpksOptions::default();
            return device.solve(rhs, options.tolerance, options.max_iterations, _relaxation, apply);
        }
        solve_response_columns(rhs, |u| self.precondition(u), apply)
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

fn field_response<const N: usize>(
    calc: &GxtbCalculation,
    group: &symmetry::ResponseGroup,
    kernel: &mut impl NuclearKernel<N>,
    spins: [SpinOrbitals; N],
    dipole: DipoleResponse,
) -> Result<(MolecularPolarizability, Matrix)> {
    let mut response = Susceptibility::for_calculation(spins, calc)?;
    let shell_kernels = kernel.shell_preconditioner_kernels()?;
    if !shell_kernels.is_empty() {
        response.prepare_shell_preconditioner(calc.basis(), calc.overlap()?, &shell_kernels)?;
    }
    let mut derivatives = dipole.derivatives;
    let dof = derivatives.nrows();
    group.log(0, group.fields.0.len(), 0);
    let (polarizability, amplitudes) =
        response.spin_field_response(kernel, calc, &group, |_, a| &dipole.fock[a])?;
    if dof == 0 {
        return Ok((polarizability, derivatives));
    }
    for (beta, field) in dipole.fock.iter().enumerate() {
        let amplitude = amplitudes.column(beta);
        let density_mo = response.mo_density(amplitude);
        let field_density = response.amplitude_density(amplitude);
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
        return Err(Error::Numerical("nonfinite molecular electric-field response".into()));
    }
    Ok((polarizability, derivatives))
}

fn nuclear_properties<const N: usize>(
    mut kernel: impl NuclearKernel<N>,
    spins: [SpinOrbitals; N],
    mut dipole: Option<DipoleResponse>,
    calculation: &GxtbCalculation,
    cache: &mut crate::container::ContainerCache,
    energy: EnergyResult,
    interaction: Option<InteractionCurvature>,
    raman: Option<RamanMode>,
    group: symmetry::ResponseGroup,
    links: Option<berry::Links>,
) -> Result<NuclearOrbitalResponse> {
    let spins = if let Some(mode) = raman {
        let mut response = Susceptibility::for_calculation(spins, calculation)?;
        if let Some(mut links) = links {
            let overlap = calculation.overlap()?;
            let mut operators = links
                .operators(
                    &response.spins,
                    overlap,
                    true,
                    &group,
                    calculation.basis(),
                    calculation.prepared_nuclear_structure(),
                )?
                .into_iter();
            dipole = Some(DipoleResponse {
                fock: operators.next().unwrap(),
                beta: operators.next(),
                links: Some(links),
                derivatives: Matrix::zeros((0, 3)),
                fields: None,
            });
        }
        let dipole = dipole.as_mut().expect("electric perturbation");
        let (alpha, fields) = kernel.with_interactions(cache, |op| {
            let shell_kernels = op.shell_preconditioner_kernels()?;
            if !shell_kernels.is_empty() {
                response.prepare_shell_preconditioner(
                    calculation.basis(),
                    calculation.overlap()?,
                    &shell_kernels,
                )?;
            }
            response.spin_field_response(op, calculation, &group, |s, b| dipole.operator(s, b))
        })?;
        let weights = if matches!(mode, RamanMode::BornNuclear | RamanMode::BornField) {
            None
        } else {
            let mut weights = calculation.raman_weights(std::array::from_fn(|a| {
                response.amplitude_density(fields.column(a))
            }))?;
            calculation.add_raman_interaction_weights(cache, &mut weights)?;
            Some(weights)
        };
        dipole.fields = Some((alpha, fields, weights, mode));
        response.spins
    } else {
        spins
    };
    drop(kernel);
    nuclear_response(
        spins,
        dipole,
        calculation,
        energy,
        RESPONSE_CACHE_ELEMENTS,
        interaction,
        group,
    )
}

fn nuclear_response<const N: usize>(
    spins: [SpinOrbitals; N],
    mut dipole: Option<DipoleResponse>,
    calculation: &GxtbCalculation,
    reference_energy: EnergyResult,
    cache_limit: usize,
    interaction: Option<InteractionCurvature>,
    group: symmetry::ResponseGroup,
) -> Result<NuclearOrbitalResponse> {
    let dof = 3 * calculation.structure().natoms;
    let nao = calculation.basis().nao();
    let mut response = Susceptibility::for_calculation(spins, calculation)?;
    let pairs = response.pairs;
    let (field_data, mut raman) = match dipole.as_mut().and_then(|d| d.fields.take()) {
        Some((alpha, u, w, mode)) => (Some((alpha, u, mode)), w),
        None => (None, None),
    };
    let hessian_requested = !matches!(
        field_data,
        Some((_, _, RamanMode::FieldAdjoints | RamanMode::BornField))
    );
    let mut energy_density = Matrix::zeros(if hessian_requested { (nao, nao) } else { (0, 0) });
    if hessian_requested {
        for spin in &response.spins {
            let weighted = &spin.energies * &spin.occupation;
            energy_density += &(&spin.coefficients * &weighted).dot(&spin.coefficients.t());
        }
    }
    let nseed = group.seeds.len();
    let cartesian = group
        .seeds
        .iter()
        .enumerate()
        .all(|(x, (i, r))| *i == x / 3 && r[x % 3] == 1.0)
        && nseed == dof;
    group.log(
        if hessian_requested { nseed } else { 0 },
        if field_data.is_some() {
            group.fields.0.len()
        } else {
            0
        },
        if !hessian_requested && raman.is_some() {
            group.pairs.0.len()
        } else {
            0
        },
    );
    // The standalone adjoints apply the transpose directly in AO space.
    let cache = pairs
        .checked_mul(dof)
        .filter(|&size| hessian_requested && cartesian && size <= cache_limit)
        .map(|_| Matrix::zeros((pairs, dof)));
    let sites = group.site_images();
    let (metric, mut fixed_density_terms, mut potential, h0) = calculation
        .nuclear_metric_response(
            &energy_density,
            interaction,
            raman.as_mut(),
            hessian_requested,
            &sites,
        )?;
    let NuclearMetricResponse {
        first,
        weighted_second,
        charge_derivatives: charges,
        basis_derivatives: basis,
    } = metric;
    let state = calculation
        .state()?
        .ok_or_else(|| Error::InvalidInput("missing exchange response density".into()))?;
    let mut link_orbitals = None;
    let mut cell_hyperpolarizability = None;
    if let Some(d) = &mut dipole {
        if let Some(links) = d.links.take() {
            let (born, orbital, triple) = links.derivatives(
                calculation.prepared_nuclear_structure(),
                calculation.basis(),
                &basis,
                &first,
                &response.spins,
                raman.as_mut(),
                &state.n0at,
                calculation.overlap()?,
                &field_data.as_ref().expect("periodic fields").1,
                &response.ranges,
            )?;
            d.derivatives = born;
            link_orbitals = orbital.map(|p| p.into_iter());
            cell_hyperpolarizability = raman.as_ref().map(|_| triple);
        }
    }
    calculation.add_dispersion_curvature(
        &charges.first,
        &first,
        &basis.descriptors,
        &mut potential,
        &mut fixed_density_terms,
        raman.as_mut(),
        hessian_requested,
    )?;
    let (exchange_owner, exchange, mut core) = calculation.add_basis_curvatures(
        &basis,
        &charges,
        &first,
        h0,
        &mut potential,
        &mut fixed_density_terms,
        raman.as_mut(),
        hessian_requested,
        &sites,
    )?;
    if calculation.structure().periodic == PeriodicBoundary::None {
        if let Some(dipole) = &mut dipole {
            dipole.derivatives = core.take_dipole_derivatives();
        }
    }
    let exchange_input = calculation.exchange_input()?;
    response.prepare_shell_preconditioner(
        exchange_input.basis,
        exchange_input.overlap,
        potential.shell_kernels(),
    )?;
    let ranges = &response.ranges;
    let spins = &response.spins;
    let build_kernel = || ElectronicKernel {
        scc: core.potential_response(exchange_input.structure, &potential, N),
        exchange: &exchange,
        exchange_owner: &exchange_owner,
        input: exchange_input,
    };
    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    if response.on_device() {
        response.assemble_molecular(build_kernel())?;
    }
    let field_mo: Option<[[Matrix; 3]; N]> = dipole.as_ref().map(|dipole| {
        std::array::from_fn(|s| std::array::from_fn(|b| spins[s].to_mo(dipole.operator(s,b))))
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

    let mut pair_source = None;
    if let Some(weights) = &mut raman {
        let mut electronic = build_kernel();
        let d = dipole.as_ref().expect("molecular field operator");
        let amplitudes = &field_data.as_ref().expect("field amplitudes").1;
        let directions: [&[Matrix;N];3] = weights.states.each_ref().map(|v|
            v.density.as_slice().try_into().expect("field spin channels"));
        let mut screened = Vec::with_capacity(3);
        let mut shell_field = Vec::with_capacity(3);
        for (axis, density) in directions.into_iter().enumerate() {
            let mut fock = electronic.apply(density)?;
            let mut shell = electronic.scc.shell_field().clone();
            if link_orbitals.is_none() {
                for (sh,&atom) in exchange_input.basis.sh2at.iter().enumerate() {
                    shell[[sh,0]] -= exchange_input.structure.positions[atom][axis];
                }
            }
            shell_field.push(shell);
            for (s,matrix) in fock.iter_mut().enumerate() { *matrix += d.operator(s,axis); }
            screened.push(fock);
        }
        let mut bands = Vec::with_capacity(N);
        for (s,spin) in spins.iter().enumerate() {
            let fields = std::array::from_fn(|a| spin.to_mo(&screened[a][s]));
            let density = std::array::from_fn(|a| spin.response_density_mo(amplitudes.slice(s![ranges[s].clone(),a])));
            bands.push(spin.band_field_weights(fields,&density)?.into_iter());
        }
        let exchange_pairs = exchange.field_pair_weights(&exchange_owner,exchange_input,directions,
            weights.states.each_ref().map(|v| v.qsh[0].view()))?;
        let mut projection = Matrix::zeros((pairs,6));
        let mut overlaps = Vec::with_capacity(6);
        for (lane, (mut extra,mut overlap,mut gradient)) in exchange_pairs.into_iter().enumerate() {
            let (a,b) = field_pair::FIELD_PAIRS[lane];
            let bare: [Matrix; N] = std::array::from_fn(|s| {
                let (p,w) = bands[s].next().expect("six field pairs");
                overlap -= &w;
                p
            });
            let (j,exchange_gradient) = electronic.apply_and_contract(&bare,&mut overlap)?;
            if let Some(triple)=&mut cell_hyperpolarizability {
                for c in 0..3 {
                    for s in 0..N {
                        triple[c][a][b]-=ndarray::Zip::from(&bare[s]).and(d.operator(s,c))
                            .fold(0.,|sum,&p,&f|sum+p*f);
                    }
                }
            }
            gradient += &exchange_gradient;
            gradient += &electronic.scc.contract(&bare,&basis.descriptors.first,&mut overlap)?;
            if let Some(orbitals) = &mut link_orbitals {
                for (x,f) in extra.iter_mut().zip(orbitals.next().expect("six link derivatives")) { *x+=&f; }
            } else {
                for (atom,(&qa,&qb)) in weights.states[a].qat[0].iter().zip(&weights.states[b].qat[0]).enumerate() {
                    gradient[3*atom+a] -= qb;
                    gradient[3*atom+b] -= qa;
                }
            }
            for s in 0..N {
                let spin = &spins[s];
                extra[s] += &j[s];
                for ((i,k),fock) in extra[s].indexed_iter_mut() {
                    let (u,v) = (exchange_input.basis.ao2sh[i], exchange_input.basis.ao2sh[k]);
                    let pair_weight = 0.5*(weights.shell[[u,lane]]+weights.shell[[v,lane]]);
                    *fock -= pair_weight * exchange_input.overlap[[i,k]];
                    overlap[[i,k]] -= pair_weight * state.density[s][[i,k]];
                    for (left,right) in [(a,b),(b,a)] {
                        let pot = &shell_field[right];
                        let mut w = pot[[u,0]]+pot[[v,0]];
                        if N == 2 { w += (if s==0 {1.0} else {-1.0})*(pot[[u,1]]+pot[[v,1]]); }
                        overlap[[i,k]] -= 0.5*w*directions[left][s][[i,k]];
                    }
                }
                let chart = spin.metric_chart(&extra[s]);
                overlap += &spin.metric_to_ao(&spin.metric_density(&chart));
                let mut col = projection.slice_mut(s![ranges[s].clone(),lane]);
                spin.add_perturbation(&chart,col.view_mut());
                spin.remove_chemical_potential(col);
            }
            overlaps.push(overlap);
            weights.cartesian.column_mut(lane).scaled_add(1.0,&gradient);
        }
        let metrics: [_;6] = first.contract_panel(|i,j| std::array::from_fn(|p| overlaps[p][[i,j]]));
        for (mut column,metric) in weights.cartesian.columns_mut().into_iter().zip(metrics) { column += &metric; }
        if let Some(triple)=&mut cell_hyperpolarizability {
            for (lane,(a,b)) in field_pair::FIELD_PAIRS.into_iter().enumerate() {
                for c in 0..3 {
                    triple[c][a][b]-=projection.column(lane).dot(&amplitudes.column(c));
                    triple[c][b][a]=triple[c][a][b];
                }
            }
        }
        pair_source = Some(projection);
    }
    let metric_tangent = |k: usize| {
        let (atom, r) = group.seeds[k];
        let mut active = (0..3).filter(|&a| r[a] != 0.);
        let a = active.next().unwrap();
        let mut sx = first.direction(3 * atom + a);
        if r[a] != 1. {
            sx *= r[a];
        }
        for a in active {
            sx.scaled_add(r[a], &first.direction(3 * atom + a));
        }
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
        (
            CartesianMetric {
                overlap: sx,
                chart: x_mo,
                dipole: ir,
            },
            px,
        )
    };
    let assemble = |x: usize,
                    tangent: CartesianMetric<N>,
                    jpx: [Matrix; N]|
     -> Result<(Array1<f64>, CartesianColumn)> {
        let CartesianMetric {
            overlap: sx,
            chart: x_mo,
            dipole: ir,
        } = tangent;
        let mut weight = Matrix::zeros((nao, nao));
        let mut fock_weight = Matrix::zeros((nao, nao));
        let (atom, r) = group.seeds[x];
        let fock_direction = |a, overlap: &Matrix| -> Result<Vec<Matrix>> {
            let axis = 3 * atom + a;
            let mut f = core.direction(
                exchange_input.structure,
                &basis.descriptors.first,
                &potential,
                overlap,
                axis,
            )?;
            let exchange_x =
                exchange.direction(&exchange_owner, exchange_input, axis, overlap.view())?;
            for (v, e) in f.iter_mut().zip(exchange_x) {
                *v += &e;
            }
            Ok(f)
        };
        let mut axes = (0..3).filter(|&a| r[a] != 0.);
        let a = axes.next().unwrap();
        let mut fock_x = if r[a] == 1. {
            fock_direction(a, &sx)?
        } else {
            let mut f = fock_direction(a, &first.direction(3 * atom + a))?;
            for v in &mut f {
                *v *= r[a];
            }
            f
        };
        for a in axes {
            let f = fock_direction(a, &first.direction(3 * atom + a))?;
            for (v, u) in fock_x.iter_mut().zip(f) {
                v.scaled_add(r[a], &u);
            }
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
        let [metric, metric_cross] = first.contract_panel(|i, j| [weight[[i, j]], fock_weight[[i, j]]]);
        Ok((source, CartesianColumn { metric, metric_cross, dipole: ir }))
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

    let extent = if hessian_requested {
        (nseed, dof)
    } else {
        (0, 0)
    };
    let mut metric_seed = Matrix::zeros(extent);
    let mut cross_seed = Matrix::zeros(extent);
    let mut relaxed_seed = Matrix::zeros((extent.1, extent.0).f());
    let mut dipole_seed = dipole
        .as_ref()
        .filter(|_| hessian_requested)
        .map(|d| group.project_seeds(&d.derivatives));
    let mut raman_seed = raman
        .as_ref()
        .filter(|_| hessian_requested)
        .map(|w| group.project_seeds(&w.cartesian));
    let rows = CartesianRows {
        metric: metric_seed.view_mut(),
        cross: cross_seed.view_mut(),
        relaxation: relaxed_seed.view_mut().reversed_axes(),
        dipole: dipole_seed.as_mut().map(|m| m.view_mut()),
        raman: raman_seed.as_mut().map(|m| m.view_mut()),
    };
    let mut residual_max = 0.0_f64;

    let ao_elements = N.saturating_mul(nao).saturating_mul(nao).max(1);
    let panel_width = (RESPONSE_CACHE_ELEMENTS / ao_elements).max(1).min(nseed.max(1));
    if let Some((_,amplitudes,RamanMode::FieldAdjoints|RamanMode::BornField)) = &field_data {
        let mut electronic = build_kernel();
        if let (Some(w),Some(projection))=(raman.as_mut(),pair_source.as_ref()) {
            let rhs=projection.select(Axis(1),&group.pairs.0);
            let (adjoints,residual)=response.solve_panel(&rhs,None,|p|electronic.apply_panel(p))?;
            residual_max=residual;
            let gradients=adjoints.columns().into_iter().map(|a|contract(a,&mut electronic)).collect::<Result<Vec<_>>>()?;
            for (lane,terms) in group.pairs.1.iter().enumerate() {
                for &(seed,g,scale) in terms {
                    let gradient=group.ops[g].rotate_gradient(gradients[seed].view());
                    w.cartesian.column_mut(lane).scaled_add(-scale,&gradient);
                }
            }
        }
        let fields = field_mo.as_ref().unwrap();
        let target = &mut dipole.as_mut().unwrap().derivatives;
        for a in 0..3 {
            let mut metric = Matrix::zeros((nao,nao));
            for (s,spin) in spins.iter().enumerate() {
                metric += &spin.to_ao(&spin.metric_density(&fields[s][a]));
            }
            target.column_mut(a).scaled_add(-1.0,&first.contract(metric.view()));
            target.column_mut(a).scaled_add(-1.0,&contract(amplitudes.column(a),&mut electronic)?);
        }
    } else if let Some(mixed) = cache {
        let mut mixed = mixed;
        let mut electronic = build_kernel();
        let mut rows = rows;
        for (x, mut target) in mixed.columns_mut().into_iter().enumerate() {
            let (tangent, density) = metric_tangent(x);
            let (source, column) = assemble(x, tangent, electronic.apply(&density)?)?;
            target.assign(&source);
            rows.store_geometry(x, column);
        }
        for start in (0..dof).step_by(panel_width) {
            let end = (start + panel_width).min(dof);
            let rhs = -mixed.slice(s![.., start..end]).to_owned();
            let mut device_block = (response.on_device() && pairs > 0 && end - start == dof)
                .then(|| Matrix::zeros((0, 0)));
            let (amplitudes, residual) = response.solve_panel(
                &rhs, device_block.as_mut(), |panel| electronic.apply_panel(panel),
            )?;
            residual_max = residual_max.max(residual);
            for (lane, amplitude) in amplitudes.columns().into_iter().enumerate() {
                let column = match &device_block {
                    Some(block) => block.column(lane).to_owned(),
                    None => mixed.t().dot(&amplitude),
                };
                rows.store_relaxation(start + lane, column, field_source.as_ref(), pair_source.as_ref(), amplitude);
            }
        }
    } else {
        let panel_count = nseed.div_ceil(panel_width);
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
                let (amplitudes, residual) = if width == 1 && !response.on_device() {
                    response.solve(&rhs, |density| electronic.apply(density))?
                } else {
                    response.solve_panel(&rhs, None, |density| electronic.apply_panel(density))?
                };
                residual_max = residual_max.max(residual);
                for (lane, amplitude) in amplitudes.columns().into_iter().enumerate() {
                    let relaxed = contract(amplitude, &mut electronic)?;
                    rows.store_relaxation(row + lane, relaxed, field_source.as_ref(), pair_source.as_ref(), amplitude);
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
                    let end = (((worker + 1) * panel_count / workers) * panel_width).min(nseed);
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
    let mut metric = -weighted_second;
    let mut relaxation = relaxed_seed;
    if hessian_requested {
        let (m, c) = if cartesian {
            (metric_seed, cross_seed)
        } else {
            relaxation = group.expand_cartesian(relaxation.view());
            (
                group.expand_cartesian(metric_seed.t()).reversed_axes(),
                group.expand_cartesian(cross_seed.t()).reversed_axes(),
            )
        };
        metric += &m;
        metric += &c;
        metric += &c.t();
        if let (Some(d), Some(rows)) = (&mut dipole, dipole_seed) {
            d.derivatives = if cartesian {
                rows
            } else {
                group.expand_rows(rows.view(), 3)
            };
        }
        if let (Some(w), Some(rows)) = (&mut raman, raman_seed) {
            w.cartesian = if cartesian {
                rows
            } else {
                group.expand_rows(rows.view(), 6)
            };
        }
    }
    let raman = raman.map(|w| {
        let mut tensor = ndarray::Array3::zeros((dof,3,3));
        for (lane,(a,b)) in field_pair::FIELD_PAIRS.into_iter().enumerate() {
            let derivative = -&w.cartesian.column(lane);
            tensor.slice_mut(s![..,a,b]).assign(&derivative);
            tensor.slice_mut(s![..,b,a]).assign(&derivative);
        }
        tensor
    });
    let dipole = dipole.map_or_else(|| Matrix::zeros((0, 3)), |d| d.derivatives);
    if relaxation
        .iter()
        .chain(metric.iter())
        .chain(dipole.iter())
        .chain(raman.iter().flat_map(|tensor| tensor.iter()))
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
        polarizability:field_data.map(|(alpha,_,_)|alpha),
        polarizability_derivatives:raman,
        cell_hyperpolarizability,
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
            let group=symmetry::ResponseGroup::discover(&calculation,|g,_| {
                g.atoms.iter().enumerate().all(|(i,&j)|i==j) && (g.rotation-nalgebra::Matrix3::identity()).amax()<1e-12
            }).unwrap();
            let NuclearReference::Unrestricted(_, spins, dipole) =
                calculation.nuclear_reference(&options, &mut Default::default(), &group).unwrap()
            else {
                panic!("expected unrestricted g-xTB reference");
            };
            nuclear_response(spins, dipole, &calculation, reference.clone(), limit, None, group).unwrap()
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
    nuclear_derivatives: bool,
    mut lowering: impl FnMut(usize) -> Result<Matrix>,
) -> Result<DipoleResponse> {
    if !nuclear_derivatives {
        return Ok(DipoleResponse { fock, beta:None, links:None, derivatives: Matrix::zeros((0, 3)), fields: None });
    }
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
        beta:None,
        links:None,
        derivatives: result,
        fields: None,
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
        self.nuclear_response_at_energy(options, energy, None)
    }

    /// Share the nuclear and electric amplitudes between the Hessian, IR and Raman.
    pub fn molecular_vibration_response(&mut self, options: &ScfOptions) -> Result<NuclearOrbitalResponse> {
        self.converged_nuclear_energy(options)?;
        self.retained_molecular_vibration_response(options)
    }

    pub fn retained_molecular_vibration_response(&mut self, options: &ScfOptions) -> Result<NuclearOrbitalResponse> {
        if self.structure().periodic!=PeriodicBoundary::None {
            return Err(Error::UnsupportedProperty("molecular vibrations require a nonperiodic structure".into()));
        }
        let energy = self.accepted_energy()?;
        self.nuclear_response_at_energy(options, energy, Some(RamanMode::NuclearAmplitudes))
    }

    /// Return alpha, the dipole derivative and the polarizability derivative in atomic units.
    pub fn periodic_vibration_response(&mut self, options:&ScfOptions) -> Result<NuclearOrbitalResponse> {
        self.converged_nuclear_energy(options)?;
        self.retained_periodic_vibration_response(options)
    }

    pub fn retained_periodic_vibration_response(&mut self, options:&ScfOptions) -> Result<NuclearOrbitalResponse> {
        if self.structure().periodic!=PeriodicBoundary::Bulk {
            return Err(Error::UnsupportedProperty("Gamma vibrations require a three-dimensional cell".into()));
        }
        let energy=self.accepted_energy()?;
        self.nuclear_response_at_energy(options,energy,Some(RamanMode::NuclearAmplitudes))
    }

    pub fn retained_periodic_raman_response(&mut self, options:&ScfOptions)
        -> Result<(MolecularPolarizability,Matrix,ndarray::Array3<f64>,[[[f64;3];3];3])> {
        if self.structure().periodic!=PeriodicBoundary::Bulk {
            return Err(Error::UnsupportedProperty("Gamma Raman requires a three-dimensional cell".into()));
        }
        let energy=self.accepted_energy()?;
        let response=self.nuclear_response_at_energy(options,energy,Some(RamanMode::FieldAdjoints))?;
        let alpha=response.polarizability.expect("Gamma polarizability");
        let derivative=response.polarizability_derivatives.expect("Gamma Raman");
        Ok((alpha,response.dipole_derivatives,derivative,response.cell_hyperpolarizability.expect("Gamma electric response")))
    }

    pub fn retained_periodic_electric_response(&mut self, options:&ScfOptions)
        -> Result<(MolecularPolarizability,Matrix)> {
        let response=self.gamma_born_response(options,RamanMode::BornField)?;
        Ok((response.polarizability.expect("Gamma polarizability"),response.dipole_derivatives))
    }

    pub fn retained_nuclear_response_with_born(&mut self, options:&ScfOptions) -> Result<NuclearOrbitalResponse> {
        self.gamma_born_response(options,RamanMode::BornNuclear)
    }

    fn gamma_born_response(&mut self,options:&ScfOptions,mode:RamanMode) -> Result<NuclearOrbitalResponse> {
        if self.structure().periodic!=PeriodicBoundary::Bulk {
            return Err(Error::UnsupportedProperty("Born charges require a three-dimensional cell".into()));
        }
        let energy=self.accepted_energy()?;
        self.nuclear_response_at_energy(options,energy,Some(mode))
    }

    /// Return alpha, the dipole derivative and the polarizability derivative in atomic units.
    pub fn molecular_raman_response(&mut self, options: &ScfOptions)
        -> Result<(MolecularPolarizability, Matrix, ndarray::Array3<f64>)> {
        self.converged_nuclear_energy(options)?;
        self.retained_molecular_raman_response(options)
    }

    pub fn retained_molecular_raman_response(&mut self, options: &ScfOptions)
        -> Result<(MolecularPolarizability, Matrix, ndarray::Array3<f64>)> {
        if self.structure().periodic!=PeriodicBoundary::None {
            return Err(Error::UnsupportedProperty("molecular Raman requires a nonperiodic structure".into()));
        }
        let energy = self.accepted_energy()?;
        let result = self.nuclear_response_at_energy(options,energy,Some(RamanMode::FieldAdjoints))?;
        let alpha=result.polarizability.expect("molecular polarizability");
        let derivative=result.polarizability_derivatives.expect("molecular Raman response");
        Ok((alpha,result.dipole_derivatives,derivative))
    }

    /// Evaluate the Hessian at the accepted state with the same numerical settings.
    pub fn retained_nuclear_response(&mut self, options: &ScfOptions) -> Result<NuclearOrbitalResponse> {
        if !self.supports_nuclear_hessian(options) {
            return Err(Error::UnsupportedProperty("unsupported retained nuclear response".into()));
        }
        let energy = self.accepted_energy()?;
        self.nuclear_response_at_energy(options, energy, None)
    }

    fn nuclear_response_at_energy(
        &mut self,
        options: &ScfOptions,
        energy: EnergyResult,
        raman: Option<RamanMode>,
    ) -> Result<NuclearOrbitalResponse> {
        if raman.is_some() && self.structure().periodic == PeriodicBoundary::Bulk {
            self.check_gamma_occupations()?;
        }
        if raman.is_some() && !self.supports_nuclear_hessian(options) {
            return Err(Error::UnsupportedProperty(
                "Raman requires analytical g-xTB nuclear response".into(),
            ));
        }
        let hessian = !matches!(raman, Some(RamanMode::FieldAdjoints | RamanMode::BornField));
        let links = if raman.is_some() && self.structure().periodic == PeriodicBoundary::Bulk {
            Some(berry::Links::new(self.prepared_nuclear_structure())?)
        } else {
            None
        };
        let charge =
            self.with_response_interactions(|calc, cache| calc.response_charge_kernel(cache))?;
        let group = symmetry::ResponseGroup::discover(self, |g, t| {
            charge
                .as_ref()
                .is_none_or(|c| g.preserves_charge_kernel(c, t))
        })?;
        crate::diagnostics::with_trace_sink(options.trace_sink, || {
            group.with_reference(self, |calc, group| {
                let interaction = calc.interaction_curvature(hessian)?;
                calc.with_response_interactions(|calc, cache| {
                    let reference = calc.nuclear_reference(options, cache, &group)?;
                    let group = group.for_perturbations(
                        calc,
                        links.as_ref(),
                        calc.temperature(options.electronic_temperature)? > 0.,
                        interaction.as_ref(),
                        128. * f64::EPSILON * (calc.basis().nao.max(16) as f64),
                    )?;
                    match reference {
                        NuclearReference::Restricted(op, spins, dipole) => nuclear_properties(
                            op,
                            spins,
                            dipole,
                            calc,
                            cache,
                            energy,
                            interaction,
                            raman,
                            group,
                            links,
                        ),
                        NuclearReference::Unrestricted(op, spins, dipole) => nuclear_properties(
                            op,
                            spins,
                            dipole,
                            calc,
                            cache,
                            energy,
                            interaction,
                            raman,
                            group,
                            links,
                        ),
                    }
                })
            })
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
        self.molecular_field_response(options, true).map(|(_, derivatives)| derivatives)
    }

    pub(in crate::xtb::gxtb) fn molecular_field_response(
        &mut self,
        options: &ScfOptions,
        nuclear_derivatives: bool,
    ) -> Result<(MolecularPolarizability, Matrix)> {
        let charge = self.with_response_interactions(|c, cache| c.response_charge_kernel(cache))?;
        let group = symmetry::ResponseGroup::discover(self, |op, t| {
            charge
                .as_ref()
                .is_none_or(|m| op.preserves_charge_kernel(m, t))
                && options.external_electric_field.is_none_or(|f| {
                    let v = nalgebra::Vector3::from(f);
                    (op.rotation * v - v).norm() <= t * v.norm()
                })
        })?;
        crate::diagnostics::with_trace_sink(options.trace_sink, || {
            group.with_reference(self, |c, group| {
                c.with_response_interactions(|calc, cache| {
                    match calc.field_reference(options, cache, nuclear_derivatives, &group)? {
                        NuclearReference::Restricted(mut op, spins, Some(dipole)) => op
                            .with_interactions(cache, |op| {
                                field_response(calc, &group, op, spins, dipole)
                            }),
                        NuclearReference::Unrestricted(mut op, spins, Some(dipole)) => op
                            .with_interactions(cache, |op| {
                                field_response(calc, &group, op, spins, dipole)
                            }),
                        _ => Err(Error::Numerical("missing molecular dipole response".into())),
                    }
                })
            })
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

    fn nuclear_reference(&self, options: &ScfOptions, cache:&mut crate::container::ContainerCache, group: &symmetry::ResponseGroup) -> Result<NuclearReference<'_>> {
        self.field_reference(options, cache, false, group)
    }

    fn field_reference(
        &self, options: &ScfOptions, cache: &mut crate::container::ContainerCache,
        nuclear_derivatives: bool,
        group: &symmetry::ResponseGroup,
    ) -> Result<NuclearReference<'_>> {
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
                let spin = SpinOrbitals::new(&group.project_matrix(&op.with_interactions(cache, |op| op.fock())?), &op.overlap()?, state.nel[0], 2.0, kt)?;
                let dipole = if molecular {
                    let fields = op.unit_field_focks()?;
                    let charges = op.state().qat[0].clone();
                    Some(explicit_dipole(&charges, fields, nuclear_derivatives, |beta| {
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
                    SpinOrbitals::new(&group.project_matrix(&f[0]), &overlap, state.nel[0], 1.0, kt)?,
                    SpinOrbitals::new(&group.project_matrix(&f[1]), &overlap, state.nel[1], 1.0, kt)?,
                ];
                let dipole = if molecular {
                    let fields = op.unit_field_focks()?;
                    let total = pa + pb;
                    let charges = op.state().qat[0].clone();
                    Some(explicit_dipole(&charges, fields, nuclear_derivatives, |beta| {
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
