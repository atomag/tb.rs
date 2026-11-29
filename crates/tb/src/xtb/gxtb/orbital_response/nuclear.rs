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
use crate::xtb::gxtb::{GxtbCalculation, GxtbFockResponse, GxtbUnrestrictedFockResponse};
use crate::xtb::qvszp::MolecularMetricResponse;
use crate::xtb::{EnergyResult, ScfOptions};
use mctc::io::PeriodicBoundary;
use ndarray::{s, Array1, Array2, ArrayView1, ArrayViewMut1};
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

struct DipoleResponse {
    fock: [Matrix; 3],
    derivatives: Matrix,
}

trait NuclearKernel<const N: usize> {
    fn jacobian(&mut self, density: &[Matrix; N]) -> Result<[Matrix; N]>;
    fn contract(&mut self, density: &[Matrix; N], zero_metric: &Matrix) -> Result<Matrix>;
}

impl NuclearKernel<1> for GxtbFockResponse<'_> {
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
        Ok(Self {
            coefficients,
            energies,
            occupation,
            pairs,
            slope_sum,
        })
    }

    fn to_mo(&self, matrix: &Matrix) -> Matrix {
        self.coefficients.t().dot(matrix).dot(&self.coefficients)
    }

    fn to_ao(&self, matrix: &Matrix) -> Matrix {
        self.coefficients.dot(matrix).dot(&self.coefficients.t())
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
    preconditioner: Matrix,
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
            preconditioner: Matrix::ones((offset, 1)),
        }
    }

    fn mo_density(&self, amplitudes: &Matrix) -> [Matrix; N] {
        std::array::from_fn(|s| {
            self.spins[s].response_density_mo(amplitudes.slice(s![self.ranges[s].clone(), 0]))
        })
    }

    fn ao_density(&self, density: &[Matrix; N]) -> [Matrix; N] {
        std::array::from_fn(|s| self.spins[s].to_ao(&density[s]))
    }

    fn solve(&self, kernel: &mut impl NuclearKernel<N>, rhs: &Matrix) -> Result<(Matrix, f64)> {
        let (amplitude, _, residual) =
            solve_cp_response(rhs, &self.preconditioner, &CpksOptions::default(), |u| {
                let jvp = kernel.jacobian(&self.ao_density(&self.mo_density(u)))?;
                let mut out = Matrix::zeros(u.dim());
                for (s, spin) in self.spins.iter().enumerate() {
                    let mut column = out.slice_mut(s![self.ranges[s].clone(), 0]);
                    spin.add_perturbation(&spin.to_mo(&jvp[s]), column.view_mut());
                    spin.remove_chemical_potential(column);
                }
                Ok(out + u)
            })?;
        Ok((amplitude, residual))
    }
}

fn dipole_adjoint<const N: usize>(
    mut kernel: impl NuclearKernel<N>,
    spins: [SpinOrbitals; N],
    dipole: DipoleResponse,
) -> Result<Matrix> {
    let response = Susceptibility::new(spins);
    let mut derivatives = dipole.derivatives;
    let dof = derivatives.nrows();
    for (beta, field) in dipole.fock.iter().enumerate() {
        let mut source = Matrix::zeros(response.preconditioner.dim());
        for (s, spin) in response.spins.iter().enumerate() {
            let mut column = source.slice_mut(s![response.ranges[s].clone(), 0]);
            spin.add_perturbation(&spin.to_mo(field), column.view_mut());
            spin.remove_chemical_potential(column);
        }
        let (amplitude, _) = response.solve(&mut kernel, &-source)?;
        let density_mo = response.mo_density(&amplitude);
        let field_density = response.ao_density(&density_mo);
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
    mut kernel: impl NuclearKernel<N>,
    spins: [SpinOrbitals; N],
    mut dipole: Option<DipoleResponse>,
    calculation: &GxtbCalculation,
    reference_energy: EnergyResult,
) -> Result<NuclearOrbitalResponse> {
    let dof = 3 * calculation.structure().natoms;
    let nao = calculation.basis().nao();
    let response = Susceptibility::new(spins);
    let ranges = &response.ranges;
    let spins = &response.spins;
    let mut mixed = Matrix::zeros((response.preconditioner.nrows(), dof));
    let mut energy_density = Matrix::zeros((nao, nao));
    for spin in spins {
        let weighted = &spin.energies * &spin.occupation;
        energy_density += &(&spin.coefficients * &weighted).dot(&spin.coefficients.t());
    }
    let (metric, mut fixed_density_terms, h0) =
        if calculation.structure().periodic == PeriodicBoundary::Bulk {
            let (metric, terms, h0) = calculation.gamma_nuclear_metric_response(&energy_density)?;
            (metric, terms, Some(h0))
        } else {
            let (metric, terms) = calculation.nuclear_metric_response(&energy_density)?;
            (metric, terms, None)
        };
    let MolecularMetricResponse {
        first,
        weighted_second,
        charge_derivatives,
        basis_derivatives,
    } = metric;
    let charges = charge_derivatives.ok_or_else(|| {
        Error::InvalidInput("missing fixed-density atomic charge derivatives".into())
    })?;
    let basis = basis_derivatives
        .ok_or_else(|| Error::InvalidInput("missing q-vSZP basis derivatives".into()))?;
    calculation.add_dispersion_curvature(
        &charges.first,
        &charges.second,
        &mut fixed_density_terms,
    )?;
    calculation.add_basis_curvatures(&basis, &charges, &first, h0, &mut fixed_density_terms)?;
    let zero = Matrix::zeros((nao, nao));
    let mut weights: [Matrix; N] = std::array::from_fn(|_| Matrix::zeros((nao, nao)));
    for (s, spin) in spins.iter().enumerate() {
        for (row, p) in ranges[s].clone().zip(&spin.pairs) {
            let ci = spin.coefficients.column(p.i);
            let cj = spin.coefficients.column(p.j);
            for ((a, b), value) in weights[s].indexed_iter_mut() {
                *value = p.factor * ci[a] * cj[b];
                if p.i != p.j {
                    *value += p.factor * cj[a] * ci[b];
                }
            }
            let gradient = kernel.contract(&weights, &zero)?;
            mixed
                .row_mut(row)
                .assign(&gradient.into_shape_with_order(dof)?);
        }
        weights[s].fill(0.0);
    }

    // The second metric derivative of C(S) uses the quadratic 3 X² / 8 term.
    let mut metric = -weighted_second;
    let mut metric_density: Vec<[Matrix; N]> = (0..dof)
        .map(|_| std::array::from_fn(|_| Matrix::default((0, 0))))
        .collect();
    for (s, spin) in spins.iter().enumerate() {
        let mut metric_mo = Matrix::zeros((dof, nao * nao));
        let mut weighted = Matrix::zeros(metric_mo.dim());
        for (x, sx) in first.iter().enumerate() {
            let x_mo = spin.to_mo(sx);
            for ((i, j), &v) in x_mo.indexed_iter() {
                let (ei, ej) = (spin.energies[i], spin.energies[j]);
                let (fi, fj) = (spin.occupation[i], spin.occupation[j]);
                metric_mo[[x, i * nao + j]] = v;
                weighted[[x, i * nao + j]] =
                    v * (0.75 * (ei * fi + ej * fj) + 0.25 * (ei * fj + ej * fi));
            }
            let tangent = Matrix::from_shape_fn((nao, nao), |(i, j)| {
                -0.5 * (spin.occupation[i] + spin.occupation[j]) * x_mo[[i, j]]
            });
            metric_density[x][s] = spin.to_ao(&tangent);
            for (row, p) in ranges[s].clone().zip(&spin.pairs) {
                let scale = if p.i == p.j { 0.5 } else { 1.0 };
                mixed[[row, x]] -=
                    scale * p.factor * (spin.energies[p.i] + spin.energies[p.j]) * x_mo[[p.i, p.j]];
            }
        }
        metric += &weighted.dot(&metric_mo.t());
    }
    for (x, px) in metric_density.iter().enumerate() {
        let jpx = kernel.jacobian(px)?;
        let cross = kernel.contract(px, &zero)?.into_shape_with_order(dof)?;
        metric.row_mut(x).scaled_add(1.0, &cross);
        metric.column_mut(x).scaled_add(1.0, &cross);
        for (s, spin) in spins.iter().enumerate() {
            let mut column = mixed.slice_mut(s![ranges[s].clone(), x]);
            spin.add_perturbation(&spin.to_mo(&jpx[s]), column.view_mut());
            spin.remove_chemical_potential(column);
            if let Some(dipole) = &mut dipole {
                for (beta, field) in dipole.fock.iter().enumerate() {
                    dipole.derivatives[[x, beta]] -= (&px[s] * field).sum();
                }
            }
            for (y, py) in metric_density.iter().enumerate() {
                metric[[x, y]] += (&jpx[s] * &py[s]).sum();
            }
        }
    }

    if mixed.iter().any(|v| !v.is_finite()) {
        return Err(Error::Numerical("nonfinite nuclear response source".into()));
    }
    let mut relaxation = Matrix::zeros((dof, dof));
    let mut residual_max = 0.0_f64;
    for x in 0..dof {
        let rhs = -mixed.slice(s![.., x..=x]).to_owned();
        let (amplitude, residual) = response.solve(&mut kernel, &rhs)?;
        residual_max = residual_max.max(residual);
        relaxation
            .column_mut(x)
            .assign(&mixed.t().dot(&amplitude.column(0)));
        if let Some(dipole) = &mut dipole {
            for p in response.ao_density(&response.mo_density(&amplitude)) {
                for (beta, field) in dipole.fock.iter().enumerate() {
                    dipole.derivatives[[x, beta]] -= (&p * field).sum();
                }
            }
        }
    }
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
        match self.nuclear_reference(options)? {
            NuclearReference::Restricted(op, spins, dipole) => {
                nuclear_response(op, spins, dipole, self, energy)
            }
            NuclearReference::Unrestricted(op, spins, dipole) => {
                nuclear_response(op, spins, dipole, self, energy)
            }
        }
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
        let derivatives = match self.nuclear_reference(options)? {
            NuclearReference::Restricted(op, spins, Some(dipole)) => {
                dipole_adjoint(op, spins, dipole)?
            }
            NuclearReference::Unrestricted(op, spins, Some(dipole)) => {
                dipole_adjoint(op, spins, dipole)?
            }
            _ => return Err(Error::Numerical("missing molecular dipole response".into())),
        };
        Ok((energy, derivatives))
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

    fn nuclear_reference(&self, options: &ScfOptions) -> Result<NuclearReference<'_>> {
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
                let spin = SpinOrbitals::new(&op.fock()?, &op.overlap()?, state.nel[0], 2.0, kt)?;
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
                let (f, overlap) = (op.focks()?, op.overlap()?);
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
