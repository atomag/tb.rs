//! Nuclear derivatives in an occupied-space metric gauge.
//!
//! Keep the occupied AO span fixed when defining the unrelaxed orbitals.
//! For orbital occupation n and Q = Co Coᵀ, the metric contribution to
//! the density derivative is -n Q S' Q. Projection of the differentiated
//! Fock eigenproblem then gives B_ai = Caᵀ (F' - eps_i S' + J[-n Q S' Q]) Ci.
//! The unrestricted Jacobian couples both spin densities. Its transpose action
//! moves the Jacobian onto the AO weight before the nuclear contraction.
//! In this gauge the orbital part of the energy Hessian is 2n Bᵀ U, A U = -B.

use super::{ClosedShellOrbitalResponse, CpksOptions, UnrestrictedOrbitalResponse};
use crate::error::{Error, Result};
use crate::xtb::gxtb::{GxtbCalculation, GxtbFockResponse, GxtbUnrestrictedFockResponse};
use crate::xtb::qvszp::MolecularMetricResponse;
use crate::xtb::ScfOptions;
use ndarray::{s, Array1, Array2};
use std::collections::BTreeMap;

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

/// Electronic relaxation and dipole derivatives for the same nuclear perturbations.
#[derive(Debug)]
pub struct NuclearOrbitalResponse {
    /// Orbital relaxation in Hartree/Bohr². Add the fixed-orbital nuclear block
    /// in the occupied-space metric gauge to obtain the total Hessian.
    pub relaxation: Array2<f64>,
    /// Metric terms in the fixed-occupied-span Hessian, in Hartree/Bohr².
    /// The total also needs the energy curvature at fixed AO densities.
    pub metric: Array2<f64>,
    /// Available explicit energy components at fixed AO densities.
    pub fixed_density_terms: BTreeMap<&'static str, NuclearEnergyTerm>,
    /// Total dipole derivatives in e. Rows follow atom-major xyz order.
    pub dipole_derivatives: Array2<f64>,
    /// Largest absolute residual of the nuclear orbital equations in Hartree.
    pub residual_max: f64,
}

type Matrix = Array2<f64>;

trait NuclearKernel<const N: usize> {
    fn jacobian(&mut self, density: &[Matrix; N]) -> Result<[Matrix; N]>;
    fn contract(&mut self, density: &[Matrix; N], metric: &Matrix) -> Result<Matrix>;
    fn solve(&mut self, rhs: &[Matrix; N], options: &CpksOptions) -> Result<([Matrix; N], f64)>;
}

impl NuclearKernel<1> for ClosedShellOrbitalResponse<GxtbFockResponse<'_>> {
    fn jacobian(&mut self, density: &[Matrix; 1]) -> Result<[Matrix; 1]> {
        Ok([self.jvp(&density[0])?])
    }
    fn contract(&mut self, density: &[Matrix; 1], metric: &Matrix) -> Result<Matrix> {
        Ok(self
            .jacobian_mut()
            .explicit_nuclear_derivative_contraction(&density[0], metric)?
            .gradient)
    }
    fn solve(&mut self, rhs: &[Matrix; 1], options: &CpksOptions) -> Result<([Matrix; 1], f64)> {
        let (response, _, residual) = self.solve_a(&rhs[0], options)?;
        Ok(([response], residual))
    }
}

impl NuclearKernel<2> for UnrestrictedOrbitalResponse<GxtbUnrestrictedFockResponse<'_>> {
    fn jacobian(&mut self, density: &[Matrix; 2]) -> Result<[Matrix; 2]> {
        self.jvp(density)
    }
    fn contract(&mut self, density: &[Matrix; 2], metric: &Matrix) -> Result<Matrix> {
        Ok(self
            .jacobian_mut()
            .explicit_nuclear_derivative_contraction(density, metric)?
            .gradient)
    }
    fn solve(&mut self, rhs: &[Matrix; 2], options: &CpksOptions) -> Result<([Matrix; 2], f64)> {
        let (response, _, residual) = self.solve_a(rhs, options)?;
        Ok((response, residual))
    }
}

struct SpinOrbitals {
    occupied: Matrix,
    empty: Matrix,
    energies: Array1<f64>,
    projector: Matrix,
}

impl SpinOrbitals {
    fn new(c: &Matrix, eps: &Array1<f64>, no: usize) -> Self {
        let occupied = c.slice(s![.., ..no]).to_owned();
        let projector = occupied.dot(&occupied.t());
        Self {
            occupied,
            empty: c.slice(s![.., no..]).to_owned(),
            energies: eps.slice(s![..no]).to_owned(),
            projector,
        }
    }
}

fn nuclear_response<const N: usize>(
    mut kernel: impl NuclearKernel<N>,
    spins: [SpinOrbitals; N],
    fields: [Matrix; 3],
    mut dipole: Matrix,
    calculation: &GxtbCalculation,
) -> Result<NuclearOrbitalResponse> {
    let dof = dipole.nrows();
    let nao = fields[0].nrows();
    let occupation = 2. / N as f64;
    let count = |spin: &SpinOrbitals| spin.empty.ncols() * spin.occupied.ncols();
    let rotations = spins.iter().map(count).sum();
    let mut mixed = Matrix::zeros((rotations, dof));
    let mut dipole_rotation = Matrix::zeros((rotations, 3));
    let mut energy_density = Matrix::zeros((nao, nao));
    for spin in &spins {
        energy_density.scaled_add(
            occupation,
            &(&spin.occupied * &spin.energies).dot(&spin.occupied.t()),
        );
    }
    let (
        MolecularMetricResponse {
            first,
            weighted_second,
            charge_derivatives,
            basis_derivatives,
        },
        mut fixed_density_terms,
    ) = calculation.nuclear_metric_response(&energy_density)?;
    let charges = charge_derivatives.ok_or_else(|| {
        Error::InvalidInput("missing fixed-density atomic charge derivatives".into())
    })?;
    calculation.add_dispersion_curvature(
        &charges.first,
        &charges.second,
        &mut fixed_density_terms,
    )?;
    let basis = basis_derivatives
        .ok_or_else(|| Error::InvalidInput("missing molecular q-vSZP basis derivatives".into()))?;
    calculation.add_basis_curvatures(&basis, &charges, &first, &mut fixed_density_terms)?;
    let zero = Matrix::zeros((nao, nao));
    let mut weights: [Matrix; N] = std::array::from_fn(|_| Matrix::zeros((nao, nao)));
    let mut row = 0;
    for (s, spin) in spins.iter().enumerate() {
        for a in spin.empty.columns() {
            for c in spin.occupied.columns() {
                let transition = &mut weights[s];
                for ((mu, nu), value) in transition.indexed_iter_mut() {
                    *value = 0.5 * (a[mu] * c[nu] + c[mu] * a[nu]);
                }
                for (beta, field) in fields.iter().enumerate() {
                    dipole_rotation[[row, beta]] = -2. * occupation * a.dot(&field.dot(&c));
                }
                let gradient = kernel.contract(&weights, &zero)?;
                mixed
                    .row_mut(row)
                    .assign(&gradient.into_shape_with_order(dof)?);
                row += 1;
            }
        }
        weights[s].fill(0.);
    }
    // At fixed occupied span, the inverse occupied metric determines P(S).
    // E_xy contains both F_x:P_y cross terms, P_x:J[P_y], and F:P_xy.
    let mut metric = -weighted_second;
    let metric_density: Vec<[Matrix; N]> = first
        .iter()
        .map(|sx| {
            std::array::from_fn(|s| {
                spins[s].projector.dot(sx).dot(&spins[s].projector) * -occupation
            })
        })
        .collect();
    for (x, px) in metric_density.iter().enumerate() {
        let jpx = kernel.jacobian(px)?;
        let cross = kernel.contract(px, &zero)?.into_shape_with_order(dof)?;
        metric.row_mut(x).scaled_add(1., &cross);
        metric.column_mut(x).scaled_add(1., &cross);
        let mut row = 0;
        for (s, spin) in spins.iter().enumerate() {
            let fmo = spin.empty.t().dot(&jpx[s]).dot(&spin.occupied);
            let smo = spin.empty.t().dot(&first[x]).dot(&spin.occupied);
            let correction = fmo - smo * &spin.energies;
            for &v in &correction {
                mixed[[row, x]] += v;
                row += 1;
            }
            for (beta, field) in fields.iter().enumerate() {
                dipole[[x, beta]] -= (&px[s] * field).sum();
            }
            for (y, py) in metric_density.iter().enumerate() {
                metric[[x, y]] += (&jpx[s] * &py[s]).sum();
            }
        }
    }
    for spin in &spins {
        let mut oo = Matrix::zeros((dof, spin.energies.len().pow(2)));
        let mut weighted = oo.clone();
        for (x, sx) in first.iter().enumerate() {
            let metric_oo = spin.occupied.t().dot(sx).dot(&spin.occupied);
            for ((i, j), &v) in metric_oo.indexed_iter() {
                let index = i * spin.energies.len() + j;
                oo[[x, index]] = v;
                weighted[[x, index]] = occupation * (spin.energies[i] + spin.energies[j]) * v;
            }
        }
        metric += &weighted.dot(&oo.t());
    }
    if mixed.iter().chain(dipole.iter()).any(|v| !v.is_finite()) {
        return Err(Error::Numerical("nonfinite nuclear response input".into()));
    }
    let options = CpksOptions::default();
    let mut state = Matrix::zeros((rotations, dof));
    let mut residual_max = 0.0_f64;
    for x in 0..dof {
        let mut offset = 0;
        let rhs = std::array::from_fn(|s| {
            let spin = &spins[s];
            let no = spin.occupied.ncols();
            let values = Matrix::from_shape_fn((spin.empty.ncols(), no), |(a, i)| {
                -mixed[[offset + a * no + i, x]]
            });
            offset += count(spin);
            values
        });
        let (response, residual) = kernel.solve(&rhs, &options)?;
        residual_max = residual_max.max(residual);
        for (k, u) in response.iter().flatten().enumerate() {
            state[[k, x]] = *u;
        }
    }
    dipole += &state.t().dot(&dipole_rotation);
    let relaxation = mixed.t().dot(&state) * (2. * occupation);
    if relaxation
        .iter()
        .chain(metric.iter())
        .chain(dipole.iter())
        .any(|v| !v.is_finite())
    {
        return Err(Error::Numerical("nonfinite nuclear response output".into()));
    }
    Ok(NuclearOrbitalResponse {
        relaxation,
        metric,
        fixed_density_terms,
        dipole_derivatives: dipole,
        residual_max,
    })
}

fn explicit_dipole(
    charges: &Array1<f64>,
    mut lowering: impl FnMut(usize) -> Result<Matrix>,
) -> Result<Matrix> {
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
    Ok(result)
}

impl GxtbCalculation {
    /// Compute the orbital relaxation block and total dipole derivatives at zero electronic temperature.
    pub fn nuclear_orbital_response(
        &mut self,
        options: &ScfOptions,
    ) -> Result<NuclearOrbitalResponse> {
        if !self.cpu_nuclear_response()
            || self.temperature(options.electronic_temperature)? != 0.
            || options
                .external_electric_field
                .is_some_and(|field| field != [0.; 3])
        {
            return Err(Error::UnsupportedProperty("nuclear orbital response requires molecular CPU f64 at zero field and zero electronic temperature".into()));
        }
        // The released UO2Cl2 spdf pole fixture has different derivatives
        // along the two transverse axes for the same scaled s–p overlap.
        let basis = self.basis();
        let positions = &self.structure().positions;
        for (i, &shells) in basis.nsh_at.iter().enumerate() {
            if shells < 4 {
                continue;
            }
            for (j, point) in positions.iter().enumerate() {
                if j == i {
                    continue;
                }
                let r = positions[i] - point;
                if r.z.abs() == r.norm() {
                    return Err(Error::UnsupportedProperty(
                        "the released g-xTB f-shell axial gradient violates rotational covariance"
                            .into(),
                    ));
                }
            }
        }
        let energy = self.energy(options)?;
        if !energy.convergence.converged || !energy.total.is_finite() {
            return Err(Error::Convergence(
                "g-xTB nuclear orbital response requires a converged reference".into(),
            ));
        }
        let state = self
            .state()?
            .ok_or_else(|| Error::Numerical("missing converged g-xTB state".into()))?;
        if state.nel.len() != 2
            || state
                .nel
                .iter()
                .any(|&n| !n.is_finite() || n < 0. || n != n.round())
            || state.focc.iter().flatten().any(|&f| f != 0. && f != 1.)
        {
            return Err(Error::UnsupportedProperty(
                "nuclear orbital response requires integer occupations".into(),
            ));
        }
        match state.density.as_slice() {
            [p] => {
                let mut op = self.fock_response(p, options)?;
                let no = op.n_occupied()?;
                let (f, s, fields) = (op.fock()?, op.overlap()?, op.unit_field_focks()?);
                let charges = op.state().qat[0].clone();
                let dipole = explicit_dipole(&charges, |beta| {
                    Ok(op.unit_field_ao_lowering_gradient(p, beta)?.gradient)
                })?;
                let response = ClosedShellOrbitalResponse::new(op, &f, &s, no)?;
                let spins = [SpinOrbitals::new(
                    response.coefficients(),
                    response.energies(),
                    no,
                )];
                nuclear_response(response, spins, fields, dipole, self)
            }
            [pa, pb] => {
                let mut op = self.unrestricted_fock_response(&[pa.clone(), pb.clone()], options)?;
                let (f, s, fields) = (op.focks()?, op.overlap()?, op.unit_field_focks()?);
                let no = [state.nel[0] as usize, state.nel[1] as usize];
                let total = pa + pb;
                let charges = op.state().qat[0].clone();
                let dipole = explicit_dipole(&charges, |beta| {
                    Ok(op.unit_field_ao_lowering_gradient(&total, beta)?.gradient)
                })?;
                let response = UnrestrictedOrbitalResponse::new(op, &f, &s, no)?;
                let spins = std::array::from_fn(|s| {
                    SpinOrbitals::new(&response.coefficients()[s], &response.energies()[s], no[s])
                });
                nuclear_response(response, spins, fields, dipole, self)
            }
            _ => Err(Error::InvalidInput(
                "invalid g-xTB density channel count".into(),
            )),
        }
    }
}
