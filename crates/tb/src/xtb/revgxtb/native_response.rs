//! Live fixed-geometry response of the existing g-xTB scalar.
//!
//! P=C f C^T, dP=C[K,f]C^T, g_ai=2(f_i-f_a)(C^T F C)_ai.
//! H*x=2(f_i-f_a){C^T dF[dP] C + [C^T F C,K]}_ai.
//! Source: gxtb/root_search/real_stability.rs::Frame::action and the independent
//! scalar checks in tests/gxtb_variational_theory_gate.rs; see also PySCF
//! pyscf.soscf.newton_ah.gen_g_hop_rhf/uhf. Equal integer occupations within
//! each occupied/virtual sector make this the symmetric orbital Hessian.
//!
//! The complete native Fock includes all density-dependent energy owners.
//! Its derivative is a checked Richardson density difference, not an analytic
//! kernel. Small-basis response spaces stay inside the existing AO span.
//! No fitted coefficients, extra electronic energy or baseline correction is
//! added. The Schur scalar replaces the local quadratic model, with its anchor
//! counted once. An optional one-electron external potential has exactly the
//! scalar Tr(P V) and Fock V. Nuclear response is outside this interface.
use super::{RevGxtbResponse, StableSchurDownfold};
use crate::electronic::ElectronicState;
use crate::error::{Error, Result};
use crate::xtb::gxtb::{CpuDensityRequest, GxtbCalculation};
use crate::xtb::ScfOptions;
use mctc::io::PeriodicBoundary;
use nalgebra::DMatrix;
use ndarray::{Array1, Array2};

/// One real occupied-to-virtual rotation in a specified logical spin channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrbitalResponseMode {
    /// Logical spin index: zero for a restricted density, zero/one for UHF.
    pub spin: usize,
    /// Occupied molecular-orbital column.
    pub occupied: usize,
    /// Empty molecular-orbital column in the same metric-orthonormal frame.
    pub virtual_orbital: usize,
}

/// Numerical work and accuracy controls for the live density-response builder.
#[derive(Clone, Copy, Debug)]
pub struct NativeResponseAccuracy {
    /// Coarse density-direction step; the fine step is half this value.
    pub density_step: f64,
    /// Maximum absolute step-change and Hessian asymmetry, Ha/rad^2.
    pub tolerance: f64,
    /// Explicit cap on requested orbital modes and dense reduced-block storage.
    pub max_modes: usize,
}
impl Default for NativeResponseAccuracy {
    fn default() -> Self {
        Self {
            density_step: 1e-3,
            tolerance: 2e-7,
            max_modes: 128,
        }
    }
}

/// Observed numerical diagnostics; these are convergence checks, not rigorous bounds.
#[derive(Clone, Copy, Debug)]
pub struct NativeResponseNumerics {
    /// One anchor Fock plus four physical Fock calls per requested mode.
    pub fock_evaluations: usize,
    /// Largest |fine-coarse|/3 element before Richardson extrapolation.
    pub max_step_change: f64,
    /// Maximum antisymmetric element before accepted roundoff symmetrization.
    pub max_asymmetry: f64,
}

/// Linear response to E(lambda)=E_native+lambda Tr(P V), about a stationary state.
#[derive(Debug)]
pub struct NativeProbeResponse {
    /// First derivative of orbital rotations with respect to lambda.
    pub coordinates: Vec<f64>,
    /// First density derivative; each spin conserves Tr(P S).
    pub density_derivative: Vec<Array2<f64>>,
    /// Tr(P V) at the unperturbed state, including its sign convention.
    pub first_energy_derivative: f64,
    /// One half of the relaxed second energy derivative, in Hartree.
    pub quadratic_energy_coefficient: f64,
    /// Minus d^2 E/dlambda^2. For V=position this is a dipole polarizability.
    pub susceptibility: f64,
    /// Norm of H dx/dlambda + d(Tr(P V))/dx in the complete selected mode space.
    pub residual_norm: f64,
}

/// A physical orbital Hessian anchored to one immutable native calculation.
///
/// The borrow prevents geometry replacement while the response is in use.
/// Preparation leaves the calculation's retained SCF state unchanged. An
/// arbitrary supplied state must represent the same particle/spin sector.
/// The model describes the selected native AO directions; it introduces no
/// missing external polarization basis functions and no large-basis labels.
pub struct NativeOrbitalResponse<'a> {
    calculation: &'a GxtbCalculation,
    options: &'a ScfOptions,
    anchor: ElectronicState,
    occupations: Vec<Array1<f64>>,
    modes: Vec<OrbitalResponseMode>,
    quadratic: RevGxtbResponse,
    external: Option<&'a [Array2<f64>]>,
    numerics: NativeResponseNumerics,
}
fn invalid(message: &str) -> Error {
    Error::InvalidInput(format!("revgxtb native response: {message}"))
}
fn numerical(message: &str) -> Error {
    Error::Numerical(format!("revgxtb native response: {message}"))
}
fn norm(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |a, b| a.hypot(*b))
}
fn contract(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
fn occupations(state: &ElectronicState) -> Result<Vec<Array1<f64>>> {
    if !matches!(state.nspin, 1 | 2)
        || state.kt != 0.0
        || state.nel.len() != 2
        || state.nel.iter().any(|x| !x.is_finite() || *x < 0.0)
        || state.focc.len() != 2
        || state
            .focc
            .iter()
            .any(|f| f.iter().any(|x| !x.is_finite() || (*x != 0.0 && *x != 1.0)))
    {
        return Err(invalid(
            "requires a zero-temperature restricted or unrestricted determinant",
        ));
    }
    let full = if state.nspin == 1 { 2.0 } else { 1.0 };
    (0..state.nspin)
        .map(|s| {
            let f = state
                .logical_occupation(s)
                .ok_or_else(|| invalid("missing occupation channel"))?;
            if f.iter()
                .any(|v| !v.is_finite() || (*v != 0.0 && *v != full))
            {
                return Err(invalid(
                    "fractional occupations require an explicit thermal response",
                ));
            }
            Ok(f)
        })
        .collect()
}
fn validate_potential(v: &[Array2<f64>], n: usize, spins: usize) -> Result<()> {
    if v.len() != spins
        || v.iter()
            .any(|a| a.dim() != (n, n) || a.iter().any(|x| !x.is_finite()))
    {
        return Err(invalid("invalid external-potential shape or values"));
    }
    for a in v {
        for i in 0..n {
            for j in 0..i {
                if (a[[i, j]] - a[[j, i]]).abs() > 1e-12 {
                    return Err(invalid("external potential must be symmetric"));
                }
            }
        }
    }
    Ok(())
}
impl<'a> NativeOrbitalResponse<'a> {
    /// Enumerate every integer occupied/virtual rotation, including both spins.
    pub fn all_modes(state: &ElectronicState) -> Result<Vec<OrbitalResponseMode>> {
        let f = occupations(state)?;
        let mut modes = Vec::new();
        for (spin, occ) in f.iter().enumerate() {
            for i in 0..occ.len() {
                if occ[i] > 0.0 {
                    for a in 0..occ.len() {
                        if occ[a] == 0.0 {
                            modes.push(OrbitalResponseMode {
                                spin,
                                occupied: i,
                                virtual_orbital: a,
                            });
                        }
                    }
                }
            }
        }
        Ok(modes)
    }

    /// Build real coupled Hessian blocks from this calculation's full Fock.
    ///
    /// The optional potential is already amplitude-scaled and has one matrix
    /// per logical spin. It is added exactly once to both scalar and Fock.
    /// Calls to the native density evaluator are counted; no new SCF is run.
    /// Complete square MO coefficients, including virtual orbitals, are required.
    /// The density must equal C f C^T within 1e-9; loose mixed SCF states can
    /// require tighter convergence before constructing this response frame.
    ///
    /// ```
    /// use tb::xtb::{Gxtb, ScfOptions};
    /// use tb::xtb::revgxtb::NativeOrbitalResponse;
    /// use mctc::io::{Element, Structure};
    /// use nalgebra::Point3;
    /// let molecule = Structure::new(vec![Element::Lithium, Element::H],
    ///     vec![Point3::origin(), Point3::new(0.1,0.2,3.1)]).unwrap();
    /// let options = ScfOptions { energy_threshold:1e-12,
    ///     density_threshold:1e-11, max_iterations:200, ..Default::default() };
    /// let mut calculation = Gxtb::default().prepare(molecule).unwrap();
    /// assert!(calculation.energy(&options).unwrap().convergence.converged);
    /// let state = calculation.state().unwrap().unwrap();
    /// let modes = NativeOrbitalResponse::all_modes(state).unwrap();
    /// let response = NativeOrbitalResponse::prepare(&calculation, &options,
    ///     state, modes, None, Default::default()).unwrap();
    /// let effective = response.downfold_stable(&[0]).unwrap();
    /// assert_eq!(effective.reduced().dimension(), 1);
    /// ```
    pub fn prepare(
        calculation: &'a GxtbCalculation,
        options: &'a ScfOptions,
        state: &ElectronicState,
        modes: Vec<OrbitalResponseMode>,
        external: Option<&'a [Array2<f64>]>,
        accuracy: NativeResponseAccuracy,
    ) -> Result<Self> {
        let n = calculation.basis().nao();
        let f = occupations(state)?;
        if calculation.structure().periodic != PeriodicBoundary::None {
            return Err(invalid(
                "finite real-AO response only; periodic response has separate gates",
            ));
        }
        if n == 0
            || state.coeff.len() != state.nspin
            || state.density.len() != state.nspin
            || modes.is_empty()
            || modes.len() > accuracy.max_modes
            || !(1..=4096).contains(&accuracy.max_modes)
            || !accuracy.density_step.is_finite()
            || !(1e-6..=1e-2).contains(&accuracy.density_step)
            || !accuracy.tolerance.is_finite()
            || !(1e-12..=1e-5).contains(&accuracy.tolerance)
        {
            return Err(invalid(
                "invalid response frame, step, tolerance or work budget",
            ));
        }
        let s = calculation.overlap()?;
        for spin in 0..state.nspin {
            let c = &state.coeff[spin];
            let p = &state.density[spin];
            if c.dim() != (n, n)
                || p.dim() != (n, n)
                || f[spin].len() != n
                || c.iter().chain(p).any(|x| !x.is_finite())
            {
                return Err(invalid("invalid orbital/density shape or values"));
            }
            let metric = c.t().dot(s).dot(c);
            if metric.indexed_iter().any(|((i, j), v)| {
                !v.is_finite() || (v - if i == j { 1.0 } else { 0.0 }).abs() > 1e-9
            }) {
                return Err(invalid("C^T S C differs from identity"));
            }
            let mut cf = c.clone();
            for (mut col, &v) in cf.columns_mut().into_iter().zip(&f[spin]) {
                col *= v;
            }
            let represented = cf.dot(&c.t());
            if represented.iter().zip(p).any(|(a, b)| (a - b).abs() > 1e-9) {
                return Err(invalid("density differs from its orbitals and occupations"));
            }
        }
        for (k, mode) in modes.iter().enumerate() {
            if mode.spin >= state.nspin
                || mode.occupied >= n
                || mode.virtual_orbital >= n
                || f[mode.spin][mode.occupied] == 0.0
                || f[mode.spin][mode.virtual_orbital] != 0.0
                || modes[..k].contains(mode)
            {
                return Err(invalid("invalid or repeated occupied/virtual mode"));
            }
        }
        if let Some(v) = external {
            validate_potential(v, n, state.nspin)?;
        }
        let center = calculation.evaluate_cpu_density(
            &state.density,
            options,
            CpuDensityRequest::EnergyAndFock,
        )?;
        if center.state.nel.len() != state.nel.len()
            || center
                .state
                .nel
                .iter()
                .zip(&state.nel)
                .any(|(a, b)| (a - b).abs() > 1e-9)
            || (f.iter().map(|v| v.sum()).sum::<f64>() - center.state.total_electrons()).abs()
                > 1e-9
        {
            return Err(invalid("state changes the native particle or spin sector"));
        }
        for (spin, occupation) in f.iter().enumerate() {
            let target = if state.nspin == 1 {
                center.state.total_electrons()
            } else {
                center.state.nel[spin]
            };
            if (occupation.sum() - target).abs() > 1e-9 {
                return Err(invalid("occupations change an individual spin population"));
            }
        }
        let mut energy = center.total_energy;
        let mut fock = center
            .fock
            .ok_or_else(|| numerical("missing physical anchor Fock"))?;
        if let Some(v) = external {
            for spin in 0..state.nspin {
                energy += contract(&state.density[spin], &v[spin]);
                fock[spin] += &v[spin];
            }
        }
        let fm: Vec<_> = state
            .coeff
            .iter()
            .zip(&fock)
            .map(|(c, v)| c.t().dot(v).dot(c))
            .collect();
        let g: Vec<_> = modes
            .iter()
            .map(|d| 2.0 * f[d.spin][d.occupied] * fm[d.spin][[d.virtual_orbital, d.occupied]])
            .collect();
        let m = modes.len();
        let mut result = Self {
            calculation,
            options,
            anchor: state.clone(),
            occupations: f,
            modes,
            quadratic: RevGxtbResponse::new(energy, g, vec![0.0; m * m])?,
            external,
            numerics: NativeResponseNumerics {
                fock_evaluations: 1,
                max_step_change: 0.0,
                max_asymmetry: 0.0,
            },
        };
        let mut evaluator = calculation.cpu_density_fock_evaluator(options)?;
        let mut occ_lists: Vec<Vec<usize>> = vec![Vec::new(); state.nspin];
        let mut mode_occ_col = Vec::with_capacity(m);
        for d in &result.modes {
            let list = &mut occ_lists[d.spin];
            let pos = list.iter().position(|&o| o == d.occupied).unwrap_or_else(|| {
                list.push(d.occupied);
                list.len() - 1
            });
            mode_occ_col.push(pos);
        }
        let c_occ: Vec<Array2<f64>> = (0..state.nspin)
            .map(|sp| {
                let cols = &occ_lists[sp];
                Array2::from_shape_fn((n, cols.len()), |(r, c)| state.coeff[sp][[r, cols[c]]])
            })
            .collect();
        let mut plus = state.density.clone();
        let mut minus = state.density.clone();
        let mut dp_s = Array2::<f64>::zeros((n, n));
        let mut moved = vec![0.0; m];
        let mut columns = [vec![0.0; m], vec![0.0; m]];
        for j in 0..m {
            let mode_j = result.modes[j];
            let s = mode_j.spin;
            let occ = mode_j.occupied;
            let virt = mode_j.virtual_orbital;
            let occ_val = result.occupations[s][occ];
            let cs = &state.coeff[s];
            for r in 0..n {
                let cv_r = cs[[r, virt]];
                let co_r = cs[[r, occ]];
                for c in 0..=r {
                    let val = occ_val * (cv_r * cs[[c, occ]] + co_r * cs[[c, virt]]);
                    dp_s[[r, c]] = val;
                    dp_s[[c, r]] = val;
                }
            }
            if dp_s.iter().any(|x| !x.is_finite()) {
                return Err(numerical("density response overflow"));
            }
            for (i, d) in result.modes.iter().enumerate() {
                moved[i] = if d.spin == s {
                    let term1 = if d.occupied == occ {
                        fm[s][[d.virtual_orbital, virt]]
                    } else {
                        0.0
                    };
                    let term2 = if d.virtual_orbital == virt {
                        fm[s][[occ, d.occupied]]
                    } else {
                        0.0
                    };
                    term1 - term2
                } else {
                    0.0
                };
            }
            for (step_idx, h) in [accuracy.density_step, accuracy.density_step * 0.5]
                .into_iter()
                .enumerate()
            {
                plus[s].assign(&state.density[s]);
                minus[s].assign(&state.density[s]);
                plus[s].scaled_add(h, &dp_s);
                minus[s].scaled_add(-h, &dp_s);
                let fp = evaluator(&plus)?;
                let fn_ = evaluator(&minus)?;
                result.numerics.fock_evaluations += 2;
                let inv_2h = 1.0 / (2.0 * h);
                let df_c_occ: Vec<Array2<f64>> = (0..state.nspin)
                    .map(|sp| {
                        let df = (&fp[sp] - &fn_[sp]) * inv_2h;
                        df.dot(&c_occ[sp])
                    })
                    .collect();
                for (i, d) in result.modes.iter().enumerate() {
                    let induced = state.coeff[d.spin]
                        .column(d.virtual_orbital)
                        .dot(&df_c_occ[d.spin].column(mode_occ_col[i]));
                    columns[step_idx][i] =
                        2.0 * result.occupations[d.spin][d.occupied] * (induced + moved[i]);
                }
            }
            plus[s].assign(&state.density[s]);
            minus[s].assign(&state.density[s]);
            for i in 0..m {
                let correction = (columns[1][i] - columns[0][i]) / 3.0;
                result.numerics.max_step_change =
                    result.numerics.max_step_change.max(correction.abs());
                result.quadratic.hessian[i * m + j] = columns[1][i] + correction;
            }
        }
        drop(evaluator);
        for i in 0..m {
            for j in 0..i {
                let a = result.quadratic.hessian[i * m + j];
                let b = result.quadratic.hessian[j * m + i];
                result.numerics.max_asymmetry = result.numerics.max_asymmetry.max((a - b).abs());
            }
        }
        if result.quadratic.hessian.iter().any(|x| !x.is_finite())
            || result.numerics.max_step_change > accuracy.tolerance
            || result.numerics.max_asymmetry > accuracy.tolerance
        {
            return Err(numerical(&format!(
                "unresolved density response: step={} asymmetry={}",
                result.numerics.max_step_change, result.numerics.max_asymmetry
            )));
        }
        // The two numerical checks above must pass before removing FD noise.
        for i in 0..m {
            for j in 0..i {
                let mean = 0.5 * result.quadratic.hessian[i * m + j]
                    + 0.5 * result.quadratic.hessian[j * m + i];
                result.quadratic.hessian[i * m + j] = mean;
                result.quadratic.hessian[j * m + i] = mean;
            }
        }
        Ok(result)
    }

    /// The same-energy quadratic model; its anchor is the complete scalar once.
    pub fn model(&self) -> &RevGxtbResponse {
        &self.quadratic
    }
    /// Row-major physical orbital Hessian, including induced and rotation terms.
    pub fn hessian(&self) -> &[f64] {
        &self.quadratic.hessian
    }
    /// Full physical orbital gradient at this anchor, in Ha/rad.
    pub fn gradient(&self) -> &[f64] {
        &self.quadratic.gradient
    }
    /// Observed differentiation error and actual physical-Fock work count.
    pub fn numerics(&self) -> NativeResponseNumerics {
        self.numerics
    }
    /// Mode map used by every response vector and matrix.
    pub fn modes(&self) -> &[OrbitalResponseMode] {
        &self.modes
    }
    /// Form real H_QQ and H_QP blocks and eliminate only stable Q modes.
    pub fn downfold_stable(&self, retained: &[usize]) -> Result<StableSchurDownfold> {
        self.quadratic.downfold_stable(retained)
    }
    fn generators(&self, x: &[f64]) -> Result<Vec<Array2<f64>>> {
        if x.len() != self.modes.len() || x.iter().any(|v| !v.is_finite()) {
            return Err(invalid("invalid orbital direction"));
        }
        let n = self.anchor.coeff[0].nrows();
        let mut k = vec![Array2::zeros((n, n)); self.anchor.nspin];
        for (d, &v) in self.modes.iter().zip(x) {
            k[d.spin][[d.virtual_orbital, d.occupied]] = v;
            k[d.spin][[d.occupied, d.virtual_orbital]] = -v;
        }
        Ok(k)
    }
    /// Charge-conserving first density derivative in the actual AO metric.
    pub fn density_tangent(&self, x: &[f64]) -> Result<Vec<Array2<f64>>> {
        let mut k = self.generators(x)?;
        for (sp, d) in k.iter_mut().enumerate() {
            for ((i, j), v) in d.indexed_iter_mut() {
                *v *= self.occupations[sp][j] - self.occupations[sp][i];
            }
            *d = self.anchor.coeff[sp].dot(d).dot(&self.anchor.coeff[sp].t());
        }
        if k.iter().any(|d| d.iter().any(|x| !x.is_finite())) {
            return Err(numerical("density response overflow"));
        }
        Ok(k)
    }
    /// Evaluate an exact number-conserving Cayley trial with the native scalar.
    ///
    /// Returns a candidate determinant and its nonlinear energy. The trial is
    /// never installed in the calculation; the caller owns step acceptance.
    /// No Schur relaxation energy is added to this independently evaluated total.
    /// Charges and multipoles are refreshed. Canonical energies are unset (NaN),
    /// and weighted densities are empty: this candidate is no SCF restart certificate.
    pub fn trial(&self, x: &[f64]) -> Result<(ElectronicState, f64)> {
        let generators = self.generators(x)?;
        let n = self.anchor.coeff[0].nrows();
        let mut state = self.anchor.clone();
        for (sp, k) in generators.iter().enumerate() {
            let k = DMatrix::from_fn(n, n, |i, j| 0.5 * k[[i, j]]);
            let id = DMatrix::<f64>::identity(n, n);
            let u = (&id - &k)
                .lu()
                .solve(&(&id + &k))
                .ok_or_else(|| numerical("singular orbital retraction"))?;
            let u = Array2::from_shape_fn((n, n), |(i, j)| u[(i, j)]);
            state.coeff[sp] = self.anchor.coeff[sp].dot(&u);
        }
        state.update_density();
        let evaluated = self.calculation.evaluate_cpu_density(
            &state.density,
            self.options,
            CpuDensityRequest::Energy,
        )?;
        let mut energy = evaluated.total_energy;
        state.qat = evaluated.state.qat;
        state.qsh = evaluated.state.qsh;
        state.dpat = evaluated.state.dpat;
        state.qpat = evaluated.state.qpat;
        // A trial has no canonical orbital energies or energy-weighted density.
        // Clear these derived products instead of exposing stale anchor values.
        for values in &mut state.emo {
            values.fill(f64::NAN);
        }
        for matrix in &mut state.xmat {
            *matrix = Array2::zeros((0, 0));
        }
        if let Some(v) = self.external {
            for (p, v) in state.density.iter().zip(v) {
                energy += contract(p, v);
            }
        }
        if !energy.is_finite() {
            return Err(numerical("nonfinite trial scalar"));
        }
        Ok((state, energy))
    }
    /// Gradient of the explicit one-electron observable Tr(P V).
    pub fn probe_gradient(&self, potential: &[Array2<f64>]) -> Result<Vec<f64>> {
        let n = self.anchor.coeff[0].nrows();
        validate_potential(potential, n, self.anchor.nspin)?;
        let mo: Vec<_> = self
            .anchor
            .coeff
            .iter()
            .zip(potential)
            .map(|(c, v)| c.t().dot(v).dot(c))
            .collect();
        let gradient: Vec<_> = self
            .modes
            .iter()
            .map(|d| {
                2.0 * self.occupations[d.spin][d.occupied]
                    * mo[d.spin][[d.virtual_orbital, d.occupied]]
            })
            .collect();
        if gradient.iter().any(|v| !v.is_finite()) {
            return Err(numerical("external-potential response overflow"));
        }
        Ok(gradient)
    }
    /// Relax a small external field or fragment bias through the coupled Hessian.
    ///
    /// The anchor must be stationary within 1e-6 Ha/rad in the selected space.
    /// The forcing in eliminated Q is retained, including its Schur constant.
    /// Singular or negative curvature is rejected by the existing Cholesky gates.
    pub fn solve_probe(
        &self,
        potential: &[Array2<f64>],
        retained: &[usize],
    ) -> Result<NativeProbeResponse> {
        if norm(self.gradient()) > 1e-6 {
            return Err(invalid("linear response requires a stationary anchor"));
        }
        let b = self.probe_gradient(potential)?;
        let forced = RevGxtbResponse::new(0.0, b.clone(), self.hessian().to_vec())?;
        let schur = forced.downfold_stable(retained)?;
        let minimum = schur.reduced().minimum()?;
        let mut coordinates = vec![0.0; b.len()];
        schur.reconstruct_into(&minimum.coordinates, &mut coordinates)?;
        let mut residual = vec![0.0; b.len()];
        forced.energy_gradient(&coordinates, &mut residual)?;
        let curvature: f64 = b.iter().zip(&coordinates).map(|(a, b)| a * b).sum();
        Ok(NativeProbeResponse {
            density_derivative: self.density_tangent(&coordinates)?,
            coordinates,
            first_energy_derivative: self
                .anchor
                .density
                .iter()
                .zip(potential)
                .map(|(p, v)| contract(p, v))
                .sum(),
            quadratic_energy_coefficient: 0.5 * curvature,
            susceptibility: -curvature,
            residual_norm: norm(&residual),
        })
    }
}
