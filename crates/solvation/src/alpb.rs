//! ALPB (Analytical Linearized Poisson-Boltzmann) and GBSA continuum electrostatics.
//!
//! `G_ij = keps * (1 / f_ij + b / A_det)`, with `f_ii = R_i^Born`,
//! `b = 0.571412 / epsilon` (ALPB) or `0` (GBSA), and `keps = (1/epsilon - 1) / (1 + b)`.
//!
//! Exposes:
//! - Symmetric quadratic charge kernel `G` (`response_matrix()`) compatible with
//!   both CPU SCF and resident GPU g-xTB SCF.
//! - Allocation-free `charge_potential_into` (`V = G q`, `E = 0.5 q^T V`).
//! - Exact analytic fixed-charge gradient (`evaluate_fixed_charges`), including
//!   Born-radius, pairwise distance, and `A_det` molecular-shape derivatives.
//! - Exact `(3N, N)` mixed geometry-charge response `d(G q)/dR` for analytic
//!   electronic response (`mixed_geometry_charge_response`).

use crate::born::{add_radial_hessian, BornParameters, BornRadii, DEFAULT_DESCREENING};
use crate::dual::Jet;
use crate::parameters::{lookup_alpb_parameters, ParameterFlavor, ParameterSet};
use crate::{
    CavityRadii, CdsSettings, DerivativeOrder, ShiftSettings, SolvationError, SolvationEvaluation,
    SolvationResult,
};
use nalgebra::{DMatrix, DVector, Matrix3, Vector3};
use serde::{Deserialize, Serialize};

const ZETA_P16: f64 = 1.028;
const ZETA_P16_O16: f64 = ZETA_P16 / 16.0;
const ALPHA_ALPB: f64 = 0.571_412;

/// Generalized-Born effective pair-distance kernel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BornKernel {
    /// Still exponential pair kernel (`sqrt(r² + R_i R_j exp(-r² / (4 R_i R_j)))`, GBSA default).
    Still,
    /// Sigalov-Onufriev-Grimme P16 rational pair kernel (ALPB default).
    #[default]
    P16,
}

/// Configuration for ALPB / GBSA continuum electrostatics (with optional CDS and shift).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AlpbSettings {
    /// Solvent relative permittivity (`>= 1.0`, or `f64::INFINITY`).
    #[serde(with = "crate::settings::dielectric_serde")]
    pub dielectric: f64,
    /// Effective pair kernel (`P16` for ALPB, `Still` for GBSA).
    #[serde(default)]
    pub kernel: BornKernel,
    /// Include the ALPB molecular-shape (`A_det`) correction (`true` = ALPB, `false` = GBSA).
    pub use_alpb_shape: bool,
    /// Intrinsic van der Waals radii (default `CavityRadii::D3 { scale: 1.0, probe_bohr: 0.0 }`).
    #[serde(default)]
    pub radii: CavityRadii,
    /// OBC Born-radii scaling, offset, polynomial, and cutoff parameters.
    #[serde(default)]
    pub born: BornParameters,
    /// Optional per-element descreening factors (`Z = 1..=len`, fallback `0.8`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub descreening: Option<Vec<f64>>,
    /// Optional CDS non-electrostatic term (cavitation + optional H-bond).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cds: Option<CdsSettings>,
    /// Optional reference-state / fitted solvent free-energy shift.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shift: Option<ShiftSettings>,
}

impl AlpbSettings {
    /// Construct electrostatic-only ALPB or GBSA settings from static solvent parameters.
    pub fn from_solvent(
        solvent: &str,
        flavor: ParameterFlavor,
        set: ParameterSet,
    ) -> SolvationResult<Self> {
        let rec = lookup_alpb_parameters(solvent, flavor, set)?;
        let (kernel, use_alpb_shape) = match flavor {
            ParameterFlavor::Alpb => (BornKernel::P16, true),
            ParameterFlavor::Gbsa => (BornKernel::Still, false),
        };
        let settings = Self {
            dielectric: rec.epsilon,
            kernel,
            use_alpb_shape,
            radii: CavityRadii::D3 {
                scale: 1.0,
                probe_bohr: 0.0,
            },
            born: BornParameters {
                born_scale: rec.born_scaling,
                born_offset_bohr: rec.born_offset_bohr,
                ..BornParameters::default()
            },
            descreening: Some(rec.descreening.to_vec()),
            cds: None,
            shift: None,
        };
        settings.validate()?;
        Ok(settings)
    }

    /// Construct complete ALPB/GBSA + CDS + Shift settings from static solvent parameters.
    pub fn from_solvent_full(
        solvent: &str,
        flavor: ParameterFlavor,
        set: ParameterSet,
    ) -> SolvationResult<Self> {
        let mut settings = Self::from_solvent(solvent, flavor, set)?;
        settings.cds = Some(CdsSettings::gxtb_from_solvent(solvent, flavor, set)?);
        settings.shift = Some(ShiftSettings::from_solvent(solvent, flavor, set)?);
        Ok(settings)
    }

    pub fn with_cds(mut self, cds: CdsSettings) -> SolvationResult<Self> {
        cds.validate()?;
        self.cds = Some(cds);
        Ok(self)
    }

    pub fn with_shift(mut self, shift: ShiftSettings) -> SolvationResult<Self> {
        shift.validate()?;
        self.shift = Some(shift);
        Ok(self)
    }

    pub fn scf_label(&self) -> &'static str {
        if self.use_alpb_shape {
            "self-consistent ALPB"
        } else {
            "self-consistent GBSA"
        }
    }

    pub fn fixed_charge_label(&self) -> &'static str {
        if self.use_alpb_shape {
            "fixed-charge ALPB"
        } else {
            "fixed-charge GBSA"
        }
    }

    pub fn validate(&self) -> SolvationResult<()> {
        if self.dielectric.is_nan() || self.dielectric < 1.0 {
            return Err(SolvationError::InvalidInput(
                "ALPB/GBSA dielectric must be >= 1.0 or positive infinity".into(),
            ));
        }
        self.radii.validate()?;
        self.born.validate()?;
        if let Some(desc) = &self.descreening {
            if desc.is_empty() || desc.iter().any(|&v| !v.is_finite() || v < 0.0) {
                return Err(SolvationError::InvalidInput(
                    "ALPB/GBSA descreening table must be nonempty, finite, and non-negative".into(),
                ));
            }
        }
        if let Some(cds) = &self.cds {
            cds.validate()?;
        }
        if let Some(shift) = &self.shift {
            shift.validate()?;
        }
        Ok(())
    }

    fn resolve_descreening(&self, atomic_numbers: &[u8]) -> Vec<f64> {
        match &self.descreening {
            Some(table) => atomic_numbers
                .iter()
                .map(|&z| {
                    let idx = usize::from(z);
                    if idx > 0 && idx <= table.len() {
                        table[idx - 1]
                    } else {
                        DEFAULT_DESCREENING
                    }
                })
                .collect(),
            None => vec![DEFAULT_DESCREENING; atomic_numbers.len()],
        }
    }

    #[inline]
    pub fn alpbet(&self) -> f64 {
        if self.use_alpb_shape {
            ALPHA_ALPB / self.dielectric
        } else {
            0.0
        }
    }

    #[inline]
    pub fn keps(&self) -> f64 {
        let alpbet = self.alpbet();
        (self.dielectric.recip() - 1.0) / (1.0 + alpbet)
    }
}

/// Geometry-prepared ALPB / GBSA electrostatic operator.
#[derive(Clone, Debug)]
pub struct PreparedAlpb {
    positions: Vec<[f64; 3]>,
    born: BornRadii,
    kernel: BornKernel,
    alpbet: f64,
    keps: f64,
    adet: f64,
    response: DMatrix<f64>,
}

#[inline]
fn p16_arg16(ab: f64, r: f64) -> f64 {
    let arg1 = ab / (ab + ZETA_P16_O16 * r);
    let mut arg16 = arg1 * arg1;
    arg16 *= arg16;
    arg16 *= arg16;
    arg16 *= arg16;
    arg16
}

/// Effective molecular electrostatic shape radius `A_det` in bohr (Sigalov-Onufriev-Grimme ALPB).
pub fn adet(positions: &[[f64; 3]], shape_radii: &[f64]) -> f64 {
    adet_and_inertia(positions, shape_radii).0
}

fn adet_and_inertia(
    positions: &[[f64; 3]],
    shape_radii: &[f64],
) -> (f64, f64, [f64; 3], [[f64; 3]; 3]) {
    let tof = 2.0 / 5.0;
    let mut volume = 0.0;
    let mut center = [0.0; 3];
    for (&pos, &rad) in positions.iter().zip(shape_radii) {
        let rad3 = rad * rad * rad;
        volume += rad3;
        center[0] += pos[0] * rad3;
        center[1] += pos[1] * rad3;
        center[2] += pos[2] * rad3;
    }
    if volume <= 1.0e-12 {
        return (1.0, volume, center, [[0.0; 3]; 3]);
    }
    center[0] /= volume;
    center[1] /= volume;
    center[2] /= volume;

    let mut inertia = [[0.0; 3]; 3];
    for (&pos, &rad) in positions.iter().zip(shape_radii) {
        let rad2 = rad * rad;
        let rad3 = rad2 * rad;
        let v = [pos[0] - center[0], pos[1] - center[1], pos[2] - center[2]];
        let r2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        for row in 0..3 {
            for col in 0..3 {
                let unity = if row == col { 1.0 } else { 0.0 };
                inertia[row][col] += rad3 * ((r2 + tof * rad2) * unity - v[row] * v[col]);
            }
        }
    }
    let det = inertia[0][0] * (inertia[1][1] * inertia[2][2] - inertia[1][2] * inertia[2][1])
        - inertia[0][1] * (inertia[1][0] * inertia[2][2] - inertia[1][2] * inertia[2][0])
        + inertia[0][2] * (inertia[1][0] * inertia[2][1] - inertia[1][1] * inertia[2][0]);
    let adet = (det.cbrt() / (tof * volume)).sqrt().max(1.0e-12);
    (adet, volume, center, inertia)
}

/// Derivative `d(keps * alpbet / A_det) / dR[atom]` (`[nat][3]`).
///
/// Multiply by `0.5 * Q_tot^2` for energy gradient, or by `Q_tot` for `dV_i/dR`.
fn shape_shift_gradient(
    positions: &[[f64; 3]],
    shape_radii: &[f64],
    keps: f64,
    alpbet: f64,
) -> Vec<[f64; 3]> {
    let nat = positions.len();
    let mut grad = vec![[0.0; 3]; nat];
    if alpbet <= 0.0 {
        return grad;
    }
    let (adet, volume, center, a) = adet_and_inertia(positions, shape_radii);
    if volume <= 1.0e-12 {
        return grad;
    }
    // d(1/adet)/dR = -1/adet^2 * d(adet)/dR.
    // Note: in tblite, factor for dE/dR has `-0.5 * keps * alpbet * Q^2 / adet^2`,
    // so for `d(keps * alpbet / adet)/dR` the coefficient is `-keps * alpbet / adet^2`.
    let factor =
        (250.0 / (48.0 * volume.powi(3) * adet.powi(5))) * (-keps * alpbet / (adet * adet));
    let aderiv = [
        [
            a[0][0] * (a[1][1] + a[2][2]) - a[0][1].powi(2) - a[0][2].powi(2),
            a[0][1] * a[2][2] - a[0][2] * a[1][2],
            a[0][2] * a[1][1] - a[0][1] * a[2][1],
        ],
        [
            a[0][1] * a[2][2] - a[0][2] * a[1][2],
            a[1][1] * (a[0][0] + a[2][2]) - a[0][1].powi(2) - a[1][2].powi(2),
            a[0][0] * a[1][2] - a[0][1] * a[0][2],
        ],
        [
            a[0][2] * a[1][1] - a[0][1] * a[2][1],
            a[0][0] * a[1][2] - a[0][1] * a[0][2],
            a[2][2] * (a[0][0] + a[1][1]) - a[0][2].powi(2) - a[1][2].powi(2),
        ],
    ];
    for (idx, (&pos, &rad)) in positions.iter().zip(shape_radii).enumerate() {
        let rad3 = rad * rad * rad;
        let v = [pos[0] - center[0], pos[1] - center[1], pos[2] - center[2]];
        for axis in 0..3 {
            grad[idx][axis] = rad3
                * (aderiv[axis][0] * v[0] + aderiv[axis][1] * v[1] + aderiv[axis][2] * v[2])
                * factor;
        }
    }
    grad
}

/// Pair kernel `(G_ij_no_shift, coeff_r, bp_i, bp_j)` where:
/// - `dG_ij / dR_i = -coeff_r * (R_i - R_j)`
/// - `dG_ij / dR_Born_i = bp_i`, `dG_ij / dR_Born_j = bp_j`
#[inline]
fn pair_kernel_and_derivs(
    kernel: BornKernel,
    keps: f64,
    r1: f64,
    ri: f64,
    rj: f64,
) -> (f64, f64, f64, f64) {
    match kernel {
        BornKernel::Still => {
            let aa = ri * rj;
            let r2 = r1 * r1;
            let dd = 0.25 * r2 / aa;
            let expd = (-dd).exp();
            let fgb2 = r2 + aa * expd;
            let dfgb2 = fgb2.recip();
            let dfgb = dfgb2.sqrt();
            let dfgb3 = dfgb2 * dfgb * keps;
            let g_ij = keps * dfgb;
            let coeff_r = (1.0 - 0.25 * expd) * dfgb3;
            let bp = -0.5 * expd * (1.0 + dd) * dfgb3;
            (g_ij, coeff_r, rj * bp, ri * bp)
        }
        BornKernel::P16 => {
            let ab = (ri * rj).sqrt();
            let arg1 = ab / (ab + ZETA_P16_O16 * r1);
            let arg16 = p16_arg16(ab, r1);
            let fgb = r1 + ab * arg16;
            let dfgb = fgb.recip();
            let dfgb2 = dfgb * dfgb;
            let g_ij = keps * dfgb;
            let ap = (1.0 - ZETA_P16 * arg1 * arg16) * dfgb2;
            let coeff_r = ap * keps / r1;
            let bp = -0.5 * (r1 * ZETA_P16 / ab * arg1 + 1.0) / ab * arg16 * dfgb2 * keps;
            (g_ij, coeff_r, rj * bp, ri * bp)
        }
    }
}

impl PreparedAlpb {
    /// Prepare ALPB / GBSA from `positions_bohr`, `atomic_numbers`, and [`AlpbSettings`].
    pub fn prepare(
        positions_bohr: &[[f64; 3]],
        atomic_numbers: &[u8],
        settings: &AlpbSettings,
    ) -> SolvationResult<Self> {
        settings.validate()?;
        let nat = positions_bohr.len();
        if nat == 0 || atomic_numbers.len() != nat {
            return Err(SolvationError::InvalidInput(
                "ALPB/GBSA requires nonempty matching positions and atomic numbers".into(),
            ));
        }
        let intrinsic_radii = settings.radii.resolve(atomic_numbers)?;
        let descreening = settings.resolve_descreening(atomic_numbers);
        Self::prepare_with_radii(
            positions_bohr,
            &intrinsic_radii,
            &descreening,
            settings.dielectric,
            settings.kernel,
            settings.use_alpb_shape,
            &settings.born,
        )
    }

    /// Low-level constructor with explicit resolved intrinsic radii and descreening factors.
    pub fn prepare_with_radii(
        positions_bohr: &[[f64; 3]],
        intrinsic_radii: &[f64],
        descreening: &[f64],
        dielectric: f64,
        kernel: BornKernel,
        use_alpb_shape: bool,
        born_params: &BornParameters,
    ) -> SolvationResult<Self> {
        if dielectric.is_nan() || dielectric < 1.0 {
            return Err(SolvationError::InvalidInput(
                "ALPB/GBSA dielectric must be >= 1.0 or positive infinity".into(),
            ));
        }
        let born = BornRadii::prepare(positions_bohr, intrinsic_radii, descreening, born_params)?;
        Self::prepare_from_born(positions_bohr, born, dielectric, kernel, use_alpb_shape)
    }

    /// Low-level constructor from pre-computed [`BornRadii`].
    pub fn prepare_from_born(
        positions_bohr: &[[f64; 3]],
        born: BornRadii,
        dielectric: f64,
        kernel: BornKernel,
        use_alpb_shape: bool,
    ) -> SolvationResult<Self> {
        if dielectric.is_nan() || dielectric < 1.0 {
            return Err(SolvationError::InvalidInput(
                "ALPB/GBSA dielectric must be >= 1.0 or positive infinity".into(),
            ));
        }
        if positions_bohr.len() != born.natoms() {
            return Err(SolvationError::InvalidInput(
                "ALPB/GBSA positions length must match BornRadii atom count".into(),
            ));
        }
        let alpbet = if use_alpb_shape {
            ALPHA_ALPB / dielectric
        } else {
            0.0
        };
        let keps = (dielectric.recip() - 1.0) / (1.0 + alpbet);
        let (adet, _, _, _) = if alpbet > 0.0 {
            adet_and_inertia(positions_bohr, born.intrinsic_radii())
        } else {
            (1.0, 0.0, [0.0; 3], [[0.0; 3]; 3])
        };
        let shape_shift = if alpbet > 0.0 {
            keps * alpbet / adet
        } else {
            0.0
        };

        let nat = born.natoms();
        let radii = born.radii();
        let mut response = DMatrix::zeros(nat, nat);
        for i in 0..nat {
            response[(i, i)] = keps / radii[i] + shape_shift;
            for j in 0..i {
                let dx = positions_bohr[i][0] - positions_bohr[j][0];
                let dy = positions_bohr[i][1] - positions_bohr[j][1];
                let dz = positions_bohr[i][2] - positions_bohr[j][2];
                let r1 = (dx * dx + dy * dy + dz * dz).sqrt();
                let (g_ij, _, _, _) = pair_kernel_and_derivs(kernel, keps, r1, radii[i], radii[j]);
                let entry = g_ij + shape_shift;
                response[(i, j)] = entry;
                response[(j, i)] = entry;
            }
        }
        if response.iter().any(|v| !v.is_finite()) {
            return Err(SolvationError::ConvergenceFailed(
                "ALPB/GBSA response matrix exceeded finite precision".into(),
            ));
        }

        Ok(Self {
            positions: positions_bohr.to_vec(),
            born,
            kernel,
            alpbet,
            keps,
            adet,
            response,
        })
    }

    pub fn natoms(&self) -> usize {
        self.born.natoms()
    }

    pub fn born(&self) -> &BornRadii {
        &self.born
    }

    pub fn born_radii(&self) -> &[f64] {
        self.born.radii()
    }

    pub fn adet(&self) -> f64 {
        self.adet
    }

    /// Symmetric atomic-charge response matrix `G` (`E = 0.5 * q^T G q`, `V = G q`).
    pub fn response_matrix(&self) -> &DMatrix<f64> {
        &self.response
    }

    fn validate_charges(&self, charges: &[f64]) -> SolvationResult<()> {
        if charges.len() != self.natoms() || charges.iter().any(|q| !q.is_finite()) {
            return Err(SolvationError::InvalidInput(
                "ALPB/GBSA requires one finite charge per atom".into(),
            ));
        }
        Ok(())
    }

    /// Allocation-free SCF update `out = G q`, returning `E = 0.5 * q^T out`.
    pub fn charge_potential_into(&self, charges: &[f64], out: &mut [f64]) -> SolvationResult<f64> {
        self.validate_charges(charges)?;
        if out.len() != charges.len() {
            return Err(SolvationError::InvalidInput(
                "ALPB/GBSA potential output has the wrong length".into(),
            ));
        }
        out.fill(0.0);
        for (column, &charge) in self.response.column_iter().zip(charges) {
            for (value, coeff) in out.iter_mut().zip(column.as_slice()) {
                *value += coeff * charge;
            }
        }
        let energy = 0.5
            * charges
                .iter()
                .zip(out.iter())
                .map(|(q, v)| q * v)
                .sum::<f64>();
        if !energy.is_finite() || out.iter().any(|v| !v.is_finite()) {
            return Err(SolvationError::ConvergenceFailed(
                "ALPB/GBSA energy exceeds finite precision".into(),
            ));
        }
        Ok(energy)
    }

    pub fn charge_potential(&self, charges: &[f64]) -> SolvationResult<Vec<f64>> {
        self.validate_charges(charges)?;
        Ok((&self.response * DVector::from_column_slice(charges))
            .as_slice()
            .to_vec())
    }

    pub fn energy(&self, charges: &[f64]) -> SolvationResult<f64> {
        let mut pot = vec![0.0; charges.len()];
        self.charge_potential_into(charges, &mut pot)
    }

    pub fn atom_energies(&self, charges: &[f64]) -> SolvationResult<Vec<f64>> {
        let pot = self.charge_potential(charges)?;
        Ok(charges.iter().zip(pot).map(|(q, v)| 0.5 * q * v).collect())
    }

    /// Fixed-charge electrostatic energy and analytic Cartesian derivatives.
    pub fn evaluate_fixed_charges(
        &self,
        charges: &[f64],
        order: DerivativeOrder,
    ) -> SolvationResult<SolvationEvaluation> {
        self.validate_charges(charges)?;
        let energy = self.energy(charges)?;
        if order == DerivativeOrder::Energy {
            return Ok(SolvationEvaluation {
                energy,
                gradient: None,
                hessian: None,
            });
        }

        let nat = self.natoms();
        let radii = self.born.radii();
        let mut gradient = vec![[0.0; 3]; nat];
        let mut d_edbr = vec![0.0; nat];

        for i in 0..nat {
            let bp = radii[i].recip();
            d_edbr[i] += -0.5 * self.keps * charges[i] * charges[i] * bp * bp;
            for j in 0..i {
                let vec = [
                    self.positions[i][0] - self.positions[j][0],
                    self.positions[i][1] - self.positions[j][1],
                    self.positions[i][2] - self.positions[j][2],
                ];
                let r1 = (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]).sqrt();
                if r1 <= 1.0e-12 {
                    continue;
                }
                let qq = charges[i] * charges[j];
                let (_, coeff_r, bp_i, bp_j) =
                    pair_kernel_and_derivs(self.kernel, self.keps, r1, radii[i], radii[j]);
                let direct = coeff_r * qq;
                for axis in 0..3 {
                    gradient[i][axis] -= direct * vec[axis];
                    gradient[j][axis] += direct * vec[axis];
                }
                d_edbr[i] += bp_i * qq;
                d_edbr[j] += bp_j * qq;
            }
        }

        self.born
            .accumulate_weighted_gradient(&d_edbr, &mut gradient)?;

        if self.alpbet > 0.0 {
            let qtotal: f64 = charges.iter().sum();
            if qtotal.abs() > 1.0e-12 {
                let shape_g = shape_shift_gradient(
                    &self.positions,
                    self.born.intrinsic_radii(),
                    self.keps,
                    self.alpbet,
                );
                let pref = 0.5 * qtotal * qtotal;
                for i in 0..nat {
                    for axis in 0..3 {
                        gradient[i][axis] += pref * shape_g[i][axis];
                    }
                }
            }
        }

        Ok(SolvationEvaluation {
            energy,
            gradient: Some(gradient),
            hessian: (order == DerivativeOrder::Hessian)
                .then(|| self.cartesian_hessian(charges, &d_edbr))
                .transpose()?,
        })
    }

    fn cartesian_hessian(
        &self,
        charges: &[f64],
        radius_weights: &[f64],
    ) -> SolvationResult<DMatrix<f64>> {
        let n = charges.len();
        let radii = self.born.radii();
        let (mut h, jac) = self.born.weighted_hessian_and_jacobian(radius_weights)?;
        let mut mixed = DMatrix::<f64>::zeros(3 * n, n);
        let mut rr = DMatrix::<f64>::zeros(n, n);
        for i in 0..n {
            rr[(i, i)] += self.keps * charges[i].powi(2) / radii[i].powi(3);
            for j in 0..i {
                let delta: [f64; 3] =
                    std::array::from_fn(|k| self.positions[i][k] - self.positions[j][k]);
                let r = delta.iter().map(|x| x * x).sum::<f64>().sqrt();
                if r <= 1e-12 {
                    return Err(SolvationError::InvalidInput(
                        "GB curvature requires distinct sphere centers".into(),
                    ));
                }
                let unit = delta.map(|x| x / r);
                let t = radii[i] * radii[j];
                // Each pair depends on two scalar variables: distance and radius product.
                let evaluate = |dr: [f64; 2], dt: [f64; 2]| {
                    let r = Jet {
                        v: r,
                        a: dr[0],
                        b: dr[1],
                        ab: 0.0,
                    };
                    let t = Jet {
                        v: t,
                        a: dt[0],
                        b: dt[1],
                        ab: 0.0,
                    };
                    let f = match self.kernel {
                        BornKernel::Still => {
                            let r2 = r * r;
                            (r2 + t * (-0.25 * r2 / t).exp()).sqrt()
                        }
                        BornKernel::P16 => {
                            let ab = t.sqrt();
                            let ratio = ab / (ab + ZETA_P16_O16 * r);
                            let sq = ratio * ratio;
                            let fourth = sq * sq;
                            let eighth = fourth * fourth;
                            r + ab * (eighth * eighth)
                        }
                    };
                    (self.keps * charges[i] * charges[j]) / f
                };
                let distance = evaluate([1., 1.], [0., 0.]);
                let product = evaluate([0., 0.], [1., 1.]);
                let cross = evaluate([1., 0.], [0., 1.]).ab;
                add_radial_hessian(&mut h, i, j, unit, distance.a / r, distance.ab);
                for a in 0..3 {
                    for (target, other) in [(i, j), (j, i)] {
                        let entry = cross * radii[other] * unit[a];
                        mixed[(3 * i + a, target)] += entry;
                        mixed[(3 * j + a, target)] -= entry;
                    }
                }
                rr[(i, i)] += product.ab * radii[j].powi(2);
                rr[(j, j)] += product.ab * radii[i].powi(2);
                let off = product.ab * t + product.a;
                rr[(i, j)] += off;
                rr[(j, i)] += off;
            }
        }
        let cross = mixed * jac.transpose();
        h += &cross;
        h += cross.transpose();
        h += (&jac * rr) * jac.transpose();
        let qtotal: f64 = charges.iter().sum();
        if self.alpbet > 0.0 && qtotal != 0.0 {
            self.add_shape_hessian(0.5 * qtotal.powi(2), &mut h)?;
        }
        if h.iter().any(|x| !x.is_finite()) {
            return Err(SolvationError::ConvergenceFailed(
                "ALPB/GBSA Hessian exceeds finite precision".into(),
            ));
        }
        Ok(h)
    }

    fn add_shape_hessian(&self, weight: f64, h: &mut DMatrix<f64>) -> SolvationResult<()> {
        let radii = self.born.intrinsic_radii();
        let (adet, volume, center, inertia) = adet_and_inertia(&self.positions, radii);
        if volume <= 1e-12 {
            return Ok(());
        }
        let inv = Matrix3::from_fn(|i, j| inertia[i][j])
            .try_inverse()
            .ok_or_else(|| {
                SolvationError::ConvergenceFailed("singular ALPB inertia tensor".into())
            })?;
        let identity = Matrix3::identity();
        let energy = weight * self.keps * self.alpbet / adet;
        let mut log_derivatives = Vec::with_capacity(3 * radii.len());
        for (i, pos) in self.positions.iter().enumerate() {
            let v = Vector3::from(*pos) - Vector3::from(center);
            for a in 0..3 {
                let e = identity.column(a);
                let di = (2.0 * v[a] * identity - e * v.transpose() - v * e.transpose())
                    * radii[i].powi(3);
                log_derivatives.push(inv * di);
            }
        }
        // The shape energy is proportional to det(I)^(-1/6).
        let trace = inv.trace();
        for (x, dx) in log_derivatives.iter().enumerate() {
            for (y, dy) in log_derivatives.iter().enumerate() {
                let (i, a, j, b) = (x / 3, x % 3, y / 3, y % 3);
                let center_factor =
                    radii[i].powi(3) * (f64::from(i == j) - radii[j].powi(3) / volume);
                let d2i_trace = 2.0 * center_factor * (f64::from(a == b) * trace - inv[(a, b)]);
                h[(x, y)] += energy
                    * (dx.trace() * dy.trace() / 36.0 + ((dx * dy).trace() - d2i_trace) / 6.0);
            }
        }
        Ok(())
    }

    /// Exact fixed-charge mixed geometry-charge response `d(G q)/dR` in `(3N, N)`
    /// order (atom-major Cartesian rows, atom columns).
    pub fn mixed_geometry_charge_response(&self, charges: &[f64]) -> SolvationResult<DMatrix<f64>> {
        self.validate_charges(charges)?;
        let nat = self.natoms();
        let radii = self.born.radii();
        let mut out = DMatrix::zeros(3 * nat, nat);

        // `dv_d_born[i][k] = d(V_i) / d(R_Born_k)`
        let mut dv_d_born = vec![vec![0.0; nat]; nat];
        for i in 0..nat {
            let r_inv = radii[i].recip();
            dv_d_born[i][i] += -self.keps * r_inv * r_inv * charges[i];
            for j in 0..i {
                let vec = [
                    self.positions[i][0] - self.positions[j][0],
                    self.positions[i][1] - self.positions[j][1],
                    self.positions[i][2] - self.positions[j][2],
                ];
                let r1 = (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]).sqrt();
                if r1 <= 1.0e-12 {
                    continue;
                }
                let (_, coeff_r, bp_i, bp_j) =
                    pair_kernel_and_derivs(self.kernel, self.keps, r1, radii[i], radii[j]);
                for axis in 0..3 {
                    let dr = coeff_r * vec[axis];
                    // dG_ij / dR_i = -dr, dG_ij / dR_j = +dr
                    out[(3 * i + axis, i)] -= dr * charges[j];
                    out[(3 * j + axis, i)] += dr * charges[j];
                    out[(3 * i + axis, j)] -= dr * charges[i];
                    out[(3 * j + axis, j)] += dr * charges[i];
                }
                dv_d_born[i][i] += bp_i * charges[j];
                dv_d_born[i][j] += bp_j * charges[j];
                dv_d_born[j][i] += bp_i * charges[i];
                dv_d_born[j][j] += bp_j * charges[i];
            }
        }

        let mut col_grad = vec![[0.0; 3]; nat];
        for col in 0..nat {
            col_grad.fill([0.0; 3]);
            self.born
                .accumulate_weighted_gradient(&dv_d_born[col], &mut col_grad)?;
            for atom in 0..nat {
                for axis in 0..3 {
                    out[(3 * atom + axis, col)] += col_grad[atom][axis];
                }
            }
        }

        if self.alpbet > 0.0 {
            let qtotal: f64 = charges.iter().sum();
            if qtotal.abs() > 1.0e-12 {
                let shape_g = shape_shift_gradient(
                    &self.positions,
                    self.born.intrinsic_radii(),
                    self.keps,
                    self.alpbet,
                );
                for atom in 0..nat {
                    for axis in 0..3 {
                        let contrib = qtotal * shape_g[atom][axis];
                        for col in 0..nat {
                            out[(3 * atom + axis, col)] += contrib;
                        }
                    }
                }
            }
        }

        Ok(out)
    }
}

#[cfg(test)]
mod curvature_tests {
    use super::*;

    #[test]
    fn charged_dimer_curvature_matches_radial_energy() {
        // For identical spheres the shape radius is R*(1+5*d²/(8*R²))^(1/3).
        // References are twice the quadratic Taylor coefficient of the scalar energy.
        // Cauchy's coefficient integral used 128 points on a circle of radius 0.05 bohr.
        let cases = [
            (1.0, -0.007409088679183, -0.005907822615209),
            (2.75, 0.000577628968095, 0.000948951458586),
            (5.25, 0.002412391582633, 0.002080493610696),
        ];
        for (distance, still, p16) in cases {
            for (kernel, shape, expected) in [
                (BornKernel::Still, false, still),
                (BornKernel::P16, true, p16),
            ] {
                let model = PreparedAlpb::prepare_with_radii(
                    &[[distance, 0., 0.], [0.; 3]],
                    &[2.; 2],
                    &[0.75; 2],
                    8.,
                    kernel,
                    shape,
                    &BornParameters {
                        born_scale: 1.1,
                        born_offset_bohr: 0.1,
                        ..Default::default()
                    },
                )
                .unwrap();
                let result = model
                    .evaluate_fixed_charges(&[0.3, -0.8], DerivativeOrder::Hessian)
                    .unwrap();
                let h = result.hessian.unwrap();
                let transverse = result.gradient.unwrap()[0][0] / distance;
                for x in 0..6 {
                    for y in 0..6 {
                        let value = if x % 3 != y % 3 {
                            0.
                        } else if x % 3 == 0 {
                            expected
                        } else {
                            transverse
                        };
                        let signed = if x / 3 == y / 3 { value } else { -value };
                        assert!(
                            (h[(x, y)] - signed).abs() < 2e-13,
                            "{kernel:?} {distance} {x} {y}: {} vs {signed}",
                            h[(x, y)]
                        );
                    }
                }
            }
        }
    }
}
