//! GBOBCII Born radii and analytic coordinate derivatives.
//!
//! Pure-Rust implementation matching `tblite/src/tblite/solvation/born.f90`
//! with a single deduplicated pair-integral helper and memory-bounded gradient
//! contraction (`contract_gradient`, no mandatory `O(N^3)` derivative tensor).

use crate::dual::Jet;
use crate::radii::TBLITE_ANGSTROM_TO_BOHR;
use crate::{SolvationError, SolvationResult};
use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

/// Default long-range cutoff (`35 Å` in bohr).
pub const DEFAULT_BORN_CUTOFF_BOHR: f64 = 35.0 * TBLITE_ANGSTROM_TO_BOHR;

/// Default GBOBCII volume-polynomial coefficients `[alpha, beta, gamma]`.
pub const DEFAULT_OBC_COEFFS: [f64; 3] = [1.0, 0.8, 4.85];

/// Default element descreening scaling factor.
pub const DEFAULT_DESCREENING: f64 = 0.8;

/// Resolved, charge-independent parameters for OBC Born radii.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BornParameters {
    /// Global Born-radius multiplier (`born_scale`).
    pub born_scale: f64,
    /// Intrinsic-radius offset in bohr (`svdw = r_vdw - born_offset`).
    pub born_offset_bohr: f64,
    /// GBOBCII tanh polynomial coefficients `[alpha, beta, gamma]`.
    pub obc: [f64; 3],
    /// Pairwise interaction cutoff in bohr.
    pub cutoff_bohr: f64,
}

impl Default for BornParameters {
    fn default() -> Self {
        Self {
            born_scale: 1.0,
            born_offset_bohr: 0.0,
            obc: DEFAULT_OBC_COEFFS,
            cutoff_bohr: DEFAULT_BORN_CUTOFF_BOHR,
        }
    }
}

impl BornParameters {
    pub fn validate(&self) -> SolvationResult<()> {
        if !self.born_scale.is_finite()
            || self.born_scale <= 0.0
            || !self.born_offset_bohr.is_finite()
            || self.obc.iter().any(|v| !v.is_finite())
            || !self.cutoff_bohr.is_finite()
            || self.cutoff_bohr <= 0.0
        {
            return Err(SolvationError::InvalidInput(
                "invalid OBC Born-radius parameters".into(),
            ));
        }
        Ok(())
    }
}

/// Geometry-prepared OBC Born radii with exact analytic coordinate derivatives.
#[derive(Clone, Debug)]
pub struct BornRadii {
    positions: Vec<[f64; 3]>,
    vdw_radii: Vec<f64>,
    rho: Vec<f64>,
    radii: Vec<f64>,
    d_born_d_psi: Vec<f64>,
    d2_born_d_psi2: Vec<f64>,
    cutoff_bohr: f64,
}

/// Directed descreening integral for an intrinsic radius and a neighboring sphere.
#[inline]
fn psi_integral(r: Jet, rvdw_i: f64, rho_j: f64) -> Jet {
    if r.v >= rvdw_i + rho_j {
        let ap = r + rho_j;
        let am = r - rho_j;
        let ab = ap * am;
        let rhab = rho_j / ab;
        rhab + 0.5 * (am / ap).ln() / r
    } else if r.v + rho_j > rvdw_i {
        let r12 = 0.5 / r;
        let ap = r + rho_j;
        let am = r - rho_j;
        let rh1 = rvdw_i.recip();
        let rhr1 = ap.recip();
        let aprh1 = ap * rh1;
        let lnab = aprh1.ln();
        rh1 - rhr1 + r12 * (0.5 * am * (rhr1 - rh1 * aprh1) - lnab)
    } else {
        Jet::constant(0.0)
    }
}

#[inline]
fn psi_pair_term(r: f64, rvdw_i: f64, rho_j: f64) -> (f64, f64) {
    let g = psi_integral(
        Jet {
            a: 1.0,
            ..Jet::from(r)
        },
        rvdw_i,
        rho_j,
    );
    (g.v, g.a / r)
}

impl BornRadii {
    /// Prepare OBC Born radii for `positions` (bohr), `intrinsic_radii` (bohr),
    /// per-atom `descreening` factors (dimensionless), and `parameters`.
    pub fn prepare(
        positions: &[[f64; 3]],
        intrinsic_radii: &[f64],
        descreening: &[f64],
        parameters: &BornParameters,
    ) -> SolvationResult<Self> {
        parameters.validate()?;
        let nat = positions.len();
        if nat == 0 || intrinsic_radii.len() != nat || descreening.len() != nat {
            return Err(SolvationError::InvalidInput(
                "Born radii require nonempty matching positions, intrinsic radii, and descreening slices".into(),
            ));
        }
        if positions.iter().flatten().any(|v| !v.is_finite())
            || intrinsic_radii.iter().any(|&r| !r.is_finite() || r <= 0.0)
            || descreening.iter().any(|&s| !s.is_finite() || s < 0.0)
        {
            return Err(SolvationError::InvalidInput(
                "Born radii inputs must be finite with positive radii and non-negative descreening"
                    .into(),
            ));
        }

        let mut rho = Vec::with_capacity(nat);
        let mut svdw = Vec::with_capacity(nat);
        for i in 0..nat {
            let s = intrinsic_radii[i] - parameters.born_offset_bohr;
            if !s.is_finite() || s <= 0.0 {
                return Err(SolvationError::InvalidInput(format!(
                    "offset van der Waals radius must be positive for atom {i} (r={} offset={})",
                    intrinsic_radii[i], parameters.born_offset_bohr
                )));
            }
            rho.push(intrinsic_radii[i] * descreening[i]);
            svdw.push(s);
        }

        Self::prepare_resolved(
            positions,
            intrinsic_radii,
            &rho,
            &svdw,
            parameters.born_scale,
            parameters.obc,
            parameters.cutoff_bohr,
        )
    }

    /// Low-level constructor from pre-resolved per-atom `(vdw_radii, rho, svdw)` arrays.
    pub fn prepare_resolved(
        positions: &[[f64; 3]],
        vdw_radii: &[f64],
        rho: &[f64],
        svdw: &[f64],
        born_scale: f64,
        obc: [f64; 3],
        cutoff_bohr: f64,
    ) -> SolvationResult<Self> {
        let nat = positions.len();
        if nat == 0 || vdw_radii.len() != nat || rho.len() != nat || svdw.len() != nat {
            return Err(SolvationError::InvalidInput(
                "Born radii require nonempty matching positions, vdw_radii, rho, and svdw slices"
                    .into(),
            ));
        }
        if positions.iter().flatten().any(|v| !v.is_finite())
            || vdw_radii.iter().any(|&r| !r.is_finite() || r <= 0.0)
            || rho.iter().any(|&r| !r.is_finite() || r < 0.0)
            || svdw.iter().any(|&s| !s.is_finite() || s <= 0.0)
            || !born_scale.is_finite()
            || born_scale <= 0.0
            || obc.iter().any(|v| !v.is_finite())
            || !cutoff_bohr.is_finite()
            || cutoff_bohr <= 0.0
        {
            return Err(SolvationError::InvalidInput(
                "Born radii inputs must be finite with positive radii and cutoff".into(),
            ));
        }

        let cutoff2 = cutoff_bohr * cutoff_bohr;
        let mut psi = vec![0.0; nat];
        for i in 0..nat {
            for j in (i + 1)..nat {
                let dx = positions[i][0] - positions[j][0];
                let dy = positions[i][1] - positions[j][1];
                let dz = positions[i][2] - positions[j][2];
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 <= 1.0e-24 || r2 > cutoff2 {
                    continue;
                }
                let r = r2.sqrt();
                let (gi, _) = psi_pair_term(r, vdw_radii[i], rho[j]);
                let (gj, _) = psi_pair_term(r, vdw_radii[j], rho[i]);
                psi[i] += gi;
                psi[j] += gj;
            }
        }

        let mut radii = Vec::with_capacity(nat);
        let mut d_born_d_psi = Vec::with_capacity(nat);
        let mut d2_born_d_psi2 = Vec::with_capacity(nat);
        for i in 0..nat {
            let svdwi = svdw[i];
            let vdwri = vdw_radii[i];
            let s1 = svdwi.recip();
            let v1 = vdwri.recip();
            let s2 = 0.5 * svdwi;
            let br_psi = psi[i] * s2;
            let arg2 = br_psi * (obc[2] * br_psi - obc[1]);
            let arg = br_psi * (obc[0] + arg2);
            let arg2_val = 2.0 * arg2 + obc[0] + obc[2] * br_psi * br_psi;
            let th = arg.tanh();
            let ch = arg.cosh();
            let denom = s1 - v1 * th;
            let r_born = born_scale / denom;
            let dpsi = born_scale * s2 * v1 * arg2_val / ((ch * denom) * (ch * denom));
            if !r_born.is_finite() || r_born <= 0.0 || !dpsi.is_finite() {
                return Err(SolvationError::ConvergenceFailed(
                    "OBC Born radius evaluation exceeded finite precision".into(),
                ));
            }
            radii.push(r_born);
            d_born_d_psi.push(dpsi);
            let arg_first = s2 * arg2_val;
            let arg_second = s2 * s2 * (6.0 * obc[2] * br_psi - 2.0 * obc[1]);
            let scale = born_scale * v1 / (ch * denom).powi(2);
            d2_born_d_psi2.push(
                2.0 * dpsi * dpsi / r_born
                    + scale * (arg_second - 2.0 * th * arg_first * arg_first),
            );
        }

        Ok(Self {
            positions: positions.to_vec(),
            vdw_radii: vdw_radii.to_vec(),
            rho: rho.to_vec(),
            radii,
            d_born_d_psi,
            d2_born_d_psi2,
            cutoff_bohr,
        })
    }

    pub fn natoms(&self) -> usize {
        self.radii.len()
    }

    /// Computed Born radii in bohr.
    pub fn radii(&self) -> &[f64] {
        &self.radii
    }

    /// Intrinsic van der Waals radii (before Born offset/scaling) in bohr.
    pub fn intrinsic_radii(&self) -> &[f64] {
        &self.vdw_radii
    }

    /// Return the weighted Cartesian radius Hessian and the Cartesian radius Jacobian.
    /// Rows index Cartesian coordinates in atom order. Columns index the Born radii.
    pub fn weighted_hessian_and_jacobian(
        &self,
        weights: &[f64],
    ) -> SolvationResult<(DMatrix<f64>, DMatrix<f64>)> {
        let n = self.natoms();
        let dof = 3 * n;
        if weights.len() != n || weights.iter().any(|w| !w.is_finite()) {
            return Err(SolvationError::InvalidInput(
                "Born curvature requires one finite weight per atom".into(),
            ));
        }
        let mut hessian = DMatrix::<f64>::zeros(dof, dof);
        let mut jacobian = DMatrix::<f64>::zeros(dof, n);
        for i in 0..n {
            for j in 0..i {
                let delta: [f64; 3] =
                    std::array::from_fn(|k| self.positions[i][k] - self.positions[j][k]);
                let r = delta.iter().map(|x| x * x).sum::<f64>().sqrt();
                if r > self.cutoff_bohr {
                    continue;
                }
                if r <= 1e-12 || r == self.cutoff_bohr {
                    return Err(SolvationError::InvalidInput(
                        "Born curvature is undefined at coincident centers or the pair cutoff"
                            .into(),
                    ));
                }
                let unit = delta.map(|x| x / r);
                let radial = Jet {
                    v: r,
                    a: 1.0,
                    b: 1.0,
                    ab: 0.0,
                };
                let mut weighted = Jet::constant(0.0);
                for (target, neighbor) in [(i, j), (j, i)] {
                    let radius = self.vdw_radii[target];
                    let rho = self.rho[neighbor];
                    if rho == 0.0 {
                        continue;
                    }
                    if r == radius + rho || r + rho == radius {
                        return Err(SolvationError::InvalidInput(
                            "Born curvature is undefined at a descreening branch boundary".into(),
                        ));
                    }
                    let g = psi_integral(radial, radius, rho);
                    weighted += weights[target] * self.d_born_d_psi[target] * g;
                    for k in 0..3 {
                        let grad = g.a * unit[k];
                        jacobian[(3 * i + k, target)] += grad;
                        jacobian[(3 * j + k, target)] -= grad;
                    }
                }
                add_radial_hessian(&mut hessian, i, j, unit, weighted.a / r, weighted.ab);
            }
        }
        // R'' = R_psi * psi'' + R_psipsi * psi' psi'^T.
        for (i, mut column) in jacobian.column_iter_mut().enumerate() {
            hessian.ger(weights[i] * self.d2_born_d_psi2[i], &column, &column, 1.0);
            column *= self.d_born_d_psi[i];
        }
        if hessian.iter().chain(jacobian.iter()).any(|x| !x.is_finite()) {
            return Err(SolvationError::ConvergenceFailed("Born curvature exceeds finite precision".into()));
        }
        Ok((hessian, jacobian))
    }

    /// Contract `sum_k weights[k] * dR_Born[k] / dR[atom]` into `gradient` without
    /// allocating an `O(N^3)` derivative tensor.
    pub fn accumulate_weighted_gradient(
        &self,
        weights: &[f64],
        gradient: &mut [[f64; 3]],
    ) -> SolvationResult<()> {
        let nat = self.natoms();
        if weights.len() != nat || gradient.len() != nat {
            return Err(SolvationError::InvalidInput(
                "Born gradient contraction requires one weight and gradient vector per atom".into(),
            ));
        }
        let cutoff2 = self.cutoff_bohr * self.cutoff_bohr;
        for i in 0..nat {
            let wi = weights[i] * self.d_born_d_psi[i];
            for j in (i + 1)..nat {
                let wj = weights[j] * self.d_born_d_psi[j];
                if wi == 0.0 && wj == 0.0 {
                    continue;
                }
                let vec = [
                    self.positions[i][0] - self.positions[j][0],
                    self.positions[i][1] - self.positions[j][1],
                    self.positions[i][2] - self.positions[j][2],
                ];
                let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
                if r2 <= 1.0e-24 || r2 > cutoff2 {
                    continue;
                }
                let r = r2.sqrt();
                let mut coeff = 0.0;
                if wi != 0.0 {
                    let (_, dgi) = psi_pair_term(r, self.vdw_radii[i], self.rho[j]);
                    coeff += wi * dgi;
                }
                if wj != 0.0 {
                    let (_, dgj) = psi_pair_term(r, self.vdw_radii[j], self.rho[i]);
                    coeff += wj * dgj;
                }
                for axis in 0..3 {
                    let contrib = coeff * vec[axis];
                    gradient[i][axis] += contrib;
                    gradient[j][axis] -= contrib;
                }
            }
        }
        Ok(())
    }

    /// Full derivative tensor `dR_Born[target] / dR[wrt_atom, axis]` in flat
    /// `axis * nat * nat + wrt_atom * nat + target` order (matching `tblite`'s `(3, nat, nat)`).
    pub fn derivatives_tensor(&self) -> Vec<f64> {
        let nat = self.natoms();
        let mut brdr = vec![0.0; 3 * nat * nat];
        let cutoff2 = self.cutoff_bohr * self.cutoff_bohr;
        for i in 0..nat {
            for j in (i + 1)..nat {
                let vec = [
                    self.positions[i][0] - self.positions[j][0],
                    self.positions[i][1] - self.positions[j][1],
                    self.positions[i][2] - self.positions[j][2],
                ];
                let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
                if r2 <= 1.0e-24 || r2 > cutoff2 {
                    continue;
                }
                let r = r2.sqrt();
                let (_, dgi) = psi_pair_term(r, self.vdw_radii[i], self.rho[j]);
                let (_, dgj) = psi_pair_term(r, self.vdw_radii[j], self.rho[i]);
                let ci = dgi * self.d_born_d_psi[i];
                let cj = dgj * self.d_born_d_psi[j];
                for axis in 0..3 {
                    let di = ci * vec[axis];
                    let dj = cj * vec[axis];
                    // dR_i/dr_i += di, dR_i/dr_j -= di
                    brdr[axis * nat * nat + i * nat + i] += di;
                    brdr[axis * nat * nat + j * nat + i] -= di;
                    // dR_j/dr_j -= dj, dR_j/dr_i += dj
                    brdr[axis * nat * nat + j * nat + j] -= dj;
                    brdr[axis * nat * nat + i * nat + j] += dj;
                }
            }
        }
        brdr
    }
}

pub(crate) fn add_radial_hessian(
    hessian: &mut DMatrix<f64>,
    i: usize,
    j: usize,
    unit: [f64; 3],
    transverse: f64,
    longitudinal: f64,
) {
    for a in 0..3 {
        for b in 0..3 {
            let entry = (longitudinal - transverse) * unit[a] * unit[b]
                + if a == b { transverse } else { 0.0 };
            hessian[(3 * i + a, 3 * i + b)] += entry;
            hessian[(3 * j + a, 3 * j + b)] += entry;
            hessian[(3 * i + a, 3 * j + b)] -= entry;
            hessian[(3 * j + a, 3 * i + b)] -= entry;
        }
    }
}
