//! Smooth Lebedev solvent-accessible surface area (SASA) and analytic derivatives.
//!
//! Matches `tblite`'s smooth cubic-switched Lebedev SASA (`surface.f90`) by
//! default (`SasaSwitch::Cubic`), and also provides a C² quintic switch
//! (`SasaSwitch::Quintic`) for smooth second derivatives across switching boundaries.

use crate::dual::Jet;
use crate::lebedev::{list_bisection, LebedevGrid, LebedevOrder};
use crate::radii::TBLITE_ANGSTROM_TO_BOHR;
use crate::{SolvationError, SolvationResult};
use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f64::consts::PI;

/// Exposure threshold matching `tblite` `TOLSESP`.
const TOLSESP: f64 = 1.0e-6;

#[cfg(test)]
mod rotation_tests {
    use super::*;
    use crate::{
        CdsCoefficientTable, CdsSettings, DerivativeOrder, ParameterFlavor, ParameterSet,
        PreparedCds,
    };

    #[test]
    fn rotating_cds_energy_with_charge_response() {
        let pos = [[0., 0., 0.12], [0., 1.43, -0.96], [0.15, -1.41, -0.94]];
        let axis = [1., 2., 3.].map(|x| x / 14f64.sqrt());
        let cross = |r: [f64; 3]| {
            std::array::from_fn::<_, 3, _>(|k| {
                let a = (k + 1) % 3;
                let b = (k + 2) % 3;
                axis[a] * r[b] - axis[b] * r[a]
            })
        };
        let tangent = pos.map(cross);
        let acceleration = tangent.map(cross);
        let q = [-0.74, 0.37, 0.37];
        let dq = [0.025, -0.019, -0.006];
        let hb = [-0.0015, -0.0021, -0.0021];
        let gamma = [0.0002, -0.0001, -0.0001];
        for switch in [SasaSwitch::Cubic, SasaSwitch::Quintic] {
            let mut settings =
                CdsSettings::from_solvent("water", ParameterFlavor::Alpb, ParameterSet::Standard)
                    .unwrap()
                    .with_switch(switch);
            settings.sasa.angular_points = 110;
            settings.hbond_pre_scaled = true;
            settings.hbond = Some(CdsCoefficientTable::PerAtom(hb.to_vec()));
            settings.tension = CdsCoefficientTable::PerAtom(gamma.to_vec());
            let cds = PreparedCds::new(&pos, &[8, 1, 1], &settings).unwrap();
            let sasa = cds.sasa();
            // Differentiate the scalar cubature sum along a rigid rotation and a charge tangent.
            let mut energy = Jet::from(0.);
            for i in 0..3 {
                let charge = Jet {
                    v: q[i],
                    a: dq[i],
                    b: dq[i],
                    ab: 0.,
                };
                for (point, &w) in sasa.ang_points.iter().zip(&sasa.ang_weights) {
                    let mut product = Jet::from(1.);
                    for j in 0..3 {
                        if i == j {
                            continue;
                        }
                        let mut r2 = Jet::from(0.);
                        for k in 0..3 {
                            let delta = Jet {
                                v: pos[i][k] - pos[j][k] + sasa.vdwsa[i] * point[k],
                                a: tangent[i][k] - tangent[j][k],
                                b: tangent[i][k] - tangent[j][k],
                                ab: acceleration[i][k] - acceleration[j][k],
                            };
                            r2 += delta * delta;
                        }
                        let t =
                            (r2.sqrt() - sasa.vdwsa[j] + sasa.smoothing) / (2. * sasa.smoothing);
                        if t.v <= 0. {
                            product = Jet::from(0.);
                            break;
                        }
                        if t.v < 1. {
                            let s = match switch {
                                SasaSwitch::Cubic => t * t * (3. - 2. * t),
                                SasaSwitch::Quintic => t * t * t * (10. + t * (-15. + 6. * t)),
                            };
                            product = product * s;
                        }
                    }
                    if product.v > TOLSESP {
                        energy +=
                            product * (w * sasa.wrp[i]) * (gamma[i] + hb[i] * charge * charge);
                    }
                }
            }
            let eval = cds
                .evaluate_fixed_charges(Some(&q), DerivativeOrder::Hessian)
                .unwrap();
            let gradient = eval.gradient.unwrap();
            let hessian = eval.hessian.unwrap();
            let mixed = cds.hbond_mixed_geometry_charge_response(&q).unwrap();
            let kernel = cds.hbond_kernel_diag();
            let potential = cds.hbond_potential(&q).unwrap();
            let mut first = 0.;
            let mut second = 0.;
            for i in 0..3 {
                first += potential[i] * dq[i];
                second += kernel[i] * dq[i] * dq[i];
                for k in 0..3 {
                    let row = 3 * i + k;
                    first += gradient[i][k] * tangent[i][k];
                    second += gradient[i][k] * acceleration[i][k];
                    for j in 0..3 {
                        second += 2. * tangent[i][k] * mixed[(row, j)] * dq[j];
                        for l in 0..3 {
                            second += tangent[i][k] * hessian[(row, 3 * j + l)] * tangent[j][l];
                        }
                    }
                }
            }
            assert!(energy.ab.abs() > 1e-5);
            assert!((energy.v - eval.energy).abs() < 2e-14);
            assert!((energy.a - first).abs() < 2e-14);
            assert!(
                (energy.ab - second).abs() < 2e-14,
                "{switch:?}: {} vs {second}",
                energy.ab
            );
        }
    }
}

/// Default neighbor-list cutoff offset (`2.0 Å` in bohr).
pub const DEFAULT_SASA_OFFSET_BOHR: f64 = 2.0 * TBLITE_ANGSTROM_TO_BOHR;

/// Default radial smoothing half-width (`0.3 Å` in bohr).
pub const DEFAULT_SASA_SMOOTHING_BOHR: f64 = 0.3 * TBLITE_ANGSTROM_TO_BOHR;

/// Radial switching polynomial used for smooth SASA overlap truncation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SasaSwitch {
    /// `tblite` / Ehlert-Grimme C¹ cubic polynomial `0.5 + 3u/(4w) - u³/(4w³)` on `[-w, w]`.
    #[default]
    Cubic,
    /// C² quintic polynomial `t³(10 - 15t + 6t²)` on `t = (r - (R - w)) / (2w) in [0, 1]`.
    Quintic,
}

/// Configuration for smooth atomic SASA integration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SasaSettings {
    /// Target Lebedev angular point count per atom (resolved via `list_bisection`, default `230`).
    pub angular_points: usize,
    /// Radial smoothing half-width `w` in bohr (default `0.3 Å` in bohr).
    pub smoothing_bohr: f64,
    /// Switching polynomial (`Cubic` for exact tblite parity, `Quintic` for C² Hessians).
    #[serde(default)]
    pub switch: SasaSwitch,
}

impl Default for SasaSettings {
    fn default() -> Self {
        Self {
            angular_points: 230,
            smoothing_bohr: DEFAULT_SASA_SMOOTHING_BOHR,
            switch: SasaSwitch::Cubic,
        }
    }
}

impl SasaSettings {
    pub fn validate(&self) -> SolvationResult<()> {
        if self.angular_points < 6 || !self.smoothing_bohr.is_finite() || self.smoothing_bohr <= 0.0
        {
            return Err(SolvationError::InvalidInput(
                "SASA requires >= 6 angular points and positive finite smoothing width".into(),
            ));
        }
        Ok(())
    }
}

/// Geometry-prepared smooth Lebedev SASA with spatial-binned neighbors.
#[derive(Clone, Debug)]
pub struct PreparedSasa {
    positions: Vec<[f64; 3]>,
    vdwsa: Vec<f64>,
    wrp: Vec<f64>,
    trj2: Vec<[f64; 2]>,
    smoothing: f64,
    ah0: f64,
    ah1: f64,
    ah3: f64,
    switch: SasaSwitch,
    ang_points: Vec<[f64; 3]>,
    ang_weights: Vec<f64>,
    neighbors: Vec<Vec<usize>>,
    areas: Vec<f64>,
}

impl PreparedSasa {
    /// Prepare smooth SASA for `positions` (bohr) and effective sphere radii
    /// `radii_with_probe` (`R_vdw[i] + probe_bohr`, in bohr).
    pub fn new(
        positions: &[[f64; 3]],
        radii_with_probe: &[f64],
        settings: SasaSettings,
    ) -> SolvationResult<Self> {
        settings.validate()?;
        let nat = positions.len();
        if nat == 0 || radii_with_probe.len() != nat {
            return Err(SolvationError::InvalidInput(
                "SASA requires nonempty matching position and radius slices".into(),
            ));
        }
        if positions.iter().flatten().any(|v| !v.is_finite())
            || radii_with_probe.iter().any(|&r| !r.is_finite() || r <= 0.0)
        {
            return Err(SolvationError::InvalidInput(
                "SASA positions must be finite and radii must be finite and positive".into(),
            ));
        }

        let w = settings.smoothing_bohr;
        let w3 = w * w * w;
        let ah0 = 0.5;
        let ah1 = 3.0 / (4.0 * w);
        let ah3 = -1.0 / (4.0 * w3);

        let mut wrp = Vec::with_capacity(nat);
        let mut trj2 = Vec::with_capacity(nat);
        let mut max_r = 0.0_f64;
        for &rsas in radii_with_probe {
            max_r = max_r.max(rsas);
            let r_minus = (rsas - w).max(0.0);
            let r_plus = rsas + w;
            trj2.push([(rsas - w) * (rsas - w), r_plus * r_plus]);
            let weight = match settings.switch {
                SasaSwitch::Cubic => {
                    let term_plus = (0.25 / w
                        + 3.0
                            * ah3
                            * (0.2 * r_plus * r_plus - 0.5 * r_plus * rsas + rsas * rsas / 3.0))
                        * r_plus
                        * r_plus
                        * r_plus;
                    let term_minus = (0.25 / w
                        + 3.0
                            * ah3
                            * (0.2 * (rsas - w) * (rsas - w) - 0.5 * (rsas - w) * rsas
                                + rsas * rsas / 3.0))
                        * (rsas - w)
                        * (rsas - w)
                        * (rsas - w);
                    term_plus - term_minus
                }
                SasaSwitch::Quintic => {
                    // Radial weight matching integral of r^2 * dh/dr over [R-w, R+w]:
                    // for symmetric quintic dh/dr = (30/(2w)) t^2 (1-t)^2,
                    // int_{-w}^w (R+u)^2 dh/du du = R^2 + w^2 / 7.
                    let _ = r_minus;
                    rsas * rsas + (w * w) / 7.0
                }
            };
            wrp.push(weight);
        }

        let grid_idx = list_bisection(settings.angular_points);
        let order = LebedevOrder::from_grid_index(grid_idx)?;
        let grid = LebedevGrid::new(order);
        let ang_weights = grid.solid_angle_weights();

        // Spatial-binned neighbor construction (cutoff 2*(max_r + w) + offset).
        let cutoff = 2.0 * (w + max_r) + DEFAULT_SASA_OFFSET_BOHR;
        let neighbors = build_spatial_neighbors(positions, radii_with_probe, w, cutoff);

        let mut sasa = Self {
            positions: positions.to_vec(),
            vdwsa: radii_with_probe.to_vec(),
            wrp,
            trj2,
            smoothing: w,
            ah0,
            ah1,
            ah3,
            switch: settings.switch,
            ang_points: grid.points,
            ang_weights,
            neighbors,
            areas: vec![0.0; nat],
        };
        sasa.compute_areas();
        Ok(sasa)
    }

    pub fn natoms(&self) -> usize {
        self.positions.len()
    }

    pub fn areas(&self) -> &[f64] {
        &self.areas
    }

    pub fn total_area(&self) -> f64 {
        self.areas.iter().sum()
    }

    pub fn radii_with_probe(&self) -> &[f64] {
        &self.vdwsa
    }

    #[inline]
    fn eval_switch(&self, r: f64, r_sphere: f64) -> (f64, f64) {
        match self.switch {
            SasaSwitch::Cubic => {
                let u = r - r_sphere;
                let ah3u2 = self.ah3 * u * u;
                let s = self.ah0 + (self.ah1 + ah3u2) * u;
                let ds = self.ah1 + 3.0 * ah3u2;
                (s, ds)
            }
            SasaSwitch::Quintic => {
                let inv_2w = 0.5 / self.smoothing;
                let t = (r - (r_sphere - self.smoothing)) * inv_2w;
                let omt = 1.0 - t;
                let s = if t <= 0.5 {
                    t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
                } else {
                    1.0 - omt * omt * omt * (10.0 + omt * (-15.0 + 6.0 * omt))
                };
                let ds = 30.0 * t * t * omt * omt * inv_2w;
                (s, ds)
            }
        }
    }

    #[inline]
    fn eval_switch_jet(&self, r: Jet, r_sphere: f64) -> (Jet, Jet) {
        match self.switch {
            SasaSwitch::Cubic => {
                let u = r - Jet::constant(r_sphere);
                let ah3u2 = u * u * self.ah3;
                let s = Jet::constant(self.ah0) + (Jet::constant(self.ah1) + ah3u2) * u;
                let ds = Jet::constant(self.ah1) + ah3u2 * 3.0;
                (s, ds)
            }
            SasaSwitch::Quintic => {
                let inv_2w = 0.5 / self.smoothing;
                let t = (r - Jet::constant(r_sphere - self.smoothing)) * inv_2w;
                let omt = Jet::constant(1.0) - t;
                let s = if t.v <= 0.5 {
                    t * t * t * (Jet::constant(10.0) + t * (Jet::constant(-15.0) + t * 6.0))
                } else {
                    Jet::constant(1.0)
                        - omt
                            * omt
                            * omt
                            * (Jet::constant(10.0) + omt * (Jet::constant(-15.0) + omt * 6.0))
                };
                let ds = t * t * omt * omt * (30.0 * inv_2w);
                (s, ds)
            }
        }
    }

    fn compute_areas(&mut self) {
        for iat in 0..self.positions.len() {
            let rsas = self.vdwsa[iat];
            let xyza = self.positions[iat];
            let wr = self.wrp[iat];
            let mut area_i = 0.0;
            for (pt, &aw) in self.ang_points.iter().zip(&self.ang_weights) {
                let xyzp = [
                    xyza[0] + rsas * pt[0],
                    xyza[1] + rsas * pt[1],
                    xyza[2] + rsas * pt[2],
                ];
                let mut sasap = 1.0;
                for &jat in &self.neighbors[iat] {
                    let dx = xyzp[0] - self.positions[jat][0];
                    let dy = xyzp[1] - self.positions[jat][1];
                    let dz = xyzp[2] - self.positions[jat][2];
                    let r2 = dx * dx + dy * dy + dz * dz;
                    if r2 < self.trj2[jat][1] {
                        if r2 <= self.trj2[jat][0] {
                            sasap = 0.0;
                            break;
                        }
                        let (s, _) = self.eval_switch(r2.sqrt(), self.vdwsa[jat]);
                        sasap *= s;
                    }
                }
                if sasap > TOLSESP {
                    area_i += aw * wr * sasap;
                }
            }
            self.areas[iat] = area_i;
        }
    }

    /// Accumulate `sum_i atom_weights[i] * dA_i/dR` in a single `O(M * N_nbr)` pass.
    pub fn accumulate_weighted_gradient(
        &self,
        atom_weights: &[f64],
        gradient: &mut [[f64; 3]],
    ) -> SolvationResult<()> {
        let nat = self.positions.len();
        if atom_weights.len() != nat || gradient.len() != nat {
            return Err(SolvationError::InvalidInput(
                "SASA weighted gradient requires one weight and gradient vector per atom".into(),
            ));
        }
        let mut active: Vec<(usize, [f64; 3])> = Vec::new();
        for iat in 0..nat {
            let coeff = atom_weights[iat];
            if coeff == 0.0 {
                continue;
            }
            let rsas = self.vdwsa[iat];
            let xyza = self.positions[iat];
            let wr = self.wrp[iat];
            for (pt, &aw) in self.ang_points.iter().zip(&self.ang_weights) {
                let xyzp = [
                    xyza[0] + rsas * pt[0],
                    xyza[1] + rsas * pt[1],
                    xyza[2] + rsas * pt[2],
                ];
                let mut sasap = 1.0;
                active.clear();
                for &jat in &self.neighbors[iat] {
                    let dx = xyzp[0] - self.positions[jat][0];
                    let dy = xyzp[1] - self.positions[jat][1];
                    let dz = xyzp[2] - self.positions[jat][2];
                    let r2 = dx * dx + dy * dy + dz * dz;
                    if r2 < self.trj2[jat][1] {
                        if r2 <= self.trj2[jat][0] {
                            sasap = 0.0;
                            break;
                        }
                        let r = r2.sqrt();
                        let (s, ds) = self.eval_switch(r, self.vdwsa[jat]);
                        sasap *= s;
                        let factor = ds / (r * s);
                        active.push((jat, [factor * dx, factor * dy, factor * dz]));
                    }
                }
                if sasap > TOLSESP {
                    let wsa = coeff * aw * wr * sasap;
                    for &(jat, g) in &active {
                        for axis in 0..3 {
                            let contrib = wsa * g[axis];
                            gradient[iat][axis] += contrib;
                            gradient[jat][axis] -= contrib;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Atom-resolved SASA derivatives `dA[surface_atom] / dR[atom, axis]`.
    ///
    /// Returns a flat array of length `3 * nat * nat` indexed by
    /// `axis * nat * nat + atom * nat + surface_atom` (matching `tblite`'s `(3, nat, nat)` layout).
    pub fn area_derivatives(&self) -> Vec<f64> {
        let nat = self.positions.len();
        let mut dsdr = vec![0.0; 3 * nat * nat];
        let mut active: Vec<(usize, [f64; 3])> = Vec::new();
        for iat in 0..nat {
            let rsas = self.vdwsa[iat];
            let xyza = self.positions[iat];
            let wr = self.wrp[iat];
            for (pt, &aw) in self.ang_points.iter().zip(&self.ang_weights) {
                let xyzp = [
                    xyza[0] + rsas * pt[0],
                    xyza[1] + rsas * pt[1],
                    xyza[2] + rsas * pt[2],
                ];
                let mut sasap = 1.0;
                active.clear();
                for &jat in &self.neighbors[iat] {
                    let dx = xyzp[0] - self.positions[jat][0];
                    let dy = xyzp[1] - self.positions[jat][1];
                    let dz = xyzp[2] - self.positions[jat][2];
                    let r2 = dx * dx + dy * dy + dz * dz;
                    if r2 < self.trj2[jat][1] {
                        if r2 <= self.trj2[jat][0] {
                            sasap = 0.0;
                            break;
                        }
                        let r = r2.sqrt();
                        let (s, ds) = self.eval_switch(r, self.vdwsa[jat]);
                        sasap *= s;
                        let factor = ds / (r * s);
                        active.push((jat, [factor * dx, factor * dy, factor * dz]));
                    }
                }
                if sasap > TOLSESP {
                    let wsa = aw * wr * sasap;
                    for &(jat, g) in &active {
                        for axis in 0..3 {
                            let contrib = wsa * g[axis];
                            dsdr[axis * nat * nat + iat * nat + iat] += contrib;
                            dsdr[axis * nat * nat + jat * nat + iat] -= contrib;
                        }
                    }
                }
            }
        }
        dsdr
    }

    /// Single-pass analytic directional Hessian action
    /// `sum_i atom_weights[i] * d(dA_i/dR)/d(direction)`.
    pub fn accumulate_weighted_directional_hessian(
        &self,
        atom_weights: &[f64],
        direction: &[[f64; 3]],
        out: &mut [[f64; 3]],
    ) -> SolvationResult<()> {
        let nat = self.positions.len();
        if atom_weights.len() != nat
            || direction.len() != nat
            || out.len() != nat
            || direction.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(SolvationError::InvalidInput(
                "SASA directional Hessian requires one finite vector per atom".into(),
            ));
        }
        let mut active: Vec<(usize, [Jet; 3], Jet, Jet, Jet)> = Vec::new();
        for iat in 0..nat {
            let coeff = atom_weights[iat];
            if coeff == 0.0 {
                continue;
            }
            let rsas = self.vdwsa[iat];
            let xyza = self.positions[iat];
            let wr = self.wrp[iat];
            for (pt, &aw) in self.ang_points.iter().zip(&self.ang_weights) {
                let xyzp = [
                    xyza[0] + rsas * pt[0],
                    xyza[1] + rsas * pt[1],
                    xyza[2] + rsas * pt[2],
                ];
                let mut f_jet = Jet::constant(1.0);
                let mut buried = false;
                active.clear();
                for &jat in &self.neighbors[iat] {
                    let d = [
                        xyzp[0] - self.positions[jat][0],
                        xyzp[1] - self.positions[jat][1],
                        xyzp[2] - self.positions[jat][2],
                    ];
                    let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    if r2 < self.trj2[jat][1] {
                        if r2 <= self.trj2[jat][0] {
                            buried = true;
                            break;
                        }
                        let d_jet: [Jet; 3] = std::array::from_fn(|axis| Jet {
                            v: d[axis],
                            a: direction[iat][axis] - direction[jat][axis],
                            b: 0.0,
                            ab: 0.0,
                        });
                        let r_jet =
                            (d_jet[0] * d_jet[0] + d_jet[1] * d_jet[1] + d_jet[2] * d_jet[2])
                                .sqrt();
                        let (s_jet, ds_jet) = self.eval_switch_jet(r_jet, self.vdwsa[jat]);
                        f_jet = f_jet * s_jet;
                        active.push((jat, d_jet, r_jet, s_jet, ds_jet));
                    }
                }
                if buried || f_jet.v <= TOLSESP || active.is_empty() {
                    continue;
                }
                let scale_w = coeff * aw * wr;
                for &(jat, d_jet, r_jet, s_jet, ds_jet) in &active {
                    let f_excl = f_jet / s_jet;
                    let factor = (f_excl * ds_jet) / r_jet * scale_w;
                    for axis in 0..3 {
                        let contrib = factor * d_jet[axis];
                        out[iat][axis] += contrib.a;
                        out[jat][axis] -= contrib.a;
                    }
                }
            }
        }
        Ok(())
    }

    /// Differentiate the weighted area sum once per node for all Cartesian coordinates.
    pub(crate) fn weighted_curvature(
        &self,
        weights: &[f64],
    ) -> SolvationResult<(Vec<[f64; 3]>, DMatrix<f64>)> {
        struct Switch {
            atom: usize,
            unit: [f64; 3],
            log_gradient: [f64; 3],
            transverse: f64,
            longitudinal: f64,
        }
        let n = self.natoms();
        if weights.len() != n {
            return Err(SolvationError::InvalidInput(
                "SASA curvature requires one weight per atom".into(),
            ));
        }
        let mut gradient = vec![[0.; 3]; n];
        let mut hessian = DMatrix::zeros(3 * n, 3 * n);
        let mut active = Vec::new();
        for (host, &weight) in weights.iter().enumerate() {
            if weight == 0. {
                continue;
            }
            for (direction, &area) in self.ang_points.iter().zip(&self.ang_weights) {
                let center: [f64; 3] = std::array::from_fn(|a| {
                    self.positions[host][a] + self.vdwsa[host] * direction[a]
                });
                let mut product = 1.;
                active.clear();
                for &atom in &self.neighbors[host] {
                    let delta: [f64; 3] =
                        std::array::from_fn(|a| center[a] - self.positions[atom][a]);
                    let r2: f64 = delta.iter().map(|x| x * x).sum();
                    let [inner, outer] = self.trj2[atom];
                    if r2 >= outer {
                        continue;
                    }
                    if r2 <= inner {
                        product = 0.;
                        break;
                    }
                    let r = r2.sqrt();
                    let (s, ds) = self.eval_switch_jet(
                        Jet {
                            v: r,
                            a: 1.,
                            b: 0.,
                            ab: 0.,
                        },
                        self.vdwsa[atom],
                    );
                    product *= s.v;
                    let unit = delta.map(|v| v / r);
                    let slope = ds.v / s.v;
                    active.push(Switch {
                        atom,
                        unit,
                        log_gradient: unit.map(|x| x * slope),
                        transverse: slope / r,
                        longitudinal: ds.a / s.v,
                    });
                }
                if product <= TOLSESP {
                    continue;
                }
                let prefactor = weight * area * self.wrp[host] * product;
                for left in &active {
                    for a in 0..3 {
                        let dg = prefactor * left.log_gradient[a];
                        gradient[host][a] += dg;
                        gradient[left.atom][a] -= dg;
                    }
                    for right in &active {
                        for a in 0..3 {
                            for b in 0..3 {
                                // In the product rule, a single switch contributes its
                                // radial Hessian. Distinct switches contribute first derivatives.
                                let derivative = if left.atom == right.atom {
                                    (left.longitudinal - left.transverse)
                                        * left.unit[a]
                                        * left.unit[b]
                                        + f64::from(a == b) * left.transverse
                                } else {
                                    left.log_gradient[a] * right.log_gradient[b]
                                };
                                let entry = prefactor * derivative;
                                hessian[(3 * host + a, 3 * host + b)] += entry;
                                hessian[(3 * left.atom + a, 3 * right.atom + b)] += entry;
                                hessian[(3 * host + a, 3 * right.atom + b)] -= entry;
                                hessian[(3 * left.atom + a, 3 * host + b)] -= entry;
                            }
                        }
                    }
                }
            }
        }
        Ok((gradient, hessian))
    }
}

/// Spatial cell-list neighbor search (exact for all pairs within `r_i + r_j + 2*w`).
fn build_spatial_neighbors(
    positions: &[[f64; 3]],
    radii: &[f64],
    smoothing: f64,
    cutoff: f64,
) -> Vec<Vec<usize>> {
    let nat = positions.len();
    let mut neighbors = vec![Vec::new(); nat];
    if nat <= 32 {
        for i in 0..nat {
            for j in 0..nat {
                if i == j {
                    continue;
                }
                let dx = positions[i][0] - positions[j][0];
                let dy = positions[i][1] - positions[j][1];
                let dz = positions[i][2] - positions[j][2];
                let r_lim = radii[i] + radii[j] + smoothing;
                if dx * dx + dy * dy + dz * dz < (r_lim + 1.0e-8) * (r_lim + 1.0e-8) {
                    neighbors[i].push(j);
                }
            }
        }
        return neighbors;
    }

    let cell_size = cutoff.max(1.0);
    let inv_cell = cell_size.recip();
    let mut cells: HashMap<[i64; 3], Vec<usize>> = HashMap::with_capacity(nat);
    for (idx, p) in positions.iter().enumerate() {
        let key = [
            (p[0] * inv_cell).floor() as i64,
            (p[1] * inv_cell).floor() as i64,
            (p[2] * inv_cell).floor() as i64,
        ];
        cells.entry(key).or_default().push(idx);
    }

    for (i, p) in positions.iter().enumerate() {
        let cx = (p[0] * inv_cell).floor() as i64;
        let cy = (p[1] * inv_cell).floor() as i64;
        let cz = (p[2] * inv_cell).floor() as i64;
        let mut list = Vec::new();
        for dx_c in -1..=1 {
            for dy_c in -1..=1 {
                for dz_c in -1..=1 {
                    if let Some(bucket) = cells.get(&[cx + dx_c, cy + dy_c, cz + dz_c]) {
                        for &j in bucket {
                            if j == i {
                                continue;
                            }
                            let dx = p[0] - positions[j][0];
                            let dy = p[1] - positions[j][1];
                            let dz = p[2] - positions[j][2];
                            let r_lim = radii[i] + radii[j] + smoothing;
                            if dx * dx + dy * dy + dz * dz < (r_lim + 1.0e-8) * (r_lim + 1.0e-8) {
                                list.push(j);
                            }
                        }
                    }
                }
            }
        }
        list.sort_unstable();
        neighbors[i] = list;
    }
    neighbors
}

/// Reference full-sphere surface area `4π (R_vdw + probe)²` used by CDS H-bond scaling.
pub fn full_sphere_area(radius_with_probe_bohr: f64) -> f64 {
    4.0 * PI * radius_with_probe_bohr * radius_with_probe_bohr
}
