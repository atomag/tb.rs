//! Smooth atom-centered cavities with analytic first and second derivatives.
//!
//! Surface nodes use positive Gauss-Legendre x uniform-azimuth quadrature.
//! Exposure follows the quintic switching/Gaussian construction of
//! Lange and Herbert, J. Chem. Phys. 133, 244111 (2010),
//! <https://doi.org/10.1063/1.3511297>. Radius and Gaussian-width choices remain
//! explicit inputs. This product grid does not use the Lebedev-specific
//! Gaussian calibration table.
//!
//! All lengths are in bohr. Every sphere keeps the same nodes when the
//! geometry changes, including nodes with zero exposure.
use super::dual::Jet;
use super::lebedev::{swig_lebedev_switch_width, swig_lebedev_zeta, LebedevGrid};
use crate::{SolvationError, SolvationResult};
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};

/// A cavity sphere with a fixed radius.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sphere {
    pub center: [f64; 3],
    pub radius: f64,
}

/// Spherical quadrature rule for atom-centered smooth cavities.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SurfaceGrid {
    /// Gauss-Legendre in polar angle crossed with uniform azimuth.
    #[default]
    Product,
    /// Octahedral Lebedev-Laikov quadrature with calibrated York-Karplus SWIG
    /// Gaussian widths (`zeta`) and Lange-Herbert switching ratio `sqrt(14 / N)`.
    Lebedev { points: usize },
}

impl SurfaceGrid {
    pub fn is_product(&self) -> bool {
        matches!(self, Self::Product)
    }
}

/// Numerical discretization parameters for each cavity sphere.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CavitySettings {
    /// Gauss-Legendre points for cos(theta); at least two (used when `grid == SurfaceGrid::Product`).
    pub polar_points: usize,
    /// Uniform azimuthal points; at least four (used when `grid == SurfaceGrid::Product`).
    pub azimuthal_points: usize,
    /// Switching interval width divided by sphere radius, in `(0, 1]` for `Product` grids.
    pub switch_width: f64,
    /// Gaussian exponent times the square root of the unexposed patch area (for `Product` grids).
    ///
    /// The default 4.9 is a numerical starting choice for product grids.
    /// For `SurfaceGrid::Lebedev { points }`, York-Karplus calibrated widths and
    /// Lange-Herbert `sqrt(14 / points)` switching are resolved automatically.
    pub gaussian_scale: f64,
    /// Angular quadrature rule (`Product` by default for backwards compatibility).
    #[serde(default, skip_serializing_if = "SurfaceGrid::is_product")]
    pub grid: SurfaceGrid,
}

impl Default for CavitySettings {
    fn default() -> Self {
        Self {
            polar_points: 8,
            azimuthal_points: 16,
            switch_width: 0.3,
            gaussian_scale: 4.9,
            grid: SurfaceGrid::Product,
        }
    }
}

impl CavitySettings {
    /// Construct a calibrated York-Karplus / Lange-Herbert SWIG Lebedev cavity
    /// with `points` angular nodes per sphere (e.g. `50`, `110`, `194`, `302`, `434`, `590`).
    pub fn lebedev(points: usize) -> SolvationResult<Self> {
        let gaussian_scale = swig_lebedev_zeta(points)?;
        let switch_width = swig_lebedev_switch_width(points)?;
        Ok(Self {
            polar_points: 8,
            azimuthal_points: 16,
            switch_width,
            gaussian_scale,
            grid: SurfaceGrid::Lebedev { points },
        })
    }

    /// Effective SWIG switching-width ratio `eta = R_sw / R_vdw`.
    pub fn resolved_switch_width(&self) -> SolvationResult<f64> {
        match self.grid {
            SurfaceGrid::Product => Ok(self.switch_width),
            SurfaceGrid::Lebedev { points } => swig_lebedev_switch_width(points),
        }
    }

    /// Effective Gaussian width calibration `zeta`.
    pub fn resolved_gaussian_scale(&self) -> SolvationResult<f64> {
        match self.grid {
            SurfaceGrid::Product => Ok(self.gaussian_scale),
            SurfaceGrid::Lebedev { points } => swig_lebedev_zeta(points),
        }
    }

    pub fn validate(&self) -> SolvationResult<()> {
        match self.grid {
            SurfaceGrid::Product => {
                if self.polar_points < 2
                    || self.azimuthal_points < 4
                    || !self.switch_width.is_finite()
                    || self.switch_width <= 0.0
                    || self.switch_width > 1.0
                    || !self.gaussian_scale.is_finite()
                    || self.gaussian_scale <= 0.0
                {
                    return Err(SolvationError::InvalidInput(
                        "invalid cavity quadrature, switching width, or Gaussian scale".into(),
                    ));
                }
            }
            SurfaceGrid::Lebedev { points } => {
                let _ = swig_lebedev_zeta(points)?;
                let _ = swig_lebedev_switch_width(points)?;
            }
        }
        Ok(())
    }
}

/// One Gaussian surface site. Fields use atomic units.
#[derive(Clone, Copy, Debug)]
pub struct SurfacePoint {
    pub center: [f64; 3],
    pub normal: [f64; 3],
    pub owner: usize,
    /// Geometric quadrature patch area before exposure weighting.
    pub area: f64,
    /// Inverse-length exponent in erf(exponent * distance).
    pub exponent: f64,
    /// Product of the other spheres' smooth exposure functions, in [0, 1].
    pub exposure: f64,
    /// Radius of the sphere that owns this point.
    pub radius: f64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SurfaceJet {
    pub center: [Jet; 3],
    pub exposure: Jet,
}

/// Prepared, fixed-topology molecular cavity.
#[derive(Clone, Debug)]
pub struct SmoothCavity {
    spheres: Vec<Sphere>,
    settings: CavitySettings,
    points: Vec<SurfacePoint>,
    switch_intervals: Vec<(f64, f64)>,
    resolved_switch_width: f64,
    resolved_switch_alpha: f64,
}

impl SmoothCavity {
    pub fn new(spheres: Vec<Sphere>, settings: CavitySettings) -> SolvationResult<Self> {
        if spheres.is_empty() {
            return Err(SolvationError::InvalidInput(
                "a solvation cavity needs at least one sphere".into(),
            ));
        }
        settings.validate()?;
        if spheres.iter().any(|s| {
            !s.radius.is_finite() || s.radius <= 0.0 || s.center.iter().any(|v| !v.is_finite())
        }) {
            return Err(SolvationError::InvalidInput(
                "cavity centers must be finite and radii must be finite and positive".into(),
            ));
        }
        let mut points = match settings.grid {
            SurfaceGrid::Product => {
                let count = settings
                    .polar_points
                    .checked_mul(settings.azimuthal_points)
                    .and_then(|n| n.checked_mul(spheres.len()))
                    .ok_or_else(|| {
                        SolvationError::InvalidInput(
                            "cavity point count exceeds addressable storage".into(),
                        )
                    })?;
                let polar = gauss_legendre(settings.polar_points)?;
                let mut points = Vec::with_capacity(count);
                for (owner, sphere) in spheres.iter().enumerate() {
                    for &(cos_theta, polar_weight) in &polar {
                        let sin_theta = (1.0 - cos_theta * cos_theta).sqrt();
                        let area = sphere.radius * sphere.radius * polar_weight * TAU
                            / settings.azimuthal_points as f64;
                        let exponent = settings.gaussian_scale / area.sqrt();
                        for azimuth in 0..settings.azimuthal_points {
                            let phi = TAU * azimuth as f64 / settings.azimuthal_points as f64;
                            let (sin_phi, cos_phi) = phi.sin_cos();
                            let normal = [sin_theta * cos_phi, sin_theta * sin_phi, cos_theta];
                            let center = std::array::from_fn(|axis| {
                                sphere.center[axis] + sphere.radius * normal[axis]
                            });
                            if !area.is_finite()
                                || area <= 0.0
                                || !exponent.is_finite()
                                || center.iter().any(|x| !x.is_finite())
                            {
                                return Err(SolvationError::InvalidInput(
                                    "cavity dimensions exceed finite precision".into(),
                                ));
                            }
                            points.push(SurfacePoint {
                                center,
                                normal,
                                owner,
                                area,
                                exponent,
                                exposure: 0.0,
                                radius: sphere.radius,
                            });
                        }
                    }
                }
                points
            }
            SurfaceGrid::Lebedev { points: n_ang } => {
                let count = n_ang.checked_mul(spheres.len()).ok_or_else(|| {
                    SolvationError::InvalidInput(
                        "cavity point count exceeds addressable storage".into(),
                    )
                })?;
                let zeta = settings.resolved_gaussian_scale()?;
                let grid = LebedevGrid::from_points(n_ang)?;
                let solid_weights = grid.solid_angle_weights();
                let mut points = Vec::with_capacity(count);
                for (owner, sphere) in spheres.iter().enumerate() {
                    let r2 = sphere.radius * sphere.radius;
                    for (&normal, &w_solid) in grid.points.iter().zip(&solid_weights) {
                        let area = r2 * w_solid;
                        let exponent = zeta / area.sqrt();
                        let center = std::array::from_fn(|axis| {
                            sphere.center[axis] + sphere.radius * normal[axis]
                        });
                        if !area.is_finite()
                            || area <= 0.0
                            || !exponent.is_finite()
                            || center.iter().any(|x| !x.is_finite())
                        {
                            return Err(SolvationError::InvalidInput(
                                "cavity dimensions exceed finite precision".into(),
                            ));
                        }
                        points.push(SurfacePoint {
                            center,
                            normal,
                            owner,
                            area,
                            exponent,
                            exposure: 0.0,
                            radius: sphere.radius,
                        });
                    }
                }
                points
            }
        };

        // Rationalized form avoids cancellation in 1/eta - sqrt(1/eta^2 - 1/28).
        let eta = settings.resolved_switch_width()?;
        let alpha = 0.5 + eta / (28.0 * (1.0 + (1.0 - eta * eta / 28.0).sqrt()));
        let switch_intervals: Vec<_> = spheres
            .iter()
            .map(|sphere| {
                let width = eta * sphere.radius;
                let inner = sphere.radius - alpha * width;
                (inner, width)
            })
            .collect();
        let zeros = vec![[0.0; 3]; spheres.len()];
        for point in &mut points {
            let center = point.center.map(Jet::constant);
            point.exposure = exposure(
                center,
                point.owner,
                &spheres,
                &switch_intervals,
                &zeros,
                &zeros,
            )
            .v;
        }
        Ok(Self {
            spheres,
            settings,
            points,
            switch_intervals,
            resolved_switch_width: eta,
            resolved_switch_alpha: alpha,
        })
    }

    pub fn spheres(&self) -> &[Sphere] {
        &self.spheres
    }

    pub fn points(&self) -> &[SurfacePoint] {
        &self.points
    }

    pub fn settings(&self) -> CavitySettings {
        self.settings
    }

    /// Resolved SWIG switching-width ratio `eta = R_sw / R_vdw` used by this cavity.
    pub fn switch_width(&self) -> f64 {
        self.resolved_switch_width
    }

    /// Resolved SWIG volume-adjustment parameter `alpha` used by this cavity.
    pub fn switch_alpha(&self) -> f64 {
        self.resolved_switch_alpha
    }

    /// Total smooth exposed area in bohr squared.
    pub fn area(&self) -> f64 {
        self.points
            .iter()
            .map(|point| point.area * point.exposure)
            .sum()
    }

    /// Area and its two directional first derivatives and mixed derivative.
    ///
    /// Returns `(area, d_area/d_a, d_area/d_b, d2_area/d_a_d_b)`.
    /// Directions give the translation of every sphere center; radii stay fixed.
    pub fn area_directional(
        &self,
        a: &[[f64; 3]],
        b: &[[f64; 3]],
    ) -> SolvationResult<(f64, f64, f64, f64)> {
        let directional = self.directional(a, b)?;
        let area = self
            .points
            .iter()
            .zip(&directional)
            .fold(Jet::constant(0.0), |value, (point, jet)| {
                value + jet.exposure * point.area
            });
        Ok((area.v, area.a, area.b, area.ab))
    }

    /// Accumulate `sum_i weights[i] dF_i/dR` without Cartesian sweeps.
    pub(crate) fn accumulate_exposure_gradient(&self, weights: &[f64], gradient: &mut [[f64; 3]]) {
        for (point, &weight) in self.points.iter().zip(weights) {
            if point.exposure == 0.0 || weight == 0.0 {
                continue;
            }
            for (other, sphere) in self.spheres.iter().enumerate() {
                if other == point.owner {
                    continue;
                }
                let d: [f64; 3] =
                    std::array::from_fn(|axis| point.center[axis] - sphere.center[axis]);
                let r2: f64 = d.iter().map(|x| x * x).sum();
                let (inner, width) = self.switch_intervals[other];
                let outer = inner + width;
                if r2 <= inner * inner || r2 >= outer * outer {
                    continue;
                }
                let distance = r2.sqrt();
                let t = (distance - inner) / width;
                let switch = quintic(Jet::from(t)).v;
                let slope = 30.0 * t * t * (1.0 - t) * (1.0 - t);
                let scale = weight * (point.exposure / switch) * slope / (width * distance);
                for axis in 0..3 {
                    let contribution = scale * d[axis];
                    gradient[point.owner][axis] += contribution;
                    gradient[other][axis] -= contribution;
                }
            }
        }
    }

    /// Accumulate `sum_i weights[i] d(dF_i/dR)/d(direction)` in one pass for HVPs.
    pub(crate) fn accumulate_exposure_directional_hessian(
        &self,
        weights: &[f64],
        direction: &[[f64; 3]],
        out: &mut [[f64; 3]],
    ) -> SolvationResult<()> {
        if direction.len() != self.spheres.len()
            || out.len() != self.spheres.len()
            || direction.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(SolvationError::InvalidInput(
                "cavity directional Hessian requires one finite vector per sphere".into(),
            ));
        }
        let mut active: Vec<(usize, f64, [Jet; 3], Jet, Jet, Jet)> = Vec::new();
        for (point, &weight) in self.points.iter().zip(weights) {
            if point.exposure == 0.0 || weight == 0.0 {
                continue;
            }
            active.clear();
            let mut f_jet = Jet::constant(1.0);
            let mut buried = false;
            for (other, sphere) in self.spheres.iter().enumerate() {
                if other == point.owner {
                    continue;
                }
                let (inner, width) = self.switch_intervals[other];
                let outer = inner + width;
                let d: [f64; 3] =
                    std::array::from_fn(|axis| point.center[axis] - sphere.center[axis]);
                let r2: f64 = d.iter().map(|x| x * x).sum();
                if r2 <= inner * inner {
                    buried = true;
                    break;
                }
                if r2 >= outer * outer {
                    continue;
                }
                let d_jet: [Jet; 3] = std::array::from_fn(|axis| Jet {
                    v: d[axis],
                    a: direction[point.owner][axis] - direction[other][axis],
                    b: 0.0,
                    ab: 0.0,
                });
                let r_jet =
                    (d_jet[0] * d_jet[0] + d_jet[1] * d_jet[1] + d_jet[2] * d_jet[2]).sqrt();
                let t_jet = (r_jet - Jet::constant(inner)) * width.recip();
                let s_jet = quintic(t_jet);
                let one_minus_t = Jet::constant(1.0) - t_jet;
                let sp_jet = t_jet * t_jet * one_minus_t * one_minus_t * 30.0;
                f_jet = f_jet * s_jet;
                active.push((other, width, d_jet, r_jet, s_jet, sp_jet));
            }
            if buried || active.is_empty() {
                continue;
            }
            for &(other, width, d_jet, r_jet, s_jet, sp_jet) in &active {
                let f_excl = f_jet / s_jet;
                let scale = (f_excl * sp_jet) / (r_jet * width) * weight;
                for axis in 0..3 {
                    let contrib = scale * d_jet[axis];
                    out[point.owner][axis] += contrib.a;
                    out[other][axis] -= contrib.a;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn directional(
        &self,
        a: &[[f64; 3]],
        b: &[[f64; 3]],
    ) -> SolvationResult<Vec<SurfaceJet>> {
        if a.len() != self.spheres.len()
            || b.len() != self.spheres.len()
            || a.iter().chain(b).flatten().any(|value| !value.is_finite())
        {
            return Err(SolvationError::InvalidInput(
                "cavity directions must contain one finite vector per sphere".into(),
            ));
        }
        Ok(self
            .points
            .iter()
            .map(|point| {
                let center = std::array::from_fn(|axis| Jet {
                    v: point.center[axis],
                    a: a[point.owner][axis],
                    b: b[point.owner][axis],
                    ab: 0.0,
                });
                let exposure = exposure(
                    center,
                    point.owner,
                    &self.spheres,
                    &self.switch_intervals,
                    a,
                    b,
                );
                SurfaceJet { center, exposure }
            })
            .collect())
    }
}

struct ExposureSwitch {
    atom: usize,
    unit: [f64; 3],
    slope: f64,
    radial: f64,
    tangential: f64,
}

/// Sparse Cartesian derivatives of a single exposed node at fixed radii.
pub(crate) struct ExposureDerivatives {
    owner: usize,
    value: f64,
    switches: Vec<ExposureSwitch>,
    pub gradient: Vec<(usize, f64)>,
}

impl SmoothCavity {
    pub(crate) fn exposure_derivatives(&self, active: &[usize]) -> Vec<ExposureDerivatives> {
        let neighbors: Vec<Vec<usize>> = self
            .spheres
            .iter()
            .enumerate()
            .map(|(i, host)| {
                self.spheres
                    .iter()
                    .enumerate()
                    .filter_map(|(j, other)| {
                        let (inner, width) = self.switch_intervals[j];
                        let limit = host.radius + inner + width;
                        let r2: f64 = (0..3)
                            .map(|a| (host.center[a] - other.center[a]).powi(2))
                            .sum();
                        (i != j && r2 <= limit * limit).then_some(j)
                    })
                    .collect()
            })
            .collect();
        active
            .iter()
            .map(|&full| {
                let p = &self.points[full];
                let mut switches = Vec::new();
                let mut gradient = Vec::new();
                let mut host_gradient = [0.; 3];
                for &j in &neighbors[p.owner] {
                    let delta: [f64; 3] =
                        std::array::from_fn(|a| p.center[a] - self.spheres[j].center[a]);
                    let r2: f64 = delta.iter().map(|x| x * x).sum();
                    let (inner, width) = self.switch_intervals[j];
                    if r2 <= inner * inner || r2 >= (inner + width).powi(2) {
                        continue;
                    }
                    let radius = r2.sqrt();
                    let unit = delta.map(|x| x / radius);
                    let t = (radius - inner) / width;
                    let f = quintic(Jet::from(t)).v;
                    let slope = 30. * t.powi(2) * (1. - t).powi(2) / (width * f);
                    let radial = 60. * t * (1. - t) * (1. - 2. * t) / (width * width * f);
                    switches.push(ExposureSwitch {
                        atom: j,
                        unit,
                        slope,
                        radial,
                        tangential: slope / radius,
                    });
                    for axis in 0..3 {
                        let value = p.exposure * slope * unit[axis];
                        host_gradient[axis] += value;
                        gradient.push((3 * j + axis, -value));
                    }
                }
                if !switches.is_empty() {
                    gradient.extend(
                        host_gradient
                            .into_iter()
                            .enumerate()
                            .map(|(a, v)| (3 * p.owner + a, v)),
                    );
                }
                ExposureDerivatives {
                    owner: p.owner,
                    value: p.exposure,
                    switches,
                    gradient,
                }
            })
            .collect()
    }
}

impl ExposureDerivatives {
    pub fn add_hessian(&self, weight: f64, h: &mut nalgebra::DMatrix<f64>) {
        let prefactor = weight * self.value;
        for l in &self.switches {
            for r in &self.switches {
                for a in 0..3 {
                    for b in 0..3 {
                        let second = if l.atom == r.atom {
                            (l.radial - l.tangential) * l.unit[a] * l.unit[b]
                                + f64::from(a == b) * l.tangential
                        } else {
                            l.slope * l.unit[a] * r.slope * r.unit[b]
                        };
                        let term = prefactor * second;
                        h[(3 * self.owner + a, 3 * self.owner + b)] += term;
                        h[(3 * l.atom + a, 3 * r.atom + b)] += term;
                        h[(3 * self.owner + a, 3 * r.atom + b)] -= term;
                        h[(3 * l.atom + a, 3 * self.owner + b)] -= term;
                    }
                }
            }
        }
    }
}

fn exposure(
    center: [Jet; 3],
    owner: usize,
    spheres: &[Sphere],
    intervals: &[(f64, f64)],
    a: &[[f64; 3]],
    b: &[[f64; 3]],
) -> Jet {
    let mut value = Jet::constant(1.0);
    for (other, sphere) in spheres.iter().enumerate() {
        if other == owner {
            continue;
        }
        let mut r2 = Jet::constant(0.0);
        for axis in 0..3 {
            let displacement = center[axis]
                - Jet {
                    v: sphere.center[axis],
                    a: a[other][axis],
                    b: b[other][axis],
                    ab: 0.0,
                };
            r2 += displacement * displacement;
        }
        let (inner, width) = intervals[other];
        if r2.v <= inner * inner {
            // The switch and both of its derivatives vanish at the boundary.
            return Jet::constant(0.0);
        }
        let outer = inner + width;
        if r2.v >= outer * outer {
            continue;
        }
        let t = (r2.sqrt() - inner) / width;
        value = value * quintic(t);
    }
    value
}

#[inline]
fn quintic(t: Jet) -> Jet {
    if t.v <= 0.5 {
        t * t * t * (10.0 + t * (-15.0 + t * 6.0))
    } else {
        let u = 1.0 - t;
        1.0 - u * u * u * (10.0 + u * (-15.0 + u * 6.0))
    }
}

fn legendre(order: usize, x: f64) -> (f64, f64) {
    let mut previous = 1.0;
    let mut value = x;
    for degree in 2..=order {
        let next =
            ((2 * degree - 1) as f64 * x * value - (degree - 1) as f64 * previous) / degree as f64;
        previous = value;
        value = next;
    }
    let derivative = order as f64 * (x * value - previous) / (x * x - 1.0);
    (value, derivative)
}

fn gauss_legendre(order: usize) -> SolvationResult<Vec<(f64, f64)>> {
    let mut nodes = vec![(0.0, 0.0); order];
    for root in 0..(order + 1) / 2 {
        let mut x = (PI * (root as f64 + 0.75) / (order as f64 + 0.5)).cos();
        let mut converged = false;
        for _ in 0..64 {
            let (value, derivative) = legendre(order, x);
            let update = value / derivative;
            x -= update;
            if update.abs() <= 4.0 * f64::EPSILON {
                converged = true;
                break;
            }
        }
        if !converged {
            return Err(SolvationError::ConvergenceFailed(
                "Gauss-Legendre cavity quadrature did not converge".into(),
            ));
        }
        let (_, derivative) = legendre(order, x);
        let weight = 2.0 / ((1.0 - x * x) * derivative * derivative);
        if !weight.is_finite() || weight <= 0.0 || !x.is_finite() || x.abs() >= 1.0 {
            return Err(SolvationError::ConvergenceFailed(
                "invalid Gauss-Legendre cavity node".into(),
            ));
        }
        nodes[root] = (-x, weight);
        nodes[order - root - 1] = (x, weight);
    }
    let weight_sum: f64 = nodes.iter().map(|node| node.1).sum();
    for node in &mut nodes {
        node.1 *= 2.0 / weight_sum;
    }
    Ok(nodes)
}
