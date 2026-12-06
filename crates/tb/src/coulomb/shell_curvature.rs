use super::{
    dot3, dsmooth, fsmooth, norm3, shell_pair_hubbard, BasisSet, EffectiveCoulomb,
    ShellCoulombCache, ShellHubbardSource, Structure, EWD_TOL, PI,
};
use crate::error::{Error, Result};
use mctc::hyperdual::HyperDual;

/// Derivatives with respect to the center separation and one shell parameter.
#[derive(Clone, Copy, Default)]
pub(crate) struct ShellPairCurvature {
    pub value: f64,
    cartesian: [f64; 3],
    cartesian_second: [[f64; 3]; 3],
    parameter: f64,
    mixed: [f64; 3],
    parameter_second: f64,
}

impl ShellPairCurvature {
    pub(crate) fn add_parameter(&mut self, first: f64, second: f64) {
        self.parameter += first;
        self.parameter_second += second;
    }

    /// Apply the chain rule for one radial image. Self images have a fixed radius.
    pub(crate) fn add_radial(
        &mut self,
        vector: [f64; 3],
        r: f64,
        weight: f64,
        radial: f64,
        radial_second: f64,
        mixed: f64,
        hessian_requested: bool,
    ) {
        let tangent = radial / r;
        let unit = vector.map(|v| v / r);
        for a in 0..3 {
            self.cartesian[a] += weight * radial * unit[a];
            if !hessian_requested { continue; }
            self.mixed[a] += weight * mixed * unit[a];
            for b in 0..3 {
                self.cartesian_second[a][b] += weight
                    * ((radial_second - tangent) * unit[a] * unit[b] + tangent * f64::from(a == b));
            }
        }
    }

    pub(crate) fn project(
        &self,
        i: usize,
        j: usize,
        x: usize,
        y: usize,
        parameter: HyperDual,
    ) -> HyperDual {
        let sign = |atom| f64::from(atom == i) - f64::from(atom == j);
        let sx = sign(x / 3);
        let sy = sign(y / 3);
        let a = x % 3;
        let b = y % 3;
        HyperDual {
            value: self.value,
            x: self.cartesian[a] * sx + self.parameter * parameter.x,
            y: self.cartesian[b] * sy + self.parameter * parameter.y,
            xy: self.cartesian_second[a][b] * sx * sy
                + self.mixed[a] * sx * parameter.y
                + self.mixed[b] * sy * parameter.x
                + self.parameter_second * parameter.x * parameter.y
                + self.parameter * parameter.xy,
        }
    }
}

struct DirectImage {
    vector: [f64; 3],
    distance: f64,
    switch: [f64; 3],
    weight: f64,
}

impl ShellCoulombCache {
    /// Cache the Eq. 101 derivatives once per shell pair for all perturbations.
    pub(crate) fn shell_pair_curvatures(
        &self,
        model: &EffectiveCoulomb,
        structure: &Structure,
        basis: &BasisSet,
        hessian_requested: bool,
    ) -> Result<Vec<ShellPairCurvature>> {
        let hubbard = ShellHubbardSource::from_charge(&model.charge)?;
        let atom_types = model.charge.atom_types.as_deref();
        let gexp = model.charge.gexp;
        let screening = model.charge.hubbard_screening.unwrap_or(0.0);
        let mut out = vec![ShellPairCurvature::default(); basis.nsh * (basis.nsh + 1) / 2];
        let mut images = Vec::new();

        for i in 0..structure.natoms {
            for j in 0..=i {
                let delta: [f64; 3] = (structure.positions[i] - structure.positions[j]).into();
                images.clear();
                let mut common = ShellPairCurvature::default();
                if let Some(geometry) = self.periodic_geometry.as_ref() {
                    let ws = &geometry.ws;
                    let count = ws.nimg[[i, j]];
                    if count == 0 {
                        continue;
                    }
                    let weight = 1.0 / count as f64;
                    let volume = structure
                        .lattice
                        .as_ref()
                        .ok_or_else(|| Error::InvalidInput("missing shell Coulomb lattice".into()))?
                        .vectors
                        .determinant()
                        .abs();
                    common.parameter = f64::from(i == j);
                    for img in 0..count {
                        let tr = ws.tridx[[img, i, j]];
                        // Match the offsite and onsite origins of build_amat_3d.
                        let sign = if i == j { 1.0 } else { -1.0 };
                        let origin = std::array::from_fn(|a| delta[a] + sign * ws.trans[[a, tr]]);
                        for t in geometry.dtrans.columns() {
                            let v = std::array::from_fn(|a| origin[a] + t[a]);
                            let r = norm3(v);
                            if r < EWD_TOL {
                                continue;
                            }
                            let rcut = model.charge.rcut;
                            let switch = [fsmooth(r, rcut), dsmooth(r, rcut), if hessian_requested { ddsmooth(r, rcut) } else { 0. }];
                            if i != j {
                                let radius = HyperDual {
                                    x: 1.0,
                                    y: 1.0,
                                    ..HyperDual::constant(r)
                                };
                                let erfc =
                                    HyperDual::constant(1.0) - (radius * geometry.alpha).erf();
                                let bare = (erfc - radius.compose(switch[0], switch[1], switch[2]))
                                    * radius.recip();
                                common.add_radial(v, r, weight, bare.x, bare.xy, 0.0, hessian_requested);
                            }
                            if r < rcut {
                                images.push(DirectImage {
                                    vector: v,
                                    distance: r,
                                    switch,
                                    weight,
                                });
                            }
                        }
                        if i != j {
                            let alpha2 = geometry.alpha * geometry.alpha;
                            for g in geometry.rtrans.columns() {
                                let g = [g[0], g[1], g[2]];
                                let g2 = dot3(g, g);
                                if g2 < EWD_TOL {
                                    continue;
                                }
                                let phase = dot3(origin, g);
                                let factor =
                                    weight * 4.0 * PI / volume * (-0.25 * g2 / alpha2).exp() / g2;
                                let (sin, cos) = phase.sin_cos();
                                for a in 0..3 {
                                    common.cartesian[a] -= factor * sin * g[a];
                                    if !hessian_requested { continue; }
                                    for b in 0..3 {
                                        common.cartesian_second[a][b] -= factor * cos * g[a] * g[b];
                                    }
                                }
                            }
                        }
                    }
                } else if i == j {
                    common.parameter = 1.0;
                } else {
                    images.push(DirectImage {
                        vector: delta,
                        distance: norm3(delta),
                        switch: [1.0, 0.0, 0.0],
                        weight: 1.0,
                    });
                }

                for local_i in 0..basis.nsh_at[i] {
                    let s = basis.ish_at[i] + local_i;
                    let end = if i == j { local_i + 1 } else { basis.nsh_at[j] };
                    for local_j in 0..end {
                        let t = basis.ish_at[j] + local_j;
                        let gamma = shell_pair_hubbard(
                            hubbard, atom_types, basis, structure, i, j, local_i, local_j,
                        );
                        let mut pair = common;
                        pair.value = self.amat[[t, s]];
                        for image in &images {
                            let r = image.distance;
                            let [f, df, ddf] = image.switch;
                            let w = image.weight;
                            let [a, ar, arr, ag, arg, agg] =
                                screened_partials(r, gamma, gexp, screening, hessian_requested);
                            pair.add_parameter(w * f * ag, w * f * agg);
                            if i != j {
                                pair.add_radial(
                                    image.vector,
                                    r,
                                    w,
                                    f * ar + df * a,
                                    f * arr + 2.0 * df * ar + ddf * a,
                                    f * arg + df * ag,
                                    hessian_requested,
                                );
                            }
                        }
                        out[s * (s + 1) / 2 + t] = pair;
                    }
                }
            }
        }
        Ok(out)
    }
}

fn ddsmooth(r: f64, cutoff: f64) -> f64 {
    if r < cutoff - 1.0 || r > cutoff {
        0.0
    } else {
        let x = r - (cutoff - 1.0);
        -60.0 * x * (x - 1.0) * (2.0 * x - 1.0)
    }
}

// A = v^(-1/g), v = r^g + gamma^(-g) exp(-g k r). Differentiate v first.
fn screened_partials(r: f64, gamma: f64, g: f64, k: f64, hessian_requested: bool) -> [f64; 6] {
    let t = gamma.powf(-g) * (-g * k * r).exp();
    let rg = r.powf(g);
    let v = rg + t;
    let p = -1.0 / g;
    let a = v.powf(p);
    let first = p * a / v;
    let second = (p - 1.0) * first / v;
    let vr = g * (rg / r - k * t);
    let vg = -g * t / gamma;
    if !hessian_requested { return [a, first * vr, 0., first * vg, 0., 0.]; }
    [
        a,
        first * vr,
        second * vr * vr + first * g * ((g - 1.0) * rg / (r * r) + g * k * k * t),
        first * vg,
        second * vr * vg - first * g * k * vg,
        second * vg * vg - first * (g + 1.0) * vg / gamma,
    ]
}
