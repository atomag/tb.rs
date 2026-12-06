use mctc::hyperdual::HyperDual;

pub(crate) const CARTESIAN_PAIRS: [(usize, usize); 6] =
    [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)];

#[derive(Clone, Copy, Default)]
pub(crate) struct MultipoleKernelDerivative {
    pub sd: [HyperDual; 3],
    pub dd: [[HyperDual; 3]; 3],
    pub sq: [HyperDual; 6],
}

const QUADRUPOLE_AXES: [(usize, usize); 6] = [(0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2)];

/// Differentiate the variational Ewald partition of the lowest three ranks.
/// Each block uses R_j - R_i as its local coordinate and unscaled dipoles.
pub(crate) fn for_each_periodic_multipole_curvature(
    structure: &Structure,
    references: &Array2<f64>,
    [c3, c5]: [f64; 2],
    hessian_requested: bool,
    mut damping: impl FnMut(f64, f64) -> [[f64; 3]; 2],
    mut emit: impl FnMut(usize, usize, &[MultipoleKernelDerivative; 6]) -> Result<()>,
) -> Result<()> {
    let geometry = Multipole::build_gxtb_periodic_geometry(
        structure,
        GxtbPeriodicMultipoleDerivativeConvention::Variational,
    )?
    .ok_or_else(|| Error::InvalidInput("missing AES curvature lattice".into()))?;
    let volume = structure
        .lattice
        .as_ref()
        .ok_or_else(|| Error::InvalidInput("missing AES curvature lattice".into()))?
        .vectors
        .determinant()
        .abs();
    let fac = 4.0 * PI / volume;
    let alpha = geometry.alpha;
    let reciprocal = geometry
        .rtrans
        .columns()
        .into_iter()
        .filter_map(|g| {
            let v = [g[0], g[1], g[2]];
            let g2 = dot3(v, v);
            (g2 >= EPS).then(|| (v, fac * (-0.25 * g2 / (alpha * alpha)).exp() / g2))
        })
        .collect::<Vec<_>>();
    let n = structure.natoms;
    for i in 0..n {
        for j in 0..=i {
            let mut values = [MultipoleKernelDerivative::default(); 6];
            let count = geometry.wsc.nimg[[i, j]];
            let weight = (count as f64).recip();
            let extent = if i == j { 1 } else { values.len() };
            let active = f64::from(i != j);
            let delta = structure.positions[j] - structure.positions[i];
            for img in 0..count {
                let tr = geometry.wsc.tridx[[img, i, j]];
                let origin = std::array::from_fn(|a| delta[a] + geometry.wsc.trans[[a, tr]]);
                for trans in geometry.dtrans.columns() {
                    let v = std::array::from_fn(|a| origin[a] + trans[a]);
                    let r = norm3(v);
                    if r < EPS {
                        continue;
                    }
                    let [d3, d5] = damping(r, references[[i, j]]);
                    let radius = HyperDual {
                        value: r,
                        x: 1.0,
                        y: f64::from(hessian_requested),
                        xy: 0.0,
                    };
                    let inverse = radius.recip();
                    let r3 = inverse * inverse * inverse;
                    let r5 = r3 * inverse * inverse;
                    let arg = radius * alpha;
                    let expt = (-(arg * arg)).exp() * SQRT_PI.recip();
                    let e1 = inverse * inverse * (-(arg.erf() * inverse) + expt * (2.0 * alpha));
                    let e2 = inverse * inverse * (e1 + expt * (4.0 * alpha.powi(3) / 3.0));
                    let f3 = radius.compose(d3[0], d3[1], d3[2]);
                    let f5 = radius.compose(d5[0], d5[1], d5[2]);
                    let sd = (f3 * r3 + e1 * c3) * weight;
                    let diag = (f5 * r3 + e1 * c5) * weight;
                    let rank = (f5 * r5 + e2 * c5) * weight;
                    let unit = v.map(|x| x / r);
                    for (&(a, b), output) in CARTESIAN_PAIRS.iter().zip(&mut values[..extent]) {
                        if !hessian_requested && a != b { continue; }
                        let vector: [HyperDual; 3] = std::array::from_fn(|c| HyperDual {
                            value: v[c],
                            x: active * f64::from(c == a),
                            y: active * f64::from(hessian_requested && c == b),
                            xy: 0.0,
                        });
                        let radial = |d: HyperDual| {
                            let ux = active * unit[a];
                            let uy = if hessian_requested { active * unit[b] } else { 0. };
                            HyperDual {
                                value: d.value,
                                x: d.x * ux,
                                y: d.x * uy,
                                xy: (d.xy - d.x / r) * ux * uy
                                    + active * f64::from(hessian_requested && a == b) * d.x / r,
                            }
                        };
                        add_direct_tensor(output, vector, radial(sd), radial(diag), radial(rank));
                    }
                }
                for &(g, coefficient) in &reciprocal {
                    let (sin, cos) = dot3(origin, g).sin_cos();
                    for (&(a, b), output) in CARTESIAN_PAIRS.iter().zip(&mut values[..extent]) {
                        if !hessian_requested && a != b { continue; }
                        let phase = HyperDual {
                            value: 0.0,
                            x: active * g[a],
                            y: if hessian_requested { active * g[b] } else { 0. },
                            xy: 0.0,
                        };
                        let sd = phase.compose(sin, cos, -sin) * (weight * coefficient * c3);
                        let higher = phase.compose(cos, -sin, -cos) * (weight * coefficient * c5);
                        add_reciprocal_tensor(output, g, sd, higher);
                    }
                }
            }
            for output in &mut values[..extent] {
                let reciprocal_weight = f64::from(count != 0);
                let self_weight = f64::from(i == j);
                // Reciprocal zero mode, vacuum dipole surface, and Ewald self term.
                let dd = fac * (reciprocal_weight / 6.0 + 1.0 / 3.0)
                    - self_weight * 4.0 * alpha.powi(3) / (3.0 * SQRT_PI);
                let sq = -fac * reciprocal_weight / 9.0
                    + self_weight * 4.0 * alpha.powi(3) / (9.0 * SQRT_PI);
                for k in 0..3 {
                    output.dd[k][k].value += c5 * dd;
                }
                for m in [0, 2, 5] {
                    output.sq[m].value += c5 * sq;
                }
            }
            emit(i, j, &values)?;
        }
    }
    Ok(())
}

fn add_direct_tensor(
    out: &mut MultipoleKernelDerivative,
    v: [HyperDual; 3],
    sd: HyperDual,
    diag: HyperDual,
    rank: HyperDual,
) {
    for k in 0..3 {
        out.sd[k] = out.sd[k] + sd * v[k];
        for l in 0..3 {
            out.dd[k][l] = out.dd[k][l] + diag * f64::from(k == l) - rank * v[k] * v[l] * 3.0;
        }
    }
    for (m, (k, l)) in QUADRUPOLE_AXES.into_iter().enumerate() {
        out.sq[m] =
            out.sq[m] + rank * v[k] * v[l] * MPSCALE_Q[m] - diag * (f64::from(k == l) / 3.0);
    }
}

fn add_reciprocal_tensor(
    out: &mut MultipoleKernelDerivative,
    g: [f64; 3],
    sd: HyperDual,
    higher: HyperDual,
) {
    for k in 0..3 {
        out.sd[k] = out.sd[k] + sd * g[k];
        for l in 0..3 {
            out.dd[k][l] = out.dd[k][l] + higher * (g[k] * g[l]);
        }
    }
    for (m, (k, l)) in QUADRUPOLE_AXES.into_iter().enumerate() {
        out.sq[m] = out.sq[m] - higher * (g[k] * g[l] * MPSCALE_Q[m] / 3.0);
    }
}
