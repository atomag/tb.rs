//! Independent per-cell scalar image sums; gradient/strain checks use finite differences.
use super::*;
use nalgebra::Vector3;
pub fn scalar_periodic(s: &Structure, m: &Model, q: &[f64], o: Options) -> [f64; 2] {
    let s = s.central_cell_canonicalized().unwrap();
    let c = cn(&s, m, o.cutoff.cn);
    let live = c6(&s, m, &c, q);
    let zero = if o.atm_charges == AtmCharges::Neutral {
        c6(&s, m, &c, &vec![0.0; s.natoms])
    } else {
        live.clone()
    };
    let ids = m.element_indices(&s);
    let rd = |i: usize, j: usize| (3.0 * m.r4r2()[ids[i]] * m.r4r2()[ids[j]]).sqrt();
    let t = mctc::lattice::lattice_translations_for_cutoff(&s, o.cutoff.disp2.max(o.cutoff.disp3))
        .unwrap();
    let mut energy = [0.0; 2];
    for i in 0..s.natoms {
        let mut neighbors = Vec::new();
        for shift in &t {
            for j in 0..s.natoms {
                let v = s.positions[i] - s.positions[j] - Vector3::from(*shift);
                let r = v.norm();
                if r < 1e-8 {
                    continue;
                }
                if r <= o.cutoff.disp3 {
                    neighbors.push((j, v));
                }
                if r > o.cutoff.disp2 {
                    continue;
                }
                let r0 = rd(i, j);
                let k = match o.damping {
                    Damping::Rational(p) => {
                        p.s6 / (r.powi(6) + (p.a1 * r0 + p.a2).powi(6))
                            + p.s8 * r0 * r0 / (r.powi(8) + (p.a1 * r0 + p.a2).powi(8))
                    }
                    Damping::Screened(p) => {
                        let d = r
                            + (p.a1 * r0 + p.a2)
                                * 0.5
                                * (1.0 + libm::erf(-p.beta * (r - p.rs * r0)));
                        p.s6 / d.powi(6) + p.s8 * r0 * r0 / d.powi(8)
                    }
                };
                energy[0] -= 0.5 * live[[i, j]] * k * switch(r, o.cutoff.disp2, o.widths[0]);
            }
        }
        for a in 0..neighbors.len() {
            for b in 0..a {
                let (j, v) = neighbors[a];
                let (k, w) = neighbors[b];
                let u = w - v;
                let d = [v.norm(), w.norm(), u.norm()];
                if d[2] < 1e-8 || d[2] > o.cutoff.disp3 {
                    continue;
                }
                let radial = [rd(i, j), rd(i, k), rd(j, k)];
                let prod = d.iter().product::<f64>();
                let angle = 1.0
                    + 3.0
                        * (v.dot(&w) / (d[0] * d[1]))
                        * (-v.dot(&u) / (d[0] * d[2]))
                        * (w.dot(&u) / (d[1] * d[2]));
                let damping = match o.damping {
                    Damping::Rational(p) => {
                        let r0 = radial.map(|r| p.a1 * r + p.a2);
                        p.s9 / (1.0 + 6.0 * (r0.iter().product::<f64>() / prod).powf(p.alp / 3.0))
                    }
                    Damping::Screened(p) => {
                        p.s9 * (0..3)
                            .map(|e| {
                                let r = d[e]
                                    + (p.a1 * radial[e] + p.a2)
                                        * 0.5
                                        * (1.0 + libm::erf(-p.beta * (d[e] - p.rs * radial[e])));
                                (d[e] / r).powi(3)
                            })
                            .product::<f64>()
                    }
                };
                energy[1] += (zero[[i, j]] * zero[[i, k]] * zero[[j, k]]).sqrt() * angle * damping
                    / (3.0 * prod.powi(3))
                    * d.iter()
                        .map(|&r| switch(r, o.cutoff.disp3, o.widths[1]))
                        .product::<f64>();
            }
        }
    }
    energy
}
