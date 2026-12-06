use super::{axis, check_degree, cross, eri::raised};
use crate::math::am::{cart_components_ref, cart_index};
use crate::{shell_transform_ref, Basis, IntegralError, Shell};

/// Sparse maps from physical AOs to the coefficients of q_k phi and q_k q_l phi.
/// q_k(r) = -(e_k x R) . (r - R)/2. The common gauge phase cancels in exchange.
pub struct LondonLift {
    pub basis: Basis,
    pub first: [Vec<Vec<(usize, f64)>>; 3],
    pub second: [Vec<Vec<(usize, f64)>>; 6],
}

impl LondonLift {
    pub fn new(original: &Basis) -> Result<Self, IntegralError> {
        check_degree(original, 2)?;
        let mut shells = original.shells().to_vec();
        let mut offset = original.nao();
        let mut first = std::array::from_fn(|_| Vec::new());
        let mut second = std::array::from_fn(|_| Vec::new());
        for shell in original.shells() {
            let slope = std::array::from_fn::<_, 3, _>(|k| {
                cross(axis(k), shell.center()).map(|v| -0.5 * v)
            });
            let mut offsets = [0; 2];
            for (i, start) in offsets.iter_mut().enumerate() {
                *start = offset;
                let next = raised(shell, i + 1);
                offset += next.n_func();
                shells.push(next);
            }
            for ao in 0..shell.n_func() {
                for k in 0..3 {
                    first[k].push(expansion(shell, ao, offsets[0], &[slope[k]]));
                }
                for (i, (k, l)) in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
                    .into_iter()
                    .enumerate()
                {
                    second[i].push(expansion(shell, ao, offsets[1], &[slope[k], slope[l]]));
                }
            }
        }
        Ok(Self {
            basis: Basis::new(shells),
            first,
            second,
        })
    }
}

fn expansion(shell: &Shell, ao: usize, offset: usize, factors: &[[f64; 3]]) -> Vec<(usize, f64)> {
    let mut terms = Vec::<(usize, f64)>::new();
    for (j, &power) in cart_components_ref(shell.l()).iter().enumerate() {
        let c =
            shell_transform_ref(shell).map_or(f64::from(ao == j), |t| t[ao * shell.n_cart() + j]);
        if c == 0. {
            continue;
        }
        let mut polys = vec![(power, c)];
        for slope in factors {
            polys = polys
                .into_iter()
                .flat_map(|(p, v)| {
                    slope
                        .iter()
                        .enumerate()
                        .filter(|(_, s)| **s != 0.)
                        .map(move |(k, &s)| {
                            let mut q = p;
                            q[k] += 1;
                            (q, v * s)
                        })
                })
                .collect();
        }
        for (p, v) in polys {
            let col = offset + cart_index(p);
            if let Some((_, x)) = terms.iter_mut().find(|(i, _)| *i == col) {
                *x += v;
            } else {
                terms.push((col, v));
            }
        }
    }
    terms.retain(|(_, v)| *v != 0.);
    terms
}
