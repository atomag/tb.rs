use super::*;

type Steps = [(usize, usize); 3];

/// Each derivative can act on its atom or on all complementary centers with opposite sign.
/// Select the smallest expansion within the angular limits of the primitive engine.
fn assignments(
    shells: [&Shell; 4],
    positions: &[usize],
    owners: &[usize],
    coords: Steps,
) -> Result<Vec<(Steps, f64)>, IntegralError> {
    // A common translation leaves the primitive invariant. Missing centers have zero response.
    if coords
        .iter()
        .any(|(a, _)| owners.iter().all(|b| b == a) || !owners.contains(a))
    {
        return Ok(Vec::new());
    }
    let mut best: Option<Vec<_>> = None;
    for mask in 0usize..8 {
        let mut terms = vec![([(0, 0); 3], 1.)];
        for (i, (atom, axis)) in coords.into_iter().enumerate() {
            let complement = mask & (1 << i) != 0;
            let mut next = Vec::new();
            for (steps, sign) in terms {
                for (&pos, &owner) in positions.iter().zip(owners) {
                    if (owner == atom) != complement {
                        let mut steps = steps;
                        steps[i] = (pos, axis);
                        next.push((steps, if complement { -sign } else { sign }));
                    }
                }
            }
            terms = next;
        }
        if terms.is_empty() {
            return Ok(terms);
        }
        if terms.iter().all(|(steps, _)| {
            positions
                .iter()
                .all(|&p| shells[p].l() + steps.iter().filter(|&&(s, _)| s == p).count() <= MAX_L)
        }) && best.as_ref().is_none_or(|old| old.len() > terms.len())
        {
            if terms.len() == 1 {
                return Ok(terms);
            }
            best = Some(terms);
        }
    }
    best.ok_or_else(|| invalid("third RI derivative exceeds the angular recurrence limit"))
}

pub(in crate::hess) fn ri_cubic(
    shells: [&Shell; 4],
    positions: &[usize],
    owners: &[usize],
    requests: &[Steps],
    kernel: EriKernel,
) -> Result<Vec<Vec<f64>>, IntegralError> {
    let dims = shells.map(Shell::n_cart);
    let components = shells.map(|s| cart_components_ref(s.l()));
    let angular = shells.map(Shell::l);
    let area = dims.iter().product();
    let mut out = vec![vec![0.; area]; requests.len()];
    // A raised family can serve several nuclear derivatives. Contract its primitives
    // before distributing Cartesian components to the requested nuclear coordinates.
    let mut families =
        BTreeMap::<[usize; 4], BTreeMap<[usize; 4], Vec<(usize, usize, f64)>>>::new();
    for (row, &request) in requests.iter().enumerate() {
        for (steps, sign) in assignments(shells, positions, owners, request)? {
            let [(a, x), (b, y), (c, z)] = steps;
            let counts: [usize; 4] =
                std::array::from_fn(|p| steps.iter().filter(|s| s.0 == p).count());
            for index in 0..area {
                let mut flat = index;
                let mut powers = [[0; 3]; 4];
                for p in (0..4).rev() {
                    powers[p] = components[p][flat % dims[p]];
                    flat /= dims[p];
                }
                let (terms, len) = second_derivative_terms(powers, a, x, b, y, [1.; 4]);
                for term in &terms[..len] {
                    let mut add = |powers: [[usize; 3]; 4], factor: f64| {
                        let order = powers.map(|v| v.iter().sum::<usize>());
                        let raised =
                            std::array::from_fn(|p| (counts[p] + order[p] - angular[p]) / 2);
                        let src =
                            (0..4).fold(0, |i, p| i * n_cart(order[p]) + cart_index(powers[p]));
                        families
                            .entry(order)
                            .or_default()
                            .entry(raised)
                            .or_default()
                            .push((row * area + index, src, sign * term.coefficient * factor));
                    };
                    let mut shifted = term.powers;
                    shifted[c][z] += 1;
                    add(shifted, 2.);
                    let power = term.powers[c][z];
                    if power > 0 {
                        shifted[c][z] -= 2;
                        add(shifted, -(power as f64));
                    }
                }
            }
        }
    }
    for (order, weights) in families {
        let size = order.map(n_cart).iter().product();
        let mut block = vec![0.; size];
        let mut sums: Vec<_> = weights
            .into_iter()
            .map(|(p, scatter)| (p, vec![0.; size], scatter))
            .collect();
        for pa in 0..shells[0].n_prim() {
            for pb in 0..shells[1].n_prim() {
                for pc in 0..shells[2].n_prim() {
                    for pd in 0..shells[3].n_prim() {
                        let indices = [pa, pb, pc, pd];
                        let exps: [f64; 4] =
                            std::array::from_fn(|i| shells[i].exponents()[indices[i]]);
                        let [a, b, c, d] = std::array::from_fn(|i| {
                            Prim::new(exps[i], shells[i].center(), order[i])
                        });
                        let coef = (0..4)
                            .map(|i| shells[i].primitive_coeff(indices[i]))
                            .product::<f64>();
                        block.fill(0.);
                        match kernel {
                            EriKernel::Coulomb => rys::coulomb_into(a, b, c, d, coef, &mut block),
                            EriKernel::Erf { omega } => {
                                rys::erf_coulomb_into(a, b, c, d, omega, coef, &mut block)
                            }
                            EriKernel::Erfc { omega } => crate::engine::os_eri::erfc_prim_into(
                                a, b, c, d, omega, coef, &mut block,
                            ),
                        }
                        for (raised, sum, _) in &mut sums {
                            let scale = (0..4)
                                .map(|p| exps[p].powi(raised[p] as i32))
                                .product::<f64>();
                            for (dst, v) in sum.iter_mut().zip(&block) {
                                *dst += scale * v;
                            }
                        }
                    }
                }
            }
        }
        for (_, sum, scatter) in sums {
            for (dest, src, factor) in scatter {
                out[dest / area][dest % area] += factor * sum[src];
            }
        }
    }
    Ok(out
        .into_iter()
        .map(|v| to_func_eri(v, shells[0], shells[1], shells[2], shells[3]))
        .collect())
}
