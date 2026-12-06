//! Shared primitive recurrence families for exact local RI derivative batches.
use super::*;

fn selected_batch(
    shells: [&Shell; 4],
    positions: &[usize],
    owners: &[usize],
    requests: &[Vec<(usize, usize)>],
    kernel: EriKernel,
) -> Result<Vec<Vec<f64>>, IntegralError> {
    if requests.is_empty() {
        return Ok(Vec::new());
    }
    if requests.iter().any(|coordinates| {
        !(1..=3).contains(&coordinates.len()) || coordinates.iter().any(|&(_, axis)| axis >= 3)
    }) {
        return Err(invalid(
            "RI nuclear jets require one to three Cartesian coordinates",
        ));
    }
    if requests.iter().any(|r| r.len() == 3) {
        validate(kernel, &[], 0)?;
        let lower: Vec<_> = requests.iter().filter(|r| r.len() < 3).cloned().collect();
        let mut lower = selected_batch(shells, positions, owners, &lower, kernel)?.into_iter();
        let third: Vec<_> = requests
            .iter()
            .filter_map(|r| r.as_slice().try_into().ok())
            .collect();
        let mut third =
            super::super::cubic::ri_cubic(shells, positions, owners, &third, kernel)?.into_iter();
        return Ok(requests
            .iter()
            .map(|r| {
                if r.len() == 3 {
                    third.next()
                } else {
                    lower.next()
                }
                .unwrap()
            })
            .collect());
    }
    let second = requests.iter().any(|coordinates| coordinates.len() == 2);
    let order = if second { 2 } else { 1 };
    let nind = positions.len() - 1;
    let cross_metric = second && positions.len() == 2 && shells[positions[0]].l() + 2 > MAX_L;
    let exceeds = if cross_metric {
        positions
            .iter()
            .any(|&position| shells[position].l() + 1 > MAX_L)
    } else {
        positions[..nind]
            .iter()
            .any(|&position| shells[position].l() + order > MAX_L)
    };
    if shells.iter().any(|shell| shell.l() > MAX_L) || exceeds {
        return Err(invalid(
            "RI nuclear jets require angular recurrences above MAX_L",
        ));
    }
    validate(kernel, &[], 0)?;
    let components = std::array::from_fn(|center| cart_components_ref(shells[center].l()));
    let dims: [usize; 4] = components.map(<[_]>::len);
    let weights: Vec<Vec<Vec<f64>>> = requests
        .iter()
        .map(|coordinates| {
            coordinates
                .iter()
                .map(|&(atom, _)| {
                    (0..nind)
                        .map(|i| f64::from(owners[i] == atom) - f64::from(owners[nind] == atom))
                        .collect()
                })
                .collect()
        })
        .collect();
    let mut cart = vec![vec![0.0; dims.iter().product()]; requests.len()];
    // Each independent center's three axes share one first-derivative kernel.
    for center in 0..nind {
        if !requests
            .iter()
            .zip(&weights)
            .any(|(request, weight)| request.len() == 1 && weight[0][center] != 0.0)
        {
            continue;
        }
        let blocks = ri_kernel_axes(shells, positions[center], kernel);
        for ((request, weight), out) in requests.iter().zip(&weights).zip(&mut cart) {
            if request.len() != 1 || weight[0][center] == 0.0 {
                continue;
            }
            for (target, value) in out.iter_mut().zip(&blocks[request[0].1]) {
                *target += weight[0][center] * value;
            }
        }
    }
    if second {
        if let EriKernel::Erfc { omega } = kernel {
            let cross_only = cross_metric.then_some((positions[0], positions[1]));
            let families =
                ContractedErfcHessFamilies::evaluate(shells, &positions[..nind], cross_only, omega);
            let unit_exps = [0.5; 4];
            for ia in 0..dims[0] {
                for ib in 0..dims[1] {
                    for ic in 0..dims[2] {
                        for id in 0..dims[3] {
                            let index = ((ia * dims[1] + ib) * dims[2] + ic) * dims[3] + id;
                            let powers = [
                                components[0][ia],
                                components[1][ib],
                                components[2][ic],
                                components[3][id],
                            ];
                            for ((request, weight), out) in
                                requests.iter().zip(&weights).zip(&mut cart)
                            {
                                if request.len() != 2 {
                                    continue;
                                }
                                let mut value = 0.0;
                                for a in 0..nind {
                                    for b in 0..nind {
                                        let coefficient = weight[0][a] * weight[1][b];
                                        if coefficient == 0.0 {
                                            continue;
                                        }
                                        let left_pos = positions[a];
                                        let right_pos = if cross_metric {
                                            positions[1]
                                        } else {
                                            positions[b]
                                        };
                                        let sign = if cross_metric { -1.0 } else { 1.0 };
                                        let (terms, len) = second_derivative_terms(
                                            powers,
                                            left_pos,
                                            request[0].1,
                                            right_pos,
                                            request[1].1,
                                            unit_exps,
                                        );
                                        value += sign
                                            * coefficient
                                            * terms[..len]
                                                .iter()
                                                .map(|&term| {
                                                    families.term_value(left_pos, right_pos, term)
                                                })
                                                .sum::<f64>();
                                    }
                                }
                                out[index] += value;
                            }
                        }
                    }
                }
            }
            return Ok(cart
                .into_iter()
                .map(|values| to_func_eri(values, shells[0], shells[1], shells[2], shells[3]))
                .collect());
        }

        let mut families = if cross_metric {
            HessFamilies::new_cross(shells.map(Shell::l), positions[0], positions[1])
        } else {
            HessFamilies::new(shells.map(Shell::l), &positions[..nind])
        };
        for pa in 0..shells[0].n_prim() {
            for pb in 0..shells[1].n_prim() {
                for pc in 0..shells[2].n_prim() {
                    for pd in 0..shells[3].n_prim() {
                        let primitive = [pa, pb, pc, pd];
                        let exponents =
                            std::array::from_fn(|s| shells[s].exponents()[primitive[s]]);
                        let scale = (0..4)
                            .map(|s| shells[s].primitive_coeff(primitive[s]))
                            .product::<f64>();
                        families.fill_kernel(shells, exponents, scale, kernel);
                        for ia in 0..dims[0] {
                            for ib in 0..dims[1] {
                                for ic in 0..dims[2] {
                                    for id in 0..dims[3] {
                                        let index =
                                            ((ia * dims[1] + ib) * dims[2] + ic) * dims[3] + id;
                                        let powers = [
                                            components[0][ia],
                                            components[1][ib],
                                            components[2][ic],
                                            components[3][id],
                                        ];
                                        for ((request, weight), out) in
                                            requests.iter().zip(&weights).zip(&mut cart)
                                        {
                                            if request.len() != 2 {
                                                continue;
                                            }
                                            let mut value = 0.0;
                                            for a in 0..nind {
                                                for b in 0..nind {
                                                    let coefficient = weight[0][a] * weight[1][b];
                                                    if coefficient == 0.0 {
                                                        continue;
                                                    }
                                                    let right = if cross_metric {
                                                        positions[1]
                                                    } else {
                                                        positions[b]
                                                    };
                                                    let sign =
                                                        if cross_metric { -1.0 } else { 1.0 };
                                                    let (terms, len) = second_derivative_terms(
                                                        powers,
                                                        positions[a],
                                                        request[0].1,
                                                        right,
                                                        request[1].1,
                                                        exponents,
                                                    );
                                                    value += sign
                                                        * coefficient
                                                        * terms[..len]
                                                            .iter()
                                                            .map(|&term| families.term_value(term))
                                                            .sum::<f64>();
                                                }
                                            }
                                            out[index] += value;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(cart
        .into_iter()
        .map(|values| to_func_eri(values, shells[0], shells[1], shells[2], shells[3]))
        .collect())
}

impl Basis {
    /// Exact local three-center derivatives sharing primitive recurrence families.
    /// Request order and physical ownership follow `ri_3c_shell_nuclear`.
    pub fn ri_3c_shell_jets(
        &self,
        auxiliary: &Basis,
        indices: [usize; 3],
        owners: [usize; 3],
        requests: &[Vec<(usize, usize)>],
        kernel: EriKernel,
    ) -> Result<Vec<Vec<f64>>, IntegralError> {
        let a = self
            .shells()
            .get(indices[0])
            .ok_or_else(|| invalid("RI jet bra shell index"))?;
        let b = self
            .shells()
            .get(indices[1])
            .ok_or_else(|| invalid("RI jet ket shell index"))?;
        let p = auxiliary
            .shells()
            .get(indices[2])
            .ok_or_else(|| invalid("RI jet auxiliary shell index"))?;
        let dummy = unit_s(p.center());
        selected_batch([a, b, p, &dummy], &[0, 1, 2], &owners, requests, kernel)
    }

    /// Exact local metric derivatives sharing primitive recurrence families.
    /// The existing high-angular-momentum cross-center metric convention remains.
    pub fn ri_2c_shell_jets(
        &self,
        other: &Basis,
        indices: [usize; 2],
        owners: [usize; 2],
        requests: &[Vec<(usize, usize)>],
        kernel: EriKernel,
    ) -> Result<Vec<Vec<f64>>, IntegralError> {
        let a = self
            .shells()
            .get(indices[0])
            .ok_or_else(|| invalid("RI jet metric bra shell index"))?;
        let b = other
            .shells()
            .get(indices[1])
            .ok_or_else(|| invalid("RI jet metric ket shell index"))?;
        let da = unit_s(a.center());
        let db = unit_s(b.center());
        selected_batch([a, &da, b, &db], &[0, 2], &owners, requests, kernel)
    }
}
