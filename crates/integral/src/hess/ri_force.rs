//! First tensor derivatives and contracted second nuclear derivatives for
//! kernel-specific RI-K: T_{mu nu,P}=(mu nu|P), M_{PQ}=(P|Q).
//! Unit-s dummy functions represent a true constant, not an atom. No displaced
//! geometry, projected exact-K substitution, or finite-difference stencil occurs.
use super::*;
use crate::grad::ri_kernel_axes;

mod jets;

/// Evaluate selected physical nuclear coordinates before contracting AO indices.
/// The last real center is eliminated by translation invariance.
fn selected_nuclear(
    shells: [&Shell; 4],
    real_positions: &[usize],
    owners: &[usize],
    coordinates: &[(usize, usize)],
    kernel: EriKernel,
) -> Result<Vec<f64>, IntegralError> {
    if !(1..=2).contains(&coordinates.len()) || coordinates.iter().any(|&(_, axis)| axis >= 3) {
        return Err(invalid(
            "RI nuclear tensor requires one or two Cartesian coordinates",
        ));
    }
    let nind = real_positions.len() - 1;
    // The last center is eliminated before angular raising. Three-center i
    // auxiliaries therefore remain unraised. A two-center i-shell metric uses
    // d_A d_A = -d_A d_B, so each center rises only once (l=6 -> l=7).
    let cross_metric = coordinates.len() == 2
        && real_positions.len() == 2
        && shells[real_positions[0]].l() + 2 > MAX_L;
    let exceeds = if cross_metric {
        real_positions
            .iter()
            .any(|&position| shells[position].l() + 1 > MAX_L)
    } else {
        real_positions[..nind]
            .iter()
            .any(|&position| shells[position].l() + coordinates.len() > MAX_L)
    };
    if shells.iter().any(|s| s.l() > MAX_L) || exceeds {
        return Err(invalid(
            "RI nuclear tensor requires angular recurrences above MAX_L",
        ));
    }
    validate(kernel, &[], 0)?;
    let components = std::array::from_fn(|center| cart_components_ref(shells[center].l()));
    let dims: [usize; 4] = components.map(<[_]>::len);
    let weights: Vec<Vec<f64>> = coordinates
        .iter()
        .map(|&(atom, _)| {
            (0..nind)
                .map(|i| f64::from(owners[i] == atom) - f64::from(owners[nind] == atom))
                .collect()
        })
        .collect();
    let mut cart = vec![0.0; dims.iter().product()];
    if weights.iter().any(|w| w.iter().all(|&x| x == 0.0)) {
        return Ok(to_func_eri(
            cart, shells[0], shells[1], shells[2], shells[3],
        ));
    }
    if coordinates.len() == 1 {
        for i in 0..nind {
            if weights[0][i] == 0.0 {
                continue;
            }
            let blocks = ri_kernel_axes(shells, real_positions[i], kernel);
            for (out, value) in cart.iter_mut().zip(&blocks[coordinates[0].1]) {
                *out += weights[0][i] * value;
            }
        }
        return Ok(to_func_eri(
            cart, shells[0], shells[1], shells[2], shells[3],
        ));
    }
    if let EriKernel::Erfc { omega } = kernel {
        let cross_only = cross_metric.then_some((real_positions[0], real_positions[1]));
        let families = ContractedErfcHessFamilies::evaluate(
            shells,
            &real_positions[..nind],
            cross_only,
            omega,
        );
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
                        let mut value = 0.0;
                        for a in 0..nind {
                            for b in 0..nind {
                                let weight = weights[0][a] * weights[1][b];
                                if weight == 0.0 {
                                    continue;
                                }
                                let left_pos = real_positions[a];
                                let right_pos = if cross_metric {
                                    real_positions[1]
                                } else {
                                    real_positions[b]
                                };
                                let sign = if cross_metric { -1.0 } else { 1.0 };
                                let (terms, len) = second_derivative_terms(
                                    powers,
                                    left_pos,
                                    coordinates[0].1,
                                    right_pos,
                                    coordinates[1].1,
                                    unit_exps,
                                );
                                value += sign
                                    * weight
                                    * terms[..len]
                                        .iter()
                                        .map(|&term| {
                                            families.term_value(left_pos, right_pos, term)
                                        })
                                        .sum::<f64>();
                            }
                        }
                        cart[index] += value;
                    }
                }
            }
        }
        return Ok(to_func_eri(
            cart, shells[0], shells[1], shells[2], shells[3],
        ));
    }

    let mut families = if cross_metric {
        HessFamilies::new_cross(shells.map(Shell::l), real_positions[0], real_positions[1])
    } else {
        HessFamilies::new(shells.map(Shell::l), &real_positions[..nind])
    };
    for pa in 0..shells[0].n_prim() {
        for pb in 0..shells[1].n_prim() {
            for pc in 0..shells[2].n_prim() {
                for pd in 0..shells[3].n_prim() {
                    let primitive = [pa, pb, pc, pd];
                    let exponents = std::array::from_fn(|s| shells[s].exponents()[primitive[s]]);
                    let scale = (0..4)
                        .map(|s| shells[s].primitive_coeff(primitive[s]))
                        .product::<f64>();
                    families.fill_kernel(shells, exponents, scale, kernel);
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
                                    let mut value = 0.0;
                                    for a in 0..nind {
                                        for b in 0..nind {
                                            let weight = weights[0][a] * weights[1][b];
                                            if weight == 0.0 {
                                                continue;
                                            }
                                            let right = if cross_metric {
                                                real_positions[1]
                                            } else {
                                                real_positions[b]
                                            };
                                            let sign = if cross_metric { -1.0 } else { 1.0 };
                                            let (terms, len) = second_derivative_terms(
                                                powers,
                                                real_positions[a],
                                                coordinates[0].1,
                                                right,
                                                coordinates[1].1,
                                                exponents,
                                            );
                                            value += sign
                                                * weight
                                                * terms[..len]
                                                    .iter()
                                                    .map(|&term| families.term_value(term))
                                                    .sum::<f64>();
                                        }
                                    }
                                    cart[index] += value;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(to_func_eri(
        cart, shells[0], shells[1], shells[2], shells[3],
    ))
}

impl Basis {
    /// One exact nuclear derivative of an ordered three-center shell tensor.
    /// A one- or two-coordinate request selects the derivative order. Explicit
    /// physical owners map periodic shell images back to their home atoms.
    pub fn ri_3c_shell_nuclear(
        &self,
        aux: &Basis,
        indices: [usize; 3],
        owners: [usize; 3],
        coordinates: &[(usize, usize)],
        kernel: EriKernel,
    ) -> Result<Vec<f64>, IntegralError> {
        let a = self
            .shells()
            .get(indices[0])
            .ok_or_else(|| invalid("RI bra shell index"))?;
        let b = self
            .shells()
            .get(indices[1])
            .ok_or_else(|| invalid("RI ket shell index"))?;
        let p = aux
            .shells()
            .get(indices[2])
            .ok_or_else(|| invalid("RI auxiliary shell index"))?;
        let dummy = unit_s(p.center());
        selected_nuclear([a, b, p, &dummy], &[0, 1, 2], &owners, coordinates, kernel)
    }

    /// One exact nuclear derivative of an ordered two-center metric tensor.
    pub fn ri_2c_shell_nuclear(
        &self,
        other: &Basis,
        indices: [usize; 2],
        owners: [usize; 2],
        coordinates: &[(usize, usize)],
        kernel: EriKernel,
    ) -> Result<Vec<f64>, IntegralError> {
        let a = self
            .shells()
            .get(indices[0])
            .ok_or_else(|| invalid("RI metric bra shell index"))?;
        let b = other
            .shells()
            .get(indices[1])
            .ok_or_else(|| invalid("RI metric ket shell index"))?;
        let da = unit_s(a.center());
        let db = unit_s(b.center());
        selected_nuclear([a, &da, b, &db], &[0, 2], &owners, coordinates, kernel)
    }
}

impl Basis {
    /// First derivatives of one ordered (bra, ket, auxiliary) shell tensor.
    /// Layout is [center][axis][bra,ket,auxiliary], with row-major functions.
    pub fn ri_3c_shell_first(
        &self,
        aux: &Basis,
        indices: [usize; 3],
        kernel: EriKernel,
    ) -> Result<[[Vec<f64>; 3]; 3], IntegralError> {
        let a = self
            .shells()
            .get(indices[0])
            .ok_or_else(|| invalid("RI bra shell index"))?;
        let b = self
            .shells()
            .get(indices[1])
            .ok_or_else(|| invalid("RI ket shell index"))?;
        let p = aux
            .shells()
            .get(indices[2])
            .ok_or_else(|| invalid("RI auxiliary shell index"))?;
        if [a, b, p].iter().any(|s| s.l() > MAX_HESS_L) {
            return Err(invalid(
                "RI derivative shell angular momentum exceeds MAX_HESS_L",
            ));
        }
        validate(kernel, &[], 0)?;
        let dummy = unit_s(p.center());
        let mut result = std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
        for center in 0..2 {
            for (axis, block) in ri_kernel_axes([a, b, p, &dummy], center, kernel)
                .into_iter()
                .enumerate()
            {
                result[center][axis] = to_func_eri(block, a, b, p, &dummy);
            }
        }
        for axis in 0..3 {
            result[2][axis] = result[0][axis]
                .iter()
                .zip(&result[1][axis])
                .map(|(a, b)| -a - b)
                .collect();
        }
        Ok(result)
    }

    /// Exact shell Hessian contracted with row-major (bra,ket,auxiliary) weights.
    /// Layout is [center_a,center_b,axis_a,axis_b], for the three real centers.
    pub fn ri_3c_shell_second(
        &self,
        aux: &Basis,
        indices: [usize; 3],
        weights: &[f64],
        kernel: EriKernel,
    ) -> Result<Vec<f64>, IntegralError> {
        let a = self
            .shells()
            .get(indices[0])
            .ok_or_else(|| invalid("RI bra shell index"))?;
        let b = self
            .shells()
            .get(indices[1])
            .ok_or_else(|| invalid("RI ket shell index"))?;
        let p = aux
            .shells()
            .get(indices[2])
            .ok_or_else(|| invalid("RI auxiliary shell index"))?;
        if [a, b, p].iter().any(|s| s.l() > MAX_HESS_L) {
            return Err(invalid(
                "RI derivative shell angular momentum exceeds MAX_HESS_L",
            ));
        }
        validate(kernel, weights, a.n_func() * b.n_func() * p.n_func())?;
        let shells = [a, b, p];
        let dims = shells.map(Shell::n_cart);
        let transforms = shells.map(shell_transform_ref);
        let mut cart = vec![0.0; dims.iter().product()];
        for i in 0..a.n_func() {
            for j in 0..b.n_func() {
                for k in 0..p.n_func() {
                    let weight = weights[(i * b.n_func() + j) * p.n_func() + k];
                    if weight == 0.0 {
                        continue;
                    }
                    for ic in 0..dims[0] {
                        let ci = transforms[0].map_or(f64::from(i == ic), |t| t[i * dims[0] + ic]);
                        for jc in 0..dims[1] {
                            let cj =
                                transforms[1].map_or(f64::from(j == jc), |t| t[j * dims[1] + jc]);
                            for kc in 0..dims[2] {
                                let ck = transforms[2]
                                    .map_or(f64::from(k == kc), |t| t[k * dims[2] + kc]);
                                cart[(ic * dims[1] + jc) * dims[2] + kc] += weight * ci * cj * ck;
                            }
                        }
                    }
                }
            }
        }
        let dummy = unit_s(p.center());
        Ok(quartet_hess_contract_kernel(
            [a, b, p, &dummy],
            &[0, 1, 2],
            &cart,
            kernel,
        ))
    }

    /// First derivatives of one ordered two-center metric shell tensor.
    pub fn ri_2c_shell_first(
        &self,
        other: &Basis,
        indices: [usize; 2],
        kernel: EriKernel,
    ) -> Result<[[Vec<f64>; 3]; 2], IntegralError> {
        let a = self
            .shells()
            .get(indices[0])
            .ok_or_else(|| invalid("RI metric bra shell index"))?;
        let b = other
            .shells()
            .get(indices[1])
            .ok_or_else(|| invalid("RI metric ket shell index"))?;
        if a.l() > MAX_HESS_L || b.l() > MAX_HESS_L {
            return Err(invalid(
                "RI derivative shell angular momentum exceeds MAX_HESS_L",
            ));
        }
        validate(kernel, &[], 0)?;
        let da = unit_s(a.center());
        let db = unit_s(b.center());
        let mut result = std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
        for (axis, block) in ri_kernel_axes([a, &da, b, &db], 0, kernel)
            .into_iter()
            .enumerate()
        {
            result[0][axis] = to_func_eri(block, a, &da, b, &db);
            result[1][axis] = result[0][axis].iter().map(|x| -x).collect();
        }
        Ok(result)
    }

    /// Exact contracted two-center shell Hessian, in [center,center,axis,axis] order.
    pub fn ri_2c_shell_second(
        &self,
        other: &Basis,
        indices: [usize; 2],
        weights: &[f64],
        kernel: EriKernel,
    ) -> Result<Vec<f64>, IntegralError> {
        let a = self
            .shells()
            .get(indices[0])
            .ok_or_else(|| invalid("RI metric bra shell index"))?;
        let b = other
            .shells()
            .get(indices[1])
            .ok_or_else(|| invalid("RI metric ket shell index"))?;
        if a.l() > MAX_HESS_L || b.l() > MAX_HESS_L {
            return Err(invalid(
                "RI derivative shell angular momentum exceeds MAX_HESS_L",
            ));
        }
        validate(kernel, weights, a.n_func() * b.n_func())?;
        let cart = cart_rectangular(weights, b.n_func(), [0, 0], a, b);
        let da = unit_s(a.center());
        let db = unit_s(b.center());
        Ok(quartet_hess_contract_kernel(
            [a, &da, b, &db],
            &[0, 2],
            &cart,
            kernel,
        ))
    }
}

fn invalid(what: &'static str) -> IntegralError {
    IntegralError::CoulombS8IdentityMismatch { what }
}
fn validate(kernel: EriKernel, values: &[f64], expected: usize) -> Result<(), IntegralError> {
    if let EriKernel::Erf { omega } | EriKernel::Erfc { omega } = kernel {
        if !omega.is_finite() || omega <= 0.0 {
            return Err(invalid(
                "RI Hessian requires positive finite range parameter",
            ));
        }
    }
    if values.len() != expected {
        return Err(IntegralError::GammaLengthMismatch {
            expected,
            got: values.len(),
        });
    }
    if values.iter().any(|x| !x.is_finite()) {
        return Err(invalid("nonfinite RI Hessian tensor contraction"));
    }
    Ok(())
}
fn shared_atoms(primary: &Basis, auxiliary: &Basis) -> Result<(), IntegralError> {
    if primary.atoms() != auxiliary.atoms() {
        return Err(invalid(
            "RI Hessian auxiliary atoms must equal primary atoms in order",
        ));
    }
    Ok(())
}
#[inline]
fn pair(i: usize, j: usize) -> usize {
    let (a, b) = if i >= j { (i, j) } else { (j, i) };
    a * (a + 1) / 2 + b
}

/// Transform independent symmetric AO-pair coefficients from function space
/// to Cartesian shell triple indices. Off-diagonal multiplicity is *already*
/// present in the supplied packed adjoint.
fn cart_three_center(
    gamma: &[f64],
    naux: usize,
    offsets: [usize; 3],
    shells: [&Shell; 3],
) -> Vec<f64> {
    let dims = shells.map(Shell::n_cart);
    let transforms = shells.map(shell_transform_ref);
    let mut out = vec![0.0; dims.iter().product()];
    for a in 0..shells[0].n_func() {
        for b in 0..shells[1].n_func() {
            let (mu, nu) = (offsets[0] + a, offsets[1] + b);
            if mu < nu {
                continue;
            }
            for c in 0..shells[2].n_func() {
                let weight = gamma[pair(mu, nu) * naux + offsets[2] + c];
                if weight == 0.0 {
                    continue;
                }
                for ac in 0..dims[0] {
                    let ca = transforms[0].map_or(f64::from(a == ac), |t| t[a * dims[0] + ac]);
                    for bc in 0..dims[1] {
                        let cb = transforms[1].map_or(f64::from(b == bc), |t| t[b * dims[1] + bc]);
                        for cc in 0..dims[2] {
                            let cp =
                                transforms[2].map_or(f64::from(c == cc), |t| t[c * dims[2] + cc]);
                            out[(ac * dims[1] + bc) * dims[2] + cc] += weight * ca * cb * cp;
                        }
                    }
                }
            }
        }
    }
    out
}

impl Basis {
    /// All Cartesian nuclear first derivatives of the packed three-center
    /// tensor. Layout: [coordinate][pair(mu,nu)*naux+P], mu>=nu.
    pub fn ri_3c_first_kernel(
        &self,
        aux: &Basis,
        kernel: EriKernel,
    ) -> Result<Vec<Vec<f64>>, IntegralError> {
        let nc = self.atoms().len() * 3;
        if aux.shells().is_empty() {
            self.check_hess_l()?;
            aux.check_hess_l()?;
            shared_atoms(self, aux)?;
            validate(kernel, &[], 0)?;
            return Ok(vec![Vec::new(); nc]);
        }
        let mut out = None;
        self.visit_ri_3c_first(aux, kernel, aux.nao().max(1), |_, _, chunk| {
            out = Some(chunk);
            Ok::<(), IntegralError>(())
        })??;
        Ok(out.unwrap_or_else(|| vec![Vec::new(); nc]))
    }

    /// Stream Cartesian nuclear first derivatives of the packed three-center
    /// tensor in auxiliary-shell chunks, invoking `consume(aux_start, aux_count, chunk)`
    /// where `chunk[coord]` has contiguous layout `[pair(mu,nu) * aux_count + local_aux]`.
    pub fn visit_ri_3c_first<E>(
        &self,
        aux: &Basis,
        kernel: EriKernel,
        max_aux_chunk: usize,
        mut consume: impl FnMut(usize, usize, Vec<Vec<f64>>) -> Result<(), E>,
    ) -> Result<Result<(), E>, IntegralError> {
        self.check_hess_l()?;
        aux.check_hess_l()?;
        shared_atoms(self, aux)?;
        validate(kernel, &[], 0)?;
        let n = self.nao();
        let nc = self.atoms().len() * 3;
        let np = n * (n + 1) / 2;
        let atoms = self.shell_atom();
        let aux_atoms = aux.shell_atom();
        let offsets = self.offsets();
        let aoffs = aux.offsets();
        let nshells = self.shells().len();
        let naux_shells = aux.shells().len();
        let row_starts: Vec<usize> = (0..nshells)
            .map(|i| offsets[i] * (offsets[i] + 1) / 2)
            .collect();
        let row_ends: Vec<usize> = (0..nshells)
            .map(|i| {
                let end = offsets[i] + self.shells()[i].n_func();
                end * (end + 1) / 2
            })
            .collect();
        let target_aux = max_aux_chunk.max(1);
        let mut p_begin = 0;
        while p_begin < naux_shells {
            let aux_start = aoffs[p_begin];
            let mut p_end = p_begin + 1;
            let mut aux_end = aux_start + aux.shells()[p_begin].n_func();
            while p_end < naux_shells {
                let next_end = aoffs[p_end] + aux.shells()[p_end].n_func();
                if next_end - aux_start > target_aux {
                    break;
                }
                aux_end = next_end;
                p_end += 1;
            }
            let aux_count = aux_end - aux_start;
            let mut out = vec![vec![0.0; np * aux_count]; nc];
            let mut per_shell: Vec<Vec<&mut [f64]>> =
                (0..nshells).map(|_| Vec::with_capacity(nc)).collect();
            for coord_buf in &mut out {
                let mut rest = coord_buf.as_mut_slice();
                for i in 0..nshells {
                    let n_rows = row_ends[i] - row_starts[i];
                    let (head, tail) = rest.split_at_mut(n_rows * aux_count);
                    per_shell[i].push(head);
                    rest = tail;
                }
            }
            per_shell
                .into_par_iter()
                .enumerate()
                .for_each(|(i, mut coord_slices)| {
                    let base_row = row_starts[i];
                    let sa = &self.shells()[i];
                    for j in 0..=i {
                        let sb = &self.shells()[j];
                        for p in p_begin..p_end {
                            let sp = &aux.shells()[p];
                            let owners = [atoms[i], atoms[j], aux_atoms[p]];
                            if owners[0] == owners[1] && owners[1] == owners[2] {
                                continue;
                            }
                            let dummy = unit_s(sp.center());
                            let quartet = [sa, sb, sp, &dummy];
                            let b0 = ri_kernel_axes(quartet, 0, kernel)
                                .map(|b| to_func_eri(b, sa, sb, sp, &dummy));
                            let b1 = ri_kernel_axes(quartet, 1, kernel)
                                .map(|b| to_func_eri(b, sa, sb, sp, &dummy));
                            let nf_a = sa.n_func();
                            let nf_b = sb.n_func();
                            let nf_p = sp.n_func();
                            let local_p = aoffs[p] - aux_start;
                            for axis in 0..3 {
                                let c0 = owners[0] * 3 + axis;
                                let c1 = owners[1] * 3 + axis;
                                let c2 = owners[2] * 3 + axis;
                                let v0 = &b0[axis];
                                let v1 = &b1[axis];
                                for a in 0..nf_a {
                                    let mu = offsets[i] + a;
                                    for b in 0..nf_b {
                                        let nu = offsets[j] + b;
                                        if mu < nu {
                                            continue;
                                        }
                                        let row_off =
                                            (pair(mu, nu) - base_row) * aux_count + local_p;
                                        let from_base = (a * nf_b + b) * nf_p;
                                        for c in 0..nf_p {
                                            let x0 = v0[from_base + c];
                                            let x1 = v1[from_base + c];
                                            coord_slices[c0][row_off + c] += x0;
                                            coord_slices[c1][row_off + c] += x1;
                                            coord_slices[c2][row_off + c] -= x0 + x1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                });
            if let Err(err) = consume(aux_start, aux_count, out) {
                return Ok(Err(err));
            }
            p_begin = p_end;
        }
        Ok(Ok(()))
    }

    /// Full symmetric metric's Cartesian nuclear first derivatives.
    /// Layout: [coordinate][P*naux+Q], with both matrix triangles present.
    pub fn ri_2c_first_kernel(&self, kernel: EriKernel) -> Result<Vec<Vec<f64>>, IntegralError> {
        self.check_hess_l()?;
        validate(kernel, &[], 0)?;
        let m = self.nao();
        let mut out = vec![vec![0.0; m * m]; self.atoms().len() * 3];
        let owners = self.shell_atom();
        let offsets = self.offsets();
        for i in 0..self.shells().len() {
            for j in 0..i {
                if owners[i] == owners[j] {
                    continue;
                }
                let (sa, sb) = (&self.shells()[i], &self.shells()[j]);
                let da = unit_s(sa.center());
                let db = unit_s(sb.center());
                for (axis, block) in ri_kernel_axes([sa, &da, sb, &db], 0, kernel)
                    .into_iter()
                    .enumerate()
                {
                    let block = to_func_eri(block, sa, &da, sb, &db);
                    let qa = owners[i] * 3 + axis;
                    let qb = owners[j] * 3 + axis;
                    for a in 0..sa.n_func() {
                        for b in 0..sb.n_func() {
                            let (p, q) = (offsets[i] + a, offsets[j] + b);
                            let value = block[a * sb.n_func() + b];
                            for (coordinate, sign) in [(qa, 1.0), (qb, -1.0)] {
                                out[coordinate][p * m + q] += sign * value;
                                out[coordinate][q * m + p] += sign * value;
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Contract the complete d²(mu nu|P) using the *same packed AO-pair
    /// adjoint* as the RI-K first-gradient implementation.
    pub fn ri_3c_hess_contract_packed_kernel(
        &self,
        aux: &Basis,
        gamma: &[f64],
        kernel: EriKernel,
    ) -> Result<HessianContract, IntegralError> {
        self.check_hess_l()?;
        aux.check_hess_l()?;
        shared_atoms(self, aux)?;
        let n = self.nao();
        let m = aux.nao();
        let natom = self.atoms().len();
        validate(kernel, gamma, n * (n + 1) / 2 * m)?;
        let owners = self.shell_atom();
        let aux_owners = aux.shell_atom();
        let offsets = self.offsets();
        let aoffs = aux.offsets();
        let pairs: Vec<(usize, usize)> = (0..self.shells().len())
            .flat_map(|i| (0..=i).map(move |j| (i, j)))
            .collect();
        let out = pairs
            .into_par_iter()
            .fold(
                || HessianContract::zeros(natom),
                |mut local, (i, j)| {
                    let (sa, sb) = (&self.shells()[i], &self.shells()[j]);
                    for (p, sp) in aux.shells().iter().enumerate() {
                        let real_atoms = [owners[i], owners[j], aux_owners[p]];
                        if real_atoms[0] == real_atoms[1] && real_atoms[1] == real_atoms[2] {
                            continue;
                        }
                        let cart = cart_three_center(
                            gamma,
                            m,
                            [offsets[i], offsets[j], aoffs[p]],
                            [sa, sb, sp],
                        );
                        if cart.iter().all(|&weight| weight == 0.0) {
                            continue;
                        }
                        let dummy = unit_s(sp.center());
                        let hess = quartet_hess_contract_kernel(
                            [sa, sb, sp, &dummy],
                            &[0, 1, 2],
                            &cart,
                            kernel,
                        );
                        for a in 0..3 {
                            for b in 0..3 {
                                for x in 0..3 {
                                    for y in 0..3 {
                                        local.add(
                                            [real_atoms[a], real_atoms[b]],
                                            [x, y],
                                            hess[hess_block_index(3, a, b, x, y)],
                                        );
                                    }
                                }
                            }
                        }
                    }
                    local
                },
            )
            .reduce(
                || HessianContract::zeros(natom),
                |mut left, right| {
                    left.add_assign(&right);
                    left
                },
            );
        Ok(out)
    }

    /// Contract complete d²(P|Q) with the full symmetric metric adjoint.
    pub fn ri_2c_hess_contract_kernel(
        &self,
        gamma: &[f64],
        kernel: EriKernel,
    ) -> Result<HessianContract, IntegralError> {
        self.check_hess_l()?;
        let m = self.nao();
        let natom = self.atoms().len();
        validate(kernel, gamma, m * m)?;
        let owners = self.shell_atom();
        let offsets = self.offsets();
        let symmetric: Vec<_> = (0..m * m)
            .map(|index| gamma[index] + gamma[(index % m) * m + index / m])
            .collect();
        let pairs: Vec<(usize, usize)> = (0..self.shells().len())
            .flat_map(|i| (0..i).map(move |j| (i, j)))
            .filter(|&(i, j)| owners[i] != owners[j])
            .collect();
        let out = pairs
            .into_par_iter()
            .fold(
                || HessianContract::zeros(natom),
                |mut local, (i, j)| {
                    let (sa, sb) = (&self.shells()[i], &self.shells()[j]);
                    let cart = cart_rectangular(&symmetric, m, [offsets[i], offsets[j]], sa, sb);
                    if cart.iter().all(|&v| v == 0.0) {
                        return local;
                    }
                    let da = unit_s(sa.center());
                    let db = unit_s(sb.center());
                    let hess =
                        quartet_hess_contract_kernel([sa, &da, sb, &db], &[0, 2], &cart, kernel);
                    for a in 0..2 {
                        for b in 0..2 {
                            for x in 0..3 {
                                for y in 0..3 {
                                    local.add(
                                        [
                                            owners[if a == 0 { i } else { j }],
                                            owners[if b == 0 { i } else { j }],
                                        ],
                                        [x, y],
                                        hess[hess_block_index(2, a, b, x, y)],
                                    );
                                }
                            }
                        }
                    }
                    local
                },
            )
            .reduce(
                || HessianContract::zeros(natom),
                |mut left, right| {
                    left.add_assign(&right);
                    left
                },
            );
        Ok(out)
    }
}
