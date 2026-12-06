//! Raw Gaussian Fourier jets on an explicitly retained orbital-image domain.
use crate::integrals::to_func_1e_components_into;
use crate::math::am::cart_components_ref;
use crate::Shell;
use num_complex::Complex64;

type Axis = [[Complex64; 5]; 7];

// Every entry in [0..=left, 0..=right] is overwritten before it is read.
fn axis_table(out: &mut Axis, pa: f64, pb: f64, g: f64, inverse: f64, left: usize, right: usize) {
    out[0][0] = Complex64::new(1.0, 0.0);
    let a = Complex64::new(pa, -g * inverse);
    let b = Complex64::new(pb, -g * inverse);
    for i in 1..=left {
        let mut value = a * out[i - 1][0];
        if i > 1 {
            value += (i - 1) as f64 * inverse * out[i - 2][0];
        }
        out[i][0] = value;
    }
    for j in 1..=right {
        for i in 0..=left {
            let mut value = b * out[i][j - 1];
            if i > 0 {
                value += i as f64 * inverse * out[i - 1][j - 1];
            }
            if j > 1 {
                value += (j - 1) as f64 * inverse * out[i][j - 2];
            }
            out[i][j] = value;
        }
    }
}

#[inline]
fn monomial(axes: &[Axis; 3], left: [usize; 3], right: [usize; 3]) -> Complex64 {
    axes[0][left[0]][right[0]] * axes[1][left[1]][right[1]] * axes[2][left[2]][right[2]]
}

#[inline]
fn bra_first(
    axes: &[Axis; 3],
    mut left: [usize; 3],
    right: [usize; 3],
    exponent: f64,
    axis: usize,
) -> Complex64 {
    let l = left[axis];
    left[axis] += 1;
    let mut value = 2.0 * exponent * monomial(axes, left, right);
    if l > 0 {
        left[axis] -= 2;
        value -= l as f64 * monomial(axes, left, right);
    }
    value
}

#[inline]
fn bra_second(
    axes: &[Axis; 3],
    mut left: [usize; 3],
    right: [usize; 3],
    exponent: f64,
    first: usize,
    second: usize,
) -> Complex64 {
    let l = left[first];
    left[first] += 1;
    let mut value = 2.0 * exponent * bra_first(axes, left, right, exponent, second);
    if l > 0 {
        left[first] -= 2;
        value -= l as f64 * bra_first(axes, left, right, exponent, second);
    }
    value
}

/// Value and two selected physical-center derivatives of a raw shell pair.
/// Output fields are [value, first_a, first_b, second_ab], each [G,bra,ket].
/// With one coordinate only the value and first_a fields are populated.
///
/// The Gaussian event mask is applied to the original primitive and reciprocal
/// vector before angular raising. The cutoff compares its binary32 high word,
/// as in the retained paired-precision Fourier primitive evaluator.
pub fn fourier_pair_nuclear_jet(
    bra: &Shell,
    ket: &Shell,
    translation: [f64; 3],
    vectors: &[[f64; 3]],
    owners: [usize; 2],
    coordinates: &[(usize, usize)],
    exponent_cutoff: f64,
) -> Result<[Vec<Complex64>; 4], String> {
    if bra.l() > 4
        || ket.l() > 4
        || !(1..=2).contains(&coordinates.len())
        || coordinates.iter().any(|&(_, axis)| axis >= 3)
        || !exponent_cutoff.is_finite()
        || exponent_cutoff <= 0.0
    {
        return Err(
            "raw Fourier jets require s-through-g shells, one or two axes, and a positive cutoff"
                .into(),
        );
    }
    let second = coordinates.len() == 2;
    let a = coordinates[0];
    let b = *coordinates.get(1).unwrap_or(&a);
    let coefficient = |atom| {
        (
            f64::from(owners[0] == atom) - f64::from(owners[1] == atom),
            f64::from(owners[1] == atom),
        )
    };
    let (ca, ka) = coefficient(a.0);
    let (cb, kb) = coefficient(b.0);
    // With no relative-center derivative, only the common Fourier phase moves.
    // Its G-dependent factors commute with primitive sums and shell transforms.
    let phase_only = ca == 0.0 && (!second || cb == 0.0);
    let left_degree = bra.l() + if phase_only { 0 } else { 2 };
    let left = cart_components_ref(bra.l());
    let right = cart_components_ref(ket.l());
    let cart_pairs = left.len() * right.len();
    let function_pairs = bra.n_func() * ket.n_func();
    let mut out =
        std::array::from_fn(|_| vec![Complex64::default(); vectors.len() * function_pairs]);
    let mut cart = std::array::from_fn::<_, 4, _>(|field| {
        let length = if phase_only && field > 0 {
            0
        } else {
            cart_pairs
        };
        vec![Complex64::default(); length]
    });
    let center_b: [f64; 3] = std::array::from_fn(|d| ket.center()[d] + translation[d]);
    let ab: [f64; 3] = std::array::from_fn(|d| bra.center()[d] - center_b[d]);
    let distance: f64 = ab.iter().map(|x| x * x).sum();
    let fields = if phase_only {
        1
    } else if second {
        4
    } else {
        2
    };
    // Transform all real/imaginary components together and retain the scratch
    // across reciprocal vectors. Shell dimensions stay fixed for this call.
    let mut component_cart = vec![0.0; 2 * fields * cart_pairs];
    let mut transformed = Vec::with_capacity(component_cart.len());
    let mut transform_scratch = Vec::with_capacity(component_cart.len());
    // Shell momenta are fixed across G and primitive pairs. The untouched
    // rectangle remains zero; the recurrence replaces every active entry.
    let mut axes = [[[Complex64::new(0.0, 0.0); 5]; 7]; 3];
    for (gindex, &g) in vectors.iter().enumerate() {
        for field in &mut cart {
            field.fill(Complex64::default());
        }
        let g2: f64 = g.iter().map(|x| x * x).sum();
        let phase_a = Complex64::new(0.0, -g[a.1]);
        let phase_b = Complex64::new(0.0, -g[b.1]);
        let mut active_g = false;
        for ia in 0..bra.n_prim() {
            let alpha = bra.exponents()[ia];
            for ib in 0..ket.n_prim() {
                let beta = ket.exponents()[ib];
                let p = alpha + beta;
                let argument = -alpha * beta / p * distance - g2 / (4.0 * p);
                if (argument as f32) < -(exponent_cutoff as f32) {
                    continue;
                }
                let pa = ab.map(|v| -beta / p * v);
                let pb = ab.map(|v| alpha / p * v);
                let phase: f64 = (0..3).map(|d| g[d] * (bra.center()[d] + pa[d])).sum();
                let pi_over_p = std::f64::consts::PI / p;
                let scale = bra.primitive_coeff(ia)
                    * ket.primitive_coeff(ib)
                    * pi_over_p
                    * pi_over_p.sqrt()
                    * argument.exp();
                if scale == 0.0 {
                    continue;
                }
                active_g = true;
                let factor = Complex64::from_polar(scale, -phase);
                for (d, axis) in axes.iter_mut().enumerate() {
                    axis_table(axis, pa[d], pb[d], g[d], 0.5 / p, left_degree, ket.l());
                }
                if phase_only {
                    for (i, &li) in left.iter().enumerate() {
                        for (j, &lj) in right.iter().enumerate() {
                            cart[0][i * right.len() + j] += factor * monomial(&axes, li, lj);
                        }
                    }
                    continue;
                }
                for (i, &li) in left.iter().enumerate() {
                    for (j, &lj) in right.iter().enumerate() {
                        let at = i * right.len() + j;
                        let value = monomial(&axes, li, lj);
                        let da = if ca != 0.0 {
                            bra_first(&axes, li, lj, alpha, a.1)
                        } else {
                            Complex64::default()
                        };
                        cart[0][at] += factor * value;
                        cart[1][at] += factor * (ca * da + ka * phase_a * value);
                        if second {
                            let db = if cb != 0.0 {
                                bra_first(&axes, li, lj, alpha, b.1)
                            } else {
                                Complex64::default()
                            };
                            let dab = if ca * cb != 0.0 {
                                bra_second(&axes, li, lj, alpha, a.1, b.1)
                            } else {
                                Complex64::default()
                            };
                            cart[2][at] += factor * (cb * db + kb * phase_b * value);
                            cart[3][at] += factor
                                * (ca * cb * dab
                                    + ca * kb * phase_b * da
                                    + ka * cb * phase_a * db
                                    + ka * kb * phase_a * phase_b * value);
                        }
                    }
                }
            }
        }
        if !active_g {
            continue;
        }
        for (field, components) in cart
            .iter()
            .take(fields)
            .zip(component_cart.chunks_exact_mut(2 * cart_pairs))
        {
            let (real, imaginary) = components.split_at_mut(cart_pairs);
            for ((re, im), value) in real.iter_mut().zip(imaginary).zip(field) {
                *re = value.re;
                *im = value.im;
            }
        }
        let length = to_func_1e_components_into(
            &component_cart,
            bra,
            ket,
            &mut transformed,
            &mut transform_scratch,
        );
        debug_assert_eq!(length, 2 * fields * function_pairs);
        for (output, components) in out
            .iter_mut()
            .take(fields)
            .zip(transformed[..length].chunks_exact(2 * function_pairs))
        {
            let (real, imaginary) = components.split_at(function_pairs);
            let start = gindex * function_pairs;
            for ((value, &re), &im) in output[start..start + function_pairs]
                .iter_mut()
                .zip(real)
                .zip(imaginary)
            {
                *value = Complex64::new(re, im);
            }
        }
        if phase_only {
            let [value, first_a, first_b, second_ab] = &mut out;
            let start = gindex * function_pairs;
            let end = start + function_pairs;
            let publish = |target: &mut [Complex64], phase: Complex64| {
                for (target, &value) in target.iter_mut().zip(&value[start..end]) {
                    *target = phase * value;
                }
            };
            if ka != 0.0 {
                publish(&mut first_a[start..end], phase_a);
            }
            if second {
                if kb != 0.0 {
                    publish(&mut first_b[start..end], phase_b);
                }
                if ka * kb != 0.0 {
                    publish(&mut second_ab[start..end], phase_a * phase_b);
                }
            }
        }
    }
    Ok(out)
}

/// Shared relative-center Fourier jet for a batch of physical directions.
/// Fields are value, bra x/y/z, then bra xx/xy/xz/yy/yz/zz for second order.
/// All fields share the original primitive binary32 cutoff decision.
pub fn fourier_pair_geometry_jet(
    bra: &Shell,
    ket: &Shell,
    translation: [f64; 3],
    vectors: &[[f64; 3]],
    second: bool,
    exponent_cutoff: f64,
) -> Result<Vec<Vec<Complex64>>, String> {
    if bra.l() > 4 || ket.l() > 4 || !exponent_cutoff.is_finite() || exponent_cutoff <= 0.0 {
        return Err(
            "raw Fourier geometry jets require s-through-g shells and a positive cutoff".into(),
        );
    }
    let fields = if second { 10 } else { 4 };
    let left_degree = bra.l() + if second { 2 } else { 1 };
    let left = cart_components_ref(bra.l());
    let right = cart_components_ref(ket.l());
    let cart_pairs = left.len() * right.len();
    let function_pairs = bra.n_func() * ket.n_func();
    let mut out = vec![vec![Complex64::default(); vectors.len() * function_pairs]; fields];
    let mut cart = vec![vec![Complex64::default(); cart_pairs]; fields];
    let center_b: [f64; 3] = std::array::from_fn(|d| ket.center()[d] + translation[d]);
    let ab: [f64; 3] = std::array::from_fn(|d| bra.center()[d] - center_b[d]);
    let distance: f64 = ab.iter().map(|x| x * x).sum();
    let mut component_cart = vec![0.0; 2 * fields * cart_pairs];
    let mut transformed = Vec::with_capacity(component_cart.len());
    let mut transform_scratch = Vec::with_capacity(component_cart.len());
    let mut axes = [[[Complex64::new(0.0, 0.0); 5]; 7]; 3];
    for (gindex, &g) in vectors.iter().enumerate() {
        for field in &mut cart {
            field.fill(Complex64::default());
        }
        let g2: f64 = g.iter().map(|x| x * x).sum();
        let mut active_g = false;
        for ia in 0..bra.n_prim() {
            let alpha = bra.exponents()[ia];
            for ib in 0..ket.n_prim() {
                let beta = ket.exponents()[ib];
                let p = alpha + beta;
                let argument = -alpha * beta / p * distance - g2 / (4.0 * p);
                if (argument as f32) < -(exponent_cutoff as f32) {
                    continue;
                }
                let pa = ab.map(|v| -beta / p * v);
                let pb = ab.map(|v| alpha / p * v);
                let phase: f64 = (0..3).map(|d| g[d] * (bra.center()[d] + pa[d])).sum();
                let pi_over_p = std::f64::consts::PI / p;
                let scale = bra.primitive_coeff(ia)
                    * ket.primitive_coeff(ib)
                    * pi_over_p
                    * pi_over_p.sqrt()
                    * argument.exp();
                if scale == 0.0 {
                    continue;
                }
                active_g = true;
                let factor = Complex64::from_polar(scale, -phase);
                for (d, axis) in axes.iter_mut().enumerate() {
                    axis_table(axis, pa[d], pb[d], g[d], 0.5 / p, left_degree, ket.l());
                }
                for (i, &li) in left.iter().enumerate() {
                    for (j, &lj) in right.iter().enumerate() {
                        let at = i * right.len() + j;
                        cart[0][at] += factor * monomial(&axes, li, lj);
                        for axis in 0..3 {
                            cart[1 + axis][at] += factor * bra_first(&axes, li, lj, alpha, axis);
                        }
                        if second {
                            let mut field = 4;
                            for x in 0..3 {
                                for y in x..3 {
                                    cart[field][at] +=
                                        factor * bra_second(&axes, li, lj, alpha, x, y);
                                    field += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        if !active_g {
            continue;
        }
        for (field, components) in cart
            .iter()
            .zip(component_cart.chunks_exact_mut(2 * cart_pairs))
        {
            let (real, imaginary) = components.split_at_mut(cart_pairs);
            for ((re, im), value) in real.iter_mut().zip(imaginary).zip(field) {
                *re = value.re;
                *im = value.im;
            }
        }
        let length = to_func_1e_components_into(
            &component_cart,
            bra,
            ket,
            &mut transformed,
            &mut transform_scratch,
        );
        debug_assert_eq!(length, 2 * fields * function_pairs);
        for (output, components) in out
            .iter_mut()
            .zip(transformed[..length].chunks_exact(2 * function_pairs))
        {
            let (real, imaginary) = components.split_at(function_pairs);
            let start = gindex * function_pairs;
            for ((value, &re), &im) in output[start..start + function_pairs]
                .iter_mut()
                .zip(real)
                .zip(imaginary)
            {
                *value = Complex64::new(re, im);
            }
        }
    }
    Ok(out)
}

/// Exact binary32 primitive-exponent activity test matching
/// [`fourier_pair_geometry_jet`], [`fourier_pair_nuclear_jet`], and
/// `nuclear_erfc_pair_*_with_exponent_cutoff` (pass `min_g2 = 0.0` for real-space erfc).
pub fn fourier_pair_active(
    bra: &Shell,
    ket: &Shell,
    translation: [f64; 3],
    min_g2: f64,
    exponent_cutoff: f64,
) -> bool {
    let neg_cutoff = -(exponent_cutoff as f32);
    let distance: f64 = (0..3)
        .map(|d| {
            let ab = bra.center()[d] - (ket.center()[d] + translation[d]);
            ab * ab
        })
        .sum();
    bra.exponents().iter().any(|&alpha| {
        ket.exponents().iter().any(|&beta| {
            let p = alpha + beta;
            let argument = -alpha * beta / p * distance - min_g2 / (4.0 * p);
            (argument as f32) >= neg_cutoff
        })
    })
}
