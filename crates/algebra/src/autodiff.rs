// Only the electronic variables carry field tangents. The reverse sweep also
// returns the partial derivative with respect to geometry-dependent parameters.
#[macro_export]
macro_rules! field_pair_kernel {
    ($module:ident, $symbol:ident, $energy:path, $m:expr, $g:expr, $p:expr) => {
        pub mod $module {
            use std::autodiff::{autodiff_forward, autodiff_reverse};

            type Moments = [f64; $m];
            type Geometry = [f64; $g];
            type Parameters = [f64; $p];
            type Fields = [Moments; 3];
            type Pairs = [f64; 6];

            #[autodiff_forward(field_derivative, 3, Dual, Const, Const, Dual)]
            fn energy(m: &Moments, g: &Geometry, p: &Parameters) -> f64 {
                $energy(m, g, p)
            }

            #[autodiff_forward(pair_derivative, 3, Dual, Const, Const, Const, Dual)]
            fn first(m: &Moments, g: &Geometry, p: &Parameters, fields: &Fields, out: &mut [f64; 3]) {
                let [_, x, y, z] = field_derivative(m, &fields[0], &fields[1], &fields[2], g, p);
                *out = [x, y, z];
            }

            #[autodiff_reverse(pullback, 6, Duplicated, Duplicated, Const, Const, Duplicated)]
            fn second(m: &Moments, g: &Geometry, p: &Parameters, fields: &Fields, out: &mut Pairs) {
                let [mut first, mut x, mut y, mut z] = [[0.0; 3]; 4];
                pair_derivative(m, &fields[0], &fields[1], &fields[2], g, p,
                    fields, &mut first, &mut x, &mut y, &mut z);
                *out = [x[0], x[1], x[2], y[1], y[2], z[2]];
            }

            pub fn $symbol(m: &Moments, g: &Geometry, p: &Parameters, fields: &Fields,
                dm: &mut [Moments; 6], dg: &mut [Geometry; 6]) {
                let [m0, m1, m2, m3, m4, m5] = dm;
                let [g0, g1, g2, g3, g4, g5] = dg;
                let [mut a, mut b, mut c, mut d, mut e, mut f]: [Pairs; 6] =
                    std::array::from_fn(|i| std::array::from_fn(|j| f64::from(i == j)));
                pullback(m, m0, m1, m2, m3, m4, m5, g, g0, g1, g2, g3, g4, g5, p, fields,
                    &mut [0.0; 6], &mut a, &mut b, &mut c, &mut d, &mut e, &mut f);
            }
        }
    };
}
