//! Local third derivatives in the three electric-field directions.
#![feature(autodiff, float_erf)]
// The Enzyme-backed kernels need `-Zautodiff=Enable` on the final binary crate and
// do not link into `tb`'s own test binaries, so they sit behind the `enzyme` feature.
#![cfg_attr(not(feature = "enzyme"), allow(dead_code))]
#[cfg(feature = "enzyme")]
use algebra::field_pair_kernel;
pub mod energy;
pub mod pair;

fn onsite(charges: &[f64; 2], potential: &[f64; 1], _: &[f64; 0]) -> f64 {
    let [shell, atom] = *charges;
    energy::onsite_shell_energy(potential[0], atom, shell)
}

fn shell_pair(charges: &[f64; 2], kernels: &[f64; 2], hubbard: &[f64; 2]) -> f64 {
    let [left, right] = *charges;
    let [screened, tau] = *kernels;
    energy::screened_pair_energy(screened, left, right)
        + energy::directed_cubic_energy(left * left, right, hubbard[0], tau)
        + energy::directed_cubic_energy(right * right, left, hubbard[1], tau)
}

fn quartic(charge: &[f64; 1], coefficient: &[f64; 1], _: &[f64; 0]) -> f64 {
    energy::quartic_shell_energy(charge[0], coefficient[0])
}

fn repulsion(charges: &[f64; 2], radial: &[f64; 1], parameters: &[f64; 6]) -> f64 {
    let [zi, ai, bi, zj, aj, bj] = *parameters;
    use tb_gxtb::repulsion::effective_charge;
    radial[0] * effective_charge(zi,ai,bi,charges[0]) * effective_charge(zj,aj,bj,charges[1])
}

fn dispersion(charges: &[f64; 2], coefficient: &[f64; 1], parameters: &[f64; 8]) -> f64 {
    let [ai, bi, ci, di, aj, bj, cj, dj] = *parameters;
    let left = dftd4::model::rev::charge_numerator([ai, bi, ci, di], charges[0]);
    let right = dftd4::model::rev::charge_numerator([aj, bj, cj, dj], charges[1]);
    coefficient[0] * left * right
}

fn aes(moments: &[f64; 20], geometry: &[f64; 5], parameters: &[f64; 14]) -> f64 {
    let [rx, ry, rz, si, sj] = *geometry;
    let vector = [rx, ry, rz];
    let squared = pair::dot3(vector, vector);
    let distance = squared.sqrt();
    let damping = |i: usize| {
        pair::aes_damping_value(parameters[i], parameters[4 + i], distance, parameters[8])
    };
    // Fixed indices preserve the floating-point type of each LLVM value across nested AD.
    let moment = |o: usize, scale| pair::AesMoment {
        charge: moments[o],
        dipole: [moments[o + 1], moments[o + 2], moments[o + 3]],
        quadrupole: [moments[o + 4], moments[o + 5], moments[o + 6],
                     moments[o + 7], moments[o + 8], moments[o + 9]],
        scale,
    };
    let [cd, dd, cq, dq, qq] = pair::aes_pair_rank_energy(
        vector, squared, distance, [damping(0), damping(1), damping(2), damping(3)],
        [moment(0, si), moment(10, sj)],
    );
    cd * parameters[9] + dd * parameters[10] + cq * parameters[11]
        + dq * parameters[12] + qq * parameters[13]
}

/// Same signature as the Enzyme kernels; fails loudly when the feature is off.
#[cfg(not(feature = "enzyme"))]
macro_rules! field_pair_kernel {
    ($module:ident, $symbol:ident, $energy:path, $m:expr, $g:expr, $p:expr) => {
        pub mod $module {
            pub fn $symbol(_: &[f64; $m], _: &[f64; $g], _: &[f64; $p], _: &[[f64; $m]; 3],
                _: &mut [[f64; $m]; 6], _: &mut [[f64; $g]; 6]) {
                panic!(concat!(stringify!($symbol), " needs the `enzyme` feature"));
            }
        }
    };
}

field_pair_kernel!(tb1, gxtb_raman_tb1, super::onsite, 2, 1, 0);
field_pair_kernel!(tb23, gxtb_raman_tb23, super::shell_pair, 2, 2, 2);
field_pair_kernel!(tb4, gxtb_raman_tb4, super::quartic, 1, 1, 0);
field_pair_kernel!(rep, gxtb_raman_repulsion, super::repulsion, 2, 1, 6);
field_pair_kernel!(d4, gxtb_raman_dispersion, super::dispersion, 2, 1, 8);
field_pair_kernel!(multipole, gxtb_raman_aes, super::aes, 20, 5, 14);
