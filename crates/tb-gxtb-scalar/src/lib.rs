//! g-xTB scalar energy terms and their Raman field-pair derivatives.
#![feature(float_erf)]
pub mod energy;
pub mod pair;
pub mod raman;

#[cfg(test)]
mod tests {
    //! `raman` is generated from SymPy restatements of these energies. If an energy
    //! term changes without regenerating, the restated energy no longer matches.
    use super::*;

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
        let left = dispersion::d4::model::rev::charge_numerator([ai, bi, ci, di], charges[0]);
        let right = dispersion::d4::model::rev::charge_numerator([aj, bj, cj, dj], charges[1]);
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

    struct Rng(u64);
    impl Rng {
        fn range(&mut self, lo: f64, hi: f64) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            lo + (hi - lo) * ((self.0 >> 11) as f64 / (1u64 << 53) as f64)
        }
        fn array<const N: usize>(&mut self, lo: f64, hi: f64) -> [f64; N] {
            std::array::from_fn(|_| self.range(lo, hi))
        }
    }

    fn close(name: &str, rust: f64, generated: f64) {
        let error = (rust - generated).abs() / rust.abs().max(1e-300);
        assert!(error < 1e-12, "{name}: Rust {rust:e} vs generated {generated:e}");
    }

    #[test]
    fn generated_raman_energies_match_the_rust_energy_terms() {
        use raman::energies;
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for _ in 0..64 {
            let (m, g) = (rng.array(-0.8, 0.8), rng.array(0.1, 1.0));
            close("tb1", onsite(&m, &[g[0]], &[]), energies::tb1(&m, &[g[0]]));
            let h = rng.array(0.1, 1.0);
            close("tb23", shell_pair(&m, &g, &h), energies::tb23(&m, &g, &h));
            close("tb4", quartic(&[m[0]], &[g[0]], &[]), energies::tb4(&[m[0]], &[g[0]]));
            let law = [rng.range(1.0, 10.0), rng.range(0.0, 1.0), rng.range(0.0, 0.1),
                rng.range(1.0, 10.0), rng.range(0.0, 1.0), rng.range(0.0, 0.1)];
            close("rep", repulsion(&m, &[g[0]], &law), energies::rep(&m, &[g[0]], &law));
            let tanh = rng.array(0.2, 2.0);
            close("d4", dispersion(&m, &[g[0]], &tanh), energies::d4(&m, &[g[0]], &tanh));
            let moments = rng.array(-0.5, 0.5);
            let geometry = [rng.range(1.0, 5.0), rng.range(-5.0, 5.0), rng.range(-5.0, 5.0),
                rng.range(0.5, 1.5), rng.range(0.5, 1.5)];
            let parameters: [f64; 14] = std::array::from_fn(|i| match i {
                8 => rng.range(3.0, 6.0),
                _ => rng.range(0.5, 2.0),
            });
            // The generated AES energy takes the four rank dampings (and unused slopes) as inputs.
            let distance = geometry[..3].iter().map(|v| v * v).sum::<f64>().sqrt();
            let mut inputs = [0.0; 13];
            for rank in 0..4 {
                inputs[rank] = pair::aes_damping_value(parameters[rank], parameters[4 + rank], distance, parameters[8]);
            }
            inputs[8..].copy_from_slice(&parameters[9..]);
            close("aes", aes(&moments, &geometry, &parameters), energies::aes(&moments, &geometry, &inputs));
        }
    }
}
