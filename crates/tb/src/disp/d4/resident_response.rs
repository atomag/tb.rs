//! Geometry-static D4S-rev nuclear response. Charge factors are N_i(q_i),
//! exactly those used by the resident energy/potential graph. The CN response
//! retains the species-compressed reference-factor derivative, not a fitted
//! or finite-difference approximation.
use super::*;
use crate::xtb::gxtb::response::resident::{Builder, Rows, Sources};

impl D4Dispersion {
    pub(crate) fn add_periodic_resident_response(
        &self, structure: &Structure, cache: &mut ContainerCache,
        sources: Sources, rows: Rows, builder: &mut Builder,
    ) -> Result<(Array3<Real>, Array3<Real>)> {
        let nat = structure.natoms;
        if structure.periodic != mctc::io::PeriodicBoundary::Bulk
            || sources.nat != nat || rows.nat != nat || sources.nref != nat
        { return Err(Error::InvalidInput("resident D4 response requires matching bulk dimensions".into())); }
        // Periodic ATM is an immutable geometry term in the existing resident
        // energy contract. Its analytical response likewise has no SCF input.
        let (atm_gradient, _) = self.non_scf_gradient_sigma(structure, cache)?;
        builder.gradient_column(rows.pre_gradient, 0, 0, atm_gradient.view(), 1.0)?;
        let d4_cache = self.require_cache(cache)?;
        let factors = d4_cache.rev_factor.as_ref().ok_or_else(|| Error::InvalidInput("missing D4S-rev response factors".into()))?;
        let (c6, dc6) = factors.response_coefficients();
        let translations = d4_cache.disp_lattice_points.as_ref().ok_or_else(|| Error::InvalidInput("missing D4 response translations".into()))?;
        let species = self.model.element_indices(structure);
        let cutoff2 = self.cutoff.disp2 * self.cutoff.disp2;
        for iat in 0..nat {
            for jat in 0..=iat {
                let rrij = 3.0 * self.model.r4r2()[species[iat]] * self.model.r4r2()[species[jat]];
                let mut dg = [0.0; 3];
                let mut energy_kernel = 0.0;
                for image in 0..translations.ncols() {
                    let vec = std::array::from_fn::<_, 3, _>(|axis| {
                        structure.positions[iat][axis] - (structure.positions[jat][axis] + translations[[axis, image]])
                    });
                    let r2 = vec.iter().map(|v| v * v).sum::<Real>();
                    if r2 > cutoff2 || r2 < f64::EPSILON { continue; }
                    let (value, derivative_over_r) = self.resident_response_pair_kernel(r2, rrij);
                    energy_kernel += value;
                    if iat != jat {
                        for axis in 0..3 { dg[axis] -= c6[[jat, iat]] * derivative_over_r * vec[axis]; }
                    }
                }
                let left = sources.d4_weight + iat;
                let right = sources.d4_weight + jat;
                for axis in 0..3 {
                    builder.add(rows.pre_gradient + 3 * iat + axis, left, right, dg[axis])?;
                    builder.add(rows.pre_gradient + 3 * jat + axis, left, right, -dg[axis])?;
                }
                builder.add(rows.d4_cn + iat, left, right, -dc6[[iat, jat]] * energy_kernel)?;
                if iat != jat { builder.add(rows.d4_cn + jat, left, right, -dc6[[jat, iat]] * energy_kernel)?; }
            }
        }
        Ok((d4_cache.dcndr.clone(), d4_cache.dcnd_l.clone()))
    }

    /// Same radial screened/rational derivative and switch as
    /// `accumulate_two_body_derivatives`; it has no C6 or charge input.
    fn resident_response_pair_kernel(&self, r2: Real, rrij: Real) -> (Real, Real) {
        let distance = r2.sqrt();
        let reference = rrij.sqrt();
        let (value, radial_over_r) = if let Some(p) = self.screened_pair.as_ref() {
            let argument = -p.beta * (distance - p.rs * reference);
            let screen = 0.5 * (1.0 + libm::erf(argument));
            let screen_derivative = -p.beta * (-argument * argument).exp() / std::f64::consts::PI.sqrt();
            let shift = p.a1 * reference + p.a2;
            let screened_distance = distance + shift * screen;
            let derivative = 1.0 + shift * screen_derivative;
            let inverse = 1.0 / screened_distance;
            let inverse2 = inverse * inverse;
            let inverse6 = inverse2 * inverse2 * inverse2;
            let inverse8 = inverse6 * inverse2;
            (p.s6 * inverse6 + p.s8 * rrij * inverse8,
             derivative * (-6.0 * p.s6 * inverse6 * inverse - 8.0 * p.s8 * rrij * inverse8 * inverse) / distance)
        } else {
            let r0 = self.damping.a1 * reference + self.damping.a2;
            let t6 = 1.0 / (r2.powi(3) + r0.powi(6));
            let t8 = 1.0 / (r2.powi(4) + r0.powi(8));
            let d6 = -6.0 * r2.powi(2) * t6 * t6;
            let d8 = -8.0 * r2.powi(3) * t8 * t8;
            (self.damping.s6 * t6 + self.damping.s8 * rrij * t8,
             self.damping.s6 * d6 + self.damping.s8 * rrij * d8)
        };
        let (switch, derivative) = smooth_cutoff(distance, self.cutoff.disp2, self.cutoff_widths[0]);
        (value * switch, radial_over_r * switch + value * derivative / distance)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Lattice, PeriodicBoundary};
    use nalgebra::{Matrix3, Point3};

    #[test]
    fn resident_response_d4_matches_pair_cn_and_atm_owner() {
        let structure = Structure::new(
            vec![Element::Sodium, Element::Chlorine],
            vec![Point3::new(0.1, -0.2, 0.3), Point3::new(4.5, 4.3, 4.6)],
        ).unwrap().with_lattice(Lattice::new(Matrix3::new(10.0, 0.2, 0.0, 0.0, 10.5, 0.1, 0.0, 0.0, 11.0)), PeriodicBoundary::Bulk);
        let d4 = D4Dispersion::from_gxtb(&structure);
        let mut cache = ContainerCache::new();
        let sources = Sources::new(18, 6, 2, 2).unwrap();
        let rows = Rows::new(2).unwrap();
        let mut builder = Builder::new(sources.len, rows.len).unwrap();
        let (dcn, _) = d4.add_periodic_resident_response(&structure, &mut cache, sources, rows, &mut builder).unwrap();
        let program = builder.finish().unwrap();
        let (atm_gradient, _) = d4.non_scf_gradient_sigma(&structure, &mut cache).unwrap();
        for magnitude in [0.31, -0.21] {
            let charges = [magnitude, -0.8 * magnitude];
            let weights = d4.require_cache(&mut cache).unwrap().rev_factor.as_ref().unwrap().charge_values(&charges).0;
            let mut state = ElectronicState::default();
            state.qat = vec![Array1::from_vec(charges.to_vec())];
            let (pair_gradient, _) = d4.scf_gradient_sigma(&structure, &mut cache, &state).unwrap();
            let mut values = vec![0.0; sources.len];
            values[0] = 1.0;
            values[sources.d4_weight..sources.d4_weight + 2].copy_from_slice(&weights);
            let actual = program.evaluate(&values);
            let mut maximum = 0.0_f64;
            for atom in 0..2 {
                for axis in 0..3 {
                    let gradient = actual[rows.pre_gradient + 3 * atom + axis]
                        + (0..2).map(|i| actual[rows.d4_cn + i] * dcn[[axis, atom, i]]).sum::<f64>();
                    maximum = maximum.max((gradient - pair_gradient[[atom, axis]] - atm_gradient[[atom, axis]]).abs());
                }
            }
            assert!(pair_gradient.iter().any(|g| g.abs() > 1.0e-8));
            assert!(maximum < 3.0e-12, "D4 response coefficient mismatch {maximum:e}");
        }
    }
}
