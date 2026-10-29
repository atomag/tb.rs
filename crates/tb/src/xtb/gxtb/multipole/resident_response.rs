//! Geometry-static SD/DD/SQ response; no density or live atomic moment input.
//! Physical DQ/QQ are composed by the direct response graph in their own kernel.
use super::*;
use crate::xtb::gxtb::response::resident::{Builder, Rows, Sources};

impl Electrostatics {
    pub(crate) fn add_periodic_resident_response(
        &self, structure: &Structure, cn: &[Real],
        sources: Sources, rows: Rows, builder: &mut Builder,
    ) -> Result<()> {
        if structure.periodic != PeriodicBoundary::Bulk || sources.nat != structure.natoms
            || rows.nat != structure.natoms
        {
            return Err(Error::InvalidInput("resident AES response requires matching bulk geometry".into()));
        }
        let derivative = gxtb_aes_dipole_response_scale_cn_derivatives(structure, cn)?;
        let (asymptote_sd, asymptote_d2) = self.periodic_ewald_asymptotes();
        let index = |atom: usize, component: usize| match component {
            0 => sources.atom_charge + atom,
            1..=3 => sources.dipole + 3 * atom + component - 1,
            // The rank owner consumes the same packed order as the accepted
            // qpat handoff. Do not silently convert it through the Fock order.
            _ => sources.quadrupole + 6 * atom + component - 4,
        };
        crate::coulomb::multipole::periodic_multipole_response_coefficients(
            structure, &self.reference_distances, &self.dipole_response_scale,
            asymptote_sd, asymptote_d2, self.periodic_derivative_convention(),
            |distance, reference| {
                let values = self.damping.damping_values(distance, reference);
                (values.f3, aes_damping_distance_derivative(self.damping.k3, self.damping.k3s, distance, reference),
                 values.f5, aes_damping_distance_derivative(self.damping.k5, self.damping.k5s, distance, reference))
            },
            |iat, jat, left, right, gradient, scale| {
                let left = index(iat, left);
                let right = index(jat, right);
                for axis in 0..3 {
                    builder.add(rows.pre_gradient + 3 * iat + axis, left, right, gradient[axis])?;
                    builder.add(rows.pre_gradient + 3 * jat + axis, left, right, -gradient[axis])?;
                }
                if self.periodic_convention == GxtbAesPeriodicConvention::UnscaledFirstDipoleNoTrace {
                    builder.add(rows.pre_cn + iat, left, right, derivative[iat] * scale[0])?;
                    builder.add(rows.pre_cn + jat, left, right, derivative[jat] * scale[1])?;
                }
                Ok(())
            },
        )?;
        if self.periodic_convention == GxtbAesPeriodicConvention::Variational {
            // Differentiate the same full direct/reciprocal/self matrix as
            // the production energy. Unit scales avoid division by a possibly
            // zero physical scale and give its exact linear/quadratic Jacobian.
            let unscaled = self.clone().with_dipole_response_scales(vec![1.0; structure.natoms])?;
            unscaled.with_periodic_matrices(structure, |matrices| -> Result<()> {
                for atom in 0..structure.natoms {
                    for partner in 0..structure.natoms {
                        for axis in 0..3 {
                            builder.add(rows.pre_cn + atom, index(atom, 1 + axis), index(partner, 0),
                                derivative[atom] * matrices.amat_sd[[axis, atom, partner]])?;
                            for other in 0..3 {
                                builder.add(rows.pre_cn + atom, index(atom, 1 + axis), index(partner, 1 + other),
                                    derivative[atom] * self.dipole_response_scale[partner]
                                        * matrices.amat_dd[[axis, atom, other, partner]])?;
                            }
                        }
                    }
                }
                Ok(())
            })??;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Lattice};
    use nalgebra::{Matrix3, Point3};

    #[test]
    fn resident_response_aes_matches_nonzero_periodic_lower_rank_owner() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.1, 0.2, 0.3), Point3::new(1.8, -0.4, 0.1), Point3::new(-0.7, 1.6, -0.3)],
        ).unwrap().with_lattice(Lattice::new(Matrix3::new(8.0, 0.3, 0.0, 0.0, 8.5, -0.1, 0.0, 0.0, 9.0)), PeriodicBoundary::Bulk);
        let cn = [1.8, 0.7, 0.8];
        let aes = Electrostatics::from_gxtb_tables_with_coordination_numbers(&structure, &cn).unwrap();
        let sources = Sources::new(12, 6, 3, 0).unwrap();
        let rows = Rows::new(3).unwrap();
        let mut builder = Builder::new(sources.len, rows.len).unwrap();
        aes.add_periodic_resident_response(&structure, &cn, sources, rows, &mut builder).unwrap();
        let program = builder.finish().unwrap();
        let scale_cn = gxtb_aes_dipole_response_scale_cn_derivatives(&structure, &cn).unwrap();
        for magnitude in [0.3, -0.21] {
            let charges = [-0.4 * magnitude, 0.3 * magnitude, 0.1 * magnitude];
            let dipoles = Array2::from_shape_fn((3, 3), |(axis, atom)| magnitude * ((axis + 3 * atom + 1) as f64).sin());
            let quadrupoles = Array2::from_shape_fn((6, 3), |(axis, atom)| magnitude * 0.4 * ((axis * 3 + atom + 1) as f64).cos());
            let reference = aes.periodic_rank_gradient_sigma_and_scale_adjoints(&structure, &charges, &dipoles, &quadrupoles).unwrap();
            let mut values = vec![0.0; sources.len];
            values[0] = 1.0;
            for atom in 0..3 {
                values[sources.atom_charge + atom] = charges[atom];
                for axis in 0..3 { values[sources.dipole + 3 * atom + axis] = dipoles[[axis, atom]]; }
                for axis in 0..6 { values[sources.quadrupole + 6 * atom + axis] = quadrupoles[[axis, atom]]; }
            }
            let actual = program.evaluate(&values);
            for atom in 0..3 {
                for axis in 0..3 {
                    let expected = reference.gradient[..3].iter().map(|g| g[[atom, axis]]).sum::<f64>();
                    assert!((actual[rows.pre_gradient + 3 * atom + axis] - expected).abs() < 3.0e-12);
                }
                let expected = reference.scale_adjoint[..3].iter().map(|v| v[atom]).sum::<f64>() * scale_cn[atom];
                assert!((actual[rows.pre_cn + atom] - expected).abs() < 3.0e-12);
            }
            assert!(actual.iter().any(|v| v.abs() > 1.0e-5));
        }
    }
}
