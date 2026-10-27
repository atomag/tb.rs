//! Geometry-static lowering of the maintained TB response owners.
use super::*;
use crate::xtb::gxtb::response::resident::{Builder, Rows, Sources};

impl Expansion {
    pub(crate) fn add_periodic_resident_response(
        &mut self,
        structure: &Structure,
        basis: &BasisSet,
        cn: &[Real],
        sources: Sources,
        rows: Rows,
        builder: &mut Builder,
    ) -> Result<()> {
        validate_gxtb_shell_tb_inputs("resident response", structure, basis, cn)?;
        if structure.periodic != mctc::io::PeriodicBoundary::Bulk
            || sources.nat != structure.natoms || sources.nsh != basis.nsh || rows.nat != structure.natoms
        {
            return Err(Error::InvalidInput("resident TB response requires matching bulk geometry".into()));
        }
        self.ensure_second_order_cache(basis)?;
        let reference = self.first_order.reference_shell_charge();
        let kernel = &mut self.second_order_cache.as_mut().expect("ensured TB2 cache").inner;
        // TB1 offsite and TB2 differentiate the same Eq.101 lattice kernel.
        // The removed central hardness has only a CN response, handled below.
        kernel.for_each_periodic_cartesian_pair_response(
            self.second_order.effective_coulomb(), structure, basis,
            |ish, jsh, derivative| {
                let iat = basis.sh2at[ish];
                let jat = basis.sh2at[jsh];
                let qi = sources.shell_charge + ish;
                let qj = sources.shell_charge + jsh;
                for (axis, value) in derivative.into_iter().enumerate() {
                    for (atom, sign) in [(iat, 1.0), (jat, -1.0)] {
                        let row = rows.pre_gradient + 3 * atom + axis;
                        builder.add(row, qi, qj, sign * value)?;
                        builder.linear(row, qi, sign * value * reference[jsh])?;
                        builder.linear(row, qj, sign * value * reference[ish])?;
                    }
                }
                Ok(())
            },
        )?;
        let dkernel = kernel.gamma_derivative_matrix(self.second_order.effective_coulomb(), structure, basis)?;
        let mut hardness = Vec::with_capacity(basis.nsh);
        let mut hardness_cn = Vec::with_capacity(basis.nsh);
        for ish in 0..basis.nsh {
            let atom = basis.sh2at[ish];
            let local = ish - basis.ish_at[atom];
            let z = structure.elements[atom].atomic_number() as usize;
            hardness.push(self.second_order.shell_hardness[[local, atom]]);
            hardness_cn.push(required_gxtb_tb2_shell_hardness_cn_derivative(z, local, cn[atom])?);
            let dmu = gxtb_tb1_onsite_chemical_potential_cn_derivative(z, local, cn[atom])
                .ok_or_else(|| Error::InvalidInput("missing resident TB1 CN derivative".into()))?;
            builder.linear(rows.pre_cn + atom, sources.switched_shell_charge + ish, dmu)?;
        }
        for ish in 0..basis.nsh {
            let iat = basis.sh2at[ish];
            let ui = hardness[ish];
            let qi = sources.shell_charge + ish;
            for jsh in 0..=ish {
                let jat = basis.sh2at[jsh];
                let uj = hardness[jsh];
                let qj = sources.shell_charge + jsh;
                let da = dkernel[[jsh, ish]];
                let di = da * harmonic_average_derivative_lhs(ui, uj) * hardness_cn[ish];
                let dj = da * harmonic_average_derivative_rhs(ui, uj) * hardness_cn[jsh];
                if ish == jsh {
                    builder.add(rows.pre_cn + iat, qi, qi, 0.5 * (di + dj))?;
                } else {
                    builder.add(rows.pre_cn + iat, qi, qj, di)?;
                    builder.add(rows.pre_cn + jat, qi, qj, dj)?;
                }
                let offsite_da = da - if iat == jat { 1.0 } else { 0.0 };
                let offsite_di = offsite_da * harmonic_average_derivative_lhs(ui, uj) * hardness_cn[ish];
                let offsite_dj = offsite_da * harmonic_average_derivative_rhs(ui, uj) * hardness_cn[jsh];
                if ish == jsh {
                    builder.linear(rows.pre_cn + iat, qi,
                        (offsite_di + offsite_dj) * reference[ish])?;
                } else {
                    for (atom, response) in [(iat, offsite_di), (jat, offsite_dj)] {
                        builder.linear(rows.pre_cn + atom, qi, response * reference[jsh])?;
                        builder.linear(rows.pre_cn + atom, qj, response * reference[ish])?;
                    }
                }
            }
        }
        // Directed cubic E3 = sum_ij Gamma_i * tau_ij * qi^2*qj / 3.
        // Reuse the source radial/hardness derivatives, including onsite and
        // translated same-atom hardness terms. There is no explicit TB4
        // nuclear term: its shell parameters are geometry independent.
        for ish in 0..basis.nsh {
            let iat = basis.sh2at[ish];
            let ui = hardness[ish];
            let weight = self.third_order.shell_hubbard_derivatives[ish] / 3.0;
            for jsh in 0..basis.nsh {
                let jat = basis.sh2at[jsh];
                let uj = hardness[jsh];
                let mut gradient = [0.0; 3];
                let mut dui = 0.0;
                let mut duj = 0.0;
                for translation in self.translations.rows() {
                    let vec = [
                        structure.positions[iat].x - structure.positions[jat].x - translation[0],
                        structure.positions[iat].y - structure.positions[jat].y - translation[1],
                        structure.positions[iat].z - structure.positions[jat].z - translation[2],
                    ];
                    let r2 = vec.iter().map(|v| v * v).sum::<f64>();
                    if r2 <= 1.0e-24 {
                        if iat == jat {
                            dui += gxtb_tb3_onsite_tau_derivative_lhs(ui, uj);
                            duj += gxtb_tb3_onsite_tau_derivative_rhs(ui, uj);
                        }
                        continue;
                    }
                    let r = r2.sqrt();
                    if iat != jat {
                        let radial = gxtb_tb3_offsite_tau_radial_derivative_over_r(ui, uj, r);
                        for axis in 0..3 { gradient[axis] += radial * vec[axis]; }
                    }
                    dui += gxtb_tb3_offsite_tau_hardness_derivative_lhs(ui, uj, r);
                    duj += gxtb_tb3_offsite_tau_hardness_derivative_rhs(ui, uj, r);
                }
                let left = sources.squared_shell_charge + ish;
                let right = sources.shell_charge + jsh;
                for axis in 0..3 {
                    builder.add(rows.pre_gradient + 3 * iat + axis, left, right, weight * gradient[axis])?;
                    builder.add(rows.pre_gradient + 3 * jat + axis, left, right, -weight * gradient[axis])?;
                }
                builder.add(rows.pre_cn + iat, left, right, weight * dui * hardness_cn[ish])?;
                builder.add(rows.pre_cn + jat, left, right, weight * duj * hardness_cn[jsh])?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use mctc::io::{Lattice, PeriodicBoundary};
    use nalgebra::{Matrix3, Point3};

    #[test]
    fn resident_response_tb_matches_live_analytic_owner() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.1, -0.2, 0.3), Point3::new(1.61, 0.14, -0.05)],
        ).unwrap().with_lattice(Lattice::new(Matrix3::new(8.0, 0.2, 0.0, 0.0, 8.5, 0.1, 0.0, 0.0, 9.0)), PeriodicBoundary::Bulk);
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let cn = [0.35, 0.42];
        let translations = crate::xtb::gxtb::model::gxtb_lattice_translations(&structure, 12.0).unwrap();
        let mut tb = Expansion::from_gxtb_tables_with_translations(&structure, &basis, &cn, translations.view()).unwrap();
        let sources = Sources::new(basis.nao(), basis.nsh, structure.natoms, 0).unwrap();
        let rows = Rows::new(structure.natoms).unwrap();
        let mut builder = Builder::new(sources.len, rows.len).unwrap();
        tb.add_periodic_resident_response(&structure, &basis, &cn, sources, rows, &mut builder).unwrap();
        let program = builder.finish().unwrap();
        let dcn = Array3::from_shape_fn((3, 2, 2), |(axis, moved, atom)| {
            (if moved == 0 { 1.0 } else { -1.0 }) * (1 + axis + atom) as f64 * 0.03
        });
        let lattice = Array3::zeros((3, 3, 2));
        for charge_scale in [0.17, -0.31, 0.53] {
            let qsh = Array1::from_shape_fn(basis.nsh, |i| charge_scale * (1.0 - 0.63 * i as f64));
            let qat = Array1::from_shape_fn(2, |atom| {
                (basis.ish_at[atom]..basis.ish_at[atom] + basis.nsh_at[atom]).map(|s| qsh[s]).sum::<f64>()
            });
            let reference = tb.fixed_charge_explicit_gradient_with_cn_lattice_derivatives(
                &structure, &basis, &cn, dcn.view(), lattice.view(), qat.view(), qsh.view(),
            ).unwrap();
            let mut values = vec![0.0; sources.len];
            values[0] = 1.0;
            for ish in 0..basis.nsh {
                values[sources.shell_charge + ish] = qsh[ish];
                values[sources.squared_shell_charge + ish] = qsh[ish] * qsh[ish];
                values[sources.switched_shell_charge + ish] = qsh[ish] * gxtb_tb1_discontinuity_switch(qat[basis.sh2at[ish]]);
            }
            let actual = program.evaluate(&values);
            let mut maximum = 0.0_f64;
            for atom in 0..2 {
                for axis in 0..3 {
                    let gradient = actual[rows.pre_gradient + 3 * atom + axis]
                        + (0..2).map(|source| actual[rows.pre_cn + source] * dcn[[axis, atom, source]]).sum::<f64>();
                    maximum = maximum.max((gradient - reference.total[[atom, axis]]).abs());
                }
            }
            assert!(reference.total.iter().any(|g| g.abs() > 1.0e-5));
            assert!(maximum < 2.0e-12, "TB geometry lowering mismatch: {maximum:e}");
        }
    }
}
