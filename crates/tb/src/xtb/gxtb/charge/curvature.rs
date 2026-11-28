use super::*;
use crate::coulomb::shell::ShellPairCurvature;
use crate::xtb::gxtb::orbital_response::NuclearEnergyTerm;
use mctc::hyperdual::HyperDual;

impl ScreenedCoulombCache {
    /// Differentiate the quadratic shell energy and its fixed reference term.
    ///
    /// The CN and shell charge derivatives use atom-major Cartesian axes.
    /// For fixed charges, supply zero charge derivatives. The lattice is fixed.
    pub fn cartesian_curvature(
        &self,
        model: &SecondOrder,
        structure: &Structure,
        basis: &BasisSet,
        cn: &[Real],
        cn_first: ArrayView2<'_, Real>,
        cn_second: ArrayView3<'_, Real>,
        charges: ArrayView1<'_, Real>,
        charge_first: ArrayView2<'_, Real>,
        charge_second: ArrayView3<'_, Real>,
        reference: ArrayView1<'_, Real>,
    ) -> Result<NuclearEnergyTerm> {
        validate_gxtb_shell_tb_inputs("Cartesian curvature", structure, basis, cn)?;
        if reference.len() != basis.nsh || self.amat().dim() != (basis.nsh, basis.nsh) {
            return Err(Error::InvalidInput(
                "invalid shell Coulomb Cartesian curvature dimensions".into(),
            ));
        }
        let pairs =
            self.inner
                .shell_pair_curvatures(model.effective_coulomb(), structure, basis)?;
        contract_pairs(
            model,
            structure,
            basis,
            cn,
            cn_first,
            cn_second,
            charges,
            charge_first,
            charge_second,
            |[s, t], [i, j], [x, y], [qs, qt], h| {
                let gamma = h.recip();
                let kernel = pairs[s * (s + 1) / 2 + t].project(i, j, x, y, gamma);
                let offsite = if i == j { kernel - gamma } else { kernel };
                kernel * qs * qt + offsite * (qs * reference[t] + qt * reference[s])
            },
        )
    }
}

impl ThirdOrder {
    /// Differentiate the released cubic shell interaction at fixed lattice.
    ///
    /// Use the translation support of the energy model. The CN and shell
    /// charge derivatives use atom-major Cartesian axes.
    pub fn cartesian_curvature(
        &self,
        model: &SecondOrder,
        structure: &Structure,
        basis: &BasisSet,
        translations: ArrayView2<'_, Real>,
        cn: &[Real],
        cn_first: ArrayView2<'_, Real>,
        cn_second: ArrayView3<'_, Real>,
        charges: ArrayView1<'_, Real>,
        charge_first: ArrayView2<'_, Real>,
        charge_second: ArrayView3<'_, Real>,
    ) -> Result<NuclearEnergyTerm> {
        validate_gxtb_shell_tb_inputs("Cartesian curvature", structure, basis, cn)?;
        validate_tb3_translations(translations)?;
        validate_tb3_shell_charges(self, basis, charges)?;
        let pairs = self.tau_curvatures(model, structure, basis, translations)?;
        contract_pairs(
            model,
            structure,
            basis,
            cn,
            cn_first,
            cn_second,
            charges,
            charge_first,
            charge_second,
            |[s, t], [i, j], [x, y], [qs, qt], h| {
                let tau = pairs[s * (s + 1) / 2 + t].project(i, j, x, y, h);
                qs * qt
                    * tau
                    * (qs * self.shell_hubbard_derivatives[s]
                        + qt * self.shell_hubbard_derivatives[t])
                    * (1.0 / 3.0)
            },
        )
    }

    fn tau_curvatures(
        &self,
        model: &SecondOrder,
        structure: &Structure,
        basis: &BasisSet,
        translations: ArrayView2<'_, Real>,
    ) -> Result<Vec<ShellPairCurvature>> {
        let zero = Array2::zeros((1, 3));
        let translations = if translations.nrows() == 0 {
            zero.view()
        } else {
            translations
        };
        let ns = basis.nsh;
        let mut pairs = vec![ShellPairCurvature::default(); ns * (ns + 1) / 2];
        let mut images = Vec::with_capacity(translations.nrows());
        for i in 0..structure.natoms {
            for j in 0..=i {
                let delta = structure.positions[i] - structure.positions[j];
                images.clear();
                for image in translations.rows() {
                    let vector = delta - nalgebra::Vector3::new(image[0], image[1], image[2]);
                    let distance = vector.norm();
                    images.push((vector.into(), distance));
                }
                for a in 0..basis.nsh_at[i] {
                    let s = basis.ish_at[i] + a;
                    let end = if i == j { a + 1 } else { basis.nsh_at[j] };
                    for b in 0..end {
                        let t = basis.ish_at[j] + b;
                        let h = 0.5
                            * (model.shell_hardness[[a, i]].recip()
                                + model.shell_hardness[[b, j]].recip());
                        let inverse_h = h.recip();
                        let pair = &mut pairs[s * (s + 1) / 2 + t];
                        for &(vector, r) in &images {
                            if r <= 1.0e-12 {
                                if i != j {
                                    return Err(Error::InvalidInput(
                                        "coincident TB3 shell curvature centers".into(),
                                    ));
                                }
                                let tau = -GXTB_TB3_SCREENING_EXPONENT / (h * h);
                                pair.add_parameter(-2.0 * tau / h, 6.0 * tau / (h * h));
                                continue;
                            }
                            // Seed derivatives with respect to the scaled radius h r.
                            let tau = gxtb_tb3_tau_from_inverse_average(
                                HyperDual::constant(h),
                                HyperDual {
                                    x: inverse_h,
                                    y: inverse_h,
                                    ..HyperDual::constant(r)
                                },
                            );
                            pair.add_parameter(tau.x * r, tau.xy * r * r);
                            if i != j {
                                pair.add_radial(
                                    vector,
                                    r,
                                    1.0,
                                    tau.x * h,
                                    tau.xy * h * h,
                                    tau.xy * h * r + tau.x,
                                );
                            }
                        }
                        pair.value = self.tau_matrix[[s, t]];
                    }
                }
            }
        }
        Ok(pairs)
    }
}

fn contract_pairs(
    model: &SecondOrder,
    structure: &Structure,
    basis: &BasisSet,
    cn: &[Real],
    cn_first: ArrayView2<'_, Real>,
    cn_second: ArrayView3<'_, Real>,
    charges: ArrayView1<'_, Real>,
    charge_first: ArrayView2<'_, Real>,
    charge_second: ArrayView3<'_, Real>,
    pair_energy: impl Fn([usize; 2], [usize; 2], [usize; 2], [HyperDual; 2], HyperDual) -> HyperDual,
) -> Result<NuclearEnergyTerm> {
    let n = structure.natoms;
    let d = 3 * n;
    let ns = basis.nsh;
    if cn_first.dim() != (n, d)
        || cn_second.dim() != (n, d, d)
        || charges.len() != ns
        || charge_first.dim() != (ns, d)
        || charge_second.dim() != (ns, d, d)
    {
        return Err(Error::InvalidInput(
            "invalid shell Cartesian curvature dimensions".into(),
        ));
    }
    let hardness = (0..ns)
        .map(|s| {
            let i = basis.sh2at[s];
            let local = s - basis.ish_at[i];
            let z = structure.elements[i].atomic_number() as usize;
            let first = required_gxtb_tb2_shell_hardness_cn_derivative(z, local, cn[i])?;
            let second = -0.5 * first / (cn[i] + GXTB_TB2_CN_SQRT_EPS);
            Ok([model.shell_hardness[[local, i]], first, second])
        })
        .collect::<Result<Vec<_>>>()?;

    let mut result = NuclearEnergyTerm {
        energy: 0.0,
        gradient: Array1::zeros(d),
        hessian: Array2::zeros((d, d)),
    };
    let mut charge = vec![HyperDual::default(); ns];
    let mut inverse = vec![HyperDual::default(); ns];
    for x in 0..d {
        for y in 0..=x {
            for (s, &[value, first, second]) in hardness.iter().enumerate() {
                let i = basis.sh2at[s];
                inverse[s] = HyperDual {
                    value: cn[i],
                    x: cn_first[[i, x]],
                    y: cn_first[[i, y]],
                    xy: cn_second[[i, x, y]],
                }
                .compose(value, first, second)
                .recip();
                charge[s] = HyperDual {
                    value: charges[s],
                    x: charge_first[[s, x]],
                    y: charge_first[[s, y]],
                    xy: charge_second[[s, x, y]],
                };
            }
            let mut energy = HyperDual::default();
            for s in 0..ns {
                let i = basis.sh2at[s];
                for t in 0..=s {
                    let j = basis.sh2at[t];
                    let multiplicity = if s == t { 0.5 } else { 1.0 };
                    let h = (inverse[s] + inverse[t]) * 0.5;
                    energy = energy
                        + pair_energy([s, t], [i, j], [x, y], [charge[s], charge[t]], h)
                            * multiplicity;
                }
            }
            if !energy.value.is_finite() || !energy.x.is_finite() || !energy.xy.is_finite() {
                return Err(Error::Numerical(
                    "nonfinite shell Cartesian curvature".into(),
                ));
            }
            result.energy = energy.value;
            result.gradient[x] = energy.x;
            result.hessian[[x, y]] = energy.xy;
            result.hessian[[y, x]] = energy.xy;
        }
    }
    Ok(result)
}
