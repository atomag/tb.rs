use super::*;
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
        let n = structure.natoms;
        let d = 3 * n;
        let ns = basis.nsh;
        if cn.len() != n
            || cn_first.dim() != (n, d)
            || cn_second.dim() != (n, d, d)
            || charges.len() != ns
            || charge_first.dim() != (ns, d)
            || charge_second.dim() != (ns, d, d)
            || reference.len() != ns
            || self.amat().dim() != (ns, ns)
        {
            return Err(Error::InvalidInput(
                "invalid shell Coulomb Cartesian curvature dimensions".into(),
            ));
        }
        let pairs =
            self.inner
                .shell_pair_curvatures(model.effective_coulomb(), structure, basis)?;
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
                        let gamma = ((inverse[s] + inverse[t]) * 0.5).recip();
                        let kernel = pairs[s * (s + 1) / 2 + t].project(i, j, x, y, gamma);
                        let offsite = if i == j { kernel - gamma } else { kernel };
                        energy = energy
                            + (kernel * charge[s] * charge[t]
                                + offsite * (charge[s] * reference[t] + charge[t] * reference[s]))
                                * multiplicity;
                    }
                }
                if !energy.value.is_finite() || !energy.x.is_finite() || !energy.xy.is_finite() {
                    return Err(Error::Numerical("nonfinite shell Coulomb curvature".into()));
                }
                result.energy = energy.value;
                result.gradient[x] = energy.x;
                result.hessian[[x, y]] = energy.xy;
                result.hessian[[y, x]] = energy.xy;
            }
        }
        Ok(result)
    }
}
