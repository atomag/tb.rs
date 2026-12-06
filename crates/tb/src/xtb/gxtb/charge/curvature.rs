use super::*;
use crate::xtb::gxtb::calculation::RamanWeights;
use crate::coulomb::shell::ShellPairCurvature;
use crate::xtb::gxtb::orbital_response::NuclearEnergyTerm;
use mctc::hyperdual::HyperDual;
use ndarray::s;

pub(crate) struct ShellPairResponse {
    pub term: NuclearEnergyTerm,
    pub potential: Array1<Real>,
    pub potential_first: Array2<Real>,
    pub potential_kernel: Array2<Real>,
}

fn add_charge_curvature(
    weight: ArrayView1<'_, Real>,
    charge_second: ArrayView3<'_, Real>,
    hessian: &mut Array2<Real>,
) -> Result<()> {
    let (d, _) = hessian.dim();
    if charge_second.dim() != (weight.len(), d, d) {
        return Err(Error::InvalidInput("invalid shell charge curvature dimensions".into()));
    }
    for (&value, curvature) in weight.iter().zip(charge_second.outer_iter()) {
        hessian.scaled_add(value, &curvature);
    }
    Ok(())
}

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
        Ok(self.cartesian_response(
            model, structure, basis, cn, cn_first, charges, charge_first, reference, None, true,
            |weight, hessian| add_charge_curvature(weight, cn_second, hessian),
            |weight, hessian| add_charge_curvature(weight, charge_second, hessian),
        )?.term)
    }

    pub(in crate::xtb::gxtb) fn cartesian_response(
        &self,
        model: &SecondOrder,
        structure: &Structure,
        basis: &BasisSet,
        cn: &[Real],
        cn_first: ArrayView2<'_, Real>,
        charges: ArrayView1<'_, Real>,
        charge_first: ArrayView2<'_, Real>,
        reference: ArrayView1<'_, Real>,
        raman: Option<&mut RamanWeights>,
        hessian_requested: bool,
        cn_curvature: impl FnOnce(ArrayView1<'_, Real>, &mut Array2<Real>) -> Result<()>,
        charge_curvature: impl FnOnce(ArrayView1<'_, Real>, &mut Array2<Real>) -> Result<()>,
    ) -> Result<ShellPairResponse> {
        validate_gxtb_shell_tb_inputs("Cartesian curvature", structure, basis, cn)?;
        if reference.len() != basis.nsh || self.amat().dim() != (basis.nsh, basis.nsh) {
            return Err(Error::InvalidInput(
                "invalid shell Coulomb Cartesian curvature dimensions".into(),
            ));
        }
        let pairs =
            self.inner
                .shell_pair_curvatures(model.effective_coulomb(), structure, basis, hessian_requested)?;
        contract_pairs(
            model,
            structure,
            basis,
            cn,
            cn_first,
            charges,
            charge_first,
            cn_curvature,
            charge_curvature,
            raman, hessian_requested, None,
            |[s, t], [i, j], [x, y], [qs, qt], h| {
                let gamma = h.recip();
                let kernel = pairs[s * (s + 1) / 2 + t].project(i, j, x, y, gamma);
                let offsite = if i == j { kernel - gamma } else { kernel };
                (screened_pair_energy(kernel, qs, qt) + offsite * (qs * reference[t] + qt * reference[s]), kernel)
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
        Ok(self.cartesian_response(
            model, structure, basis, translations, cn, cn_first, charges, charge_first, None, true,
            |weight, hessian| add_charge_curvature(weight, cn_second, hessian),
            |weight, hessian| add_charge_curvature(weight, charge_second, hessian),
        )?.term)
    }

    pub(in crate::xtb::gxtb) fn cartesian_response(
        &self,
        model: &SecondOrder,
        structure: &Structure,
        basis: &BasisSet,
        translations: ArrayView2<'_, Real>,
        cn: &[Real],
        cn_first: ArrayView2<'_, Real>,
        charges: ArrayView1<'_, Real>,
        charge_first: ArrayView2<'_, Real>,
        raman: Option<&mut RamanWeights>,
        hessian_requested: bool,
        cn_curvature: impl FnOnce(ArrayView1<'_, Real>, &mut Array2<Real>) -> Result<()>,
        charge_curvature: impl FnOnce(ArrayView1<'_, Real>, &mut Array2<Real>) -> Result<()>,
    ) -> Result<ShellPairResponse> {
        validate_gxtb_shell_tb_inputs("Cartesian curvature", structure, basis, cn)?;
        validate_tb3_translations(translations)?;
        validate_tb3_shell_charges(self, basis, charges)?;
        let pairs = self.tau_curvatures(model, structure, basis, translations, hessian_requested)?;
        contract_pairs(
            model,
            structure,
            basis,
            cn,
            cn_first,
            charges,
            charge_first,
            cn_curvature,
            charge_curvature,
            raman, hessian_requested, Some(self.shell_hubbard_derivatives.view()),
            |[s, t], [i, j], [x, y], [qs, qt], h| {
                let tau = pairs[s * (s + 1) / 2 + t].project(i, j, x, y, h);
                (directed_cubic_energy(qs * qs, qt, self.shell_hubbard_derivatives[s], tau)
                    + directed_cubic_energy(qt * qt, qs, self.shell_hubbard_derivatives[t], tau), tau)
            },
        )
    }

    fn tau_curvatures(
        &self,
        model: &SecondOrder,
        structure: &Structure,
        basis: &BasisSet,
        translations: ArrayView2<'_, Real>,
        hessian_requested: bool,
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
                                    y: if hessian_requested { inverse_h } else { 0. },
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
                                    hessian_requested,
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
    charges: ArrayView1<'_, Real>,
    charge_first: ArrayView2<'_, Real>,
    cn_curvature: impl FnOnce(ArrayView1<'_, Real>, &mut Array2<Real>) -> Result<()>,
    charge_curvature: impl FnOnce(ArrayView1<'_, Real>, &mut Array2<Real>) -> Result<()>,
    mut raman: Option<&mut RamanWeights>,
    hessian_requested: bool,
    hubbard: Option<ArrayView1<'_, Real>>,
    pair_energy: impl Fn([usize; 2], [usize; 2], [usize; 2], [HyperDual; 2], HyperDual) -> (HyperDual,HyperDual),
) -> Result<ShellPairResponse> {
    let n = structure.natoms;
    let d = 3 * n;
    let ns = basis.nsh;
    if cn_first.dim() != (n, d)
        || charges.len() != ns
        || charge_first.dim() != (ns, d)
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

    // Accumulate each shell pair in relative Cartesian, CN, and charge coordinates.
    // Apply the dense Cartesian Jacobian once after the pair traversal.
    let extent = d + n + ns;
    let mut energy = 0.0;
    let mut first = Array1::<Real>::zeros(extent);
    let row_start = if hessian_requested { 0 } else { d + n };
    let mut second = Array2::<Real>::zeros((extent - row_start, extent));
    let mut cn_weights = raman.as_ref().map(|_| Array2::zeros((n,6)));
    for s in 0..ns {
        let i = basis.sh2at[s];
        for t in 0..=s {
            let j = basis.sh2at[t];
            let multiplicity = if s == t { 0.5 } else { 1.0 };
            let mut kernel_weights = [0.0; 6];
            let slots = |local| match local {
                0..=2 => [(3 * i + local, 1.0), (3 * j + local, -1.0)],
                3 => [(d + i, 1.0), (0, 0.0)],
                4 => [(d + j, 1.0), (0, 0.0)],
                5 => [(d + n + s, 1.0), (0, 0.0)],
                _ => [(d + n + t, 1.0), (0, 0.0)],
            };
            for x in 0..7 {
                // Geometry directions need only their slope for the explicit Raman weight.
                let first_y = if !hessian_requested && x < 5 { x } else { 0 };
                for y in first_y..=x {
                    let seed = |value, slot| HyperDual {
                        value,
                        x: Real::from(x == slot),
                        y: Real::from(y == slot),
                        xy: 0.0,
                    };
                    let inverse = |shell, atom, slot| {
                        let [value, first, second] = hardness[shell];
                        seed(cn[atom], slot).compose(value, first, second).recip()
                    };
                    let cartesian = |slot| if slot < 3 { 3 * i + slot } else { d };
                    let (value, kernel) = pair_energy(
                        [s, t],
                        [i, j],
                        [cartesian(x), cartesian(y)],
                        [seed(charges[s], 5), seed(charges[t], 6)],
                        (inverse(s, i, 3) + inverse(t, j, 4)) * 0.5,
                    );
                    let value = value * multiplicity;
                    if let Some(w) = raman.as_deref_mut() {
                        if x == 0 {
                            let field = w.states.each_ref().map(|v| [v.qsh[0][s], v.qsh[0][t]]);
                            let k = usize::from(hubbard.is_some());
                            let mut coefficients = [0.0; 2];
                            coefficients[k] = kernel.value;
                            let h = hubbard.map_or([0.0; 2], |v| [v[s],v[t]]);
                            let mut dq = [[0.0; 2]; 6];
                            let mut dg = [[0.0; 2]; 6];
                            tb_gxtb_scalar::tb23::gxtb_raman_tb23(&[charges[s],charges[t]],
                                &coefficients,&h,&field,&mut dq,&mut dg);
                            for lane in 0..6 {
                                w.shell[[s,lane]] += multiplicity * dq[lane][0];
                                w.shell[[t,lane]] += multiplicity * dq[lane][1];
                                kernel_weights[lane] = multiplicity * dg[lane][k];
                            }
                        }
                        if x == y && x < 5 {
                            for lane in 0..6 {
                                let g = kernel_weights[lane] * kernel.x;
                                if x < 3 {
                                    w.cartesian[[3*i+x,lane]] += g;
                                    w.cartesian[[3*j+x,lane]] -= g;
                                } else {
                                    cn_weights.as_mut().unwrap()[[if x == 3 {i} else {j},lane]] += g;
                                }
                            }
                        }
                    }
                    if x == 0 {
                        energy += value.value;
                    }
                    for (a, sa) in slots(x) {
                        if x == y {
                            first[a] += sa * value.x;
                        }
                        for (b, sb) in slots(y) {
                            let v = sa * sb * value.xy;
                            if a >= row_start { second[[a - row_start, b]] += v; }
                            if x != y && b >= row_start {
                                second[[b - row_start, a]] += v;
                            }
                        }
                    }
                }
            }
        }
    }
    if let (Some(w), Some(cn)) = (raman, cn_weights) {
        w.cartesian += &cn_first.t().dot(&cn);
    }
    let jacobian = Array2::from_shape_fn((extent, d), |(a, x)| {
        if a < d {
            Real::from(a == x)
        } else if a < d + n {
            cn_first[[a - d, x]]
        } else {
            charge_first[[a - d - n, x]]
        }
    });
    let mixed = second.dot(&jacobian);
    let potential = first.slice(s![d + n..]).to_owned();
    let (gradient, hessian) = if hessian_requested {
        let mut hessian = jacobian.t().dot(&mixed);
        cn_curvature(first.slice(s![d..d + n]), &mut hessian)?;
        charge_curvature(potential.view(), &mut hessian)?;
        (jacobian.t().dot(&first), hessian)
    } else {
        (Array1::zeros(0), Array2::zeros((0, 0)))
    };
    if !energy.is_finite() || gradient.iter().chain(&hessian).any(|v| !v.is_finite()) {
        return Err(Error::Numerical("nonfinite shell Cartesian curvature".into()));
    }
    Ok(ShellPairResponse {
        term: NuclearEnergyTerm { energy, gradient, hessian },
        potential,
        potential_first: mixed.slice(s![d + n - row_start.., ..]).to_owned(),
        potential_kernel: second.slice(s![d + n - row_start.., d + n..]).to_owned(),
    })
}
