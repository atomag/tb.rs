use super::super::kernel::handoff::gxtb_get_kfock_scalar_response_from_prepared_products;
use super::*;
use crate::xtb::gxtb::orbital_response::NuclearEnergyTerm;
use crate::xtb::qvszp::{molecular_metric_curvature, MolecularBasisDerivatives};

impl Fock {
    /// Differentiate the released finite get_kfock scalar at fixed AO density.
    /// With frozen fields, the staged products are quadratic in S. The
    /// scalar is linear in gamma, BO damping, and the affine get_gons fields.
    pub(crate) fn molecular_curvature(
        &mut self,
        input: DenseFockInput<'_>,
        moving: &MolecularBasisDerivatives,
        overlap_first: &[Array2<Real>],
    ) -> Result<NuclearEnergyTerm> {
        if input.structure.periodic != PeriodicBoundary::None
            || !self.uses_combined_exchange_topology()
            || self.local_response.is_some()
        {
            return Err(Error::UnsupportedProperty(
                "molecular curvature requires the released combined exchange without local corrections"
                    .into(),
            ));
        }
        let scale = self.term_weights.combined_exchange;
        let energy = scale * kfock_hadamard_energy(self.kfock_mut(), input, scale)?;
        let kfock = self
            .kfock_mut()
            .ok_or_else(|| Error::InvalidInput("missing combined exchange fields".into()))?;
        let prepared = kfock_gradient_intermediates_for_input(kfock, input)?;
        let fields = kfock
            .live_cache_fields
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("missing live combined exchange fields".into()))?;
        let spin_scale = gxtb_get_kfock_spin_scale(input.nspin)?;
        let basis = input.basis;

        let mut overlap_adjoint =
            -kfock_overlap_handoff_adjoint_for_compact_input(input, scale, &prepared)?;
        let mut shell_adjoint = Array1::zeros(basis.nsh);
        for (density, spin) in input.density.iter().zip(&prepared) {
            shell_adjoint += &gxtb_get_kfock_scalar_response_from_prepared_products(
                basis,
                density.view(),
                spin.overlap_density(),
                spin.half_overlap_density_overlap.view(),
                fields,
                scale * spin_scale,
            )?;
        }
        for ((mu, nu), value) in overlap_adjoint.indexed_iter_mut() {
            let total_density: Real = input.density.iter().map(|p| p[[nu, mu]]).sum();
            *value -= total_density * shell_adjoint[basis.ao2sh[nu]];
        }
        let dof = overlap_first.len();
        let mut gradient = Array1::from_iter(
            overlap_first
                .iter()
                .map(|tangent| inner(overlap_adjoint.view(), tangent.view())),
        );
        let mut hessian =
            molecular_metric_curvature(input.structure, basis, moving, &overlap_adjoint)?;
        let explicit = kfock_explicit_source_adjoints_for_compact_input(input, scale, &prepared)?;
        let pairs = radial_curvature(input, &explicit, &mut gradient, &mut hessian)?;
        let table = kfock
            .parameter_table
            .as_ref()
            .expect("prepared exchange table");
        let local = kfock
            .local_correction_scales
            .as_ref()
            .expect("prepared exchange damping");
        let rotational = kfock
            .live_rotational_shell_scales
            .as_ref()
            .expect("prepared rotational exchange");
        let zero = Array2::zeros(input.overlap.dim());
        let mut mixed = Array2::<Real>::zeros((dof, dof));
        let adjoint_scale = -0.25 * scale * spin_scale;
        for (x, sx) in overlap_first.iter().enumerate() {
            let mut gamma_x = Array2::zeros((basis.nsh, basis.nsh));
            let mut bo_x = Array2::zeros(local.atom_bond_order_damping_matrix.dim());
            let atom = x / 3;
            for pair in &pairs {
                let sign = Real::from(atom == pair.i) - Real::from(atom == pair.j);
                if sign == 0.0 {
                    continue;
                }
                let factor = sign * pair.unit[x % 3];
                bo_x[[pair.i, pair.j]] = factor * pair.bo_first;
                bo_x[[pair.j, pair.i]] = factor * pair.bo_first;
                for ((a, b), radial) in pair.gamma_first.indexed_iter() {
                    let (a, b) = (basis.ish_at[pair.i] + a, basis.ish_at[pair.j] + b);
                    gamma_x[[a, b]] = factor * radial;
                    gamma_x[[b, a]] = factor * radial;
                }
            }
            let qx = gxtb_kfock_charge_shell_overlap_directional_derivative(input, sx.view())?;
            let fields_x =
                prepare_gxtb_kfock_live_cache_directional_derivatives(basis, fields, qx.view())?;
            for (density, spin) in input.density.iter().zip(&prepared) {
                let density = density.view();
                // A Cartesian tangent can couple the exact blocks at the reference.
                let blocks = GxtbExactAoBlocks::from_joint_support(density, sx.view())?;
                let ps_x = blocks.product(density, sx.view())?;
                let mut first = gxtb_kfock_overlap_density_source_from_prepared_fields_in_blocks(
                    basis,
                    ps_x.t(),
                    ps_x.view(),
                    table,
                    local,
                    fields,
                    rotational.view(),
                    PeriodicBoundary::None,
                    &blocks,
                )?;
                first += &blocks.product(sx.view(), spin.density_hadamard_source.view())?;
                let onsite = kfock_onsite_overlap_column(
                    basis,
                    ps_x.view(),
                    fields.charge_scaled_lambda.view(),
                )?;
                let held = kfock_lower_overlap_handoff(
                    &blocks,
                    density,
                    ps_x.view(),
                    first.view(),
                    spin.onsite_fx_density_column.view(),
                    onsite.view(),
                    adjoint_scale,
                )?;

                let mut first = gxtb_kfock_overlap_density_source_directional_derivative(
                    basis,
                    spin.overlap_density(),
                    spin.density_overlap.view(),
                    zero.view(),
                    zero.view(),
                    bo_x.view(),
                    table,
                    gamma_x.view(),
                    local,
                    fields,
                    rotational.view(),
                    Some(&fields_x),
                )?;
                let product = gxtb_kfock_invariant_product_source_directional_derivative(
                    basis,
                    density,
                    None,
                    table,
                    gamma_x.view(),
                    fields,
                    rotational.view(),
                    Some(&fields_x),
                )?;
                first += &spin
                    .exact_blocks
                    .product(input.overlap.view(), product.view())?;
                let onsite_p =
                    kfock_onsite_overlap_column(basis, density, fields_x.lambda_cache.view())?;
                let onsite_ps = kfock_onsite_overlap_column(
                    basis,
                    spin.density_overlap.view(),
                    fields_x.lambda_cache.view(),
                )?;
                let live = kfock_lower_overlap_handoff(
                    &spin.exact_blocks,
                    density,
                    spin.density_overlap.view(),
                    first.view(),
                    onsite_p.view(),
                    onsite_ps.view(),
                    adjoint_scale,
                )?;
                for (y, sy) in overlap_first.iter().enumerate() {
                    hessian[[y, x]] += inner(sy.view(), held.view());
                    mixed[[y, x]] += inner(sy.view(), live.view());
                }
            }
        }
        hessian += &(&mixed + &mixed.t());
        if !energy.is_finite()
            || gradient
                .iter()
                .chain(hessian.iter())
                .any(|x| !x.is_finite())
        {
            return Err(Error::Numerical(
                "nonfinite molecular combined exchange curvature".into(),
            ));
        }
        Ok(NuclearEnergyTerm {
            energy,
            gradient,
            hessian,
        })
    }
}

fn inner(a: ArrayView2<'_, Real>, b: ArrayView2<'_, Real>) -> Real {
    a.iter().zip(b.iter()).map(|(a, b)| a * b).sum()
}

struct RadialPair {
    i: usize,
    j: usize,
    unit: [Real; 3],
    gamma_first: Array2<Real>,
    bo_first: Real,
}

fn radial_curvature(
    input: DenseFockInput<'_>,
    explicit: &GxtbKfockExplicitSourceAdjoints,
    gradient: &mut Array1<Real>,
    hessian: &mut Array2<Real>,
) -> Result<Vec<RadialPair>> {
    let basis = input.basis;
    let nat = input.structure.natoms;
    let setup = MolecularExchangeParameters::new(input)?;
    let kernel = mulliken::Kernel::gxtb_2025_defaults();
    let mut pairs = Vec::new();
    for i in 1..nat {
        for j in 0..i {
            let vector = input.structure.positions[i] - input.structure.positions[j];
            let distance = vector.norm();
            if distance <= 1.0e-12 {
                return Err(Error::InvalidInput(
                    "coincident centers in molecular exchange curvature".into(),
                ));
            }
            let unit: [Real; 3] = (vector / distance).into();
            let [bo_first, bo_second] = gxtb_bocorr_damping_radial_derivatives(
                nat,
                i,
                j,
                distance,
                setup.reference_distances.view(),
                setup.pair_strength.view(),
                setup.pair_radius.view(),
            )?;
            let bo_weight =
                explicit.atom_bond_order_damping[[i, j]] + explicit.atom_bond_order_damping[[j, i]];
            let mut radial_first = bo_weight * bo_first;
            let mut radial_second = bo_weight * bo_second;
            let mut gamma_first = Array2::zeros((basis.nsh_at[i], basis.nsh_at[j]));
            for ((a, b), first) in gamma_first.indexed_iter_mut() {
                let (a, b) = (basis.ish_at[i] + a, basis.ish_at[j] + b);
                let hardness = setup.effective_hardness(basis, a, b)?;
                let reference = setup.reference_distances[[i, j]];
                *first = mfx_screened_gamma_radial_derivative_from_effective_hardness(
                    distance, reference, hardness, kernel,
                )?;
                let second = mfx_screened_gamma_radial_second_derivative_from_effective_hardness(
                    distance, reference, hardness, kernel,
                )?;
                let a = basis.iao_sh[a]..basis.iao_sh[a] + basis.nao_sh[a];
                let b = basis.iao_sh[b]..basis.iao_sh[b] + basis.nao_sh[b];
                let weight = explicit.gamma.slice(s![a.clone(), b.clone()]).sum()
                    + explicit.gamma.slice(s![b, a]).sum();
                radial_first += weight * *first;
                radial_second += weight * second;
            }
            let transverse = radial_first / distance;
            for a in 0..3 {
                gradient[3 * i + a] += radial_first * unit[a];
                gradient[3 * j + a] -= radial_first * unit[a];
                for b in 0..3 {
                    let value = transverse * Real::from(a == b)
                        + (radial_second - transverse) * unit[a] * unit[b];
                    hessian[[3 * i + a, 3 * i + b]] += value;
                    hessian[[3 * j + a, 3 * j + b]] += value;
                    hessian[[3 * i + a, 3 * j + b]] -= value;
                    hessian[[3 * j + a, 3 * i + b]] -= value;
                }
            }
            pairs.push(RadialPair {
                i,
                j,
                unit,
                gamma_first,
                bo_first,
            });
        }
    }
    Ok(pairs)
}
