use super::super::kernel::dense_fock::KfockResponseSources;
use super::super::kernel::handoff::{
    gxtb_get_kfock_scalar_response_from_prepared_products, kfock_shell_potential_tangent,
};
use super::super::periodic::truncated::{for_each_supported_pair, Radial, Truncation};
use super::*;
use crate::xtb::gxtb::orbital_response::NuclearEnergyTerm;
use crate::xtb::qvszp::{
    molecular_metric_curvature, MetricProductSupport, MetricTangents, MolecularBasisDerivatives,
};
use nalgebra::Vector3;

pub(crate) struct NuclearExchange {
    density: Vec<GxtbKfockDensityEvaluation>,
    shell_potential: Array1<Real>,
    radial: Vec<RadialPair>,
    atom_pairs: Vec<Vec<usize>>,
    overlap_support: MetricProductSupport,
    reference_overlap_support: Option<MetricProductSupport>,
    shell_charge_tangent: Array2<Real>,
    overlap_sources: Vec<Array2<Real>>,
    adjoint_scale: Real,
}

impl NuclearExchange {
    /// Differentiate the fixed-geometry cache with the reference fields intact.
    pub(crate) fn jacobian<const N: usize>(
        &self,
        owner: &mut Fock,
        input: DenseFockInput<'_>,
        density: &[Array2<Real>; N],
        charge: ArrayView1<'_, Real>,
    ) -> Result<[Array2<Real>; N]> {
        self.jacobian_with_products(owner, input, density, charge, std::array::from_fn(|_| None))
    }

    pub(crate) fn jacobian_panel<const N: usize>(
        &self,
        owner: &mut Fock,
        input: DenseFockInput<'_>,
        density: &[[Array2<Real>; N]],
        charge: &[ArrayView1<'_, Real>],
    ) -> Result<Vec<[Array2<Real>; N]>> {
        let Some(support) = &self.reference_overlap_support else {
            return density.iter().zip(charge)
                .map(|(p, &q)| self.jacobian(owner, input, p, q)).collect();
        };
        let nao = input.basis.nao;
        let width = density.len();
        let mut products: [Vec<(Array2<Real>, Array2<Real>)>; N] =
            std::array::from_fn(|_| Vec::with_capacity(width));
        let mut stacked = Array2::zeros((width * nao, nao));
        for (spin, tangent) in products.iter_mut().enumerate() {
            for (lane, channel) in density.iter().enumerate() {
                stacked.slice_mut(s![lane * nao..(lane + 1) * nao, ..]).assign(&channel[spin]);
            }
            let ps = support.right_product(stacked.view(), input.overlap.view())?;
            for lane in 0..width {
                let rows = lane * nao..(lane + 1) * nao;
                stacked.slice_mut(s![rows.clone(), ..]).assign(&ps.slice(s![rows, ..]).t());
            }
            let half = support.right_product(stacked.view(), input.overlap.view())?;
            for lane in 0..width {
                let rows = lane * nao..(lane + 1) * nao;
                tangent.push((ps.slice(s![rows.clone(), ..]).to_owned(),
                    &half.slice(s![rows, ..]) * 0.5));
            }
        }
        let mut products = products.map(Vec::into_iter);
        density.iter().zip(charge).map(|(p, &q)| {
            let products = std::array::from_fn(|spin| products[spin].next());
            self.jacobian_with_products(owner, input, p, q, products)
        }).collect()
    }

    fn jacobian_with_products<const N: usize>(
        &self,
        owner: &mut Fock,
        input: DenseFockInput<'_>,
        density: &[Array2<Real>; N],
        charge: ArrayView1<'_, Real>,
        products: [Option<(Array2<Real>, Array2<Real>)>; N],
    ) -> Result<[Array2<Real>; N]> {
        let basis = input.basis;
        let kfock = owner.kfock_mut().expect("prepared combined exchange");
        let fields = kfock.live_cache_fields.as_ref().ok_or_else(|| {
            Error::InvalidInput("missing live exchange response fields".into())
        })?;
        let fields_x = prepare_gxtb_kfock_live_cache_directional_derivatives(basis, fields, charge)?;
        let rotational = fields_x.rotational_shell_scales.as_slice().expect("owned shell scales");
        let mut handoff = Array1::zeros(basis.nsh);
        let mut fock = std::array::from_fn(|_| Array2::default((0, 0)));
        for (s, (((reference, prepared), tangent), products)) in input.density.iter()
            .zip(&self.density).zip(density).zip(products).enumerate()
        {
            let families = &prepared.onsite_ri_bo_sources.source_families;
            let sp = families.overlap_density_source.view();
            let sps = families.half_overlap_density_overlap_source.view();
            let blocks = kfock.exact_blocks_for_density(tangent.view(), input.overlap.view())?;
            let response = KfockResponseSources {
                reference: [reference.view(), sp, sps],
                onsite: &prepared.source_stage.onsite_fx_inputs,
                lambda: fields_x.lambda_cache.view(),
                rotational,
                overlap_support: self.reference_overlap_support.as_ref(),
                tangent_products: products,
            };
            let (cache, scalar) = kfock.production_cache_with_reference(
                input.structure, basis, input.overlap.view(), tangent.view(), N, Some(&blocks),
                Some(response),
            )?;
            handoff += &scalar;
            fock[s] = cache;
        }
        for matrix in &mut fock {
            for mu in 0..basis.nao {
                for nu in mu..basis.nao {
                    let weight = handoff[basis.ao2sh[mu]] + handoff[basis.ao2sh[nu]];
                    let value = matrix[[mu, nu]] - 0.5 * input.overlap[[mu, nu]] * weight;
                    matrix[[mu, nu]] = value;
                    matrix[[nu, mu]] = value;
                }
            }
        }
        Ok(fock)
    }

    /// Stream the full exchange Fock derivative, including its shell handoff.
    pub(crate) fn direction(
        &self,
        owner: &mut Fock,
        input: DenseFockInput<'_>,
        x: usize,
        sx: ArrayView2<'_, Real>,
    ) -> Result<Vec<Array2<Real>>> {
        let basis = input.basis;
        let kfock = owner.kfock_mut().expect("prepared combined exchange");
        let (atom, axis) = (x / 3, x % 3);
        let mut gamma = Array2::zeros((basis.nsh, basis.nsh));
        let mut bo = Array2::zeros((input.structure.natoms, input.structure.natoms));
        for &index in &self.atom_pairs[atom] {
            let pair = &self.radial[index];
            let sign = if atom == pair.i { 1.0 } else { -1.0 };
            let weight = sign * pair.unit[axis];
            bo[[pair.i, pair.j]] += weight * pair.bo_first;
            bo[[pair.j, pair.i]] += weight * pair.bo_first;
            for ((a, b), &derivative) in pair.gamma_first.indexed_iter() {
                let a = basis.ish_at[pair.i] + a;
                let b = basis.ish_at[pair.j] + b;
                let value = weight * derivative;
                gamma[[a, b]] += value;
                gamma[[b, a]] += value;
            }
        }
        let mut handoff = Array1::zeros(basis.nsh);
        let mut fock = Vec::with_capacity(input.nspin);
        for (p, prepared) in input.density.iter().zip(&self.density) {
            fock.push(live_qsh_kfock_directional_fock_products(
                kfock, input, p.view(), sx, KfockGammaDerivative::Shell(gamma.view()),
                bo.view(), true, None, Some(prepared),
                Some(KfockCartesianProducts {
                    atom,
                    metric: &self.overlap_support,
                    overlap: self.reference_overlap_support.as_ref(),
                    shell_charge: self.shell_charge_tangent.column(x),
                    shell_handoff: &mut handoff,
                }),
            )?);
        }
        for matrix in &mut fock {
            for ((mu, nu), v) in matrix.indexed_iter_mut() {
                let a = basis.ao2sh[mu];
                let b = basis.ao2sh[nu];
                *v -= 0.5 * (sx[[mu, nu]] * (self.shell_potential[a] + self.shell_potential[b])
                    + input.overlap[[mu, nu]] * (handoff[a] + handoff[b]));
            }
        }
        Ok(fock)
    }

    /// Apply the transpose of the explicit exchange Fock derivative.
    /// Differentiate the overlap and radial energy adjoints in the density direction.
    pub(crate) fn contract<const N: usize>(
        &self,
        owner: &mut Fock,
        input: DenseFockInput<'_>,
        density: &[Array2<Real>; N],
        charge: ArrayView1<'_, Real>,
        overlap_weight: &mut Array2<Real>,
    ) -> Result<Array1<Real>> {
        let basis = input.basis;
        let kfock = owner.kfock_mut().expect("prepared combined exchange");
        let blocks = density.iter().map(|p| {
            kfock.exact_blocks_for_density(p.view(), input.overlap.view())
        }).collect::<Result<Vec<_>>>()?;
        let fields = kfock.live_cache_fields.as_ref().expect("prepared exchange fields");
        let table = kfock.parameter_table.as_ref().expect("prepared exchange table");
        let local = kfock.local_correction_scales.as_ref().expect("prepared exchange damping");
        let rotational = kfock.live_rotational_shell_scales.as_ref().expect("prepared exchange scales");
        let fields_x = prepare_gxtb_kfock_live_cache_directional_derivatives(basis, fields, charge)?;
        let spin_scale = gxtb_get_kfock_spin_scale(N)?;
        let zero_gamma = Array2::zeros((basis.nsh, basis.nsh));
        let zero_bo = Array2::zeros((input.structure.natoms, input.structure.natoms));
        let mut gradient = Array1::zeros(3 * input.structure.natoms);
        let mut handoff = Array1::zeros(basis.nsh);
        for s in 0..N {
            let p = input.density[s].view();
            let dp = density[s].view();
            let prepared = &self.density[s];
            let ref_sources = &prepared.onsite_ri_bo_sources.source_families;
            let sp = ref_sources.overlap_density_source.view();
            let half = ref_sources.half_overlap_density_overlap_source.view();
            let (ps_x, half_x) = if let Some(support) = &self.reference_overlap_support {
                let ps_x = support.right_product(dp, input.overlap.view())?;
                let half_x = support.right_product(ps_x.t(), input.overlap.view())? * 0.5;
                (ps_x, half_x)
            } else {
                let ps_x = blocks[s].product(dp, input.overlap.view())?;
                let half_x = blocks[s].symmetric_product(ps_x.t(), input.overlap.view())? * 0.5;
                (ps_x, half_x)
            };
            let first = gxtb_kfock_overlap_density_source_directional_derivative(
                basis, sp, sp.t(), ps_x.t(), ps_x.view(), zero_bo.view(), table, zero_gamma.view(),
                local, fields, rotational.view(), Some(&fields_x),
            )?;
            let invariant = gxtb_kfock_invariant_product_source_directional_derivative(
                basis, p, Some(dp), table, zero_gamma.view(), fields, rotational.view(), Some(&fields_x),
            )?;
            let mut live = self.overlap_support.product(p, first.view())?;
            self.overlap_support.add_product(&mut live, sp.t(), invariant.view())?;
            let vectors = &prepared.source_stage.onsite_fx_vectors;
            let onsite_p = kfock_onsite_overlap_column(basis, dp, fields.charge_scaled_lambda.view())?
                + kfock_onsite_overlap_column(basis, p, fields_x.lambda_cache.view())?;
            let onsite_ps = kfock_onsite_overlap_column(
                basis, ps_x.view(), fields.charge_scaled_lambda.view(),
            )? + kfock_onsite_overlap_column(basis, sp.t(), fields_x.lambda_cache.view())?;
            *overlap_weight += &metric_overlap_handoff(
                &self.overlap_support, dp, ps_x.view(), self.overlap_sources[s].view(),
                vectors.onsite_fx_density_column.view(),
                vectors.onsite_fx_density_overlap_diagonal.view(), self.adjoint_scale,
            )?;
            *overlap_weight += &add_metric_overlap_columns(
                live, p, sp.t(), onsite_p.view(),
                onsite_ps.view(), self.adjoint_scale,
            );
            handoff += &kfock_shell_potential_tangent(
                basis, [p, sp, half], Some(dp), ps_x.t(), half_x.view(), fields, spin_scale,
            )?;

            for pair in &self.radial {
                let mut radial = 0.0;
                for ((a, b), &gamma) in pair.gamma_first.indexed_iter() {
                    let a = basis.ish_at[pair.i] + a;
                    let b = basis.ish_at[pair.j] + b;
                    let a = basis.iao_sh[a]..basis.iao_sh[a] + basis.nao_sh[a];
                    let b = basis.iao_sh[b]..basis.iao_sh[b] + basis.nao_sh[b];
                    for i in a {
                        for j in b.clone() {
                            let mixed = ps_x[[i, j]] * sp[[i, j]] + sp[[j, i]] * ps_x[[j, i]];
                            let sandwich = dp[[i, j]] * half[[i, j]] + p[[i, j]] * half_x[[i, j]];
                            radial += (2.0 * gamma - 8.0 * pair.bo_first) * mixed
                                + 4.0 * gamma * sandwich;
                        }
                    }
                }
                for (a, &unit) in pair.unit.iter().enumerate() {
                    let value = self.adjoint_scale * radial * unit;
                    gradient[3 * pair.i + a] += value;
                    gradient[3 * pair.j + a] -= value;
                }
            }
        }
        for ((i, j), weight) in overlap_weight.indexed_iter_mut() {
            let shell = basis.ao2sh[j];
            for (p, dp) in input.density.iter().zip(density) {
                *weight -= dp[[j, i]] * self.shell_potential[shell] + p[[j, i]] * handoff[shell];
            }
        }
        Ok(gradient)
    }
}

impl Fock {
    /// Differentiate the released get_kfock scalar at fixed AO density.
    /// With frozen fields, the staged products are quadratic in S. The
    /// scalar is linear in gamma, BO damping, and the affine get_gons fields.
    pub(crate) fn fixed_density_curvature(
        &mut self,
        input: DenseFockInput<'_>,
        moving: &MolecularBasisDerivatives,
        overlap_first: &MetricTangents,
    ) -> Result<(NuclearEnergyTerm, NuclearExchange)> {
        if !matches!(
            input.structure.periodic,
            PeriodicBoundary::None | PeriodicBoundary::Bulk
        ) || !self.uses_combined_exchange_topology()
            || self.local_response.is_some()
        {
            return Err(Error::UnsupportedProperty(
                "curvature requires the released combined exchange without local corrections"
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

        let dof = overlap_first.len();
        let adjoint_scale = -0.25 * scale * spin_scale;
        let metric_support = overlap_first.product_support(basis);
        let mut overlap_adjoint = Array2::zeros(input.overlap.dim());
        let mut overlap_sources = Vec::with_capacity(input.nspin);
        let mut shell_adjoint = Array1::zeros(basis.nsh);
        for (density, spin) in input.density.iter().zip(&prepared) {
            let source = &spin.overlap_density_hadamard_source
                + &spin.exact_blocks.product(input.overlap.view(), spin.density_hadamard_source.view())?;
            overlap_adjoint += &kfock_lower_overlap_handoff(
                &spin.exact_blocks, density.view(), spin.density_overlap.view(), source.view(),
                spin.onsite_fx_density_column.view(), spin.onsite_fx_density_overlap_diagonal.view(),
                adjoint_scale,
            )?;
            overlap_sources.push(source);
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
        let mut gradient = overlap_first.contract(overlap_adjoint.view());
        let mut hessian =
            molecular_metric_curvature(input.structure, basis, moving, &overlap_adjoint)?;
        let explicit = kfock_explicit_source_adjoints_for_compact_input(input, scale, &prepared)?;
        let pairs = radial_curvature(
            input,
            kfock.gamma_exchange_truncation,
            &explicit,
            &mut gradient,
            &mut hessian,
        )?;
        let mut atom_pairs = vec![Vec::new(); input.structure.natoms];
        for (index, pair) in pairs.iter().enumerate() {
            atom_pairs[pair.i].push(index);
            atom_pairs[pair.j].push(index);
        }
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
        let shell_charge_tangent = input.density.iter().take(input.nspin)
            .map(|p| overlap_first.shell_charge_derivatives(p.view(), basis.nsh))
            .reduce(|total, spin| total + spin)
            .expect("at least one exchange density channel");
        let mut mixed = Array2::<Real>::zeros((dof, dof));
        for x in 0..dof {
            let sx = overlap_first.direction(x);
            let atom = x / 3;
            let start = basis.ish_at[atom];
            let stop = start + basis.nsh_at[atom];
            let mut gamma_x = Array2::zeros((stop - start, basis.nsh));
            let mut bo_x = Array1::zeros(input.structure.natoms);
            for &index in &atom_pairs[atom] {
                let pair = &pairs[index];
                let (other, sign, gamma) = if atom == pair.i {
                    (pair.j, 1.0, pair.gamma_first.view())
                } else {
                    (pair.i, -1.0, pair.gamma_first.t())
                };
                let factor = sign * pair.unit[x % 3];
                bo_x[other] += factor * pair.bo_first;
                let col = basis.ish_at[other];
                gamma_x.slice_mut(s![.., col..col + basis.nsh_at[other]])
                    .scaled_add(factor, &gamma);
            }
            let fields_x = prepare_gxtb_kfock_live_cache_directional_derivatives(
                basis, fields, shell_charge_tangent.column(x),
            )?;
            for (density, spin) in input.density.iter().zip(&prepared) {
                let density = density.view();
                // A Cartesian tangent can couple the exact blocks at the reference.
                let blocks = spin.exact_blocks.merged_with_joint_support(density, sx.view())?;
                let ps_x = metric_support.right_product(density, sx.view())?;
                let first = gxtb_kfock_overlap_density_source_from_prepared_fields_in_blocks(
                    basis,
                    ps_x.t(),
                    ps_x.view(),
                    table,
                    local,
                    fields,
                    rotational.view(),
                    input.structure.periodic,
                    &blocks,
                )?;
                // Use P(S' I) = (P S')I and compute only the metric blocks.
                let mut held = metric_support.product(density, first.view())?;
                metric_support.add_product(
                    &mut held, ps_x.view(), spin.density_hadamard_source.view(),
                )?;
                let onsite = kfock_onsite_overlap_column(
                    basis,
                    ps_x.view(),
                    fields.charge_scaled_lambda.view(),
                )?;
                let held = contract_overlap_handoff(
                    overlap_first,
                    held.view(),
                    density,
                    ps_x.view(),
                    spin.onsite_fx_density_column.view(),
                    onsite.view(),
                    adjoint_scale,
                );

                let (first, product) = radial_source_tangents(
                    basis, start..stop, density, spin.overlap_density(),
                    gamma_x.view(), bo_x.view(), &fields_x,
                )?;
                // A radial tangent has offsite blocks only at the displaced
                // atom. The charge-field tangent adds the onsite blocks.
                let mut live = Array2::zeros(input.overlap.dim());
                add_radial_source_product(basis, atom, density, first.view(), &mut live)?;
                add_radial_source_product(
                    basis, atom, spin.density_overlap.view(), product.view(), &mut live,
                )?;
                let onsite_p =
                    kfock_onsite_overlap_column(basis, density, fields_x.lambda_cache.view())?;
                let onsite_ps = kfock_onsite_overlap_column(
                    basis,
                    spin.density_overlap.view(),
                    fields_x.lambda_cache.view(),
                )?;
                let live = contract_overlap_handoff(
                    overlap_first,
                    live.view(),
                    density,
                    spin.density_overlap.view(),
                    onsite_p.view(),
                    onsite_ps.view(),
                    adjoint_scale,
                );
                hessian.column_mut(x).scaled_add(1.0, &held);
                mixed.column_mut(x).scaled_add(1.0, &live);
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
                "nonfinite combined exchange curvature".into(),
            ));
        }
        let response = NuclearExchange {
            density: kfock_density_evaluations_for_input(kfock, input)?,
            shell_potential: shell_adjoint,
            radial: pairs,
            atom_pairs,
            overlap_support: metric_support,
            reference_overlap_support: MetricProductSupport::from_overlap(basis, input.overlap.view()),
            shell_charge_tangent,
            overlap_sources,
            adjoint_scale,
        };
        Ok((NuclearEnergyTerm { energy, gradient, hessian }, response))
    }
}

/// Evaluate the symmetrized weight at the overlap tangent blocks.
fn contract_overlap_handoff(
    metric: &MetricTangents,
    destination: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
    density_overlap: ArrayView2<'_, Real>,
    onsite_density: ArrayView1<'_, Real>,
    onsite_density_overlap: ArrayView1<'_, Real>,
    scale: Real,
) -> Array1<Real> {
    let entry = |i, j| {
        destination[[i, j]]
            + 0.5 * density[[i, j]] * onsite_density_overlap[j]
            + 0.5 * density_overlap[[i, j]] * onsite_density[j]
    };
    metric.contract_with(|i, j| scale * (entry(i, j) + entry(j, i)))
}

fn radial_source_tangents(
    basis: &BasisSet,
    shells: std::ops::Range<usize>,
    density: ArrayView2<'_, Real>,
    sp: ArrayView2<'_, Real>,
    gamma: ArrayView2<'_, Real>,
    bo: ArrayView1<'_, Real>,
    fields: &GxtbKfockLiveCacheDirectionalDerivatives,
) -> Result<(Array2<Real>, Array2<Real>)> {
    let mut first = Array2::zeros(density.dim());
    let mut product = Array2::zeros(density.dim());
    let screened = |value: Real| {
        if value.abs() < GXTB_ONSITE_RI_HADAMARD_ADD_THRESHOLD {
            0.0
        } else {
            value
        }
    };
    for (local, shell) in shells.enumerate() {
        let i = basis.iao_sh[shell]..basis.iao_sh[shell] + basis.nao_sh[shell];
        for (partner, &gamma) in gamma.row(local).iter().enumerate() {
            let j = basis.iao_sh[partner]..basis.iao_sh[partner] + basis.nao_sh[partner];
            let gamma = screened(gamma);
            let overlap_scale = gamma + screened(-4.0 * bo[basis.sh2at[partner]]);
            for (r, c) in [(i.clone(), j.clone()), (j, i.clone())] {
                first.slice_mut(s![r.clone(), c.clone()])
                    .scaled_add(overlap_scale, &sp.slice(s![r.clone(), c.clone()]));
                product.slice_mut(s![r.clone(), c.clone()])
                    .scaled_add(gamma, &density.slice(s![r, c]));
            }
        }
    }
    let rotational = fields.rotational_shell_scales.as_slice().expect("owned shell scales");
    for (target, lambda_source, rotational_source) in [
        (&mut first, sp.t(), sp),
        (&mut product, density, density),
    ] {
        gxtb_onsite_fx_onecenter_tensor_hadamard_add(
            target, lambda_source, basis, fields.lambda_cache.view(), 0.5,
        )?;
        gxtb_onsite_ri_hadamard_add(target, rotational_source, basis, rotational, -2.0)?;
    }
    Ok((first, product))
}

/// Multiply a source supported on the displaced row, column, and onsite blocks.
pub(super) fn add_radial_source_product(
    basis: &BasisSet,
    atom: usize,
    lhs: ArrayView2<'_, Real>,
    rhs: ArrayView2<'_, Real>,
    target: &mut Array2<Real>,
) -> Result<()> {
    let (start, end) = active_atom_ao_range(basis, atom)?;
    let (row, col) = (start..end, start..end);
    let error = |error: algebra::Error| Error::Linalg(error.to_string());
    algebra::blas::gemm_view(
        1.0, lhs.slice(s![.., row.clone()]), rhs.slice(s![row, ..]), 1.0, target.view_mut(),
    ).map_err(error)?;
    for neighbor in 0..basis.nsh_at.len() {
        if neighbor == atom {
            continue;
        }
        let (left, right) = active_atom_ao_range(basis, neighbor)?;
        let ao = left..right;
        algebra::blas::gemm_view(
            1.0, lhs.slice(s![.., ao.clone()]), rhs.slice(s![ao.clone(), ao.clone()]),
            1.0, target.slice_mut(s![.., ao]),
        ).map_err(error)?;
    }
    for rest in [0..start, end..basis.nao] {
        algebra::blas::gemm_view(
            1.0, lhs.slice(s![.., rest.clone()]), rhs.slice(s![rest, col.clone()]),
            1.0, target.slice_mut(s![.., col.clone()]),
        ).map_err(error)?;
    }
    Ok(())
}

/// The following overlap contraction reads only its local AO blocks.
/// Evaluate the dense product on that support before adding the onsite terms.
fn metric_overlap_handoff(
    support: &MetricProductSupport,
    density: ArrayView2<'_, Real>,
    density_overlap: ArrayView2<'_, Real>,
    first_destination: ArrayView2<'_, Real>,
    onsite_density: ArrayView1<'_, Real>,
    onsite_density_overlap: ArrayView1<'_, Real>,
    scale: Real,
) -> Result<Array2<Real>> {
    Ok(add_metric_overlap_columns(
        support.product(density, first_destination)?, density, density_overlap,
        onsite_density, onsite_density_overlap, scale,
    ))
}

fn add_metric_overlap_columns(
    mut destination: Array2<Real>,
    density: ArrayView2<'_, Real>,
    density_overlap: ArrayView2<'_, Real>,
    onsite_density: ArrayView1<'_, Real>,
    onsite_density_overlap: ArrayView1<'_, Real>,
    scale: Real,
) -> Array2<Real> {
    for ((i, j), value) in destination.indexed_iter_mut() {
        *value += 0.5 * density[[i, j]] * onsite_density_overlap[j]
            + 0.5 * density_overlap[[i, j]] * onsite_density[j];
    }
    (&destination + &destination.t()) * scale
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
    radii: Option<Truncation>,
    explicit: &GxtbKfockExplicitSourceAdjoints,
    gradient: &mut Array1<Real>,
    hessian: &mut Array2<Real>,
) -> Result<Vec<RadialPair>> {
    let basis = input.basis;
    let nat = input.structure.natoms;
    let mut pairs = Vec::new();
    let mut add_pair = |i: usize,
                        j: usize,
                        unit: Vector3<Real>,
                        distance: Real,
                        [bo_first, bo_second]: [Real; 2],
                        gamma: &dyn Fn(usize, usize) -> Result<[Real; 2]>| {
        let bo_weight =
            explicit.atom_bond_order_damping[[i, j]] + explicit.atom_bond_order_damping[[j, i]];
        let mut radial_first = bo_weight * bo_first;
        let mut radial_second = bo_weight * bo_second;
        let mut gamma_first = Array2::zeros((basis.nsh_at[i], basis.nsh_at[j]));
        for ((a, b), first) in gamma_first.indexed_iter_mut() {
            let (a, b) = (basis.ish_at[i] + a, basis.ish_at[j] + b);
            let [slope, second] = gamma(a, b)?;
            *first = slope;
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
            unit: unit.into(),
            gamma_first,
            bo_first,
        });
        Ok(())
    };
    if input.structure.periodic == PeriodicBoundary::Bulk {
        let radii = radii.ok_or_else(|| {
            Error::UnsupportedProperty("Gamma exchange curvature requires fixed radii".into())
        })?;
        for_each_supported_pair(
            input.structure,
            radii,
            |i, j, vector, distance, reference| {
                if i == j {
                    return Ok(());
                }
                // The Gamma BO matrix is zero in the released periodic dispatch.
                add_pair(i, j, vector / distance, distance, [0.0; 2], &|a, b| {
                    let hardness = periodic::pair_hardness(input.structure, basis, a, b, false)?;
                    let radial = Radial::new(radii, reference, hardness)?;
                    Ok([
                        radial.evaluate(distance)?.1,
                        radial.second_derivative(distance)?,
                    ])
                })
            },
        )?;
    } else {
        let setup = MolecularExchangeParameters::new(input)?;
        let kernel = mulliken::Kernel::gxtb_2025_defaults();
        for i in 1..nat {
            for j in 0..i {
                let vector = input.structure.positions[i] - input.structure.positions[j];
                let distance = vector.norm();
                if distance <= 1.0e-12 {
                    return Err(Error::InvalidInput(
                        "coincident centers in molecular exchange curvature".into(),
                    ));
                }
                let bo = gxtb_bocorr_damping_radial_derivatives(
                    nat,
                    i,
                    j,
                    distance,
                    setup.reference_distances.view(),
                    setup.pair_strength.view(),
                    setup.pair_radius.view(),
                )?;
                add_pair(i, j, vector / distance, distance, bo, &|a, b| {
                    let hardness = setup.effective_hardness(basis, a, b)?;
                    let reference = setup.reference_distances[[i, j]];
                    Ok([
                        mfx_screened_gamma_radial_derivative_from_effective_hardness(
                            distance, reference, hardness, kernel,
                        )?,
                        mfx_screened_gamma_radial_second_derivative_from_effective_hardness(
                            distance, reference, hardness, kernel,
                        )?,
                    ])
                })?;
            }
        }
    }
    Ok(pairs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::multicharge::eeqbc2025::Eeqbc2025PeriodicSolveInput;
    use crate::xtb::gxtb::Model;
    use crate::xtb::qvszp::{descriptor_response, metric_and_populations};
    use mctc::io::{Element, Lattice};
    use mctc::lattice::lattice_array;
    use nalgebra::{Matrix3, Point3};

    #[test]
    fn gamma_exchange_curvature_matches_the_scalar_and_analytical_gradient() {
        let mut structure = Structure::new(
            vec![Element::O, Element::H],
            vec![Point3::new(0.1, 0.3, 0.2), Point3::new(3.3, 1.5, 0.7)],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::new(10.0, 0.4, 0.2, 0.0, 11.2, 0.3, 0.0, 0.0, 12.3)),
            PeriodicBoundary::Bulk,
        );
        structure.positions[1] -= structure.lattice.as_ref().unwrap().vectors.column(0);
        let mut model = Model::from_gxtb_tables(&structure).unwrap();
        model.set_gamma_exchange_truncation(Some(Truncation::new(2.0, 4.5).unwrap()));
        let prepared = model
            .prepare_periodic_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .unwrap();
        let basis = &prepared.acp_basis;
        let lattice = lattice_array(structure.lattice.as_ref().unwrap());
        let descriptor_charge = model
            .eeqbc2025()
            .periodic_cartesian_charge_response(
                Eeqbc2025PeriodicSolveInput {
                    positions: prepared.state.positions(),
                    lattice: lattice.view(),
                    periodic: [true; 3],
                    external_potential: None,
                    total_charge: 0.0,
                },
                model.eeqbc2025_parameters(),
            )
            .unwrap();
        let [descriptors, _] = descriptor_response(
            &structure,
            prepared.state.translations(),
            &descriptor_charge,
        )
        .unwrap();
        let overlap = &prepared.scf_integrals.overlap;
        let density = [Array2::from_shape_fn(overlap.dim(), |(i, j)| {
            (1.0 + i.abs_diff(j) as Real).recip() * 0.27
        })];
        let metric = metric_and_populations(
            &structure,
            basis,
            &descriptors.into(),
            false,
            &Array2::zeros((basis.nao, basis.nao)),
            &density,
        )
        .unwrap();
        let moving = metric.basis_derivatives;
        let mut exchange = model
            .mfx_ofx_dense_fock_from_pre_scf_state_with_gxtb_defaults(
                &structure,
                basis,
                &prepared.state,
            )
            .unwrap();
        let state = model
            .fixed_density_wavefunction_from_density_channels(
                &structure,
                basis,
                &prepared.scf_integrals,
                &density,
            )
            .unwrap();
        let input = DenseFockInput {
            structure: &structure,
            basis,
            overlap,
            density: &density,
            nspin: 1,
            charge_shell_charges: Some(state.qsh[0].view()),
        };
        let (term, _) = exchange
            .fixed_density_curvature(input, &moving, &metric.first)
            .unwrap();
        let scalar = exchange.energy(input).unwrap();
        let split = exchange
            .kfock_derivative_split_for_density_with_shell_charges(
                &structure,
                basis,
                overlap,
                &density,
                1,
                input.charge_shell_charges,
            )
            .unwrap();
        exchange
            .add_fock(input, &mut [Array2::zeros(overlap.dim())])
            .unwrap();
        let shell_adjoint = exchange.last_shell_potential_handoff.as_ref().unwrap();
        assert!((term.energy - scalar).abs() < 1.0e-13);
        assert!(term.hessian.iter().any(|h| h.abs() > 1.0e-6));
        assert!(split.explicit_mulliken_bocorr_gradient[[1, 0]].abs() > 1.0e-7);
        for x in 0..metric.first.len() {
            let ds = metric.first.direction(x);
            let mut expected = split.explicit_mulliken_bocorr_gradient[[x / 3, x % 3]];
            for ((mu, nu), &value) in ds.indexed_iter() {
                expected -= value
                    * (split.overlap_handoff_adjoint[[mu, nu]]
                        + density[0][[mu, nu]] * shell_adjoint[basis.ao2sh[nu]]);
            }
            assert!((term.gradient[x] - expected).abs() < 1.0e-12);
            for y in 0..6 {
                assert!((term.hessian[[x, y]] - term.hessian[[y, x]]).abs() < 1.0e-12);
            }
            for axis in 0..3 {
                assert!((term.hessian[[x, axis]] + term.hessian[[x, 3 + axis]]).abs() < 1.0e-12);
            }
        }
    }
}
