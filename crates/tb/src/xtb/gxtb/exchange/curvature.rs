use super::super::kernel::dense_fock::{KfockCacheSources, KfockResponseSources, KfockResponseWeights};
use super::super::kernel::handoff::gxtb_get_kfock_scalar_response_from_prepared_products;
use super::super::kernel::source_stage::gxtb_kfock_onsite_fx_input_vectors;
use super::super::periodic::truncated::{for_each_supported_pair, Radial, Truncation};
use super::*;
use crate::xtb::gxtb::orbital_response::NuclearEnergyTerm;
use crate::xtb::qvszp::{
    molecular_metric_curvature, MetricProductSupport, MetricTangents, MolecularBasisDerivatives,
};
use nalgebra::Vector3;

pub(crate) struct ElectronicExchange {
    density: Vec<NuclearSpinExchange>,
    reference_overlap_support: Option<MetricProductSupport>,
    pub(crate) response_weights: KfockResponseWeights,
}

pub(crate) struct NuclearExchange {
    electronic: ElectronicExchange,
    shell_potential: Array1<Real>,
    radial: Vec<RadialPair>,
    atom_pairs: Vec<Vec<usize>>,
    overlap_support: MetricProductSupport,
    shell_charge_tangent: Array2<Real>,
    overlap_sources: Vec<Array2<Real>>,
    adjoint_scale: Real,
}

impl std::ops::Deref for NuclearExchange {
    type Target = ElectronicExchange;
    fn deref(&self) -> &ElectronicExchange {
        &self.electronic
    }
}

struct NuclearSpinExchange {
    ps: Array2<Real>,
    half_sps: Array2<Real>,
    invariant: Array2<Real>,
    accumulator: Array2<Real>,
    onsite_inputs: GxtbKfockOnsiteFxInputVectors,
    onsite_density_column: Array1<Real>,
    onsite_ps_diagonal: Array1<Real>,
}

impl NuclearSpinExchange {
    fn overlap_density(&self) -> ArrayView2<'_, Real> {
        self.ps.t()
    }

    fn directional_reference<'a>(&'a self, kfock: &'a GxtbKfockDenseFock) -> KfockDirectionalReference<'a> {
        KfockDirectionalReference {
            ps: self.ps.view(),
            sp: self.overlap_density(),
            half_sps: self.half_sps.view(),
            invariant: self.invariant.view(),
            accumulator: self.accumulator.view(),
            onsite_inputs: &self.onsite_inputs,
            onsite_density_column: self.onsite_density_column.view(),
            onsite_ps_diagonal: self.onsite_ps_diagonal.view(),
            one_based_column: 1,
            parameter_table: kfock.parameter_table.as_ref().expect("prepared exchange table"),
            local: kfock.local_correction_scales.as_ref().expect("prepared exchange damping"),
            fields: kfock.live_cache_fields.as_ref(),
            rotational: kfock.live_rotational_shell_scales.as_ref().map(|scales| scales.view()),
        }
    }
}

struct ExchangeAdjoint<'a> {
    nuclear: &'a NuclearExchange,
    gradient: Array1<Real>,
    overlap_weight: &'a mut Array2<Real>,
}

type ExchangeSources = (KfockCacheSources, Arc<GxtbExactAoBlocks>);

#[path = "field_pair.rs"]
mod field_pair;

impl ElectronicExchange {
    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    pub(crate) fn reference_products(&self, spin: usize) -> (&Array2<Real>, &Array2<Real>) {
        let reference = &self.density[spin];
        (&reference.ps, &reference.half_sps)
    }

    /// Differentiate the fixed-geometry cache with the reference fields intact.
    pub(crate) fn jacobian<const N: usize>(
        &self,
        owner: &Fock,
        input: DenseFockInput<'_>,
        density: &[Array2<Real>; N],
        charge: ArrayView1<'_, Real>,
    ) -> Result<[Array2<Real>; N]> {
        self.jacobian_with_products(
            owner, input, density, charge, std::array::from_fn(|_| None), None,
        )
    }

}

impl NuclearExchange {
    /// Apply the Jacobian and the Cartesian transpose to one density tangent.
    pub(crate) fn jacobian_and_contract<const N: usize>(
        &self,
        owner: &Fock,
        input: DenseFockInput<'_>,
        density: &[Array2<Real>; N],
        charge: ArrayView1<'_, Real>,
        overlap_weight: &mut Array2<Real>,
    ) -> Result<([Array2<Real>; N], Array1<Real>)> {
        let mut adjoint = ExchangeAdjoint {
            nuclear:self,
            gradient: Array1::zeros(3 * input.structure.natoms),
            overlap_weight,
        };
        let fock = self.jacobian_with_products(
            owner, input, density, charge, std::array::from_fn(|_| None), Some(&mut adjoint),
        )?;
        Ok((fock, adjoint.gradient))
    }

}

impl ElectronicExchange {
    pub(crate) fn jacobian_panel<const N: usize>(
        &self,
        owner: &Fock,
        input: DenseFockInput<'_>,
        density: &[[Array2<Real>; N]],
        charge: &[ArrayView1<'_, Real>],
    ) -> Result<Vec<[Array2<Real>; N]>> {
        // Dense overlaps already use one full GEMM per product.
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
        let kfock = owner.kfock().expect("prepared combined exchange");
        let mut products = products.map(Vec::into_iter);
        let mut sources = Vec::with_capacity(width);
        for (p, &q) in density.iter().zip(charge) {
            let products = std::array::from_fn(|spin| products[spin].next());
            sources.push(self.prepare_jacobian_sources(kfock, input, p, q, products, None)?);
        }
        // For symmetric S, S B = (Bᵀ S)ᵀ. Stack the transposes so each
        // supported overlap tile can serve every lane in one GEMM.
        let mut lowered = Array2::zeros(stacked.dim());
        for spin in 0..N {
            for (lane, channel) in sources.iter_mut().enumerate() {
                let invariant = channel[spin].0.invariant.take().expect("full exchange source");
                stacked.slice_mut(s![lane * nao..(lane + 1) * nao, ..]).assign(&invariant.t());
            }
            lowered.fill(0.0);
            support.add_right_product(&mut lowered, stacked.view(), input.overlap.view(), 0.5)?;
            for (lane, channel) in sources.iter_mut().enumerate() {
                let rows = lane * nao..(lane + 1) * nao;
                channel[spin].0.accumulator.scaled_add(1.0, &lowered.slice(s![rows.clone(), ..]).t());
                stacked.slice_mut(s![rows, ..]).assign(&channel[spin].0.accumulator);
            }
            lowered.fill(0.0);
            support.add_right_product(&mut lowered, stacked.view(), input.overlap.view(), 1.0)?;
            for (lane, channel) in sources.iter_mut().enumerate() {
                let rows = lane * nao..(lane + 1) * nao;
                channel[spin].0.sandwich.scaled_add(1.0, &lowered.slice(s![rows, ..]));
            }
        }
        sources.into_iter().map(|channel| {
            let handoff = Self::shell_handoff(&channel, input.basis.nsh);
            let mut fock = std::array::from_fn(|_| Array2::default((0, 0)));
            for ((sources, blocks), target) in channel.into_iter().zip(&mut fock) {
                *target = sources.finish(
                    input.overlap.view(), input.basis, N, &blocks, Some(support), Some(handoff.view()),
                    &kfock.matrix_pool,
                )?.0;
            }
            Ok(fock)
        }).collect()
    }

    fn jacobian_with_products<const N: usize>(
        &self,
        owner: &Fock,
        input: DenseFockInput<'_>,
        density: &[Array2<Real>; N],
        charge: ArrayView1<'_, Real>,
        products: [Option<(Array2<Real>, Array2<Real>)>; N],
        mut adjoint: Option<&mut ExchangeAdjoint<'_>>,
    ) -> Result<[Array2<Real>; N]> {
        let basis = input.basis;
        let kfock = owner.kfock().expect("prepared combined exchange");
        let sources = self.prepare_jacobian_sources(
            kfock, input, density, charge, products, adjoint.as_deref_mut(),
        )?;
        let handoff = Self::shell_handoff(&sources, basis.nsh);
        let mut fock = std::array::from_fn(|_| Array2::default((0, 0)));
        for (((sources, blocks), tangent), target) in sources.into_iter().zip(density).zip(&mut fock) {
            *target = kfock.lower_cache_sources(
                basis, input.overlap.view(), tangent.view(), N, &blocks,
                self.reference_overlap_support.as_ref(), sources, Some(handoff.view()),
            )?.0;
        }
        if let Some(adjoint) = adjoint {
            for ((i, j), weight) in adjoint.overlap_weight.indexed_iter_mut() {
                let shell = basis.ao2sh[j];
                for (p, dp) in input.density.iter().zip(density) {
                    *weight -= dp[[j, i]] * adjoint.nuclear.shell_potential[shell] + p[[j, i]] * handoff[shell];
                }
            }
        }
        Ok(fock)
    }

    fn prepare_jacobian_sources<const N: usize>(
        &self,
        kfock: &GxtbKfockDenseFock,
        input: DenseFockInput<'_>,
        density: &[Array2<Real>; N],
        charge: ArrayView1<'_, Real>,
        products: [Option<(Array2<Real>, Array2<Real>)>; N],
        mut adjoint: Option<&mut ExchangeAdjoint<'_>>,
    ) -> Result<Vec<ExchangeSources>> {
        let basis = input.basis;
        let fields = kfock.live_cache_fields.as_ref().ok_or_else(|| {
            Error::InvalidInput("missing live exchange response fields".into())
        })?;
        let fields_x = prepare_gxtb_kfock_live_cache_directional_derivatives(basis, fields, charge)?;
        let rotational = fields_x.rotational_shell_scales.as_slice().expect("owned shell scales");
        let mut output = Vec::with_capacity(N);
        for (s, (((reference, prepared), tangent), products)) in input.density.iter()
            .zip(&self.density).zip(density).zip(products).enumerate()
        {
            let sp = prepared.overlap_density();
            let sps = prepared.half_sps.view();
            let blocks = kfock.exact_response_blocks(tangent.view(), input.overlap.view())?;
            let products = if let Some(adjoint) = adjoint.as_deref_mut() {
                let (ps, half) = if let Some(products) = products {
                    products
                } else if let Some(support) = &self.reference_overlap_support {
                    let ps = support.right_product(tangent.view(), input.overlap.view())?;
                    let half = support.right_product(ps.t(), input.overlap.view())? * 0.5;
                    (ps, half)
                } else {
                    let ps = blocks.product(tangent.view(), input.overlap.view())?;
                    let half = blocks.symmetric_product(ps.t(), input.overlap.view())? * 0.5;
                    (ps, half)
                };
                adjoint.nuclear.contract_spin(
                    kfock, basis, input.structure.natoms, s, reference.view(), tangent.view(),
                    ps.view(), half.view(), &fields_x, adjoint,
                )?;
                Some((ps, half))
            } else {
                products
            };
            let response = KfockResponseSources {
                reference: [reference.view(), sp, sps],
                onsite: &prepared.onsite_inputs,
                lambda: fields_x.lambda_cache.view(),
                rotational,
                overlap_support: self.reference_overlap_support.as_ref(),
                tangent_products: products,
                weights: &self.response_weights,
            };
            let sources = kfock.prepare_cache_sources(
                input.structure, basis, input.overlap.view(), tangent.view(), N, &blocks,
                Some(response),
            )?;
            output.push((sources, blocks));
        }
        Ok(output)
    }

    fn shell_handoff(sources: &[ExchangeSources], nsh: usize) -> Array1<Real> {
        let mut handoff = Array1::zeros(nsh);
        for (sources, _) in sources {
            handoff += &sources.scalar();
        }
        handoff
    }

}

impl NuclearExchange {
    /// Stream the full exchange Fock derivative, including its shell handoff.
    pub(crate) fn direction(
        &self,
        owner: &Fock,
        input: DenseFockInput<'_>,
        x: usize,
        sx: ArrayView2<'_, Real>,
    ) -> Result<Vec<Array2<Real>>> {
        let basis = input.basis;
        let kfock = owner.kfock().expect("prepared combined exchange");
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
                bo.view(), true, None, prepared.directional_reference(kfock),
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
    fn contract_spin(
        &self,
        kfock: &GxtbKfockDenseFock,
        basis: &BasisSet,
        natoms: usize,
        spin: usize,
        p: ArrayView2<'_, Real>,
        dp: ArrayView2<'_, Real>,
        ps_x: ArrayView2<'_, Real>,
        half_x: ArrayView2<'_, Real>,
        fields_x: &GxtbKfockLiveCacheDirectionalDerivatives,
        adjoint: &mut ExchangeAdjoint<'_>,
    ) -> Result<()> {
        let fields = kfock.live_cache_fields.as_ref().expect("prepared exchange fields");
        let table = kfock.parameter_table.as_ref().expect("prepared exchange table");
        let local = kfock.local_correction_scales.as_ref().expect("prepared exchange damping");
        let rotational = kfock.live_rotational_shell_scales.as_ref().expect("prepared exchange scales");
        let zero_gamma = Array2::zeros((basis.nsh, basis.nsh));
        let zero_bo = Array2::zeros((natoms, natoms));
        let prepared = &self.density[spin];
        let sp = prepared.overlap_density();
        let half = prepared.half_sps.view();
        let first = gxtb_kfock_overlap_density_source_directional_derivative(
            basis, sp, sp.t(), ps_x.t(), ps_x, zero_bo.view(), table, zero_gamma.view(),
            local, fields, rotational.view(), Some(fields_x),
        )?;
        let invariant = gxtb_kfock_invariant_product_source_directional_derivative(
            basis, p, Some(dp), table, zero_gamma.view(), fields, rotational.view(), Some(fields_x),
        )?;
        let mut live = self.overlap_support.product(p, first.view())?;
        self.overlap_support.add_product(&mut live, sp.t(), invariant.view())?;
        let onsite_p = kfock_onsite_overlap_column(basis, dp, fields.charge_scaled_lambda.view())?
            + kfock_onsite_overlap_column(basis, p, fields_x.lambda_cache.view())?;
        let onsite_ps = kfock_onsite_overlap_column(
            basis, ps_x, fields.charge_scaled_lambda.view(),
        )? + kfock_onsite_overlap_column(basis, sp.t(), fields_x.lambda_cache.view())?;
        *adjoint.overlap_weight += &metric_overlap_handoff(
            &self.overlap_support, dp, ps_x, self.overlap_sources[spin].view(),
            prepared.onsite_density_column.view(),
            prepared.onsite_ps_diagonal.view(), self.adjoint_scale,
        )?;
        *adjoint.overlap_weight += &add_metric_overlap_columns(
            live, p, sp.t(), onsite_p.view(),
            onsite_ps.view(), self.adjoint_scale,
        );

        self.add_radial_gradient(basis, [p, sp, half], [dp, ps_x.t(), half_x], &mut adjoint.gradient);
        Ok(())
    }

    fn add_radial_gradient(
        &self, basis: &BasisSet, [p, sp, half]: [ArrayView2<'_, Real>; 3],
        [dp, sp_x, half_x]: [ArrayView2<'_, Real>; 3], gradient: &mut Array1<Real>,
    ) {
        for pair in &self.radial {
            let mut radial = 0.0;
            for ((a, b), &gamma) in pair.gamma_first.indexed_iter() {
                let a = basis.ish_at[pair.i] + a;
                let b = basis.ish_at[pair.j] + b;
                let a = basis.iao_sh[a]..basis.iao_sh[a] + basis.nao_sh[a];
                let b = basis.iao_sh[b]..basis.iao_sh[b] + basis.nao_sh[b];
                for i in a {
                    for j in b.clone() {
                        let mixed = sp_x[[j, i]] * sp[[i, j]] + sp[[j, i]] * sp_x[[i, j]];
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
        hessian_requested: bool,
        sites: &[algebra::orbit::SiteImage<'_>],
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
        let mut accumulators = Vec::with_capacity(input.nspin);
        let mut shell_adjoint = Array1::zeros(basis.nsh);
        for (density, spin) in input.density.iter().zip(&prepared) {
            let product = spin.exact_blocks.product(input.overlap.view(), spin.density_hadamard_source.view())?;
            let source = &spin.overlap_density_hadamard_source + &product;
            let accumulator=spin.response_accumulator(input.overlap,&product)?;
            accumulators.push(accumulator);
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
        let mut hessian = if hessian_requested {
            molecular_metric_curvature(input.structure, basis, moving, &overlap_adjoint)?
        } else {Array2::zeros((0,0))};
        let explicit = kfock_explicit_source_adjoints_for_compact_input(input, scale, &prepared)?;
        let pairs = radial_curvature(
            input,
            kfock.gamma_exchange_truncation,
            &explicit,
            &mut gradient,
            &mut hessian,
            hessian_requested,
        )?;
        let mut atom_pairs = vec![Vec::new(); input.structure.natoms];
        for (index, pair) in pairs.iter().enumerate() {
            atom_pairs[pair.i].push(index);
            atom_pairs[pair.j].push(index);
        }
        let response_weights = kfock.response_weights(input.structure, basis)?;
        let shell_charge_tangent = input.density.iter().take(input.nspin)
            .map(|p| overlap_first.shell_charge_derivatives(p.view(), basis.nsh))
            .reduce(|total, spin| total + spin)
            .expect("at least one exchange density channel");
        // The held-field term is quadratic in S. In local coordinates each
        // tangent touches one atom and its overlap neighbors.
        if hessian_requested {
            let extent = dof + input.structure.natoms;
            let mut held = Array2::zeros((extent, extent));
            for coordinate in 0..extent {
                let atom = if coordinate < dof {
                    coordinate / 3
                } else {
                    coordinate - dof
                };
                if sites[atom].representative != atom {
                    continue;
                }
                let (first_ao, last_ao) = active_atom_ao_range(basis, atom)?;
                let aos = first_ao..last_ao;
                let mut inner = metric_support.row_support(first_ao).to_vec();
                if !inner.iter().any(|span| span.contains(&first_ao)) {
                    let index = inner.partition_point(|span| span.end <= first_ao);
                    inner.insert(index, aos.clone());
                }
                let sx = overlap_first.local_direction(coordinate);
                for (density, spin) in input.density.iter().zip(&prepared) {
                    let p = density.view();
                    let ps_x = metric_support.right_atom_product(p, sx.view(), aos.clone())?;
                    let first = response_weights.overlap_source(ps_x.t(), ps_x.view());
                    let mut weight = Array2::zeros(input.overlap.dim());
                    metric_support.add_product_on_inner(&mut weight, p, first.view(), &inner)?;
                    metric_support.add_product_on_inner(
                        &mut weight,
                        ps_x.view(),
                        spin.density_hadamard_source.view(),
                        &inner,
                    )?;
                    let onsite = kfock_onsite_overlap_column(
                        basis,
                        ps_x.view(),
                        fields.charge_scaled_lambda.view(),
                    )?;
                    let tangent = overlap_first.contract_local_with(overlap_handoff_weight(
                        weight.view(),
                        p,
                        ps_x.view(),
                        spin.onsite_fx_density_column.view(),
                        onsite.view(),
                        adjoint_scale,
                    ));
                    held.column_mut(coordinate).scaled_add(1.0, &tangent);
                }
            }
            algebra::orbit::complete_site_columns(&mut held, sites);
            overlap_first.add_local_curvature(&held, &mut hessian)?;
            let mut mixed = Array2::<Real>::zeros((dof, dof));
            for x in 0..dof {
                let atom = x / 3;
                if sites[atom].representative != atom {
                    continue;
                }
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
                    gamma_x
                        .slice_mut(s![.., col..col + basis.nsh_at[other]])
                        .scaled_add(factor, &gamma);
                }
                let fields_x = prepare_gxtb_kfock_live_cache_directional_derivatives(
                    basis,
                    fields,
                    shell_charge_tangent.column(x),
                )?;
                for (density, spin) in input.density.iter().zip(&prepared) {
                    let density = density.view();
                    let (first, product) = radial_source_tangents(
                        basis,
                        start..stop,
                        density,
                        spin.overlap_density(),
                        gamma_x.view(),
                        bo_x.view(),
                        &fields_x,
                    )?;
                    // A radial tangent has offsite blocks only at the displaced
                    // atom. The charge-field tangent adds the onsite blocks.
                    let mut live = Array2::zeros(input.overlap.dim());
                    add_radial_source_product(basis, atom, density, first.view(), &mut live)?;
                    add_radial_source_product(
                        basis,
                        atom,
                        spin.density_overlap.view(),
                        product.view(),
                        &mut live,
                    )?;
                    let onsite_p =
                        kfock_onsite_overlap_column(basis, density, fields_x.lambda_cache.view())?;
                    let onsite_ps = kfock_onsite_overlap_column(
                        basis,
                        spin.density_overlap.view(),
                        fields_x.lambda_cache.view(),
                    )?;
                    let live = overlap_first.contract_with(overlap_handoff_weight(
                        live.view(),
                        density,
                        spin.density_overlap.view(),
                        onsite_p.view(),
                        onsite_ps.view(),
                        adjoint_scale,
                    ));
                    mixed.column_mut(x).scaled_add(1.0, &live);
                }
            }
            algebra::orbit::complete_site_columns(&mut mixed, sites);
            hessian += &(&mixed + &mixed.t());
        }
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
        // Retain the fixed reference products used by both directions.
        // The nuclear response does not need the full exchange replay.
        let response = NuclearExchange {
            electronic:ElectronicExchange::from_prepared(input,prepared,accumulators,response_weights)?,
            shell_potential: shell_adjoint,
            radial: pairs,
            atom_pairs,
            overlap_support: metric_support,

            shell_charge_tangent,
            overlap_sources,
            adjoint_scale,
        };
        Ok((NuclearEnergyTerm { energy, gradient, hessian }, response))
    }
}

/// Evaluate the symmetrized weight at the overlap tangent blocks.
fn overlap_handoff_weight<'a>(
    destination: ArrayView2<'a, Real>,
    density: ArrayView2<'a, Real>,
    density_overlap: ArrayView2<'a, Real>,
    onsite_density: ArrayView1<'a, Real>,
    onsite_density_overlap: ArrayView1<'a, Real>,
    scale: Real,
) -> impl Fn(usize, usize) -> Real + 'a {
    let entry = move |i, j| {
        destination[[i, j]]
            + 0.5 * density[[i, j]] * onsite_density_overlap[j]
            + 0.5 * density_overlap[[i, j]] * onsite_density[j]
    };
    move |i, j| scale * (entry(i, j) + entry(j, i))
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
    hessian_requested: bool,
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
            if !hessian_requested { continue; }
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
                        if hessian_requested { radial.second_derivative(distance)? } else { 0. },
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
                        if hessian_requested {
                            mfx_screened_gamma_radial_second_derivative_from_effective_hardness(distance, reference, hardness, kernel)?
                        } else { 0. },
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
            true,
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
        let identity: Vec<_> = (0..structure.natoms).collect();
        let sites: Vec<_> = identity.iter().map(|&representative| algebra::orbit::SiteImage {
            representative, permutation: &identity, rotation: nalgebra::Matrix3::identity(),
        }).collect();
        let (term, _) = exchange
            .fixed_density_curvature(input, &moving, &metric.first, true, &sites)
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

impl GxtbKfockGradientIntermediates {
    fn response_accumulator(
        &self,
        overlap: &Array2<Real>,
        product: &Array2<Real>,
    ) -> Result<Array2<Real>> {
        let mut accumulator = self.overlap_density_hadamard_source.clone();
        accumulator.scaled_add(0.5, product);
        gxtb_kfock_add_symmetric_onsite_source(
            &mut accumulator,
            overlap.view(),
            self.onsite_fx_density_column.view(),
        )?;
        Ok(accumulator)
    }
}

impl ElectronicExchange {
    fn from_prepared(
        input: DenseFockInput<'_>,
        prepared: Vec<GxtbKfockGradientIntermediates>,
        accumulators: Vec<Array2<Real>>,
        response_weights: KfockResponseWeights,
    ) -> Result<Self> {
        let basis = input.basis;
        let density = prepared
            .into_iter()
            .zip(accumulators)
            .zip(input.density)
            .map(|((spin, accumulator), density)| {
                let product = &spin.density_overlap * input.overlap;
                let onsite_inputs = gxtb_kfock_onsite_fx_input_vectors(
                    density.view(),
                    1,
                    spin.density_overlap.view(),
                    product.view(),
                )?;
                Ok(NuclearSpinExchange {
                    ps: spin.density_overlap,
                    half_sps: spin.half_overlap_density_overlap,
                    invariant: spin.density_hadamard_source,
                    accumulator,
                    onsite_inputs,
                    onsite_density_column: spin.onsite_fx_density_column,
                    onsite_ps_diagonal: spin.onsite_fx_density_overlap_diagonal,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            density,
            response_weights,
            reference_overlap_support: MetricProductSupport::from_overlap(
                basis,
                input.overlap.view(),
            ),
        })
    }
}

impl Fock {
    pub(crate) fn electronic_exchange(
        &mut self,
        input: DenseFockInput<'_>,
    ) -> Result<ElectronicExchange> {
        let scale = self.term_weights.combined_exchange;
        kfock_hadamard_energy(self.kfock_mut(), input, scale)?;
        let kfock = self
            .kfock_mut()
            .ok_or_else(|| Error::InvalidInput("missing combined exchange fields".into()))?;
        let prepared = kfock_gradient_intermediates_for_input(kfock, input)?;
        let accumulators = prepared
            .iter()
            .map(|spin| {
                let product = spin
                    .exact_blocks
                    .product(input.overlap.view(), spin.density_hadamard_source.view())?;
                spin.response_accumulator(input.overlap, &product)
            })
            .collect::<Result<_>>()?;
        ElectronicExchange::from_prepared(
            input,
            prepared,
            accumulators,
            kfock.response_weights(input.structure, input.basis)?,
        )
    }
}
